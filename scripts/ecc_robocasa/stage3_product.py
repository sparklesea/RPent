# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Freeze and verify the task corrections produced by stage 3."""

from __future__ import annotations

import json
import shutil
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import reflect as R
from scripts.ecc_robocasa import stage1 as S1
from scripts.ecc_robocasa.stage3_config import (
    PRODUCT_SCHEMA,
    STAGE,
    STOP_REASONS,
    reflection_model,
    v2_settings,
)

if TYPE_CHECKING:
    from scripts.ecc_robocasa.stage3 import Stage3


def chain_problems(stage: Stage3, task: str) -> list[str]:
    """The task's memory chain: each reflection edits the previous reflection's entries, and
    each snapshot renders them (parallel sessions: the entries at the start of its session)."""
    problems = []
    rows = []
    history = stage.corrections_dir(task) / "history.jsonl"
    if history.exists():
        rows = [
            json.loads(line)
            for line in history.read_text().splitlines()
            if line.strip()
        ]
    recorded = {row["episode"]: row.get("reflection_json_sha256") for row in rows}
    previous: list[dict[str, Any]] = []
    session_memory: list[dict[str, Any]] = []
    for e in range(stage.budget):
        if e % stage.attempts == 0:
            session_memory = previous
        path = stage.reflection_path(task, e)
        snapshot = stage.snapshot(task, e)
        if not path.exists():
            break
        record = C.read_json(path) or {}
        if record.get("entries_before") != previous:
            problems.append(
                f"{stage.name_of(e)}: entries_before differ from the previous entries_after"
            )
        ran_with = session_memory if stage.parallel else previous
        if snapshot.exists() and snapshot.read_text(encoding="utf-8") != R.render_file(
            ran_with
        ):
            problems.append(
                f"{stage.name_of(e)}: corrections_used.md is not "
                + ("its session's memory" if stage.parallel else "the previous memory")
            )
        if stage.parallel and not set(record.get("used") or []) <= {
            str(x["id"]) for x in ran_with
        }:
            problems.append(
                f"{stage.name_of(e)}: entries counted as used that the episode was not shown"
            )
        if recorded.get(record.get("episode")) not in (None, C.sha256_file(path)):
            problems.append(
                f"{stage.name_of(e)}: reflection.json changed after it was written"
            )
        if stage.v2:
            problems.extend(v2_chain_problems(stage, task, e, record, ran_with))
        previous = record.get("entries_after") or []
    return problems


def v2_chain_problems(
    stage: Stage3,
    task: str,
    e: int,
    record: Mapping[str, Any],
    ran_with: list[dict[str, Any]],
) -> list[str]:
    """Stage 3 v2's checks of one reflection: the episode ran on its session's seed; with
    cross-scene verification every entry verified here was in the episode's corrections file
    as it stood (``ran_with``, the memory the snapshot renders) and applied in this successful
    episode on another seed than its text's, and a verified entry's text never changes; with
    scene-free entries every field the reflection added or changed passes the scene check the
    runner applies (:func:`reflect.item_problems`, the episode's task language)."""
    name, problems = stage.name_of(e), []
    seed = stage.seed_of(e)
    episode = C.read_json(stage.episode_dir(task, e) / "episode.json") or {}
    if episode.get("seed") != seed or record.get("seed") != seed:
        problems.append(f"{name}: not recorded on its session's seed {seed}")
    before = {str(x["id"]): x for x in record.get("entries_before") or []}
    after = {str(x["id"]): x for x in record.get("entries_after") or []}
    shown = {str(x["id"]): x for x in ran_with}
    if stage.cross_scene:
        for i, x in after.items():
            if x.get("status") != "verified":
                continue
            old = before.get(i)
            if old is not None and old.get("status") == "verified":
                if any(x.get(f) != old.get(f) for f in R.ENTRY_FIELDS):
                    problems.append(f"{name}: verified entry {i} changed its text")
                continue
            by = x.get("verified_by") or {}
            stood = (
                old is not None
                and i in shown
                and all(
                    shown[i].get(k) == old.get(k) for k in ("trigger", *R.ENTRY_FIELDS)
                )
            )
            if (
                not stood
                or by.get("episode") != record.get("episode")
                or not record.get("success")
                or i not in set(record.get("used") or [])
                or by.get("seed") != seed
                or old.get("text_seed") in (None, seed)
                or x.get("text_seed") != old.get("text_seed")
                or {"episode": record.get("episode"), "seed": seed, "success": True}
                not in (x.get("applied_in") or [])
            ):
                problems.append(
                    f"{name}: entry {i} is verified without a success on another scene "
                    "that was shown it as it stood"
                )
    if stage.scene_free and record.get("status") == "applied":
        language = R.task_language(Path(record.get("try_dir") or ""))
        for i, x in after.items():
            old = before.get(i)
            if old is None:  # added here: every field, and the trigger
                item, add = x, True
            else:  # revised here: the fields that changed
                item = {f: x.get(f) for f in R.ENTRY_FIELDS if x.get(f) != old.get(f)}
                add = False
                if not item:
                    continue
            found = R.item_problems(item, language, stage.allowed_numbers, add=add)
            if found:
                problems.append(
                    f"{name}: entry {i} is not scene-free: "
                    + "; ".join(
                        f"{p['field']} {p['rule']} ({p['match']!r})" for p in found[:2]
                    )
                )
    return problems


def freeze(
    stage: Stage3,
    manifest: Mapping[str, Any],
    *,
    allow_incomplete: bool = False,
    allow_cross_task_writes: bool = False,
) -> dict[str, Any]:
    """Copy every task's kept memory into ``product/final``, hash it and make it read-only."""
    product = stage.layout.product
    if (product / "FROZEN").exists():
        return verify(product)
    records = {task: C.read_json(stage.record_path(task)) for _, task in stage.tasks}
    missing = [t for t, r in records.items() if not r]
    if missing:
        raise SystemExit(
            f"cannot freeze: {len(missing)} task(s) are not final: {missing[:10]}"
        )
    incomplete = [t for t, r in records.items() if r["status"] == "infra_exhausted"]
    if incomplete and not allow_incomplete:
        raise SystemExit(
            f"cannot freeze: {len(incomplete)} task(s) stopped on infrastructure errors "
            f"(requeue them, or freeze --allow-incomplete): {incomplete}"
        )
    writers = {
        t: [
            h["file_access"]["cross_writes"]
            for h in r["history"]
            if (h.get("file_access") or {}).get("cross_writes")
        ]
        for t, r in records.items()
    }
    writers = {t: w for t, w in writers.items() if w}
    if writers and not allow_cross_task_writes:
        raise SystemExit(
            "refusing to freeze: episodes wrote into another task's folder or another run "
            f"(inspect, then freeze --allow-cross-task-writes): {json.dumps(writers)[:1500]}"
        )
    chains = {t: chain_problems(stage, t) for _, t in stage.tasks}
    chains = {t: p for t, p in chains.items() if p}
    if chains:
        raise SystemExit(
            f"refusing to freeze: broken correction-memory chains: {json.dumps(chains)[:1500]}"
        )
    s1_now = S1.verify(Path(manifest["inputs"]["s1"]["product"]))
    if (
        not s1_now.get("ok")
        or s1_now["corpus_tree_sha256"]
        != manifest["inputs"]["s1"]["corpus_tree_sha256"]
    ):
        raise SystemExit(
            "the stage-1 product changed during the run; refusing to freeze"
        )
    rules = manifest["inputs"]["rules"]
    for task, digest in rules["files"].items():
        path = Path(rules["folder"]) / rules["name"].format(task=task)
        if not path.is_file() or C.sha256_file(path) != digest:
            raise SystemExit(
                f"the stage-2 rule of {task} changed during the run; refusing to freeze"
            )
    if product.exists():
        S1._make_writable(product)
        shutil.rmtree(product)
    (product / "final").mkdir(parents=True)
    for _, task in stage.tasks:
        for suffix in (".md", ".json"):
            shutil.copyfile(
                stage.layout.task_dir(task) / f"final{suffix}",
                product / "final" / f"{task}{suffix}",
            )
    C.atomic_write_json(product / "tasks.json", records)
    summary = summarize(records)
    C.atomic_write_json(product / "summary.json", summary)
    files = C.tree_files(product / "final")
    tree = C.tree_hash(files)
    model, effort = reflection_model(stage.cfg)
    doc = {
        "schema": PRODUCT_SCHEMA,
        "stage": STAGE,
        "run_id": manifest["run_id"],
        "created_at": C.now_iso(),
        "code": manifest["code"],
        "config_sha256": manifest["config_sha256"],
        "experiment_sha256": manifest["experiment_sha256"],
        "seed": stage.seed,
        "budget": manifest["budget"],
        "inputs": manifest["inputs"],
        "reflection": {"model": model, "reasoning_effort": effort},
        "final": "final",
        "final_tree_sha256": tree,
        "files": files,
        "tasks_json_sha256": C.sha256_file(product / "tasks.json"),
        "summary_json_sha256": C.sha256_file(product / "summary.json"),
        "summary": summary,
        "incomplete_accepted": incomplete,
        "cross_task_writes_accepted": writers,
        "tasks": {
            task: {
                k: rec.get(k)
                for k in (
                    "split",
                    "status",
                    "rule",
                    "rung",
                    "episodes",
                    "first_success",
                    "entries_kept",
                    "final_md_sha256",
                    *(("stop_reason", "sessions_run") if stage.v2 else ()),
                )
            }
            for task, rec in records.items()
        },
    }
    if stage.v2:
        doc["v2"] = v2_settings(stage.cfg)
    C.atomic_write_json(product / "PRODUCT.json", doc)
    S1._make_read_only(product / "final")
    C.atomic_write_text(product / "FROZEN", tree + "\n")
    for name in ("PRODUCT.json", "tasks.json", "summary.json", "FROZEN"):
        (product / name).chmod(0o444)
    C.append_jsonl(
        stage.layout.progress, {"event": "frozen", "final_tree_sha256": tree}
    )
    return {
        "ok": True,
        "final_tree_sha256": tree,
        "files": len(files),
        "product": str(product),
    }


def summarize(records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """run_ecc_stage3's ``summary.json`` fields plus the reflections, the errors trigger and cost."""
    recs = list(records.values())
    v2 = (
        {
            "stop_reasons": {
                reason: sum(1 for r in recs if r.get("stop_reason") == reason)
                for reason in STOP_REASONS
            },
            "sessions_run": sum(int(r.get("sessions_run") or 0) for r in recs),
            "scene_free": {
                k: sum(int((r.get("scene_free") or {}).get(k) or 0) for r in recs)
                for k in (
                    "reflections_with_rejections",
                    "rejected_items",
                    "rewritten_kept",
                    "dropped",
                )
            },
        }
        if any("stop_rule" in r for r in recs)
        else {}
    )
    return {
        **_summary(records, recs),
        **v2,
    }


def _summary(
    records: Mapping[str, Mapping[str, Any]], recs: list[Mapping[str, Any]]
) -> dict[str, Any]:
    return {
        "tasks": len(recs),
        "solved": sum(bool(r["solved"]) for r in recs),
        "episodes": sum(r["episodes"] for r in recs),
        "gpt_calls_in_episodes": sum(r["gpt_calls_in_episodes"] for r in recs),
        "reflections": sum(
            r["reflections"]["applied"] + r["reflections"]["unparsed"] for r in recs
        ),
        "reflections_skipped": sum(r["reflections"]["skipped"] for r in recs),
        "verified_entries": sum(r["entries_kept"] for r in recs),
        "tasks_with_entries": sum(bool(r["entries_kept"]) for r in recs),
        "errors_trigger": sum(r["errors_trigger"] for r in recs),
        "infra_exhausted": sorted(
            t for t, r in records.items() if r["status"] == "infra_exhausted"
        ),
        "usd": {
            k: round(sum(r["usd"][k] for r in recs), 2)
            for k in ("episodes", "reflections", "total")
        },
        "by_split": {
            split: {
                "tasks": sum(1 for r in recs if r["split"] == split),
                "solved": sum(1 for r in recs if r["split"] == split and r["solved"]),
            }
            for split in C.SPLITS
        },
    }


def v2_product_problems(final: Path, doc: Mapping[str, Any]) -> list[str]:
    """A cross-scene product's provenance: every kept entry was verified by a success on a
    session seed other than its text's seed, and ``<Task>.md`` renders exactly the kept entries."""
    seeds = set((doc.get("v2") or {}).get("session_seeds") or [])
    problems = []
    for task in doc["tasks"]:
        data = C.read_json(final / f"{task}.json") or {}
        entries = data.get("entries") or []
        for x in entries:
            by = x.get("verified_by") or {}
            if (
                x.get("status") != "verified"
                or by.get("seed") not in seeds
                or x.get("text_seed") not in seeds
                or by.get("seed") == x.get("text_seed")
                or not any(
                    a.get("episode") == by.get("episode")
                    and a.get("seed") == by.get("seed")
                    and a.get("success")
                    for a in x.get("applied_in") or []
                )
            ):
                problems.append(
                    f"{task}: entry {x.get('id')} has no cross-scene verification"
                )
        md = final / f"{task}.md"
        if md.is_file() and md.read_text(encoding="utf-8") != R.render_file(entries):
            problems.append(f"{task}.md does not render {task}.json's entries")
    return problems


def verify(product: Path) -> dict[str, Any]:
    """Recompute a frozen stage-3 product's hashes (what the final test does before reading it)."""
    doc = C.read_json(product / "PRODUCT.json")
    if not doc or doc.get("schema") != PRODUCT_SCHEMA:
        return {"ok": False, "error": "no PRODUCT.json with the stage-3 schema"}
    files = C.tree_files(product / doc["final"])
    problems = []
    if C.tree_hash(files) != doc["final_tree_sha256"]:
        changed = sorted(set(files.items()) ^ set(doc["files"].items()))
        problems.append(
            f"final/ hash mismatch ({len(changed)} differing entries, e.g. {changed[:3]})"
        )
    frozen = (
        (product / "FROZEN").read_text().strip()
        if (product / "FROZEN").exists()
        else None
    )
    if frozen != doc["final_tree_sha256"]:
        problems.append("FROZEN marker missing or different")
    for name, key in (
        ("tasks.json", "tasks_json_sha256"),
        ("summary.json", "summary_json_sha256"),
    ):
        if not (product / name).is_file() or C.sha256_file(product / name) != doc[key]:
            problems.append(f"{name} changed")
    expected = {f"{t}{s}" for t in doc["tasks"] for s in (".md", ".json")}
    if set(files) != expected:
        problems.append(
            f"final/ holds {len(files)} files, expected {len(expected)} (<Task>.md and .json)"
        )
    writable = [
        p
        for p in (product / doc["final"]).rglob("*")
        if p.stat().st_mode & stat.S_IWUSR
    ]
    if writable:
        problems.append(f"{len(writable)} final/ entries are writable")
    if (doc.get("v2") or {}).get("cross_scene_verify"):
        problems.extend(v2_product_problems(product / doc["final"], doc))
    return {
        "ok": not problems,
        "problems": problems,
        "final_tree_sha256": doc["final_tree_sha256"],
        "files": len(files),
    }
