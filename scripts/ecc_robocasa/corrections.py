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

"""Verify frozen correction files used by optional evaluation arms."""

from __future__ import annotations

import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scripts.ecc_robocasa import common as C

PRODUCT_SCHEMA = "rc-ecc-s3-product/1"


def render_file(entries: list[dict[str, Any]]) -> str:
    return "".join(
        f"- [{e['id']}] ({e['status']}; trigger: {e['trigger']}) situation: {e['situation']} | "
        f"diagnosis: {e['diagnosis']} | fix: {e['fix']}\n"
        for e in entries
    )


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
        if md.is_file() and md.read_text(encoding="utf-8") != render_file(entries):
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
