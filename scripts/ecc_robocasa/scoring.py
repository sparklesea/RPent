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

"""Task-weighted scores, paired comparisons and text reports for Target50."""

from __future__ import annotations

import itertools
import json
import math
import random
import statistics
from collections.abc import Mapping
from typing import Any

from scripts.ecc_robocasa import common as C


def binom_two_sided(b: int, c: int) -> float:
    """Exact two-sided sign test; with discordant cell counts it is the exact McNemar test."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def task_weighted(outcomes: Mapping[tuple[str, str], list[bool]]) -> dict[str, Any]:
    """Target50 rates (%): per split the mean of its tasks' rates; overall the mean over all tasks."""
    per_task = {key: sum(v) / len(v) for key, v in outcomes.items() if v}
    out: dict[str, Any] = {}
    for split in C.SPLITS:
        rates = [r for (s, _), r in per_task.items() if s == split]
        out[split] = 100 * statistics.fmean(rates) if rates else None
        out[f"{split}_tasks"] = len(rates)
    out["overall"] = 100 * statistics.fmean(per_task.values()) if per_task else None
    out["tasks"] = len(per_task)
    return out


def sign_flip_test(
    diffs: list[float], *, permutations: int, seed: int
) -> dict[str, Any]:
    """Two-sided task-clustered permutation test of mean(d_t) = 0, flipping each task's sign.

    ``d_t`` is a task's mean paired difference (arm A minus arm B over its cells),
    so swapping the arms of all of a task's cells flips its sign. Exact over all
    sign patterns when at most 16 tasks differ; otherwise Monte Carlo with
    ``permutations`` draws and p = (1 + hits) / (1 + draws).
    """
    if not diffs:
        return {"stat": None, "p": None, "method": "none", "tasks_differing": 0}
    stat = statistics.fmean(diffs)
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    m, total = len(nonzero), len(diffs)
    target = abs(stat) - 1e-12
    if m == 0:
        return {"stat": stat, "p": 1.0, "method": "exact", "tasks_differing": 0}
    if m <= 16:
        hits = sum(
            1
            for signs in itertools.product((1, -1), repeat=m)
            if abs(sum(s * d for s, d in zip(signs, nonzero)) / total) >= target
        )
        return {"stat": stat, "p": hits / 2**m, "method": "exact", "tasks_differing": m}
    rng = random.Random(seed)
    hits = sum(
        1
        for _ in range(permutations)
        if abs(sum(d if rng.random() < 0.5 else -d for d in nonzero) / total) >= target
    )
    return {
        "stat": stat,
        "p": (1 + hits) / (1 + permutations),
        "method": f"monte_carlo_{permutations}",
        "tasks_differing": m,
    }


def bootstrap_ci(diffs: list[float], *, draws: int, seed: int) -> list[float] | None:
    """95 % percentile interval of mean(d_t), resampling tasks with replacement."""
    if len(diffs) < 2 or draws <= 0:
        return None
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(draws)
    )
    return [means[int(0.025 * (draws - 1))], means[int(math.ceil(0.975 * (draws - 1)))]]


def scored(record: Mapping[str, Any], include_mismatch: bool = False) -> bool:
    """A record counts when its final launch was valid and its escalation log matched the arm."""
    return bool(record.get("valid")) and (
        include_mismatch or record.get("evidence_ok") is not False
    )


def paired(
    records: list[Mapping[str, Any]],
    a: str,
    b: str,
    *,
    permutations: int,
    bootstrap: int,
    seed: int,
    include_mismatch: bool = False,
) -> dict[str, Any]:
    """Arm ``a`` against arm ``b`` on the cells scored in both."""
    by = {
        (r["arm"], r["task"], r["seed"], r["rep"]): r
        for r in records
        if r["arm"] in (a, b) and scored(r, include_mismatch)
    }
    cells = sorted({k[1:] for k in by if k[0] == a} & {k[1:] for k in by if k[0] == b})
    split_of = {r["task"]: r["split"] for r in records}
    out: dict[str, Any] = {"a": a, "b": b, "cells": len(cells)}
    for scope in (*C.SPLITS, "all"):
        cs = [c for c in cells if scope == "all" or split_of[c[0]] == scope]
        win_a = [c for c in cs if by[(a, *c)]["success"] and not by[(b, *c)]["success"]]
        win_b = [c for c in cs if by[(b, *c)]["success"] and not by[(a, *c)]["success"]]
        per_task: dict[str, list[float]] = {}
        for c in cs:
            per_task.setdefault(c[0], []).append(
                float(by[(a, *c)]["success"]) - float(by[(b, *c)]["success"])
            )
        diffs = [statistics.fmean(v) for v in per_task.values()]
        up = sum(1 for d in diffs if d > 1e-12)
        down = sum(1 for d in diffs if d < -1e-12)
        ci = bootstrap_ci(diffs, draws=bootstrap, seed=seed)
        out[scope] = {
            "cells": len(cs),
            "a_success": sum(1 for c in cs if by[(a, *c)]["success"]),
            "b_success": sum(1 for c in cs if by[(b, *c)]["success"]),
            "a_only": len(win_a),
            "b_only": len(win_b),
            "mcnemar_p": binom_two_sided(len(win_a), len(win_b)),
            "tasks": len(diffs),
            "tasks_a_better": up,
            "tasks_b_better": down,
            "sign_test_p": binom_two_sided(up, down),
            "task_weighted_diff_pct": 100 * statistics.fmean(diffs) if diffs else None,
            "permutation": sign_flip_test(diffs, permutations=permutations, seed=seed),
            "bootstrap_ci_pct": [100 * x for x in ci] if ci else None,
        }
    return out


def arm_summary(
    records: list[Mapping[str, Any]],
    arm: str,
    include_mismatch: bool = False,
    invalid_as_failure: bool = False,
) -> dict[str, Any]:
    """One arm's success, GPT-6 calls, error trigger and cost over its scored episodes.

    Rates count the scored episodes only (as the Target50 ablation scorer does);
    with ``invalid_as_failure`` an episode that stayed invalid after its retries
    counts as a failed cell in the rates (a leaderboard-style denominator).
    """
    mine = [r for r in records if r["arm"] == arm]
    valid = [r for r in mine if scored(r, include_mismatch)]
    outcomes: dict[tuple[str, str], list[bool]] = {}
    for r in valid:
        outcomes.setdefault((r["split"], r["task"]), []).append(bool(r["success"]))
    if invalid_as_failure:
        for r in mine:
            if not r.get("valid"):
                outcomes.setdefault((r["split"], r["task"]), []).append(False)
    n = len(valid)
    successes = sum(1 for r in valid if r["success"])
    reasons: dict[str, int] = {}
    senior = worker = errors_turns = errors_episodes = 0
    usd = usd_worker = usd_senior = 0.0
    runs = []
    for r in valid:
        ep = r.get("episode") or {}
        for reason, count in (ep.get("gpt_calls_by_reason") or {}).items():
            reasons[reason] = reasons.get(reason, 0) + int(count or 0)
        senior += int(ep.get("gpt_calls") or 0)
        worker += int((ep.get("qwen") or {}).get("calls") or 0)
        errors_turns += int(ep.get("errors_trigger") or 0)
        errors_episodes += int((ep.get("errors_trigger") or 0) > 0)
        usd += float(r.get("usd") or 0.0)
        usd_worker += float((ep.get("qwen") or {}).get("usd") or 0.0)
        usd_senior += float((ep.get("gpt6") or {}).get("usd") or 0.0)
        if r.get("error_runs"):
            runs.append(r["error_runs"]["max_run"])
    audit_keys = ("cross_reads", "cross_writes", "memory_writes", "code_dir_writes")
    summary = {
        "arm": arm,
        "final": len(mine),
        "scored": n,
        "successes": successes,
        "invalid": sum(1 for r in mine if not r.get("valid")),
        "evidence_mismatch": sum(
            1 for r in mine if r.get("valid") and r.get("evidence_ok") is False
        ),
        "task_weighted_pct": task_weighted(outcomes),
        "gpt6_calls_per_episode": senior / n if n else None,
        "gpt6_calls_per_episode_by_reason": {
            k: v / n for k, v in sorted(reasons.items()) if v
        }
        if n
        else {},
        "qwen_calls_per_episode": worker / n if n else None,
        "errors_trigger": {
            "turns": errors_turns,
            "episodes": errors_episodes,
            "episodes_with_errored_run_ge": {
                str(k): sum(1 for x in runs if x >= k) for k in (2, 3, 4)
            },
            "episodes_with_transcript": len(runs),
        },
        "usd_per_episode": usd / n if n else None,
        "usd_per_success": usd / successes if successes else None,
        "usd_scored": usd,
        "usd_qwen": usd_worker,
        "usd_gpt6": usd_senior,
        "usd_all_launches": sum(float(r.get("usd_all_tries") or 0.0) for r in mine),
        "flagged_file_access": sorted(
            r["job_id"]
            for r in mine
            if any((r.get("file_tool_audit") or {}).get(k) for k in audit_keys)
        ),
    }
    takeovers = [
        t
        for r in valid
        if isinstance(t := (r.get("episode") or {}).get("vla_takeover"), Mapping)
    ]
    if takeovers:  # only arms with the VLA takeover: other summaries keep their keys
        summary["vla_takeover"] = takeover_summary(takeovers, n)
    bases = [
        b
        for r in valid
        if isinstance(b := (r.get("episode") or {}).get("baseline"), Mapping)
    ]
    if bases:  # only baseline arms
        summary["baseline"] = baseline_summary(bases, n)
    return summary


def baseline_summary(counts: list[Mapping[str, Any]], episodes: int) -> dict[str, Any]:
    """A baseline arm's replayed method events, summed over its scored episodes (and per episode)."""
    totals: dict[str, Any] = {"name": sorted({str(c.get("name")) for c in counts})}
    for c in counts:
        for key, value in c.items():
            if isinstance(value, bool) or key == "name":
                continue
            if isinstance(value, (int, float)):
                totals[key] = totals.get(key, 0) + value
            elif isinstance(value, Mapping):
                bucket = totals.setdefault(key, {})
                for k, v in value.items():
                    bucket[str(k)] = bucket.get(str(k), 0) + int(v or 0)
            elif isinstance(value, str):
                bucket = totals.setdefault(key, {})
                bucket[value] = bucket.get(value, 0) + 1
    totals["per_episode"] = {
        k: v / episodes
        for k, v in totals.items()
        if isinstance(v, (int, float)) and episodes
    }
    return totals


def takeover_summary(counts: list[Mapping[str, Any]], episodes: int) -> dict[str, Any]:
    """Takeovers, their turns, endings and unreviewed finishes over an arm's scored episodes."""

    def tally(key: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in counts:
            for k, v in (c.get(key) or {}).items():
                out[k] = out.get(k, 0) + int(v or 0)
        return dict(sorted(out.items()))

    return {
        "trigger": sorted({str(c.get("trigger") or "vla_fail") for c in counts}),
        "takeovers_per_episode": sum(int(c.get("takeovers") or 0) for c in counts)
        / episodes,
        "turns_per_episode": sum(int(c.get("turns") or 0) for c in counts) / episodes,
        "episodes_with_takeover": sum(1 for c in counts if c.get("takeovers")),
        "ends": tally("ends"),
        "end_events": tally("end_events"),
        "open_at_end": sum(1 for c in counts if c.get("open_at_end")),
        "unreviewed_finishes": sum(int(c.get("finishes") or 0) for c in counts),
        "finish_status": tally("finish_status"),
    }


def score(
    records: list[Mapping[str, Any]],
    arms: list[str],
    pairs: list[tuple[str, str]],
    *,
    permutations: int,
    bootstrap: int,
    seed: int,
    include_mismatch: bool = False,
    invalid_as_failure: bool = False,
) -> dict[str, Any]:
    return {
        "invalid_as_failure": invalid_as_failure,
        "arms": {
            arm: arm_summary(records, arm, include_mismatch, invalid_as_failure)
            for arm in arms
        },
        "pairs": [
            paired(
                records,
                a,
                b,
                permutations=permutations,
                bootstrap=bootstrap,
                seed=seed,
                include_mismatch=include_mismatch,
            )
            for a, b in pairs
        ],
    }


def _num(value: float | None, fmt: str = "{:.1f}") -> str:
    return "-" if value is None else fmt.format(value)


def format_score(doc: Mapping[str, Any]) -> str:
    lines = [
        "per arm: task-weighted success % (Target50: a split = mean of its tasks' rates; overall = mean over tasks; "
        + (
            "invalid episodes count as failures)"
            if doc.get("invalid_as_failure")
            else "scored episodes only)"
        ),
        f"  {'arm':<18} {'scored':>6} {'succ':>5} {'atomic':>7} {'seen':>6} {'unseen':>7} {'overall':>8} | "
        f"{'GPT-6/ep':>8} {'Qwen/ep':>7} | {'$/ep':>6} {'$/succ':>7} {'$ all':>8} | invalid mismatch",
    ]
    for arm, s in doc["arms"].items():
        tw = s["task_weighted_pct"]
        lines.append(
            f"  {arm:<18} {s['scored']:>6} {s['successes']:>5} {_num(tw['atomic']):>7} "
            f"{_num(tw['composite_seen']):>6} {_num(tw['composite_unseen']):>7} {_num(tw['overall']):>8} | "
            f"{_num(s['gpt6_calls_per_episode'], '{:.2f}'):>8} {_num(s['qwen_calls_per_episode']):>7} | "
            f"{_num(s['usd_per_episode'], '{:.2f}'):>6} {_num(s['usd_per_success'], '{:.2f}'):>7} "
            f"{s['usd_all_launches']:>8.2f} | {s['invalid']:>7} {s['evidence_mismatch']:>8}"
        )
    lines.append("GPT-6 calls per episode by reason; the N-error trigger")
    for arm, s in doc["arms"].items():
        reasons = (
            ", ".join(
                f"{k} {v:.2f}" for k, v in s["gpt6_calls_per_episode_by_reason"].items()
            )
            or "none"
        )
        e = s["errors_trigger"]
        ge = e["episodes_with_errored_run_ge"]
        lines.append(
            f"  {arm:<18} {reasons}; errors turns {e['turns']} in {e['episodes']} episodes; "
            f"episodes with >= 2/3/4 errored tool results in a row: {ge['2']}/{ge['3']}/{ge['4']} "
            f"of {e['episodes_with_transcript']} with a transcript"
        )
        if s["flagged_file_access"]:
            lines.append(
                f"    file-tool access outside the task: {', '.join(s['flagged_file_access'][:8])}"
            )
        b = s.get("baseline")
        if b:
            shown = {k: round(v, 2) for k, v in b["per_episode"].items()}
            lines.append(
                f"    baseline {'/'.join(b['name'])} per episode: {json.dumps(shown, sort_keys=True)}"
            )
        t = s.get("vla_takeover")
        if t:
            lines.append(
                f"    takeovers ({'/'.join(t['trigger'])}): {t['takeovers_per_episode']:.2f}/ep, "
                f"{t['turns_per_episode']:.2f} GPT-6 turns/ep, {t['episodes_with_takeover']} episodes "
                f"with one; ends {t['ends']} (events {t['end_events']}), open at the end "
                f"{t['open_at_end']}; unreviewed finishes {t['unreviewed_finishes']} {t['finish_status']}"
            )
    for p in doc["pairs"]:
        lines.append(f"{p['a']} vs {p['b']}: {p['cells']} cells scored in both")
        for scope in (*C.SPLITS, "all"):
            q = p[scope]
            if not q["cells"]:
                continue
            perm, ci = q["permutation"], q["bootstrap_ci_pct"]
            lines.append(
                f"  {scope:<17} {q['cells']:>4} cells: solved {q['a_success']} vs {q['b_success']}; only "
                f"{p['a']} {q['a_only']}, only {p['b']} {q['b_only']}, McNemar p = {q['mcnemar_p']:.4f}; tasks "
                f"better {q['tasks_a_better']}/{q['tasks_b_better']}, sign p = {q['sign_test_p']:.4f}; "
                f"task-weighted diff {_num(q['task_weighted_diff_pct'])} pts, permutation p = "
                f"{_num(perm['p'], '{:.4f}')} ({perm['method']})"
                + (f", 95% CI [{ci[0]:.1f}, {ci[1]:.1f}]" if ci else "")
            )
    return "\n".join(lines)
