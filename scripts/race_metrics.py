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

"""Cloud usage and episode averages for the RACE evaluation tables."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import fmean


def senior_calls(path: Path) -> tuple[list[dict], bool]:
    """Retain observed calls even when a watchdog truncates the last row."""
    calls = []
    seen = False
    try:
        with path.open() as log:
            for line in log:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    return calls, False
                seen = True
                if (
                    row.get("role") == "senior"
                    and "error" not in row
                    and not row.get("cancelled")
                ):
                    calls.append(row)
    except (OSError, ValueError):
        return calls, False
    return calls, seen


def sum_known(rows: list[dict], key: str) -> float | None:
    values = [row.get(key) for row in rows]
    return None if None in values else sum(values)


def cloud_usage(stats: dict, log: Path, mode: str) -> dict:
    """Count completed GPT requests. Use transcript totals for cloud-only runs."""
    if mode == "qwen":
        return {"gpt_calls": 0, "gpt_cost_usd": 0.0}
    observed = {}
    if mode == "gpt":
        count = stats.get("requests")
        tokens = [
            stats.get(k)
            for k in ("total_input_tokens", "cache_read_tokens", "total_output_tokens")
        ]
    elif mode == "escalation":
        calls, complete = senior_calls(log)
        reasons = Counter(str(row.get("reason") or "unknown") for row in calls)
        observed = {"senior_reason_counts": dict(reasons), "usage_complete": complete}
        if not complete:
            return {**observed, "gpt_calls": len(calls) or None, "gpt_cost_usd": None}
        count = len(calls)
        tokens = []
        for key in ("input_tokens", "cached_input_tokens", "output_tokens"):
            tokens.append(sum_known(calls, key))
    else:
        return {"gpt_calls": None, "gpt_cost_usd": None}
    prompt, cached, output = tokens
    cost = None
    if count is not None and None not in tokens and 0 <= cached <= prompt:
        cost = ((prompt - cached) * 10 + cached + output * 50) / 1e6
    return {
        **observed,
        "gpt_calls": count,
        "gpt_cost_usd": cost,
    }


def paper_metrics(rows: list[dict], planned: int) -> dict:
    """Table II uses successful episodes. Table III includes failures."""
    solved = [r for r in rows if r["success"]]
    complete = len(rows) == planned

    def averages(group):
        result = {"episodes": len(group)}
        for field in ("gpt_calls", "gpt_cost_usd", "elapsed_s"):
            values = [
                None
                if field == "gpt_calls" and r.get("usage_complete") is False
                else r.get(field)
                for r in group
            ]
            result[field] = (
                fmean(values) if complete and values and None not in values else None
            )
        return result

    return {
        "planned": planned,
        "complete": complete,
        "success_pct": 100 * len(solved) / planned if planned and complete else None,
        "table_ii": averages(solved),
        "table_iii": averages(rows),
    }
