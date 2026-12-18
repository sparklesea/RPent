#!/usr/bin/env python3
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

"""Evaluate optional Qwen-gated Best-of-M proposals on RoboTwin.

This runner reuses the stage-2 Qwen memory and the same per-task GPT memory as
the K8/K4 collaborative evaluation. It intentionally loads no stage-2 call
rules. In the default mode every planner request samples ``M`` Qwen candidates
and sends one verifier request to GPT. With ``--qwen-gate``, Qwen first reviews
its own candidates and GPT is called only when Qwen rejects the whole set.
"""

from __future__ import annotations

import collections
import os
import sys
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ecc_robotwin.evaluation import (
    SENIOR,
    WORKER,
    evaluate,
    parse_args,
    parser_for,
)
from scripts.ecc_robotwin.twin_runtime import log_rows

RUNNER = Path(__file__).resolve().parent / "run_candidate_verify_episode.sh"


def parse_selection_log(output_dir: Path) -> dict[str, Any]:
    """Aggregate candidate/verifier calls from one completed episode."""
    path = output_dir / "candidate_selection.jsonl"
    rows = log_rows(path)
    histogram = collections.Counter(
        int(row["selected_candidate"])
        for row in rows
        if isinstance(row.get("selected_candidate"), int)
    )
    return {
        "candidate_requests": len(rows),
        "qwen_calls": sum(len(row.get("candidates") or []) for row in rows)
        + sum("gate_text" in row or "gate_error" in row for row in rows),
        "gpt_calls": sum(
            "selector_text" in row or "selection_error" in row for row in rows
        ),
        "gate_calls": sum("gate_text" in row or "gate_error" in row for row in rows),
        "gate_selections": sum(row.get("gate_decision") == "select" for row in rows),
        "gate_rejections": sum(row.get("gate_decision") == "none" for row in rows),
        "gate_disagreements": sum(
            row.get("gate_decision") == "disagreement" for row in rows
        ),
        "gpt_escalations": sum(bool(row.get("gpt_escalated")) for row in rows),
        "fallback_count": sum(bool(row.get("invalid_selection")) for row in rows),
        "selection_histogram": dict(sorted(histogram.items())),
    }


def main() -> int:
    parser = parser_for(cloud_flag="selector")
    parser.add_argument("--candidate-count", type=int, default=4)
    parser.add_argument("--candidate-concurrency", type=int, default=1)
    parser.add_argument(
        "--qwen-gate",
        action="store_true",
        help="Ask Qwen to select before falling back to GPT",
    )
    parser.add_argument(
        "--gate-min-tool-agreement",
        type=int,
        default=1,
        help="Minimum matching tool sequences for a local selection",
    )
    args = parse_args(parser)
    if args.candidate_count < 1 or args.candidate_concurrency < 1:
        parser.error("candidate count and concurrency must be positive")
    if not 1 <= args.gate_min_tool_agreement <= args.candidate_count:
        parser.error("--gate-min-tool-agreement must be within candidate count")
    phase = (
        "qwen-gate-gpt-fallback-eval"
        if args.qwen_gate
        else "qwen-candidate-verify-eval"
    )
    stage = (
        "RoboTwin Qwen-gated Best-of-M with GPT fallback"
        if args.qwen_gate
        else "RoboTwin Best-of-M Qwen with GPT verifier"
    )
    return evaluate(
        args,
        RUNNER,
        stage,
        {
            "phase": phase,
            "worker_model": os.getenv("RACE_WORKER_MODEL", WORKER),
            "worker_reasoning_effort": "none",
            "selector_model": SENIOR,
            "selector_reasoning_effort": "high",
            "candidate_count": args.candidate_count,
            "candidate_concurrency": args.candidate_concurrency,
            "qwen_gate": args.qwen_gate,
            "gate_min_tool_agreement": args.gate_min_tool_agreement,
        },
        {
            "RPENT_CANDIDATE_COUNT": str(args.candidate_count),
            "RPENT_CANDIDATE_CONCURRENCY": str(args.candidate_concurrency),
            "RPENT_CANDIDATE_QWEN_GATE": str(int(args.qwen_gate)),
            "RPENT_CANDIDATE_GATE_MIN_TOOL_AGREEMENT": str(
                args.gate_min_tool_agreement
            ),
        },
        read_log=parse_selection_log,
    )


if __name__ == "__main__":
    raise SystemExit(main())
