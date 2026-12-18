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

"""Evaluate per-turn Qwen routing between Qwen and GPT on RoboTwin.

Every planner request first asks Qwen for a route. Qwen then handles the action
when the decision is ``qwen``; GPT handles it when the decision is ``gpt``. The
Qwen branch uses the stage-2 local memory profile, while the GPT branch receives
the same per-task memory used by the previous collaborative evaluations.
"""

from __future__ import annotations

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

RUNNER = Path(__file__).resolve().parent / "run_qwen_router_episode.sh"


def parse_router_log(output_dir: Path) -> dict[str, Any]:
    """Aggregate router decisions and model calls from one episode."""
    path = output_dir / "qwen_router.jsonl"
    rows = log_rows(path)
    router_calls = len(rows)
    selected_qwen = sum(row.get("selected") == "qwen" for row in rows)
    selected_gpt = sum(row.get("selected") == "gpt" for row in rows)
    return {
        "router_requests": router_calls,
        "qwen_calls": router_calls + selected_qwen,
        "gpt_calls": selected_gpt,
        "qwen_route_count": selected_qwen,
        "gpt_route_count": selected_gpt,
        "route_error_count": sum(bool(row.get("route_error")) for row in rows),
        "route_fallback_count": sum(bool(row.get("route_fallback")) for row in rows),
        "qwen_action_error_count": sum(bool(row.get("qwen_error")) for row in rows),
        "gpt_action_error_count": sum(bool(row.get("gpt_error")) for row in rows),
    }


def main() -> int:
    parser = parser_for(cloud_flag="gpt")
    parser.add_argument("--gpt-model", default=SENIOR)
    parser.add_argument("--gpt-reasoning-effort", default="high")
    parser.add_argument("--router-temperature", type=float, default=0.0)
    args = parse_args(parser)
    if not 0 <= args.router_temperature <= 2:
        parser.error("--router-temperature must be between 0 and 2")
    worker = os.getenv("RACE_WORKER_MODEL", WORKER)
    return evaluate(
        args,
        RUNNER,
        "RoboTwin per-turn Qwen routing between Qwen and GPT",
        {
            "phase": "qwen-router-gpt-memory-eval",
            "worker_model": worker,
            "worker_reasoning_effort": "none",
            "router_model": worker,
            "router_temperature": args.router_temperature,
            "gpt_model": args.gpt_model,
            "gpt_reasoning_effort": args.gpt_reasoning_effort,
        },
        {
            "RPENT_QWEN_ROUTER_GPT_MODEL": args.gpt_model,
            "RPENT_QWEN_ROUTER_GPT_REASONING_EFFORT": args.gpt_reasoning_effort,
            "RPENT_QWEN_ROUTER_TEMPERATURE": str(args.router_temperature),
        },
        read_log=parse_router_log,
    )


if __name__ == "__main__":
    raise SystemExit(main())
