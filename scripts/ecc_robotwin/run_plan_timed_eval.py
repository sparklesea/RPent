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

"""Evaluate the RoboTwin GPT-plan / Qwen-execute timed-replan baseline.

GPT-6 plans initially and at each elapsed interval (default 600 s).
Qwen executes the plan. The models read separate task memories.
"""

from __future__ import annotations

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ecc_robotwin.evaluation import SENIOR, evaluate, parse_args, parser_for

RUNNER = Path(__file__).resolve().parent / "run_plan_timed_episode.sh"


def main() -> int:
    parser = parser_for(default_dir="robotwin-plan-timed-eval")
    parser.add_argument("--replan-interval-s", type=float, default=600.0)
    args = parse_args(parser)
    if args.replan_interval_s < 0:
        parser.error("--replan-interval-s must not be negative")
    return evaluate(
        args,
        RUNNER,
        "RoboTwin GPT-plan / Qwen-execute timed-replan baseline",
        {
            "phase": "plan-timed-eval",
            "policy": "gpt_plan_qwen_execute_timed_replan",
            "worker_model": "openai-chat:qwen3.8-27b",
            "worker_reasoning_effort": "none",
            "senior_model": SENIOR,
            "senior_reasoning_effort": "high",
            "replan_interval_s": args.replan_interval_s,
        },
        {
            "RPENT_PLAN_TIMED": "1",
            "RPENT_PLAN_TIME_REPLAN_S": str(args.replan_interval_s),
        },
    )


if __name__ == "__main__":
    raise SystemExit(main())
