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

"""Evaluate the RoboTwin BRACE-style event-triggered replanning baseline."""

from __future__ import annotations

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ecc_robotwin.evaluation import SENIOR, evaluate, parse_args, parser_for

RUNNER = Path(__file__).resolve().parent / "run_brace_episode.sh"


def main() -> int:
    parser = parser_for(default_dir="robotwin-brace-event-eval", brace=True)
    parser.add_argument("--checkin", type=int, default=8)
    parser.add_argument("--errors", type=int, default=4)
    parser.add_argument("--stall-window", type=int, default=4)
    parser.add_argument("--stall-span-m", type=float, default=0.01)
    parser.add_argument("--max-vetoes", type=int, default=1)
    args = parse_args(parser)
    if args.checkin < 1 or args.errors < 1 or args.max_vetoes < 0:
        parser.error("checkin and errors must be positive and max-vetoes non-negative")
    if args.stall_window < 2 or args.stall_span_m < 0:
        parser.error("--stall-window must be >= 2 and --stall-span-m non-negative")
    controls = {
        "brace_checkin": args.checkin,
        "brace_errors": args.errors,
        "brace_stall_window": args.stall_window,
        "brace_stall_span_m": args.stall_span_m,
        "brace_max_vetoes": args.max_vetoes,
    }
    return evaluate(
        args,
        RUNNER,
        "RoboTwin BRACE-style event-triggered replanning baseline",
        dict(
            phase="brace-event-eval",
            policy="gpt_plan_qwen_execute_brace_event_replan",
            worker_model="openai-chat:qwen3.8-27b",
            worker_reasoning_effort="none",
            senior_model=SENIOR,
            senior_reasoning_effort="high",
            episode_timeout_s=args.timeout_s,
            triggers=["initial_plan", "tool_errors", "eef_stall", "periodic_checkin"],
            **controls,
        ),
        {
            "RPENT_BRACE": "1",
            **{"RPENT_" + k.upper(): str(v) for k, v in controls.items()},
        },
    )


if __name__ == "__main__":
    raise SystemExit(main())
