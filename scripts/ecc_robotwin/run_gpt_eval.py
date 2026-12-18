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

"""Run RoboTwin GPT-6 evaluations against GPT's own fixed memory snapshot.

Each requested evaluation entry produces one independent episode. The batch
launcher starts one shared LingBot VLA server per GPU and never publishes run
artifacts back into the memory directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ecc_robotwin.evaluation import (
    SENIOR,
    evaluate,
    parse_args,
    parser_for,
)

RUNNER = Path(__file__).resolve().parent / "run_eval_gpt.sh"


def main() -> int:
    parser = parser_for(solo=True)
    parser.add_argument("--base-url", default=os.getenv("RPENT_BASE_URL"))
    args = parse_args(parser)
    return evaluate(
        args,
        RUNNER,
        "RoboTwin GPT memory evaluation",
        {
            "phase": "gpt-memory-eval",
            "memory_profile": "hf",
            "model": SENIOR,
            "reasoning_effort": "high",
        },
        {"RPENT_BASE_URL": args.base_url},
    )


if __name__ == "__main__":
    raise SystemExit(main())
