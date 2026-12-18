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

"""Evaluate Qwen+GPT collaborative RoboTwin control with stage-2 rules.

The Qwen worker reads the stage-1 task memory. The GPT-6 senior reads a
separate per-task memory rendered from the official RoboTwin GPT corpus and
receives it through the escalation correction hook. Both evaluation seeds are
run for all selected tasks, using the same stage-2 call rule for every
occurrence of a task.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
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
from scripts.ecc_robotwin.twin_runtime import parse_episode as parse_episode
from scripts.ecc_robotwin.twin_runtime import routing_controls

RUNNER = Path(__file__).resolve().parent / "run_collab_eval_episode.sh"


def load_rules(rules_dir: Path) -> dict[str, dict[str, Any]]:
    rules: dict[str, dict[str, Any]] = {}
    for path in sorted(rules_dir.glob("*.json")):
        rule = json.loads(path.read_text(encoding="utf-8"))
        task = rule.get("task")
        if not task:
            raise ValueError(f"rule has no task: {path}")
        if task in rules:
            raise ValueError(f"duplicate rule for task {task!r}")
        required = {"gpt_plan", "checkin_K", "errors_N"}
        if not required.issubset(rule.get("rule") or {}):
            raise ValueError(f"rule is missing fields: {path}")
        rules[task] = rule
    return rules


def main(*, default_model: str = WORKER, compact: bool = False) -> int:
    parser = parser_for(rules=True)
    parser.add_argument(
        "--model", default=os.getenv("RACE_WORKER_MODEL", default_model)
    )
    parser.add_argument("--compact", action="store_true", default=compact)
    args = parse_args(parser)
    rules = load_rules(args.rules_dir)
    controls = routing_controls()

    def config(run: dict) -> tuple[dict, dict]:
        task = run["task_name"]
        if task not in rules:
            raise ValueError(f"Missing rule for {task}")
        doc = rules[task]
        if doc.get("search_seed") is None:
            warnings.warn(f"{task}: legacy rule has no search seed", stacklevel=2)
        elif int(doc["search_seed"]) == run["seed"]:
            raise ValueError(f"{task}: evaluation overlaps search seed {run['seed']}")
        if doc.get("routing", controls) != controls:
            raise ValueError(f"{task}: search and evaluation routing controls differ")
        rule = doc["rule"]
        fields = {"rule": rule, "rule_config": doc["config"]}
        if args.compact:
            fields["tool_variant"] = "compact_memory_ref_chunks"
        return fields, {
            "RPENT_ESCALATION_PLAN": str(int(rule["gpt_plan"])),
            "RPENT_ESCALATION_CHECKIN": str(rule["checkin_K"]),
            "RPENT_ESCALATION_ERRORS": str(rule["errors_N"]),
        }

    return evaluate(
        args,
        RUNNER,
        "RoboTwin Qwen+GPT collaborative evaluation",
        {
            "phase": "qwen-gpt-collab-eval",
            "worker_model": args.model,
            "worker_reasoning_effort": "none",
            "senior_model": SENIOR,
            "senior_reasoning_effort": "high",
            "compact": args.compact,
            "routing": controls,
        },
        {"RACE_ROBOT": "robotwin_compact" if args.compact else "robotwin"},
        per_run=config,
    )


if __name__ == "__main__":
    raise SystemExit(main())
