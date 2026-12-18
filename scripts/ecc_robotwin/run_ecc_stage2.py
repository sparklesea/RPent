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

"""ECC RoboTwin stage 2: search per-task cloud-call rules.

Each task uses the stage-1 memory read-only and tries configurations from the
least to most GPT-heavy escalation rule. A configuration is accepted only after
it succeeds `success_threshold` times on the same seed; if none reaches the
threshold, the strongest configuration is selected.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).resolve().parent / "run_ecc_stage2_episode.sh"
WORKER_MODEL = "openai-chat:qwen3.6-27b"
SENIOR_MODEL = "openai:gpt-6-astra"
CONFIGS = [
    (False, 8, 4),
    (True, 8, 4),
    (False, 4, 4),
    (True, 4, 4),
    (True, 4, 3),
    (True, 4, 2),
]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from twin_runtime import (  # noqa: E402
    load_tasks,
    parse_episode,
    start_shared_vla,
    stop_shared_vla,
    utc_now,
    validate_memory,
    write_json,
)


def config_name(index: int, config: tuple[bool, int, int]) -> str:
    gpt_plan, checkin, errors = config
    return f"c{index + 1}_{'gptplan' if gpt_plan else 'qwenplan'}_K{checkin}_N{errors}"


def run_episode(
    task: dict[str, Any],
    config: tuple[bool, int, int],
    *,
    run_dir: Path,
    memory_dir: Path,
    gpu: str,
    settings: dict[str, Any],
    attempt: int,
) -> dict[str, Any]:
    gpt_plan, checkin, errors = config
    output_dir = (
        run_dir
        / f"{task['task_name']}_s{task['seed']}"
        / config_name(CONFIGS.index(config), config)
    )
    if settings["success_threshold"] > 1:
        output_dir = (
            output_dir
            / f"threshold_{settings['success_threshold']}"
            / f"attempt_{attempt}"
        )
    result_path = output_dir / "result.json"
    if result_path.exists():
        row = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            row.get("worker_model") != settings["model"]
            or row.get("seed") != task["seed"]
        ):
            raise ValueError(
                f"Different model in {result_path}. Use a separate run directory."
            )
        if row.get("environment_success") is not None:
            return row

    output_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "RACE_WORKER_MODEL": settings["model"],
            "TASK_NAME": task["task_name"],
            "SEED": str(task["seed"]),
            "OUTPUT_DIR": str(output_dir),
            "MEMORY_DIR": str(memory_dir),
            "GPU": gpu,
            "ROBOTWIN_ASSETS_PATH": settings["assets_path"],
            "LINGBOT_MODEL_PATH": settings["model_path"],
            "INFINI_BASE_URL": settings["worker_base_url"],
            "RPENT_BASE_URL": settings["senior_base_url"],
            "SESSION_TIMEOUT_S": str(settings["timeout_s"]),
            "TOOL_TIMEOUT_S": str(settings["timeout_s"]),
            "MAX_TURNS": str(settings["max_turns"]),
            "MAX_EPISODE_STEPS": str(settings["max_episode_steps"]),
            "RPENT_ESCALATION_PLAN": "1" if gpt_plan else "0",
            "RPENT_ESCALATION_CHECKIN": str(checkin),
            "RPENT_ESCALATION_ERRORS": str(errors),
            "VLA_ENDPOINT": settings["vla_endpoints"][gpu],
        }
    )
    if settings["rpent"]:
        environment["RPENT_BIN"] = settings["rpent"]

    started = time.monotonic()
    timed_out = False
    with (output_dir / "stdout.log").open("w", encoding="utf-8") as stdout:
        try:
            completed = subprocess.run(
                [str(RUNNER)],
                cwd=ROOT,
                env=environment,
                stdout=stdout,
                stderr=subprocess.STDOUT,
                timeout=settings["subprocess_timeout_s"],
                check=False,
            )
            return_code = completed.returncode
        except subprocess.TimeoutExpired:
            return_code = 124
            timed_out = True
            stdout.write(
                f"\n[runner] subprocess timeout after "
                f"{settings['subprocess_timeout_s']}s\n"
            )

    result = {
        "phase": 2,
        "task": task["task_name"],
        "seed": task["seed"],
        "task_language": task["task_language"],
        "gpu": gpu,
        "worker_model": settings["model"],
        "worker_reasoning_effort": "none",
        "senior_model": SENIOR_MODEL,
        "senior_reasoning_effort": "high",
        "config": {
            "gpt_plan": gpt_plan,
            "checkin_K": checkin,
            "errors_N": errors,
        },
        "success_threshold": settings["success_threshold"],
        "attempt": attempt,
        "planner_timeout_s": settings["timeout_s"],
        "tool_timeout_s": settings["timeout_s"],
        "exit_code": return_code,
        "subprocess_timeout": timed_out,
        "elapsed_s": round(time.monotonic() - started, 1),
        **parse_episode(output_dir),
        "finished_at": utc_now(),
    }
    write_json(result_path, result)
    return result


def run_rung(
    index: int,
    history: list[dict[str, Any]],
    task: dict[str, Any],
    *,
    run_dir: Path,
    rules_dir: Path,
    memory_dir: Path,
    gpu: str,
    settings: dict[str, Any],
) -> dict[str, Any] | None:
    task_name = task["task_name"]
    rule_path = rules_dir / f"{task_name}.json"
    config = CONFIGS[index]
    name = config_name(index, config)
    attempt_results = []
    successes = 0
    for attempt in range(1, settings["success_threshold"] + 1):
        result = run_episode(
            task,
            config,
            run_dir=run_dir,
            memory_dir=memory_dir,
            gpu=gpu,
            settings=settings,
            attempt=attempt,
        )
        if result["environment_success"] is None:
            raise RuntimeError(
                f"No environment result for {task_name} at {name}. Check stdout.log before resuming."
            )
        attempt_results.append(result)
        if not result.get("solved"):
            break
        successes += 1

    config_success = successes >= settings["success_threshold"]
    history.append(
        {
            "config": name,
            "success": config_success,
            "attempts": len(attempt_results),
            "successes": successes,
            "gpt_calls": sum(result.get("gpt_calls", 0) for result in attempt_results),
            "turns": [result.get("turns") for result in attempt_results],
            "finish_status": [
                result.get("finish_status") for result in attempt_results
            ],
            "subprocess_timeout": any(
                bool(result.get("subprocess_timeout")) for result in attempt_results
            ),
        }
    )
    if not config_success and index + 1 < len(CONFIGS):
        return None
    rule = {
        "task": task_name,
        "search_seed": task["seed"],
        "worker_model": settings["model"],
        "rule": {
            "gpt_plan": config[0],
            "checkin_K": config[1],
            "errors_N": config[2],
        },
        "config": name,
        "solved_in_search": config_success,
        "episodes": sum(item.get("attempts", 1) for item in history),
        "gpt_calls_in_search": sum(item["gpt_calls"] for item in history),
        "success_threshold": settings["success_threshold"],
        "history": history,
        "written_at": utc_now(),
    }
    write_json(rule_path, rule)
    return rule


def collect_rules(rules_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(rules_dir.glob("*.json"))
    ]


def update_status(
    run_dir: Path,
    rules: list[dict[str, Any]],
    total: int,
    entry_index: int,
    settings: dict[str, Any],
) -> None:
    episodes = [item for rule in rules for item in rule.get("history", [])]
    write_json(
        run_dir / "status.json",
        {
            "phase": 2,
            "worker_model": settings["model"],
            "worker_reasoning_effort": "none",
            "senior_model": SENIOR_MODEL,
            "senior_reasoning_effort": "high",
            "entry_index": entry_index,
            "task_config": "demo_randomized",
            "planned_task_count": total,
            "finished_count": len(rules),
            "solved_in_search_count": sum(
                bool(rule.get("solved_in_search")) for rule in rules
            ),
            "episode_count": sum(item.get("attempts", 1) for item in episodes),
            "successful_episode_count": sum(
                item.get("successes", 1 if item.get("success") else 0)
                for item in episodes
            ),
            "gpt_call_count": sum(rule.get("gpt_calls_in_search", 0) for rule in rules),
            "updated_at": utc_now(),
        },
    )


def parse_args(default_model: str = WORKER_MODEL) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("rules_dir", type=Path)
    parser.add_argument("memory_dir", type=Path)
    parser.add_argument("--assets-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--workers-per-gpu", type=int, default=5)
    parser.add_argument("--entry-index", type=int, default=1)
    parser.add_argument("--success-threshold", type=int, default=1)
    parser.add_argument("--timeout-s", type=int, default=1200)
    parser.add_argument("--subprocess-timeout-s", type=int, default=1200)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    parser.add_argument("--worker-base-url", default="https://cloud.infini-ai.com/maas")
    parser.add_argument("--senior-base-url", default="https://ai.soruxgpt.com")
    parser.add_argument("--rpent", default=None)
    parser.add_argument(
        "--model",
        default=os.environ.get("RACE_WORKER_MODEL", default_model),
        help="RPent model ID, including its provider prefix",
    )
    args = parser.parse_args()
    if args.workers_per_gpu < 1:
        parser.error("--workers-per-gpu must be positive")
    if args.timeout_s < 1 or args.subprocess_timeout_s < 1:
        parser.error("timeouts must be positive")
    if args.max_turns < 1 or args.max_episode_steps < 1:
        parser.error("--max-turns and --max-episode-steps must be positive")
    if args.success_threshold < 1:
        parser.error("--success-threshold must be positive")
    return args


def main(*, default_model: str = WORKER_MODEL) -> int:
    args = parse_args(default_model)
    if not RUNNER.is_file():
        raise RuntimeError(f"stage-2 episode runner not found: {RUNNER}")
    if not Path(args.assets_path).is_dir():
        raise RuntimeError(f"RoboTwin assets not found: {args.assets_path}")
    if not Path(args.model_path).is_dir():
        raise RuntimeError(f"LingBot model not found: {args.model_path}")
    if not os.environ.get("INFINI_API_KEY"):
        raise RuntimeError("INFINI_API_KEY is required")
    if not os.environ.get("RPENT_API_KEY"):
        raise RuntimeError("RPENT_API_KEY is required")

    tasks = load_tasks(args.entry_index)
    validate_memory(args.memory_dir, tasks)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.rules_dir.mkdir(parents=True, exist_ok=True)

    settings = {
        "model": args.model,
        "assets_path": str(Path(args.assets_path).resolve()),
        "model_path": str(Path(args.model_path).resolve()),
        "worker_base_url": args.worker_base_url,
        "senior_base_url": args.senior_base_url,
        "timeout_s": args.timeout_s,
        "subprocess_timeout_s": args.subprocess_timeout_s,
        "max_turns": args.max_turns,
        "max_episode_steps": args.max_episode_steps,
        "rpent": args.rpent,
        "workers_per_gpu": args.workers_per_gpu,
        "success_threshold": args.success_threshold,
        "vla_endpoints": {},
    }
    rules = collect_rules(args.rules_dir)
    seeds = {task["task_name"]: task["seed"] for task in tasks}
    for rule in rules:
        if (
            rule.get("worker_model", WORKER_MODEL) != args.model
            or rule.get("success_threshold", 1) != args.success_threshold
            or rule.get("search_seed") != seeds.get(rule["task"])
            or rule.get("algorithm")
        ):
            raise ValueError(
                f"Incompatible rule for {rule['task']}. Use a separate rules directory."
            )
    finished_tasks = {rule["task"] for rule in rules}
    write_json(
        args.run_dir / "batch.json",
        {
            "stage": "ECC RoboTwin stage 2 call-rule search",
            "worker_model": settings["model"],
            "worker_reasoning_effort": "none",
            "senior_model": SENIOR_MODEL,
            "senior_reasoning_effort": "high",
            "entry_index": args.entry_index,
            "success_threshold": args.success_threshold,
            "configs": [
                config_name(index, config) for index, config in enumerate(CONFIGS)
            ],
            "timeout_s": args.timeout_s,
            "tool_timeout_s": args.timeout_s,
            "gpus": args.gpus.split(","),
            "workers_per_gpu": args.workers_per_gpu,
            "memory_dir": str(args.memory_dir.resolve()),
            "rules_dir": str(args.rules_dir.resolve()),
            "started_at": utc_now(),
        },
    )

    pending = [task for task in tasks if task["task_name"] not in finished_tasks]
    update_status(args.run_dir, rules, len(tasks), args.entry_index, settings)

    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("--gpus requires distinct GPU ids")
    histories = {task["task_name"]: [] for task in pending}
    shared_vlas: dict[str, tuple[subprocess.Popen, str]] = {}
    try:
        for gpu in gpus if pending else []:
            shared_vlas[gpu] = start_shared_vla(
                gpu, Path(settings["model_path"]), args.run_dir
            )
            settings["vla_endpoints"][gpu] = shared_vlas[gpu][1]

        slots = dict.fromkeys(gpus, args.workers_per_gpu)
        with ThreadPoolExecutor(max_workers=sum(slots.values())) as pool:
            for index in range(len(CONFIGS)):
                if not pending:
                    break
                queue = list(reversed(pending))
                running = {}
                while queue or running:
                    while queue and max(slots.values()):
                        gpu = max(slots, key=slots.__getitem__)
                        task = queue.pop()
                        slots[gpu] -= 1
                        future = pool.submit(
                            run_rung,
                            index,
                            histories[task["task_name"]],
                            task,
                            run_dir=args.run_dir,
                            rules_dir=args.rules_dir,
                            memory_dir=args.memory_dir,
                            gpu=gpu,
                            settings=settings,
                        )
                        running[future] = gpu
                    done, _ = wait(running, return_when=FIRST_COMPLETED)
                    for future in done:
                        slots[running.pop(future)] += 1
                        rule = future.result()
                        if rule is None:
                            continue
                        rules.append(rule)
                        finished_tasks.add(rule["task"])
                        update_status(
                            args.run_dir, rules, len(tasks), args.entry_index, settings
                        )
                        print(
                            f"{len(rules)}/{len(tasks)} {rule['task']} {rule['config']}",
                            flush=True,
                        )
                pending = [
                    task for task in pending if task["task_name"] not in finished_tasks
                ]
    finally:
        for process, _ in shared_vlas.values():
            stop_shared_vla(process)

    rules = collect_rules(args.rules_dir)
    update_status(args.run_dir, rules, len(tasks), args.entry_index, settings)
    chosen_counts: dict[str, int] = {}
    for rule in rules:
        chosen_counts[rule["config"]] = chosen_counts.get(rule["config"], 0) + 1
    write_json(
        args.run_dir / "summary.json",
        {
            "tasks": len(rules),
            "solved_in_search": sum(
                bool(rule.get("solved_in_search")) for rule in rules
            ),
            "episodes": sum(rule.get("episodes", 0) for rule in rules),
            "gpt_calls_in_search": sum(
                rule.get("gpt_calls_in_search", 0) for rule in rules
            ),
            "chosen_config_counts": dict(sorted(chosen_counts.items())),
            "finished_at": utc_now(),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
