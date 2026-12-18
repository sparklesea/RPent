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

"""ECC RoboTwin stage 1: device-side task-memory exploration.

Qwen alone explores all 50 ``demo_randomized`` tasks using the first
official seed entry for each task. Each task uses independent exploration
sessions with a per-session planner timeout. The source memory is copied to
``memory_dir`` so the official corpus is never mutated.

The official corpus stores task recipes as ``<task>_s0`` while local RoboTwin
prompts reference ``robotwin_<task>_demo_randomized_s0``. Initialization
creates the latter as compatibility aliases. A solved exploration replaces
both slots with its audit/recipe pair and archives the official files.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_MEMORY = ROOT / "memory" / "robotwin"
RUNNER = Path(__file__).resolve().parent / "run_explore_qwen.sh"
MODEL_ID = "openai-chat:qwen3.6-27b"


sys.path.insert(0, str(Path(__file__).resolve().parent))
from twin_runtime import (  # noqa: E402
    environment_result,
    launch_episode,
    load_tasks,
    start_shared_vla,
    stop_shared_vla,
    utc_now,
    write_json,
)


def initialize_memory(
    memory_dir: Path,
    source_memory: Path,
    tasks: list[dict[str, Any]],
) -> None:
    source, target = source_memory.resolve(), memory_dir.resolve()
    if target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError("Use separate source and exploration memory directories")
    memory_dir.mkdir(parents=True, exist_ok=True)
    if not any(memory_dir.iterdir()):
        shutil.copytree(source_memory, memory_dir, dirs_exist_ok=True)

    task_specific = memory_dir / "task-specific"
    task_specific.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        task_name = task["task_name"]
        official_stem = f"{task_name}_s0"
        prompt_stem = f"robotwin_{task_name}_demo_randomized_s0"
        for suffix in (".json", "_recipe.jsonl"):
            official = task_specific / f"{official_stem}{suffix}"
            alias = task_specific / f"{prompt_stem}{suffix}"
            if official.is_file() and not alias.exists():
                shutil.copy2(official, alias)


def recipe_paths(output_dir: Path, task_name: str, seed: int) -> tuple[Path, Path]:
    tag = f"robotwin_{task_name}_demo_randomized_s{seed}"
    return output_dir / f"{tag}.json", output_dir / f"{tag}_recipe.jsonl"


def completed(row: dict[str, Any]) -> bool:
    return row.get("exit_code") == 0 and (
        row.get("solved") or isinstance(row.get("environment_success"), bool)
    )


def publish_memory(
    memory_dir: Path,
    output_dir: Path,
    task_name: str,
    seed: int,
) -> dict[str, Any]:
    audit, recipe = recipe_paths(output_dir, task_name, seed)
    if not audit.is_file() or not recipe.is_file():
        return {"replaced": False, "reason": "successful audit/recipe pair missing"}

    task_specific = memory_dir / "task-specific"
    archive = memory_dir / "_internal" / "replaced" / "official" / task_name
    archive.mkdir(parents=True, exist_ok=True)
    targets = {
        f"robotwin_{task_name}_demo_randomized_s0.json": audit,
        f"robotwin_{task_name}_demo_randomized_s0_recipe.jsonl": recipe,
        f"{task_name}_s0.json": audit,
        f"{task_name}_s0_recipe.jsonl": recipe,
    }
    for target_name, source in targets.items():
        target = task_specific / target_name
        if target.exists():
            shutil.copy2(target, archive / f"official-{target_name}")
        shutil.copy2(source, target)
    return {
        "replaced": True,
        "targets": sorted(targets),
        "archive": str(archive),
    }


def run_task(
    task: dict[str, Any],
    *,
    run_dir: Path,
    memory_dir: Path,
    gpu: str,
    settings: dict[str, Any],
) -> dict[str, Any]:
    task_name = task["task_name"]
    seed = task["seed"]
    output_dir = run_dir / f"{task_name}_s{seed}"
    result = launch_episode(
        RUNNER,
        output_dir,
        task,
        gpu,
        settings["vla_endpoints"][gpu],
        settings,
        {
            "RACE_WORKER_MODEL": settings["model"],
            "MEMORY_DIR": str(memory_dir.resolve()),
            "INFINI_BASE_URL": settings["base_url"],
            "EXPLORE_SESSIONS": str(settings["sessions"]),
            "EXPLORE_ATTEMPTS": str(settings["attempts"]),
        },
    )
    sessions = sorted((output_dir / "sessions").glob("session_*"))
    if sessions:
        result.update(environment_result(sessions[-1]))
    audit, recipe = recipe_paths(output_dir, task_name, seed)
    solved = result["exit_code"] == 0 and audit.is_file() and recipe.is_file()
    result.update(
        phase=1,
        model=settings["model"],
        reasoning_effort="none",
        explore_sessions=settings["sessions"],
        explore_attempts_per_session=settings["attempts"],
        solved=solved,
        audit=str(audit) if audit.exists() else None,
        recipe=str(recipe) if recipe.exists() else None,
        memory_publication=publish_memory(memory_dir, output_dir, task_name, seed)
        if solved
        else {"replaced": False},
    )
    write_json(output_dir / "result.json", result)
    return result


def update_status(
    run_dir: Path,
    rows: list[dict[str, Any]],
    total: int,
    settings: dict[str, Any],
) -> None:
    finished = sum(completed(row) for row in rows)
    write_json(
        run_dir / "status.json",
        {
            "phase": 1,
            "model": settings.get("model", MODEL_ID),
            "reasoning_effort": "none",
            "planner_timeout_s": settings["planner_timeout_s"],
            "tool_timeout_s": settings["tool_timeout_s"],
            "task_config": "demo_randomized",
            "planned_task_count": total,
            "finished_count": finished,
            "pending_count": total - finished,
            "success_count": sum(bool(row.get("solved")) for row in rows),
            "updated_at": utc_now(),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("memory_dir", type=Path)
    parser.add_argument("--source-memory", type=Path, default=DEFAULT_SOURCE_MEMORY)
    parser.add_argument("--assets-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--workers-per-gpu", type=int, default=2)
    parser.add_argument("--entry-index", type=int, default=0)
    parser.add_argument("--sessions", type=int, default=5)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--planner-timeout-s", type=int, default=1200)
    parser.add_argument("--tool-timeout-s", type=int, default=1200)
    parser.add_argument("--subprocess-timeout-s", type=int, default=6600)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    parser.add_argument("--base-url", default=os.getenv("INFINI_BASE_URL"))
    parser.add_argument("--rpent", default=None)
    parser.add_argument("--only", default=None, help="comma list of task names")
    parser.add_argument(
        "--model", default=os.environ.get("RACE_WORKER_MODEL", MODEL_ID)
    )
    args = parser.parse_args()
    if args.sessions < 1 or args.attempts < 0:
        parser.error("--sessions must be positive and --attempts nonnegative")
    if args.planner_timeout_s < 1 or args.tool_timeout_s < 1:
        parser.error("timeouts must be positive")
    if args.subprocess_timeout_s < args.planner_timeout_s * args.sessions:
        parser.error("--subprocess-timeout-s must cover all exploration sessions")
    if args.workers_per_gpu < 1:
        parser.error("--workers-per-gpu must be positive")
    return args


def main() -> int:
    args = parse_args()
    if not RUNNER.is_file():
        raise RuntimeError(f"exploration runner not found: {RUNNER}")
    if not args.source_memory.is_dir():
        raise RuntimeError(f"source memory not found: {args.source_memory}")
    if not Path(args.assets_path).is_dir():
        raise RuntimeError(f"RoboTwin assets not found: {args.assets_path}")
    if not Path(args.model_path).is_dir():
        raise RuntimeError(f"LingBot model not found: {args.model_path}")
    if not args.base_url:
        raise RuntimeError("Set INFINI_BASE_URL or pass --base-url")
    if not os.environ.get("INFINI_API_KEY"):
        raise RuntimeError("INFINI_API_KEY is required")

    only = set(args.only.split(",")) if args.only else None
    tasks = load_tasks(args.entry_index, only)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(args.run_dir.glob("*/result.json"))
    ]
    seeds = {task["task_name"]: task["seed"] for task in tasks}
    if any(
        row.get("model") != args.model or row["seed"] != seeds[row["task"]]
        for row in rows
        if row["task"] in seeds
    ):
        raise ValueError(
            "Different worker or seed in existing results. Use a new run and memory directory."
        )
    initialize_memory(args.memory_dir, args.source_memory, tasks)

    settings = {**vars(args), "vla_endpoints": {}}
    write_json(
        args.run_dir / "batch.json",
        {
            "stage": "ECC RoboTwin stage 1 device-side exploration",
            "model": settings.get("model", MODEL_ID),
            "reasoning_effort": "none",
            "entry_index": args.entry_index,
            "sessions": args.sessions,
            "attempts": args.attempts,
            "planner_timeout_s": args.planner_timeout_s,
            "tool_timeout_s": args.tool_timeout_s,
            "gpus": args.gpus.split(","),
            "workers_per_gpu": args.workers_per_gpu,
            "memory_dir": str(args.memory_dir.resolve()),
            "source_memory": str(args.source_memory.resolve()),
            "started_at": utc_now(),
            "only": sorted(only) if only else None,
        },
    )

    rows = [row for row in rows if row["task"] in seeds and completed(row)]
    finished_tasks = {row["task"] for row in rows}
    pending = [task for task in tasks if task["task_name"] not in finished_tasks]
    update_status(args.run_dir, rows, len(tasks), settings)

    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("--gpus requires distinct GPU ids")
    gpus = gpus[: len(pending)]
    with ExitStack() as stack:
        futures = {}
        for index, gpu in enumerate(gpus):
            process, endpoint = start_shared_vla(
                gpu, Path(args.model_path).resolve(), args.run_dir
            )
            stack.callback(stop_shared_vla, process)
            settings["vla_endpoints"][gpu] = endpoint
            pool = stack.enter_context(
                ThreadPoolExecutor(max_workers=args.workers_per_gpu)
            )
            for task in pending[index :: len(gpus)]:
                future = pool.submit(
                    run_task,
                    task,
                    run_dir=args.run_dir,
                    memory_dir=args.memory_dir,
                    gpu=gpu,
                    settings=settings,
                )
                futures[future] = task["task_name"]
        for future in as_completed(futures):
            task_name = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {
                    "task": task_name,
                    "solved": False,
                    "runner_error": f"{type(exc).__name__}: {exc}",
                }
                print(f"{task_name}: {row['runner_error']}", file=sys.stderr)
            rows.append(row)
            update_status(args.run_dir, rows, len(tasks), settings)
            print(
                json.dumps(
                    {
                        "finished": sum(completed(r) for r in rows),
                        "total": len(tasks),
                        "task": task_name,
                        "success": bool(row.get("solved")),
                    }
                ),
                flush=True,
            )

    missing = len(tasks) - sum(completed(row) for row in rows)
    write_json(
        args.run_dir / "summary.json",
        {
            "tasks": len(tasks),
            "pending_count": missing,
            "success": sum(bool(row.get("solved")) for row in rows),
            "finished_at": None if missing else utc_now(),
        },
    )
    return int(missing > 0)


if __name__ == "__main__":
    raise SystemExit(main())
