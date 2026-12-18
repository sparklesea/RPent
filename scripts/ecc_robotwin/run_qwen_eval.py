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

"""Run RoboTwin Qwen evaluations against a fixed memory snapshot.

Each requested evaluation entry produces one independent episode. The batch
launcher starts one shared LingBot VLA server per GPU and never publishes
run artifacts back into the memory directory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).resolve().parent / "run_eval_qwen.sh"
MODEL_ID = "openai-chat:qwen3.6-27b"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from twin_runtime import (  # noqa: E402
    environment_result,
    evaluation_dir,
    load_runs,
    start_shared_vla,
    stop_shared_vla,
    utc_now,
    validate_memory,
    write_json,
)


def run_episode(
    run: dict[str, Any],
    *,
    run_dir: Path,
    memory_dir: Path,
    gpu: str,
    settings: dict[str, Any],
) -> dict[str, Any]:
    task_name = run["task_name"]
    seed = run["seed"]
    entry_index = run["entry_index"]
    output_dir = evaluation_dir(run_dir, run)
    result_path = output_dir / "result.json"

    output_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "RACE_MEMORY_PROFILE": settings["memory_profile"],
            "RACE_WORKER_MODEL": settings["model"],
            "TASK_NAME": task_name,
            "SEED": str(seed),
            "OUTPUT_DIR": str(output_dir),
            "MEMORY_DIR": str(memory_dir),
            "GPU": gpu,
            "ROBOTWIN_ASSETS_PATH": settings["assets_path"],
            "LINGBOT_MODEL_PATH": settings["model_path"],
            "INFINI_BASE_URL": settings["base_url"],
            "SESSION_TIMEOUT_S": str(settings["timeout_s"]),
            "TOOL_TIMEOUT_S": str(settings["timeout_s"]),
            "MAX_TURNS": str(settings["max_turns"]),
            "MAX_EPISODE_STEPS": str(settings["max_episode_steps"]),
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
        "phase": settings["phase"],
        "memory_profile": settings["memory_profile"],
        "task": task_name,
        "entry_index": entry_index,
        "seed": seed,
        "task_language": run["task_language"],
        "gpu": gpu,
        "model": settings["model"],
        "reasoning_effort": "none",
        "planner_timeout_s": settings["timeout_s"],
        "tool_timeout_s": settings["timeout_s"],
        "exit_code": return_code,
        "subprocess_timeout": timed_out,
        "elapsed_s": round(time.monotonic() - started, 1),
        **environment_result(output_dir),
        "finished_at": utc_now(),
    }
    write_json(result_path, result)
    return result


def update_status(
    run_dir: Path,
    rows: list[dict[str, Any]],
    total: int,
    entry_indexes: list[int],
    settings: dict[str, Any],
) -> None:
    by_entry = {
        entry_index: {
            "finished": sum(row.get("entry_index") == entry_index for row in rows),
            "success": sum(
                row.get("entry_index") == entry_index and bool(row.get("solved"))
                for row in rows
            ),
        }
        for entry_index in entry_indexes
    }
    write_json(
        run_dir / "status.json",
        {
            "phase": settings["phase"],
            "memory_profile": settings["memory_profile"],
            "model": settings["model"],
            "reasoning_effort": "none",
            "task_config": "demo_randomized",
            "entry_indexes": entry_indexes,
            "planned_run_count": total,
            "finished_count": len(rows),
            "success_count": sum(bool(row.get("solved")) for row in rows),
            "by_entry_index": by_entry,
            "updated_at": utc_now(),
        },
    )


def parse_args(
    default_model: str = MODEL_ID, memory_profile: str = "local"
) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("memory_dir", type=Path)
    parser.add_argument("--assets-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--workers-per-gpu", type=int, default=5)
    parser.add_argument("--entry-indexes", default="2,3")
    parser.add_argument("--timeout-s", type=int, default=1200)
    parser.add_argument("--subprocess-timeout-s", type=int, default=1200)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    parser.add_argument("--base-url", default="https://cloud.infini-ai.com/maas")
    parser.add_argument("--rpent", default=None)
    parser.add_argument(
        "--model",
        default=os.environ.get("RACE_WORKER_MODEL", default_model),
        help="RPent model ID, including its provider prefix",
    )
    parser.add_argument(
        "--memory-profile", choices=("local", "hf"), default=memory_profile
    )
    args = parser.parse_args()
    if args.workers_per_gpu < 1:
        parser.error("--workers-per-gpu must be positive")
    if args.timeout_s < 1 or args.subprocess_timeout_s < 1:
        parser.error("timeouts must be positive")
    if args.max_turns < 1 or args.max_episode_steps < 1:
        parser.error("--max-turns and --max-episode-steps must be positive")
    try:
        args.entry_indexes = [
            int(value) for value in args.entry_indexes.split(",") if value
        ]
    except ValueError as error:
        parser.error(f"--entry-indexes must be a comma-separated integer list: {error}")
    if not args.entry_indexes:
        parser.error("--entry-indexes must not be empty")
    return args


def main(*, default_model: str = MODEL_ID, memory_profile: str = "local") -> int:
    args = parse_args(default_model, memory_profile)
    if not RUNNER.is_file():
        raise RuntimeError(f"evaluation runner not found: {RUNNER}")
    if not Path(args.assets_path).is_dir():
        raise RuntimeError(f"RoboTwin assets not found: {args.assets_path}")
    if not Path(args.model_path).is_dir():
        raise RuntimeError(f"LingBot model not found: {args.model_path}")
    if not os.environ.get("INFINI_API_KEY"):
        raise RuntimeError("INFINI_API_KEY is required")

    if args.memory_profile == "hf":
        # RPent resolves the HF corpus from the repository and rejects --memory-dir.
        corpus = Path(os.environ.get("RPENT_REPO_ROOT") or ROOT) / "memory" / "robotwin"
        if args.memory_dir.resolve() != corpus.resolve():
            raise ValueError(
                f"The hf profile reads {corpus}. Use --memory-profile local for a custom corpus."
            )
    runs = load_runs(args.entry_indexes)
    rows = []
    for run in runs:
        path = evaluation_dir(args.run_dir, run) / "result.json"
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            if (
                row.get("model") != args.model
                or row.get(
                    "memory_profile",
                    "hf" if row.get("phase") == "qwen38-gpt-memory-eval" else "local",
                )
                != args.memory_profile
            ):
                raise ValueError(
                    f"Different evaluation settings in {path}. Use a separate run directory."
                )
            rows.append(row)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    validate_memory(args.memory_dir, runs, args.memory_profile)

    settings = {
        "model": args.model,
        "phase": "qwen38-gpt-memory-eval"
        if args.memory_profile == "hf" and args.model == "openai-chat:qwen3.8-27b"
        else "qwen-memory-eval",
        "memory_profile": args.memory_profile,
        "assets_path": str(Path(args.assets_path).resolve()),
        "model_path": str(Path(args.model_path).resolve()),
        "base_url": args.base_url,
        "timeout_s": args.timeout_s,
        "subprocess_timeout_s": args.subprocess_timeout_s,
        "max_turns": args.max_turns,
        "max_episode_steps": args.max_episode_steps,
        "rpent": args.rpent,
        "workers_per_gpu": args.workers_per_gpu,
        "vla_endpoints": {},
    }
    write_json(
        args.run_dir / "batch.json",
        {
            "stage": "RoboTwin Qwen memory evaluation",
            "memory_profile": args.memory_profile,
            "model": settings["model"],
            "reasoning_effort": "none",
            "entry_indexes": args.entry_indexes,
            "timeout_s": args.timeout_s,
            "tool_timeout_s": args.timeout_s,
            "gpus": args.gpus.split(","),
            "workers_per_gpu": args.workers_per_gpu,
            "memory_dir": str(args.memory_dir.resolve()),
            "planned_run_count": len(runs),
            "started_at": utc_now(),
        },
    )

    finished_runs = {(row["task"], row["entry_index"], row["seed"]) for row in rows}
    pending = [
        run
        for run in runs
        if (run["task_name"], run["entry_index"], run["seed"]) not in finished_runs
    ]
    update_status(args.run_dir, rows, len(runs), args.entry_indexes, settings)

    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    batches = {gpu: pending[index :: len(gpus)] for index, gpu in enumerate(gpus)}
    shared_vlas: dict[str, tuple[subprocess.Popen, str]] = {}
    executors = []
    futures = {}
    try:
        for gpu in gpus if pending else []:
            shared_vlas[gpu] = start_shared_vla(
                gpu, Path(settings["model_path"]), args.run_dir
            )
            settings["vla_endpoints"][gpu] = shared_vlas[gpu][1]
        for gpu, batch in batches.items():
            executor = ThreadPoolExecutor(
                max_workers=settings["workers_per_gpu"], thread_name_prefix=f"gpu{gpu}"
            )
            executors.append(executor)
            for run in batch:
                future = executor.submit(
                    run_episode,
                    run,
                    run_dir=args.run_dir,
                    memory_dir=args.memory_dir,
                    gpu=gpu,
                    settings=settings,
                )
                futures[future] = run

        for future in as_completed(futures):
            result = future.result()
            rows.append(result)
            update_status(args.run_dir, rows, len(runs), args.entry_indexes, settings)
            print(
                json.dumps(
                    {
                        "finished": len(rows),
                        "total": len(runs),
                        "task": result["task"],
                        "entry_index": result["entry_index"],
                        "seed": result["seed"],
                        "success": bool(result["solved"]),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    finally:
        for executor in executors:
            executor.shutdown(wait=True, cancel_futures=True)
        for process, _ in shared_vlas.values():
            stop_shared_vla(process)

    update_status(args.run_dir, rows, len(runs), args.entry_indexes, settings)
    write_json(
        args.run_dir / "summary.json",
        {
            "runs": len(runs),
            "success": sum(bool(row.get("solved")) for row in rows),
            "finished_at": utc_now(),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
