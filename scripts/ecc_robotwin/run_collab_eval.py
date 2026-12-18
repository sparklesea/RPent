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
RUNNER = Path(__file__).resolve().parent / "run_collab_eval_episode.sh"
WORKER_MODEL = "openai-chat:qwen3.6-27b"
SENIOR_MODEL = "openai:gpt-6-astra"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from twin_runtime import (  # noqa: E402
    evaluation_dir,
    load_runs,
    parse_episode,
    start_shared_vla,
    stop_shared_vla,
    utc_now,
    validate_memory,
    write_json,
)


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


def validate_inputs(
    runs: list[dict[str, Any]],
    rules: dict[str, dict[str, Any]],
    qwen_memory_dir: Path,
    gpt_memory_source: Path,
) -> None:
    task_names = {run["task_name"] for run in runs}
    missing_rules = task_names - set(rules)
    if missing_rules:
        raise RuntimeError(f"stage-2 rules missing tasks: {sorted(missing_rules)}")

    validate_memory(qwen_memory_dir, runs)
    gpt_task_memory = gpt_memory_source / "task-specific"
    if not gpt_task_memory.is_dir():
        raise RuntimeError(f"GPT memory directory not found: {gpt_task_memory}")
    for task_name in task_names:
        gpt_audit = gpt_task_memory / f"{task_name}_s0.json"
        if not gpt_audit.is_file():
            raise RuntimeError(f"GPT memory audit missing: {gpt_audit}")


def render_gpt_memory(
    task_name: str,
    source: Path,
    destination: Path,
) -> None:
    audit = json.loads(source.read_text(encoding="utf-8"))
    sections = [
        f"# GPT-6 task memory: {task_name}",
        f"Task: {audit.get('task_language') or task_name}",
    ]
    semantic_recipe = audit.get("semantic_recipe")
    if semantic_recipe:
        sections.append(
            "## Semantic recipe\n"
            + json.dumps(semantic_recipe, ensure_ascii=False, indent=2)
        )
    strategy_notes = audit.get("strategy_notes")
    if strategy_notes:
        sections.append(
            "## Strategy notes\n"
            + json.dumps(strategy_notes, ensure_ascii=False, indent=2)
        )
    vla_recipe = audit.get("vla_recipe")
    if vla_recipe:
        sections.append(f"## Verified VLA guidance\n{vla_recipe}")
    what_failed = audit.get("what_failed")
    if what_failed:
        sections.append(
            "## Failure notes\n" + json.dumps(what_failed, ensure_ascii=False, indent=2)
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def prepare_gpt_memories(
    run_dir: Path,
    gpt_memory_source: Path,
    task_names: set[str],
) -> dict[str, Path]:
    destination_root = run_dir / "gpt-memory"
    paths: dict[str, Path] = {}
    for task_name in sorted(task_names):
        source = gpt_memory_source / "task-specific" / f"{task_name}_s0.json"
        destination = destination_root / f"{task_name}.md"
        render_gpt_memory(task_name, source, destination)
        paths[task_name] = destination
    return paths


def run_episode(
    run: dict[str, Any],
    rule: dict[str, Any],
    *,
    run_dir: Path,
    qwen_memory_dir: Path,
    gpt_memory_file: Path,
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
            "RACE_ROBOT": "robotwin_compact" if settings["compact"] else "robotwin",
            "RACE_WORKER_MODEL": settings["model"],
            "TASK_NAME": task_name,
            "SEED": str(seed),
            "OUTPUT_DIR": str(output_dir),
            "QWEN_MEMORY_DIR": str(qwen_memory_dir),
            "GPT_MEMORY_FILE": str(gpt_memory_file),
            "GPU": gpu,
            "ROBOTWIN_ASSETS_PATH": settings["assets_path"],
            "LINGBOT_MODEL_PATH": settings["model_path"],
            "INFINI_BASE_URL": settings["worker_base_url"],
            "RPENT_BASE_URL": settings["senior_base_url"],
            "SESSION_TIMEOUT_S": str(settings["timeout_s"]),
            "TOOL_TIMEOUT_S": str(settings["timeout_s"]),
            "MAX_TURNS": str(settings["max_turns"]),
            "MAX_EPISODE_STEPS": str(settings["max_episode_steps"]),
            "RPENT_ESCALATION_PLAN": "1" if rule["rule"]["gpt_plan"] else "0",
            "RPENT_ESCALATION_CHECKIN": str(rule["rule"]["checkin_K"]),
            "RPENT_ESCALATION_ERRORS": str(rule["rule"]["errors_N"]),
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
        "phase": "qwen-gpt-collab-eval",
        "task": task_name,
        "entry_index": entry_index,
        "seed": seed,
        "task_language": run["task_language"],
        "gpu": gpu,
        "worker_model": settings["model"],
        "worker_reasoning_effort": "none",
        "senior_model": SENIOR_MODEL,
        "senior_reasoning_effort": "high",
        "rule": rule["rule"],
        "rule_config": rule["config"],
        "qwen_memory_dir": str(qwen_memory_dir.resolve()),
        "gpt_memory_file": str(gpt_memory_file.resolve()),
        "planner_timeout_s": settings["timeout_s"],
        "tool_timeout_s": settings["timeout_s"],
        "exit_code": return_code,
        "subprocess_timeout": timed_out,
        "elapsed_s": round(time.monotonic() - started, 1),
        **parse_episode(output_dir),
        "finished_at": utc_now(),
    }
    if settings["compact"]:
        result["tool_variant"] = "compact_memory_ref_chunks"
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
            "gpt_calls": sum(
                row.get("entry_index") == entry_index and row.get("gpt_calls", 0)
                for row in rows
            ),
        }
        for entry_index in entry_indexes
    }
    write_json(
        run_dir / "status.json",
        {
            "phase": "qwen-gpt-collab-eval",
            "worker_model": settings["model"],
            "compact": settings["compact"],
            "worker_reasoning_effort": "none",
            "senior_model": SENIOR_MODEL,
            "senior_reasoning_effort": "high",
            "task_config": "demo_randomized",
            "entry_indexes": entry_indexes,
            "planned_run_count": total,
            "finished_count": len(rows),
            "success_count": sum(bool(row.get("solved")) for row in rows),
            "gpt_call_count": sum(row.get("gpt_calls", 0) for row in rows),
            "subprocess_timeout_count": sum(
                bool(row.get("subprocess_timeout")) for row in rows
            ),
            "by_entry_index": by_entry,
            "updated_at": utc_now(),
        },
    )


def parse_args(
    default_model: str = WORKER_MODEL, compact: bool = False
) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("rules_dir", type=Path)
    parser.add_argument("qwen_memory_dir", type=Path)
    parser.add_argument("gpt_memory_source", type=Path)
    parser.add_argument("--assets-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--workers-per-gpu", type=int, default=5)
    parser.add_argument("--entry-indexes", default="2,3")
    parser.add_argument("--task-limit", type=int, default=None)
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
    parser.add_argument(
        "--compact",
        action="store_true",
        default=compact,
        help="Use short memory references and compact VLA calls",
    )
    args = parser.parse_args()
    if args.workers_per_gpu < 1:
        parser.error("--workers-per-gpu must be positive")
    if args.timeout_s < 1 or args.subprocess_timeout_s < 1:
        parser.error("timeouts must be positive")
    if args.max_turns < 1 or args.max_episode_steps < 1:
        parser.error("--max-turns and --max-episode-steps must be positive")
    if args.task_limit is not None and args.task_limit < 1:
        parser.error("--task-limit must be positive")
    try:
        args.entry_indexes = [
            int(value) for value in args.entry_indexes.split(",") if value
        ]
    except ValueError as error:
        parser.error(f"--entry-indexes must be integers: {error}")
    if not args.entry_indexes:
        parser.error("--entry-indexes must not be empty")
    return args


def main(*, default_model: str = WORKER_MODEL, compact: bool = False) -> int:
    args = parse_args(default_model, compact)
    if not RUNNER.is_file():
        raise RuntimeError(f"collaborative evaluation runner not found: {RUNNER}")
    if not Path(args.assets_path).is_dir():
        raise RuntimeError(f"RoboTwin assets not found: {args.assets_path}")
    if not Path(args.model_path).is_dir():
        raise RuntimeError(f"LingBot model not found: {args.model_path}")
    if not os.environ.get("INFINI_API_KEY"):
        raise RuntimeError("INFINI_API_KEY is required")
    if not os.environ.get("RPENT_API_KEY"):
        raise RuntimeError("RPENT_API_KEY is required")

    runs = load_runs(args.entry_indexes, args.task_limit)
    rules = load_rules(args.rules_dir)
    validate_inputs(runs, rules, args.qwen_memory_dir, args.gpt_memory_source)
    rows = []
    for run in runs:
        path = evaluation_dir(args.run_dir, run) / "result.json"
        if path.is_file():
            row = json.loads(path.read_text(encoding="utf-8"))
            if (
                row.get("worker_model") != args.model
                or bool(row.get("tool_variant")) != args.compact
                or row.get("rule") != rules[row["task"]]["rule"]
            ):
                raise ValueError(
                    f"Different evaluation settings in {path}. Use a separate run directory."
                )
            rows.append(row)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    gpt_memory_files = prepare_gpt_memories(
        args.run_dir, args.gpt_memory_source, {run["task_name"] for run in runs}
    )

    settings = {
        "model": args.model,
        "compact": args.compact,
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
        "vla_endpoints": {},
    }
    write_json(
        args.run_dir / "batch.json",
        {
            "stage": "RoboTwin Qwen+GPT collaborative evaluation",
            "worker_model": settings["model"],
            "compact": settings["compact"],
            "worker_reasoning_effort": "none",
            "senior_model": SENIOR_MODEL,
            "senior_reasoning_effort": "high",
            "entry_indexes": args.entry_indexes,
            "task_limit": args.task_limit,
            "rules_dir": str(args.rules_dir.resolve()),
            "qwen_memory_dir": str(args.qwen_memory_dir.resolve()),
            "gpt_memory_source": str(args.gpt_memory_source.resolve()),
            "timeout_s": args.timeout_s,
            "tool_timeout_s": args.timeout_s,
            "gpus": args.gpus.split(","),
            "workers_per_gpu": args.workers_per_gpu,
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
                    rules[run["task_name"]],
                    run_dir=args.run_dir,
                    qwen_memory_dir=args.qwen_memory_dir,
                    gpt_memory_file=gpt_memory_files[run["task_name"]],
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
                        "gpt_calls": result.get("gpt_calls", 0),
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
            "gpt_calls": sum(row.get("gpt_calls", 0) for row in rows),
            "finished_at": utc_now(),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
