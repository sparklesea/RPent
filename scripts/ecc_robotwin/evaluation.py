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


"""Run RoboTwin evaluations against frozen memory, one shared VLA per GPU."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Callable

from .twin_runtime import (
    ROOT,
    evaluation_dir,
    launch_episode,
    load_runs,
    start_shared_vla,
    stop_shared_vla,
    utc_now,
    validate_memory,
    write_json,
)

WORKER = "openai-chat:qwen3.6-27b"
SENIOR = "openai:gpt-6-astra"
LOCAL_URL = "https://cloud.infini-ai.com/maas"
CLOUD_URL = "https://ai.soruxgpt.com"
EXPLORATION = ROOT / "runs" / "robotwin-ecc-stage1"
DEFAULT_MODEL = EXPLORATION / "models" / "LingBot-VLA-RoboTwin-EEF-ckpt1500"
DEFAULT_MEMORY = ROOT / "runs" / "robotwin-ecc-stage2-gpt-memory" / "memory"
Row = dict[str, Any]


def parser_for(
    *,
    solo: bool = False,
    rules: bool = False,
    default_dir: str | None = None,
    cloud_flag: str = "senior",
    brace: bool = False,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    if default_dir:
        parser.add_argument(
            "run_dir", type=Path, nargs="?", default=ROOT / "runs" / default_dir
        )
    else:
        parser.add_argument("run_dir", type=Path)
    if solo:
        parser.add_argument("memory_dir", type=Path)
    else:
        if rules:
            parser.add_argument("rules_dir", type=Path)
            parser.add_argument("qwen_memory_dir", type=Path)
            parser.add_argument("gpt_memory_source", type=Path)
        else:
            parser.add_argument("--qwen-memory-dir", type=Path, default=DEFAULT_MEMORY)
            parser.add_argument(
                "--gpt-memory-source", type=Path, default=ROOT / "memory" / "robotwin"
            )
        parser.add_argument("--worker-base-url", default=LOCAL_URL)
        parser.add_argument(
            f"--{cloud_flag}-base-url", dest="senior_base_url", default=CLOUD_URL
        )
    parser.add_argument(
        "--assets-path",
        type=Path,
        required=solo or rules,
        default=EXPLORATION / "assets",
    )
    parser.add_argument(
        "--model-path", type=Path, required=solo or rules, default=DEFAULT_MODEL
    )
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--workers-per-gpu", type=int, default=5)
    parser.add_argument("--entry-indexes", default="2,3")
    parser.add_argument("--task-limit", type=int)
    parser.add_argument("--timeout-s", type=int, default=1200)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    if brace:
        parser.add_argument("--cleanup-grace-s", type=int, default=60)
    else:
        parser.add_argument("--subprocess-timeout-s", type=int, default=1200)
    if default_dir is None:
        parser.add_argument("--rpent")
    return parser


def parse_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    args = parser.parse_args()
    args.gpus = [v.strip() for v in args.gpus.split(",") if v.strip()]
    if not args.gpus or len(set(args.gpus)) != len(args.gpus):
        parser.error("--gpus requires distinct GPU ids")
    try:
        args.entry_indexes = [int(v) for v in args.entry_indexes.split(",")]
    except ValueError:
        parser.error("--entry-indexes must be comma-separated integers")
    if hasattr(args, "cleanup_grace_s"):
        if not 0 <= args.cleanup_grace_s < args.timeout_s:
            parser.error("cleanup grace must be non-negative and smaller than timeout")
        args.subprocess_timeout_s = args.timeout_s
    args.planner_timeout_s = args.timeout_s - getattr(args, "cleanup_grace_s", 0)
    if (
        min(
            args.workers_per_gpu,
            args.timeout_s,
            args.subprocess_timeout_s,
            args.max_turns,
            args.max_episode_steps,
        )
        < 1
    ):
        parser.error("workers, timeouts and episode limits must be positive")
    if args.task_limit is not None and args.task_limit < 1:
        parser.error("--task-limit must be positive")
    return args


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


def metrics(rows: list[Row]) -> Row:
    """Keep the published per-method summary names and success denominators."""
    solved = [r for r in rows if r["solved"]]
    clean = [r for r in solved if r.get("clean_success")]

    def avg(key: str, group: list[Row] = solved) -> float | None:
        if not group:
            return None if any("clean_success" in r for r in rows) else 0.0
        return round(
            sum(r.get(key) or 0 for r in group) / len(group),
            1 if key == "elapsed_s" else 2,
        )

    stats = {"success": len(solved), "success_count": len(solved)}
    reasons = Counter()
    for row in rows:
        reasons.update(row.get("senior_reason_counts") or {})
    if reasons:
        stats["senior_reason_counts"] = dict(sorted(reasons.items()))
    for field, summary, status in [
        ("gpt_calls", "gpt_calls", "gpt_call_count"),
        ("qwen_calls", "qwen_calls", "qwen_call_count"),
        ("gate_calls", "gate_calls", "gate_call_count"),
        ("gpt_escalations", "gpt_escalations", "gpt_escalation_count"),
        ("gate_disagreements", "gate_disagreements", "gate_disagreement_count"),
        ("fallback_count", "fallbacks", "fallback_count"),
        ("router_requests", "router_requests", "router_request_count"),
        ("qwen_route_count", "qwen_routes", "qwen_route_count"),
        ("gpt_route_count", "gpt_routes", "gpt_route_count"),
        ("route_error_count", "route_errors", "route_error_count"),
        ("route_fallback_count", "route_fallbacks", "route_fallback_count"),
        ("qwen_action_error_count", "qwen_action_errors", "qwen_action_error_count"),
        ("gpt_action_error_count", "gpt_action_errors", "gpt_action_error_count"),
        ("subprocess_timeout", "subprocess_timeouts", "subprocess_timeout_count"),
        ("clean_success", "clean_success", "clean_success_count"),
    ]:
        if any(field in r for r in rows):
            stats[summary] = stats[status] = sum(r.get(field) or 0 for r in rows)
    for field in (
        "turns",
        "elapsed_s",
        "gpt_calls",
        "qwen_calls",
        "gate_calls",
        "gpt_escalations",
        "router_requests",
        "gpt_route_count",
    ):
        if any(field in r for r in rows):
            name = "router_calls" if field == "router_requests" else field
            stats[f"avg_{name}_per_success"] = avg(field)
    if any("clean_success" in r for r in rows):
        for field in ("gpt_calls", "elapsed_s"):
            stats[f"avg_{field}_per_clean_success"] = avg(field, clean)
    return stats


def report(root: Path, batch: Row, rows: list[Row], error_count: int) -> None:
    counts = {}
    for index in batch["entry_indexes"]:
        group = [row for row in rows if row["entry_index"] == index]
        counts[index] = {
            "finished": len(group),
            "success": sum(r["solved"] for r in group),
        }
        for key in ("gpt_calls", "clean_success"):
            if any(key in row for row in group):
                counts[index][key] = sum(r.get(key, 0) for r in group)
    totals = {
        **metrics(rows),
        "finished_count": len(rows),
        "pending_count": batch["planned_run_count"] - len(rows),
        "runner_error_count": error_count,
        "by_entry_index": counts,
    }
    write_json(root / "status.json", {**batch, **totals, "updated_at": utc_now()})
    write_json(
        root / "summary.json",
        {
            **totals,
            "planned_run_count": batch["planned_run_count"],
            "runs": len(rows),
            "finished_at": utc_now()
            if len(rows) == batch["planned_run_count"]
            else None,
        },
    )


def progress(root: Path, row: Row, finished: int, total: int) -> None:
    keys = (
        "task",
        "entry_index",
        "seed",
        "gpu",
        "exit_code",
        "turns",
        "elapsed_s",
        "subprocess_timeout",
        "runner_error",
        "gpt_calls",
        "qwen_calls",
        "gate_calls",
        "gpt_escalations",
        "router_requests",
        "clean_success",
        "finish_status",
    )
    record = {
        **{key: row[key] for key in keys if key in row},
        "finished": finished,
        "total": total,
        "success": row["solved"],
    }
    for key in ("qwen_routes", "gpt_routes", "route_errors", "fallbacks"):
        if key[:-1] + "_count" in row:
            record[key] = row[key[:-1] + "_count"]
    with (root / "runner.log").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(record, ensure_ascii=False), flush=True)


def evaluate(
    args: argparse.Namespace,
    runner: Path,
    stage: str,
    metadata: Row,
    env: dict[str, str],
    *,
    per_run: Callable[[Row], tuple[Row, dict[str, str]]] | None = None,
    read_log: Callable[[Path], Row] | None = None,
) -> int:
    """Validate the selected cells before starting a server or changing a run."""
    if (
        not runner.is_file()
        or not args.assets_path.is_dir()
        or not args.model_path.is_dir()
    ):
        raise RuntimeError(
            f"Check runner {runner}, assets {args.assets_path} and model {args.model_path}"
        )
    runs = load_runs(args.entry_indexes, args.task_limit)
    root = args.run_dir.resolve()
    common = {
        **metadata,
        "planner_timeout_s": args.planner_timeout_s,
        "tool_timeout_s": args.planner_timeout_s,
    }
    if hasattr(args, "memory_dir"):
        profile = metadata["memory_profile"]
        if profile == "hf":
            corpus = Path(os.getenv("RPENT_REPO_ROOT") or ROOT) / "memory" / "robotwin"
            if args.memory_dir.resolve() != corpus.resolve():
                raise ValueError(f"The hf profile reads {corpus}.")
        validate_memory(args.memory_dir, runs, profile)
        common["memory_dir"] = str(args.memory_dir.resolve())
        env["MEMORY_DIR"] = common["memory_dir"]
    else:
        validate_memory(args.qwen_memory_dir, runs)
        common["qwen_memory_dir"] = str(args.qwen_memory_dir.resolve())
        common["gpt_memory_source"] = str(args.gpt_memory_source.resolve())
        env.update(
            QWEN_MEMORY_DIR=common["qwen_memory_dir"],
            INFINI_BASE_URL=args.worker_base_url,
            RPENT_BASE_URL=args.senior_base_url,
        )
    for provider in ("INFINI", "RPENT"):
        if f"{provider}_BASE_URL" in env and not os.getenv(f"{provider}_API_KEY"):
            raise RuntimeError(f"{provider}_API_KEY is required")
    if "worker_model" in common:
        env["RACE_WORKER_MODEL"] = common["worker_model"]
    common.update(
        max_turns=args.max_turns,
        max_episode_steps=args.max_episode_steps,
        subprocess_timeout_s=args.subprocess_timeout_s,
    )
    rows = []
    pending = []
    for run in runs:
        fields, options = per_run(run) if per_run else ({}, {})
        expected = {
            **common,
            **fields,
            "entry_index": run["entry_index"],
            "task": run["task_name"],
            "seed": run["seed"],
        }
        path = evaluation_dir(root, run) / "result.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("phase") in ("qwen38-gpt-memory-eval", "qwen-memory-eval"):
                old.setdefault(
                    "memory_profile",
                    "hf" if old["phase"] == "qwen38-gpt-memory-eval" else "local",
                )
            if "compact" in common:
                old.setdefault("compact", bool(old.get("tool_variant")))
            if any(old[k] != v for k, v in expected.items() if k in old):
                raise ValueError(
                    f"Different evaluation settings in {path}. Use a separate run directory."
                )
            if isinstance(old.get("environment_success"), bool):
                rows.append(old)
                continue
        pending.append((run, expected, options))

    root.mkdir(parents=True, exist_ok=True)
    if pending and hasattr(args, "qwen_memory_dir"):
        memories = prepare_gpt_memories(
            root, args.gpt_memory_source, {run["task_name"] for run, _, _ in pending}
        )
        for run, fields, options in pending:
            path = str(memories[run["task_name"]].resolve())
            fields["gpt_memory_file"] = path
            options["GPT_MEMORY_FILE"] = path
    batch = {
        **common,
        "stage": stage,
        "task_config": "demo_randomized",
        "entry_indexes": args.entry_indexes,
        "task_limit": args.task_limit,
        "planned_run_count": len(runs),
        "gpus": args.gpus,
        "workers_per_gpu": args.workers_per_gpu,
        "timeout_s": args.timeout_s,
        "started_at": utc_now(),
    }
    if hasattr(args, "rules_dir"):
        batch["rules_dir"] = str(args.rules_dir.resolve())
    if hasattr(args, "cleanup_grace_s"):
        batch["cleanup_grace_s"] = args.cleanup_grace_s
    write_json(root / "batch.json", batch)
    error_count = 0

    def episode(item, gpu, endpoint):
        run, fields, options = item
        output = evaluation_dir(root, run)
        result = {
            **fields,
            **launch_episode(
                runner, output, run, gpu, endpoint, vars(args), {**env, **options}
            ),
        }
        if "memory_dir" in fields:
            # Solo runs have no escalation log from which to count API calls.
            del result["gpt_calls"], result["senior_reason_counts"]
        if read_log:
            result.update(read_log(output))
        if "brace_checkin" in fields:
            clean = result["exit_code"] == 0 and not result["subprocess_timeout"]
            result.update(
                task_success=result["solved"],
                clean_exit=clean,
                clean_success=clean
                and result["solved"]
                and result["finish_status"] == "success",
            )
        if result["environment_success"] is None:
            result["runner_error"] = (
                f"No environment result (exit {result['exit_code']}). See {output}/stdout.log"
            )
        write_json(output / "result.json", result)
        return result

    if not (root / "runner.log").exists():
        for i, row in enumerate(
            sorted(rows, key=lambda r: r.get("finished_at", "")), 1
        ):
            progress(root, row, i, len(runs))
    report(root, batch, rows, error_count)
    with ExitStack() as stack:
        servers = {}
        for gpu in args.gpus[: len(pending)]:
            proc, endpoint = start_shared_vla(gpu, args.model_path.resolve(), root)
            stack.callback(stop_shared_vla, proc)
            servers[gpu] = endpoint
        futures = {}
        for i, (gpu, endpoint) in enumerate(servers.items()):
            jobs = pending[i :: len(servers)]
            pool = ThreadPoolExecutor(max_workers=args.workers_per_gpu)
            stack.callback(pool.shutdown, wait=True, cancel_futures=True)
            for item in jobs:
                futures[pool.submit(episode, item, gpu, endpoint)] = item
        for future in as_completed(futures):
            try:
                row = future.result()
            except FileExistsError:
                raise
            except Exception as exc:
                run, fields, _ = futures[future]
                row = {
                    **fields,
                    "solved": False,
                    "environment_success": None,
                    "runner_error": f"{type(exc).__name__}: {exc}",
                }
                write_json(evaluation_dir(root, run) / "result.json", row)
            if row.get("runner_error"):
                error_count += 1
            else:
                rows.append(row)
            report(root, batch, rows, error_count)
            progress(root, row, len(rows), len(runs))
    return int(len(rows) != len(runs))
