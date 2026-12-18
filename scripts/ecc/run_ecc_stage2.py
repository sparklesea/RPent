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

"""Search LIBERO-Pro in six rounds, freezing the first successful rule per task."""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .run_escalation_batch80 import TASKS, launch, prune_npz, write_json
else:
    from run_escalation_batch80 import TASKS, launch, prune_npz, write_json


from scripts.race_metrics import sum_known  # noqa: E402


def ladder(k_max: int) -> list[tuple[bool, int, int]]:
    k = k_max // 2
    return [
        (False, k_max, 4),
        (True, k_max, 4),
        (False, k, 4),
        (True, k, 4),
        (True, k, 3),
        (True, k, 2),
    ]


def config_name(i: int, cfg) -> str:
    plan, k, n = cfg
    return f"c{i + 1}_{'gptplan' if plan else 'qwenplan'}_K{k}_N{n}"


def run_episode(
    out: Path,
    suite: str,
    task: int,
    seed: int,
    cfg,
    memory_dir: str,
    label: str,
    model: str,
) -> dict:
    if (out / "result.json").exists():
        cached = json.loads((out / "result.json").read_text())
        if cached.get("worker_model", "openai-chat:qwen3.6-27b") != model:
            raise ValueError(f"Different worker in {out}. Use a new run directory.")
        if cached["started"]:
            return cached
    plan, k, n = cfg
    env = {
        **os.environ,
        "RACE_WORKER_MODEL": model,
        "MEMORY_DIR": memory_dir,
        "RPENT_SHARED_SIM": "1",
        "RPENT_ESCALATION_PLAN": "1" if plan else "0",
        "RPENT_ESCALATION_CHECKIN": str(k),
        "RPENT_ESCALATION_ERRORS": str(n),
    }
    env.pop("PLANNER_MODE", None)
    res = launch(out, suite, task, seed, label, "run_escalation_smoke.sh", env, cfg)
    res.update(worker_model=model, config={"gpt_plan": plan, "K": k, "N": n})
    write_json(out / "result.json", res)
    prune_npz(out)
    return res


def search(
    args: argparse.Namespace, tasks: dict[str, tuple[int, str, int]]
) -> list[dict]:
    configs = ladder(args.k_max)
    names = [config_name(i, cfg) for i, cfg in enumerate(configs)]
    rules = []
    histories = {}
    for tag in tasks:
        path = args.rules_dir / f"{tag}.json"
        if not path.exists():
            histories[tag] = []
            continue
        rule = json.loads(path.read_text())
        if (
            rule["search_seed"] != args.seed
            or rule.get("worker_model", "openai-chat:qwen3.6-27b") != args.model
            or rule.get("k_max", 12) != args.k_max
            or rule["task"] != tag
        ):
            raise ValueError(f"Incompatible rule in {path}. Use a new rules directory.")
        rules.append(rule)

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for i, cfg in enumerate(configs):
            if not histories:
                break
            jobs = {}
            for tag in histories:
                index, suite, task = tasks[tag]
                folder = (
                    args.run_dir / f"{index:02d}_{suite}_task{task}_seed{args.seed}"
                )
                future = pool.submit(
                    run_episode,
                    folder / names[i],
                    suite,
                    task,
                    args.seed,
                    cfg,
                    args.memory_dir,
                    f"{tag} {names[i]}",
                    args.model,
                )
                jobs[tag] = (folder, future)
            for tag, (folder, future) in jobs.items():
                res = future.result()
                if not res["started"]:
                    raise RuntimeError(
                        f"{tag} {names[i]} did not start after retries. Resume after fixing the launcher."
                    )
                history = histories[tag]
                history.append(
                    {
                        "config": names[i],
                        **{
                            key: res.get(key)
                            for key in (
                                "success",
                                "gpt_calls",
                                "gpt_cost_usd",
                                "wall_s",
                                "turns",
                                "finish_status",
                                "last_error",
                            )
                        },
                    }
                )
                if not res["success"] and i < len(configs) - 1:
                    continue
                _, suite, task = tasks[tag]
                plan, k, n = cfg
                rule = {
                    "task": tag,
                    "suite": suite,
                    "task_id": task,
                    "search_seed": args.seed,
                    "worker_model": args.model,
                    "k_max": args.k_max,
                    "rule": {"gpt_plan": plan, "checkin_K": k, "errors_N": n},
                    "config": names[i],
                    "solved_in_search": res["success"],
                    "episodes": len(history),
                    "gpt_calls_in_search": sum_known(history, "gpt_calls"),
                    "history": history,
                    "written_at": datetime.now(timezone.utc),
                }
                folder.mkdir(parents=True, exist_ok=True)
                write_json(folder / "rule.json", rule)
                write_json(args.rules_dir / f"{tag}.json", rule)
                rules.append(rule)
                del histories[tag]
    return rules


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("rules_dir", type=Path)
    ap.add_argument("memory_dir")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument(
        "--legacy",
        action="store_true",
        help="Use the original K=12/6, seed 2 and Qwen3.6 defaults",
    )
    ap.add_argument("--model")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--only", help="Comma-separated suite:task pairs")
    args = ap.parse_args()
    if args.parallel < 1:
        ap.error("--parallel must be positive")
    args.k_max = 12 if args.legacy else 6
    if args.seed is None:
        args.seed = 2 if args.legacy else 0
    if not args.model:
        args.model = (
            "openai-chat:qwen3.6-27b" if args.legacy else "openai-chat:qwen3.8-27b"
        )
    only = set(args.only.split(",")) if args.only else None
    tasks = {
        f"{suite.removeprefix('libero_')}_t{task}": (i, suite, task)
        for i, (suite, task) in enumerate(TASKS, 1)
        if only is None or f"{suite}:{task}" in only
    }
    if only and len(tasks) != len(only):
        ap.error("Unknown suite:task in --only")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.rules_dir.mkdir(parents=True, exist_ok=True)
    configs = [config_name(i, c) for i, c in enumerate(ladder(args.k_max))]
    batch = {
        "stage": "ECC stage 2 call-rule search",
        "seed": args.seed,
        "worker_model": args.model,
        "parallel": args.parallel,
        "configs": configs,
        "memory_dir": args.memory_dir,
        "rules_dir": str(args.rules_dir),
        "started_at": datetime.now(timezone.utc),
        "only": sorted(only) if only else None,
    }
    path = args.run_dir / "batch.json"
    if path.exists():
        prev = json.loads(path.read_text())
        prev.setdefault("worker_model", "openai-chat:qwen3.6-27b")
        if any(
            prev.get(k) != batch[k]
            for k in ("worker_model", "seed", "configs", "memory_dir", "rules_dir")
        ):
            ap.error(f"Incompatible settings in {path}. Use a new run directory.")
    write_json(path, batch)
    rules = search(args, tasks)
    trials = [trial for rule in rules for trial in rule["history"]]
    summary = {
        "tasks": len(rules),
        "gpt_cost_usd": sum_known(trials, "gpt_cost_usd"),
        "worker_elapsed_s": sum_known(trials, "wall_s"),
        "solved_in_search": sum(r["solved_in_search"] for r in rules),
        "episodes": sum(r["episodes"] for r in rules),
        "gpt_calls_in_search": sum_known(rules, "gpt_calls_in_search"),
        "chosen_config_counts": Counter(r["config"] for r in rules),
    }
    write_json(args.run_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
