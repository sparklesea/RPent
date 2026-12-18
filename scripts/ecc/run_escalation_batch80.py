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

"""Run LIBERO-Pro cells against the shared VLA and SAM3 servers.

RUNNER_SCRIPT selects the launcher. Resume completed episodes and retry
launches that never reach the first planner turn.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .rule import evaluation_rule
else:
    from rule import evaluation_rule

ROOT = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(ROOT.parents[1]))
from scripts.race_metrics import cloud_usage, paper_metrics  # noqa: E402

SUITES = [
    "libero_10_swap",
    "libero_10_task",
    "libero_goal_swap",
    "libero_goal_task",
    "libero_object_swap",
    "libero_object_task",
    "libero_spatial_swap",
    "libero_spatial_task",
]
TASKS = [(suite, i) for i in range(10) for suite in SUITES]
SEED = 1
INFRA_RETRIES = 2


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def prune_npz(out: Path) -> None:
    """Drop the episode's depth/point-cloud .npz artifacts (~80% of its size); KEEP_NPZ=1 keeps them."""
    if os.environ.get("KEEP_NPZ") == "1":
        return
    for path in out.rglob("*.npz"):
        if path.is_file():
            path.unlink()
    # Codex raw event streams (~10-30 MB each) duplicate run.log/transcript; KEEP_STREAM=1 keeps them.
    if os.environ.get("KEEP_STREAM") != "1":
        for path in out.glob("*.stream.jsonl"):
            path.unlink()
    for path in sorted(out.rglob("*.npz"), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def outcome(out: Path, mode: str = "escalation") -> dict:
    log = out / "run.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    transcripts = sorted(out.glob("transcript_*.json"))
    tr = {}
    if transcripts:
        try:
            tr = json.loads(transcripts[-1].read_text())
        except ValueError:
            tr = {}
    stats = tr.get("stats") or {}
    recipe = re.findall(r"\[agent\] recipe: (.+)", text)
    errors = re.findall(r" E \[[^\]]+\] (.+)", text)
    return {
        "started": "=== turn 1/" in text,
        "success": bool(recipe) and "not written" not in recipe[-1],
        "finish_status": (tr.get("finish") or {}).get("status"),
        "turns": stats.get("turns_used"),
        "elapsed_s": tr.get("elapsed_s"),
        **cloud_usage(stats, out / "escalation.jsonl", mode),
        "active_elapsed_s": stats.get("active_elapsed_s"),
        "excluded_wait_s": stats.get("excluded_wait_s"),
        "api_retries": text.count("[api_retry]"),
        "tool_timeouts": text.count('"code": "tool_timeout"'),
        "planner_timed_out": "planner timed out" in text,
        "last_error": errors[-1][:300] if errors else None,
    }


def run_one(
    run_dir: Path,
    index: int,
    suite: str,
    task: int,
    rep: int | None = None,
    seed: int = SEED,
    policy: dict | None = None,
) -> dict:
    out = run_dir / (
        f"{index:02d}_{suite}_task{task}_seed{seed}"
        + (f"_r{rep}" if rep is not None else "")
    )
    label = f"{index:02d} {suite} t{task} s{seed}" + (
        f" r{rep}" if rep is not None else ""
    )
    path = out / "result.json"
    if path.is_file():
        cached = json.loads(path.read_text())
        if not policy or cached.get("policy") != policy:
            raise ValueError(
                f"Different evaluation policy in {path}. Use a new run directory."
            )
        if cached["started"]:
            return cached
    res = launch(
        out,
        suite,
        task,
        seed,
        label,
        os.environ.get("RUNNER_SCRIPT", "run_escalation_smoke.sh"),
        os.environ,
    )
    res.update(repeat=rep, policy=policy)
    write_json(out / "result.json", res)
    prune_npz(out)
    print(
        f"done  {label} success={res['success']} turns={res['turns']} "
        f"retries={res['api_retries']} rc={res['returncode']}",
        flush=True,
    )
    return res


def launch(
    out: Path,
    suite: str,
    task: int,
    seed: int,
    label: str,
    runner: str,
    environment,
    config=None,
) -> dict:
    """Retry startup errors without counting them as completed episodes."""
    for attempt in range(INFRA_RETRIES + 1):
        out.mkdir(parents=True, exist_ok=True)
        env = {
            **environment,
            "SUITE": suite,
            "TASK": str(task),
            "SEED": str(seed),
            "OUTPUT_DIR": str(out),
            "VLA_ENDPOINT": "http://127.0.0.1:51157",
            "SAM3_ENDPOINT": "http://127.0.0.1:56897",
        }
        started = time.time()
        with open(out / f"stdout.attempt{attempt}.log", "w") as log:
            proc = subprocess.Popen(
                [str(ROOT / runner)],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            write_json(
                out / "launch.json",
                {
                    "suite": suite,
                    "task": task,
                    "seed": seed,
                    "pid": proc.pid,
                    **({"config": list(config)} if config is not None else {}),
                    "attempt": attempt,
                    "started_at": datetime.now(timezone.utc),
                },
            )
            print(f"start {label} attempt={attempt} pid={proc.pid}", flush=True)
            rc = proc.wait()
        res = {
            "suite": suite,
            "task": task,
            "seed": seed,
            "returncode": rc,
            "attempt": attempt,
            "wall_s": round(time.time() - started, 1),
            **outcome(
                out,
                "escalation"
                if Path(runner).name == "run_ecc_rules.sh"
                else environment.get("PLANNER_MODE") or "escalation",
            ),
        }
        if res["started"] or attempt == INFRA_RETRIES:
            break
        print(f"infra-retry {label}: {res['last_error']}", flush=True)
        for stale in out.glob("transcript_*.json"):
            stale.rename(stale.with_suffix(f".json.attempt{attempt}"))
        time.sleep(10)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--parallel", type=int, default=5)
    ap.add_argument("--only", default=None, help="comma list of suite:task to (re)run")
    ap.add_argument(
        "--repeats", type=int, default=1, help="independent runs per task (same seed)"
    )
    ap.add_argument(
        "--seeds", default=str(SEED), help="comma list of env seeds (default 1)"
    )
    ap.add_argument(
        "--planner-label",
        default=os.environ.get("RACE_WORKER_MODEL", "openai-chat:qwen3.6-27b"),
    )
    args = ap.parse_args()
    only = None
    if args.only:
        only = {(s.split(":")[0], int(s.split(":")[1])) for s in args.only.split(",")}
        unknown = only - set(TASKS)
        if unknown:
            raise SystemExit(f"unknown tasks: {sorted(unknown)}")
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.repeats < 1 or args.parallel < 1:
        ap.error("repeats and parallel must be positive")
    if len(set(seeds)) != len(seeds):
        ap.error("Use --repeats for multiple runs of the same seed")
    runner = os.getenv("RUNNER_SCRIPT", "run_escalation_smoke.sh")
    cells = []
    for seed in seeds:
        for index, (suite, task) in enumerate(TASKS, 1):
            if only and (suite, task) not in only:
                continue
            policy = {
                "runner": runner,
                "planner": args.planner_label,
                "mode": os.getenv("PLANNER_MODE"),
                "settings": {
                    key: os.environ[key]
                    for key in (
                        "MEMORY_DIR",
                        "CORR_DIR",
                        "RACE_WORKER_MODEL",
                        "RPENT_CLOUD_CORRECTIONS",
                        "RPENT_ESCALATION_PLAN",
                        "RPENT_ESCALATION_CHECKIN",
                        "RPENT_ESCALATION_ERRORS",
                        "RPENT_ESCALATION_MAX_SHARE",
                        "RPENT_ESCALATION_STALL",
                        "RPENT_ESCALATION_MAX_VETOES",
                        "RPENT_BASELINE",
                        "RPENT_ESCALATION_PLAN_FILES",
                    )
                    if key in os.environ
                },
            }
            if Path(runner).name == "run_ecc_rules.sh":
                policy["rule"] = evaluation_rule(suite, task, seed)
            cells.append((index, suite, task, seed, policy))
    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        args.run_dir / "batch.json",
        {
            "task_set": "LIBERO-PRO 8 suites x 10 tasks",
            "suites": SUITES,
            "seeds": seeds,
            "parallel": args.parallel,
            "planner": args.planner_label,
            "runner": runner,
            "planned": len(cells) * args.repeats,
            "attempts_per_task": 1,
            "repeats": args.repeats,
            "started_at": datetime.now(timezone.utc),
            "only": sorted(only) if only else None,
        },
    )
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        jobs = [
            pool.submit(
                run_one,
                args.run_dir,
                index,
                suite,
                task,
                r if args.repeats > 1 else None,
                seed,
                policy,
            )
            for r in range(args.repeats)
            for index, suite, task, seed, policy in cells
        ]
        rows = [row for job in jobs if (row := job.result())["started"]]
    pending = len(jobs) - len(rows)
    write_json(
        args.run_dir / "summary.json",
        {
            "only": sorted(only) if only else None,
            "planned": len(jobs),
            "pending": pending,
            "paper": paper_metrics(rows, len(jobs)),
            "finished": len(rows),
            "success": sum(r["success"] for r in rows),
            "by_suite": {
                s: f"{sum(r['success'] for r in rows if r['suite'] == s)}/"
                f"{sum(1 for r in rows if r['suite'] == s)}"
                for s in SUITES
            },
            "by_task": {
                f"{s}:{t}": f"{sum(r['success'] for r in rows if (r['suite'], r['task']) == (s, t))}/"
                f"{sum(1 for r in rows if (r['suite'], r['task']) == (s, t))}"
                for s, t in TASKS
                if any((r["suite"], r["task"]) == (s, t) for r in rows)
            },
        },
    )
    print(
        json.dumps(json.loads((args.run_dir / "summary.json").read_text()), indent=2),
        flush=True,
    )
    if pending:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
