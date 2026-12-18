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

"""Shared RoboTwin task manifest, VLA lifecycle and episode records."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))
from scripts.race_metrics import cloud_usage  # noqa: E402
from scripts.race_metrics import senior_calls as senior_calls  # noqa: E402
from scripts.race_metrics import sum_known as sum_known  # noqa: E402

EVALUATION_PATH = ROOT / "robots" / "robotwin" / "eval" / "demo_randomized.json"
SHARED_VLA_RUNNER = Path(__file__).resolve().parent / "run_shared_vla.sh"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    """Atomically replace a JSON artifact so concurrent readers see one version."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
    os.replace(temporary, path)


def pick_free_port() -> int:
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        return int(server.getsockname()[1])


def start_shared_vla(
    gpu: str, model_path: Path, run_dir: Path
) -> tuple[subprocess.Popen, str]:
    port = pick_free_port()
    log_path = run_dir / f"shared_vla_gpu{gpu}.log"
    command = [str(SHARED_VLA_RUNNER), gpu, str(port), str(model_path)]
    environment = os.environ.copy()
    environment["PYTHON_BIN"] = sys.executable
    log_stream = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=environment,
        stdin=subprocess.PIPE,
        stdout=log_stream,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    deadline = time.monotonic() + 900.0
    while time.monotonic() < deadline:
        if process.poll() is not None:
            log_stream.close()
            raise RuntimeError(
                f"shared VLA on GPU {gpu} exited with code {process.returncode}; "
                f"see {log_path}"
            )
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                log_stream.close()
                return process, f"ws://127.0.0.1:{port}"
        except OSError:
            time.sleep(1.0)
    process.terminate()
    try:
        process.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        process.kill()
    log_stream.close()
    raise RuntimeError(f"shared VLA on GPU {gpu} did not listen within 900s")


def stop_shared_vla(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10.0)
    if process.stdin is not None:
        process.stdin.close()


def load_tasks(entry_index: int, only: set[str] | None = None) -> list[dict[str, Any]]:
    """Load the selected RoboTwin task entries for exploration or rule search."""
    evaluation = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
    tasks = []
    for task_name, entries in evaluation["tasks"].items():
        if only is not None and task_name not in only:
            continue
        if not 0 <= entry_index < len(entries):
            raise ValueError(
                f"task {task_name!r} has no entry {entry_index}; "
                f"only {len(entries)} entries are available"
            )
        tasks.append(
            {
                "task_name": task_name,
                "seed": int(entries[entry_index]["seed"]),
                "task_language": entries[entry_index]["task_language"],
            }
        )
    if only is None and len(tasks) != 50:
        raise RuntimeError(f"expected 50 RoboTwin tasks, found {len(tasks)}")
    if only is not None:
        missing = only - {task["task_name"] for task in tasks}
        if missing:
            raise ValueError(f"unknown task names: {sorted(missing)}")
    return tasks


def validate_memory(
    memory_dir: Path, runs: list[dict[str, Any]], profile: str = "local"
) -> None:
    task_specific = memory_dir / "task-specific"
    if not task_specific.is_dir():
        raise RuntimeError(f"memory task-specific directory not found: {task_specific}")
    for run in runs:
        stem = (
            f"{run['task_name']}_s0"
            if profile == "hf"
            else f"robotwin_{run['task_name']}_demo_randomized_s0"
        )
        for suffix in (".json", "_recipe.jsonl"):
            if not (task_specific / f"{stem}{suffix}").is_file():
                raise RuntimeError(f"memory reference missing: {stem}{suffix}")


def load_runs(
    entry_indexes: list[int], task_limit: int | None = None
) -> list[dict[str, Any]]:
    if len(set(entry_indexes)) != len(entry_indexes):
        raise ValueError("Use separate directories for repeated evaluation entries.")
    return [
        {"entry_index": index, **task}
        for index in entry_indexes
        for task in load_tasks(index)[:task_limit]
    ]


def evaluation_dir(run_dir: Path, run: dict[str, Any]) -> Path:
    return run_dir / f"{run['task_name']}_entry{run['entry_index']}_s{run['seed']}"


def environment_result(output_dir: Path) -> dict[str, Any]:
    states_path = output_dir / "states.json"
    environment_success = None
    if states_path.is_file():
        try:
            states = json.loads(states_path.read_text(encoding="utf-8"))
            for step in states.get("steps") or []:
                # The recorded state also covers episodes without an action result.
                for key in ("state", "result"):
                    status = (step.get(key) or {}).get("episode_status") or {}
                    value = status.get("eval_success")
                    if isinstance(value, bool):
                        environment_success = value
                        break
                if environment_success:
                    break
        except (OSError, json.JSONDecodeError):
            environment_success = None
    return {
        "solved": environment_success is True,
        "environment_success": environment_success,
        "states": str(states_path) if states_path.exists() else None,
    }


def parse_episode(output_dir: Path, mode: str = "escalation") -> dict[str, Any]:
    log = output_dir / "escalation.jsonl"
    transcript = {}
    turns = None
    finish_status = None
    transcripts = sorted(output_dir.glob("transcript_*.json"))
    if transcripts:
        try:
            transcript = json.loads(transcripts[-1].read_text(encoding="utf-8"))
            turns = (transcript.get("stats") or {}).get("turns_used")
            finish_status = (transcript.get("finish") or {}).get("status")
        except (OSError, json.JSONDecodeError):
            pass

    return {
        **environment_result(output_dir),
        **cloud_usage(transcript.get("stats") or {}, log, mode),
        "episode_elapsed_s": transcript.get("elapsed_s"),
        "turns": turns,
        "finish_status": finish_status,
    }


def routing_controls() -> dict:
    """The three additional intervention controls used by the episode launcher."""
    return {
        "max_share": float(os.getenv("RPENT_ESCALATION_MAX_SHARE") or "0.2"),
        "stall": os.getenv("RPENT_ESCALATION_STALL") or None,
        "max_vetoes": int(os.getenv("RPENT_ESCALATION_MAX_VETOES") or "3"),
    }


def launch_episode(
    runner: Path,
    output_dir: Path,
    task: dict,
    gpu: str,
    endpoint: str,
    settings: dict,
    extra: dict,
) -> dict:
    """Run one episode in its own process group and retain failed launch logs."""
    if output_dir.exists() and any(output_dir.iterdir()):
        if not any(
            (output_dir / f).exists()
            for f in ("stdout.log", "states.json", "result.json")
        ):
            raise FileExistsError(f"Unrecognized episode directory: {output_dir}")
        # A retry must not read a prior transcript or append to its call log.
        archive = output_dir.parent / ".attempts"
        archive.mkdir(exist_ok=True)
        output_dir.rename(archive / f"{output_dir.name}-{time.time_ns()}")
    output_dir.mkdir(parents=True, exist_ok=True)
    timeout = settings["subprocess_timeout_s"]
    budget = settings.get("planner_timeout_s") or settings["timeout_s"]
    tool_budget = settings.get("tool_timeout_s", budget)
    env = {
        **os.environ,
        "TASK_NAME": task["task_name"],
        "SEED": str(task["seed"]),
        "GPU": gpu,
        "VLA_ENDPOINT": endpoint,
        "OUTPUT_DIR": str(output_dir.resolve()),
        "ROBOTWIN_ASSETS_PATH": str(Path(settings["assets_path"]).resolve()),
        "LINGBOT_MODEL_PATH": str(Path(settings["model_path"]).resolve()),
        "SESSION_TIMEOUT_S": str(budget),
        "TOOL_TIMEOUT_S": str(tool_budget),
        "MAX_TURNS": str(settings["max_turns"]),
        "MAX_EPISODE_STEPS": str(settings["max_episode_steps"]),
        **extra,
    }
    if settings.get("rpent"):
        env["RPENT_BIN"] = settings["rpent"]
    started = time.monotonic()
    timed_out = False
    with (output_dir / "stdout.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [str(runner)],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            code = 124
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=20)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            log.write(f"\n[runner] subprocess timeout after {timeout}s\n")
    return {
        "task": task["task_name"],
        "seed": task["seed"],
        "task_language": task["task_language"],
        "gpu": gpu,
        "planner_timeout_s": budget,
        "tool_timeout_s": tool_budget,
        "exit_code": code,
        "subprocess_timeout": timed_out,
        "elapsed_s": round(time.monotonic() - started, 1),
        "finished_at": utc_now(),
        **parse_episode(
            output_dir,
            "escalation"
            if "INFINI_BASE_URL" in extra and "RPENT_BASE_URL" in extra
            else "gpt"
            if "RPENT_BASE_URL" in extra
            else "qwen",
        ),
    }


def parse_search_args(
    default_model: str, runner: Path, *, random_search: bool = False
) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("rules_dir", type=Path)
    parser.add_argument("memory_dir", type=Path)
    parser.add_argument("--assets-path", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--workers-per-gpu", type=int, default=5)
    parser.add_argument("--entry-index", type=int, default=1)
    if random_search:
        parser.add_argument("--random-seed", type=int, default=0)
    else:
        parser.add_argument("--success-threshold", type=int, default=1)
    parser.add_argument("--timeout-s", type=int, default=1200)
    parser.add_argument("--subprocess-timeout-s", type=int, default=1200)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--max-episode-steps", type=int, default=10000)
    parser.add_argument("--worker-base-url", default=os.getenv("INFINI_BASE_URL"))
    parser.add_argument("--senior-base-url", default=os.getenv("RPENT_BASE_URL"))
    parser.add_argument("--rpent", default=None)
    if random_search:
        parser.add_argument("--only", default=None, help="comma list of task names")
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
    if not random_search and args.success_threshold < 1:
        parser.error("--success-threshold must be positive")
    if not runner.is_file():
        raise RuntimeError(f"stage-2 episode runner not found: {runner}")
    if not Path(args.assets_path).is_dir():
        raise RuntimeError(f"RoboTwin assets not found: {args.assets_path}")
    if not Path(args.model_path).is_dir():
        raise RuntimeError(f"LingBot model not found: {args.model_path}")
    if not args.worker_base_url or not args.senior_base_url:
        parser.error(
            "set INFINI_BASE_URL and RPENT_BASE_URL or provide both endpoint flags"
        )
    if not os.environ.get("INFINI_API_KEY"):
        raise RuntimeError("INFINI_API_KEY is required")
    if not os.environ.get("RPENT_API_KEY"):
        raise RuntimeError("RPENT_API_KEY is required")

    return args


def search_settings(args: argparse.Namespace) -> dict[str, Any]:
    """Episode settings shared by both stage-2 search schedules."""
    gpus = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("--gpus requires distinct GPU ids")
    return {
        "model": args.model,
        "routing": routing_controls(),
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
        "gpu_list": gpus,
        "vla_endpoints": {},
    }


def config_record(config: tuple[bool, int, int]) -> dict[str, Any]:
    """Return the rule fields for one configuration tuple."""
    gpt_plan, checkin, errors = config
    return {
        "gpt_plan": gpt_plan,
        "checkin_K": checkin,
        "errors_N": errors,
    }


def search_episode(
    runner: Path,
    output_dir: Path,
    task: dict,
    config: tuple[bool, int, int],
    memory_dir: Path,
    gpu: str,
    settings: dict,
    *,
    pricing=None,
    **metadata,
) -> dict:
    plan, k, n = config
    path = output_dir / "result.json"
    expected = {
        **metadata,
        "task": task["task_name"],
        "seed": task["seed"],
        "worker_model": settings["model"],
        "routing": settings["routing"],
        "config": config_record(config),
        "memory_dir": str(memory_dir.resolve()),
    }
    if path.exists():
        row = json.loads(path.read_text())
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(
                f"Different search settings in {path}. Use a separate run directory."
            )
        if isinstance(row.get("environment_success"), bool):
            return row
    result = launch_episode(
        runner,
        output_dir,
        task,
        gpu,
        settings["vla_endpoints"][gpu],
        settings,
        {
            "RACE_WORKER_MODEL": settings["model"],
            "MEMORY_DIR": str(memory_dir.resolve()),
            "INFINI_BASE_URL": settings["worker_base_url"],
            "RPENT_BASE_URL": settings["senior_base_url"],
            "RPENT_ESCALATION_PLAN": str(int(plan)),
            "RPENT_ESCALATION_CHECKIN": str(k),
            "RPENT_ESCALATION_ERRORS": str(n),
        },
    )
    result.update(
        expected,
        worker_reasoning_effort="none",
        senior_model="openai:gpt-6-astra",
        senior_reasoning_effort="high",
        cloud_usd=result["gpt_cost_usd"],
    )
    if pricing:
        result.update(pricing(output_dir))
    write_json(path, result)
    return result
