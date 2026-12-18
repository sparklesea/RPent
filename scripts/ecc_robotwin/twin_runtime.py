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

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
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
            outcomes = [
                (step.get("result") or {}).get("episode_status", {}).get("eval_success")
                for step in states.get("steps") or []
            ]
            if any(isinstance(value, bool) for value in outcomes):
                environment_success = any(value is True for value in outcomes)
        except (OSError, json.JSONDecodeError):
            environment_success = None
    return {
        "solved": environment_success is True,
        "environment_success": environment_success,
        "states": str(states_path) if states_path.exists() else None,
    }


def parse_episode(output_dir: Path) -> dict[str, Any]:
    gpt_calls = 0
    escalation_path = output_dir / "escalation.jsonl"
    if escalation_path.is_file():
        for line in escalation_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                gpt_calls += json.loads(line).get("role") == "senior"
            except json.JSONDecodeError:
                # A timeout can interrupt the last write.
                continue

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
        "gpt_calls": gpt_calls,
        "turns": turns,
        "finish_status": finish_status,
    }
