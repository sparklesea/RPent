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

"""Offline machine for the RC-ECC stage-2 runner: a frozen stage-1 product built by the
real stage-1 runner with fake cells, fake hybrid cells, fake RLDX servers and GPUs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tests.unit_tests.ecc_robocasa.conftest import FAKES, REPO, EccEnv, RunEnv

STAGE2 = REPO / "scripts" / "ecc_robocasa" / "stage2.py"
FAKE_HYBRID = FAKES / "fake_hybrid_cell.py"


def build_s1_product(root: Path, tasks: list[str]) -> tuple[EccEnv, Path]:
    """Run stage 1 with fake cells (every task solved) and return its frozen product."""
    env = EccEnv(root)
    env.set_scenario({task: {"kind": "solve", "sleep_s": 0.01} for task in tasks})
    config = env.config(tasks=tasks, max_slots=4, endpoints=((4, 4),))
    proc = env.go(config)
    assert "runner finished: done" in proc.stdout, proc.stdout + proc.stderr
    product = env.run_root / "product"
    assert (product / "FROZEN").exists()
    return env, product


class S2Env(RunEnv):
    """One stage-2 test's machine on top of a frozen stage-1 product."""

    def __init__(self, root: Path, s1: EccEnv, product: Path):
        self.root = root
        self.s1 = s1
        self.venv, self.cred, self.cloud = s1.venv, s1.cred, s1.cloud
        self.product = product
        self.runs = root / "s2runs"
        self.scenario = root / "s2_scenario.json"
        self.fake_log = root / "s2_fake_log.jsonl"
        self.gpus = root / "gpus.json"
        self.set_gpus({4: (10, 0), 5: (10, 0), 6: (20000, 60), 7: (5, 0)})
        self.scenario.write_text("{}")
        self.run_id = "s2"
        self.config_path = root / "config_s2.json"

    def config(
        self,
        *,
        tasks,
        endpoints=((4, 4),),
        max_slots=4,
        stage2=None,
        scheduler=None,
        **extra,
    ) -> Path:
        cfg = self.machine_config(endpoints, max_slots, scheduler)
        cfg["stage2"] = {
            "s1_product": str(self.product),
            "tasks": list(tasks),
            "launcher": [sys.executable, str(FAKE_HYBRID)],
            **(stage2 or {}),
        }
        cfg.update(extra)
        self.config_path.write_text(json.dumps(cfg, indent=2))
        return self.config_path

    def stage2(self, *args: str, timeout: float = 240) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(STAGE2), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )

    def go(self, *extra: str, timeout: float = 240) -> subprocess.CompletedProcess:
        proc = self.stage2(
            "run",
            "--config",
            str(self.config_path),
            "--run-id",
            self.run_id,
            "--go",
            *extra,
            timeout=timeout,
        )
        assert proc.returncode in (0, 1), proc.stdout + proc.stderr
        return proc

    def popen_go(self) -> subprocess.Popen:
        return subprocess.Popen(
            [
                sys.executable,
                str(STAGE2),
                "run",
                "--config",
                str(self.config_path),
                "--run-id",
                self.run_id,
                "--go",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
            start_new_session=True,
        )

    def cli(self, cmd: str, *extra: str) -> subprocess.CompletedProcess:
        return self.stage2(
            cmd, "--config", str(self.config_path), "--run-id", self.run_id, *extra
        )

    def state(self, task: str, rung: int, attempt: int = 0) -> dict:
        """A job's state; ``attempt`` for runs with one job per attempt."""
        name = f"{task}__r{rung}" + (f"a{attempt}" if attempt else "")
        return json.loads(
            (self.run_root / "state" / "jobs" / f"{name}.json").read_text()
        )

    def rule(self, task: str) -> dict:
        return json.loads((self.run_root / "tasks" / task / "rule.json").read_text())

    def record(self, task: str, rung: int, attempt: int = 0) -> dict:
        folder = f"r{rung}" + (f"a{attempt}" if attempt else "")
        return json.loads(
            (self.run_root / "tasks" / task / folder / "episode.json").read_text()
        )
