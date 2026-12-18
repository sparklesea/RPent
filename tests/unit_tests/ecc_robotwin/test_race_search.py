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

"""Offline checks for the RACE search and evaluation commands."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ecc import run_ecc_stage2 as libero
from scripts.ecc_robotwin import run_collab_eval as collab
from scripts.ecc_robotwin import run_ecc_stage2 as twin

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"


@pytest.mark.parametrize("legacy", [False, True])
def test_libero_search_and_resume(monkeypatch, tmp_path, legacy):

    calls = []

    def episode(out, suite, task, seed, cfg, memory, label, model):
        calls.append((task, cfg))
        return {"started": True, "success": task == 0, "gpt_calls": 1}

    monkeypatch.setattr(libero, "run_episode", episode)
    rules = tmp_path / "rules"
    argv = [
        "search",
        str(tmp_path / "run"),
        str(rules),
        "memory",
        "--parallel",
        "1",
        "--only",
        "libero_10_task:0,libero_10_task:1",
    ]
    monkeypatch.setattr(sys, "argv", argv + (["--legacy"] if legacy else []))
    libero.main()
    k = 12 if legacy else 6
    assert calls == [(0, (False, k, 4)), *[(1, c) for c in libero.ladder(k)]]
    last = json.loads((rules / "10_task_t1.json").read_text())
    assert last["search_seed"] == (2 if legacy else 0)
    assert last["rule"] == {"gpt_plan": True, "checkin_K": k // 2, "errors_N": 2}
    calls.clear()
    libero.main()
    assert not calls
    (rules / "10_task_t1.json").unlink()
    monkeypatch.setattr(libero, "run_episode", lambda *args: {"started": False})
    with pytest.raises(RuntimeError, match="did not start"):
        libero.main()
    assert not (rules / "10_task_t1.json").exists()


def test_twin_search_rounds(monkeypatch, tmp_path):
    tasks = twin.load_tasks(1)[:3]
    names = [t["task_name"] for t in tasks]
    calls = []

    def episode(task, config, **kwargs):
        calls.append((task["task_name"], config))
        solved = task["task_name"] == names[1] or config == (True, 8, 4)
        return {"environment_success": solved, "solved": solved}

    for key in ("RPENT_API_KEY", "INFINI_API_KEY"):
        monkeypatch.setenv(key, "offline")
        monkeypatch.setenv(
            key.replace("API_KEY", "BASE_URL"), "https://offline.invalid"
        )
    monkeypatch.setattr(twin, "load_tasks", lambda entry: tasks)
    monkeypatch.setattr(twin, "validate_memory", lambda *args: None)
    monkeypatch.setattr(twin, "start_shared_vla", lambda *args: (None, "offline"))
    monkeypatch.setattr(twin, "stop_shared_vla", lambda *args: None)
    monkeypatch.setattr(twin, "run_episode", episode)
    rules = tmp_path / "rules"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "search",
            str(tmp_path / "run"),
            str(rules),
            str(tmp_path),
            "--assets-path",
            str(tmp_path),
            "--model-path",
            str(tmp_path),
            "--gpus",
            "0",
            "--workers-per-gpu",
            "1",
        ],
    )
    assert twin.main() == 0
    assert calls == [(n, (False, 8, 4)) for n in names] + [
        (n, (True, 8, 4)) for n in names[::2]
    ]
    assert len(list(rules.glob("*.json"))) == 3
    (rules / f"{names[0]}.json").unlink()
    monkeypatch.setattr(
        twin, "run_episode", lambda *args, **kwargs: {"environment_success": None}
    )
    with pytest.raises(RuntimeError, match="No environment result"):
        twin.main()
    assert not (rules / f"{names[0]}.json").exists()


def test_compact_launch(tmp_path):
    fake = tmp_path / "rpent"
    fake.write_text("""#!/bin/sh
echo "$RPENT_ESCALATION_MAX_SHARE $RPENT_ESCALATION_STALL $RPENT_ESCALATION_MAX_VETOES $RPENT_ESCALATION_REASONING_EFFORT"
echo "$@"
""")
    fake.chmod(0o755)
    env = dict.fromkeys(
        (
            "TASK_NAME",
            "QWEN_MEMORY_DIR",
            "GPT_MEMORY_FILE",
            "ROBOTWIN_ASSETS_PATH",
            "INFINI_BASE_URL",
            "INFINI_API_KEY",
            "RPENT_BASE_URL",
            "RPENT_API_KEY",
            "VLA_ENDPOINT",
        ),
        "offline",
    )
    env.update(
        PATH=os.environ["PATH"],
        RPENT_BIN=str(fake),
        GPU="0",
        SEED="11",
        OUTPUT_DIR=str(tmp_path),
        RPENT_ESCALATION_PLAN="1",
        RPENT_ESCALATION_CHECKIN="8",
        RPENT_ESCALATION_ERRORS="4",
    )
    out = subprocess.check_output(
        [
            SCRIPTS / "race_paper.sh",
            SCRIPTS / "ecc_robotwin" / "run_compact_eval_episode.sh",
        ],
        env=env,
        text=True,
    )
    assert out.splitlines()[0] == "1 off 0 high"
    assert (
        "--robot robotwin_compact" in out and "--model openai-chat:qwen3.8-27b" in out
    )
    (tmp_path / "escalation.jsonl").write_text('{"role":"senior"}\n{"role":')
    episode = collab.parse_episode(tmp_path)
    assert episode["gpt_calls"] == 1
    assert episode["usage_complete"] is False and episode["gpt_cost_usd"] is None


def test_paper_preset_ignores_inherited_experiment_switches():
    preset = Path(__file__).resolve().parents[3] / "scripts/race_paper.sh"
    stale = (
        "RPENT_QWEN_ROUTER",
        "RPENT_QWEN_WAIT",
        "RPENT_ESCALATION_TAKEOVER",
        "RPENT_CANDIDATE_SELECTION",
    )
    result = subprocess.check_output(
        ["bash", str(preset), "env"],
        env={**os.environ, **dict.fromkeys(stale, "1")},
        text=True,
    )
    env = dict(line.split("=", 1) for line in result.splitlines() if "=" in line)
    assert not set(stale).intersection(env)
    assert (
        env["RPENT_ESCALATION_STALL"] == "off"
        and env["RPENT_ESCALATION_MAX_VETOES"] == "0"
    )
