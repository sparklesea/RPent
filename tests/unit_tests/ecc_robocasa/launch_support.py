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

"""Run the shell launchers with a recorder in place of RPent."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import final_test as FT
from scripts.ecc_robocasa import hybrid_episode as H
from tests.unit_tests.ecc_robocasa.conftest import REPO

HYBRID = REPO / "scripts" / "ecc_robocasa" / "hybrid_cell.sh"


def _dumper(path: Path) -> Path:
    path.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        "json.dump({'argv': sys.argv, 'env': dict(os.environ), 'cwd': os.getcwd()}, open(os.environ['FAKE_DUMP'], 'w'))\n"
    )
    path.chmod(0o755)
    return path


def _venv(root: Path, *, python_dumps: bool = False) -> Path:
    (root / "bin").mkdir(parents=True)
    python = root / "bin" / "python"
    if python_dumps:
        _dumper(python)
    else:
        python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        python.chmod(0o755)
    _dumper(root / "bin" / "rpent")
    return root


def _frozen_corpus(root: Path) -> Path:
    (root / "global").mkdir(parents=True)
    (root / "task-specific").mkdir()
    (root / "global" / "GLOBAL_MEMORY.md").write_text("# global\n")
    for path in (root / "global", root / "task-specific", root):
        path.chmod(0o555)
    return root


def _knobs(planner: str, **extra) -> dict:
    """Knobs as final_test.resolve_knobs makes them (the hybrid rule = the unused routing values
    the runner passes for the alone arms: plan on, K = senior.checkin (5), N = 2)."""
    knobs = {
        "planner": planner,
        "escalation": planner == "hybrid",
        "timeout_s": 1800,
        "corrections": None,
        "plan": True if planner == "hybrid" else None,
        "checkin": 5 if planner == "hybrid" else None,
        "errors": 2 if planner == "hybrid" else None,
    }
    if planner == "gpt6":
        knobs.update(
            model="openai:gpt-6-astra",
            reasoning_effort="low",
            max_images=40,
            reasoning_ids=False,
        )
    knobs.update(extra)
    return knobs


def arm_environment(ecc, arms, name, *, corrections=None):
    """Resolve one OpenDrawer final-test arm through the real configuration path."""
    cfg = C.load_config(ecc.config(tasks=["OpenDrawer"], final_test={"arms": arms}))
    cfg["episode"]["env"].update(
        ECC_RC_RLDX_LAZY_RENDER="1",
        ECC_RC_EPISODE_VIDEO="0",
        ECC_RC_HISTORY_IMAGE_BLOCK="20",
    )
    inputs = {"memory": {"s1": {"snapshot": str(ecc.root)}}}
    if corrections:
        inputs["corrections"] = {"OpenDrawer": corrections}
    job = C.Job(
        job_id=f"{name}__OpenDrawer_s1_r1",
        task="OpenDrawer",
        split="atomic",
        seed=1,
        order=0,
        meta={"arm": name},
    )
    knobs = FT.resolve_knobs(cfg, inputs, job, H.TARGET50_TIMEOUT_S)
    ep = C.endpoints_from_config(cfg)[0]
    return cfg, knobs, FT.cell_env(cfg, job, 1, ep, knobs, parent={})


def launcher_config(ecc, tmp_path):
    venv = _venv(tmp_path / "fakevenv")
    llvmpipe = tmp_path / "llvmpipe.sh"
    llvmpipe.write_text("echo 8\n")
    config = ecc.config(tasks=["CloseFridge"], endpoints=((4, 2),))
    raw = json.loads(config.read_text())
    raw["paths"].update(venv=str(venv), llvmpipe_index_script=str(llvmpipe))
    raw["episode"]["env"] = {"HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1"}
    config.write_text(json.dumps(raw))
    return C.load_config(config), venv


def launcher_files(ecc, tmp_path):
    cfg, venv = launcher_config(ecc, tmp_path)
    return cfg, venv, _frozen_corpus(tmp_path / "corpus")


def record_launch(root, script, split, task, seed, corpus, env, overrides):
    out, dump = root / "out", root / "dump.json"
    dump.unlink(missing_ok=True)
    env.update(FAKE_DUMP=str(dump), **(overrides or {}))
    proc = subprocess.run(
        ["bash", str(script), split, task, str(seed), str(out), str(corpus)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc, json.loads(dump.read_text()) if proc.returncode == 0 else None, out


@pytest.fixture
def launch(ecc, tmp_path):
    cfg, venv, corpus = launcher_files(ecc, tmp_path)
    job = C.Job(
        job_id="a__CloseFridge_s1_r1",
        task="CloseFridge",
        split="atomic",
        seed=1,
        order=0,
    )

    def run(knobs, *, overrides=None, script=HYBRID, corrections=None, stage_rule=None):
        endpoint = C.endpoints_from_config(cfg)[0]
        parent = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
        if stage_rule is not None:
            env = H.hybrid_env(
                cfg,
                split="atomic",
                try_n=1,
                endpoint=endpoint,
                rule=stage_rule,
                timeout_s=1800,
                corrections=corrections,
                corrections_sha256=C.sha256_file(corrections) if corrections else "",
                parent=parent,
            )
        else:
            if corrections:
                knobs = dict(
                    knobs, corrections={"file": str(corrections), "sha256": ""}
                )
            env = FT.cell_env(cfg, job, 1, endpoint, knobs, parent=parent)
        proc, dump, _ = record_launch(
            tmp_path, script, "atomic", "CloseFridge", 1, corpus, env, overrides
        )
        return proc, dump

    run.cfg, run.venv, run.corpus = cfg, venv, corpus
    yield run
    for path in (corpus, corpus / "global", corpus / "task-specific"):
        path.chmod(0o755)
