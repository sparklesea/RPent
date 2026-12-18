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

"""Frozen products and offline launchers for evaluation tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import final_test as FT
from scripts.ecc_robocasa import hybrid_episode as HE
from scripts.ecc_robocasa import stage1 as S1
from tests.unit_tests.ecc_robocasa.conftest import FAKES, REPO, TASKS

FINAL = REPO / "scripts" / "ecc_robocasa" / "final_test.py"
FAKE_CELL = FAKES / "fake_final_cell.py"
HYBRID_CELL = REPO / "scripts" / "ecc_robocasa" / "hybrid_cell.sh"
THREE = TASKS[:3]  # CloseBlenderLid, CloseFridge, CloseToasterOvenDoor (atomic)
#: Rungs given to the fake stage-2 rules, by task index.
RUNGS = [2, 6, 1, 3, 5, 4, 2, 6, 1, 3]
ARMS = {
    "s2_rules": {
        "planner": "hybrid",
        "memory": "s1",
        "rule": "s2",
        "corrections": "none",
    },
    "s3_rules_corr": {
        "planner": "hybrid",
        "memory": "s1",
        "rule": "s2",
        "corrections": "s3",
    },
    "base_hybrid": {
        "planner": "hybrid",
        "memory": "cloud",
        "rule": "fixed",
        "plan": True,
        "checkin": 5,
        "errors": 2,
    },
    "qwen_only": {"planner": "qwen", "memory": "cloud"},
}


class FinalEnv:
    """Frozen stage products (S1 corpus, S2 rules, S3 corrections) next to the S1 test machine.

    Their layout and documents are the ones ``stage1/2/3.verify`` accept.
    """

    def __init__(self, ecc, root: Path):
        self.ecc = ecc
        ecc.run_id = "ft1"  # the S1 fixture's cleanup then covers this run's servers
        self.root = root
        self.s1 = root / "products" / "s1" / "product"
        self._s1_product()
        self.s1_hash = json.loads((self.s1 / "PRODUCT.json").read_text())[
            "corpus_tree_sha256"
        ]
        self.s2 = self.s2_product(root / "products" / "s2" / "product", self.s1_hash)
        self.rules = self.s2 / "rules"
        self.s3 = self.s3_product(root / "products" / "s3" / "product")
        self.final = self.s3 / "final"

    def _s1_product(self) -> None:
        corpus = self.s1 / "corpus"
        shutil.copytree(self.ecc.cloud, corpus)
        (self.s1 / "tasks.json").write_text("{}\n")
        files = C.tree_files(corpus)
        digest = C.tree_hash(files)
        C.atomic_write_json(
            self.s1 / "PRODUCT.json",
            {
                "schema": S1.PRODUCT_SCHEMA,
                "corpus": "corpus",
                "corpus_tree_sha256": digest,
                "files": files,
                "tasks_json_sha256": C.sha256_file(self.s1 / "tasks.json"),
            },
        )
        (self.s1 / "FROZEN").write_text(digest + "\n")
        S1._make_read_only(corpus)
        assert S1.verify(self.s1)["ok"]

    def s2_product(
        self,
        product: Path,
        s1_hash: str,
        rungs: list[int] | None = None,
        accept: int = 1,
    ) -> Path:
        """A frozen stage-2 product: task i gets ``rungs[i]`` (default ``RUNGS``); with
        ``accept`` > 1 it is a search that needed that many successes in a row."""
        from scripts.ecc_robocasa import stage2 as S2

        (product / "rules").mkdir(parents=True)
        tasks = {}
        for i, task in enumerate(TASKS):
            rung = (rungs or RUNGS)[i]
            rule = HE.LEADER_LADDER[rung - 1]
            doc = {
                "schema": S2.RULE_SCHEMA,
                "task": task,
                "rule": rule.as_json(),
                "config": rule.config_name(rung),
                "rung": rung,
                "rule_source": "first_success" if rung < 6 else "fallback",
                "solved_in_search": rung < 6,
                **({"successes_required": accept} if accept > 1 else {}),
            }
            (product / "rules" / f"{task}.json").write_text(json.dumps(doc))
            tasks[task] = {"rung": rung, "config": doc["config"], "rule": doc["rule"]}
        (product / "episodes.json").write_text("{}\n")
        files = C.tree_files(product / "rules")
        digest = C.tree_hash(files)
        C.atomic_write_json(
            product / "RULES.json",
            {
                "schema": S2.PRODUCT_SCHEMA,
                "seed": 11,
                **({"successes_to_accept": accept} if accept > 1 else {}),
                "rules": "rules",
                "rules_tree_sha256": digest,
                "files": files,
                "episodes_json_sha256": C.sha256_file(product / "episodes.json"),
                "tasks": tasks,
                "s1_product": {"corpus_tree_sha256": s1_hash},
            },
        )
        (product / "FROZEN").write_text(digest + "\n")
        S1._make_read_only(product / "rules")
        assert S2.verify(product)["ok"]
        return product

    def s3_product(self, product: Path) -> Path:
        from scripts.ecc_robocasa import corrections as S3

        final = product / "final"
        final.mkdir(parents=True)
        for i, task in enumerate(TASKS):
            text = (
                ""
                if i % 3 == 2
                else f"- [c{i}] (verified; trigger: checkin) situation: {task} lid | fix: push left\n"
            )
            (final / f"{task}.md").write_text(text)
            (final / f"{task}.json").write_text(
                json.dumps({"task": task, "entries": []})
            )
        for name in ("tasks.json", "summary.json"):
            (product / name).write_text("{}\n")
        files = C.tree_files(final)
        digest = C.tree_hash(files)
        rule_files = {
            task: C.sha256_file(self.rules / f"{task}.json") for task in TASKS
        }
        C.atomic_write_json(
            product / "PRODUCT.json",
            {
                "schema": S3.PRODUCT_SCHEMA,
                "final": "final",
                "final_tree_sha256": digest,
                "files": files,
                "tasks_json_sha256": C.sha256_file(product / "tasks.json"),
                "summary_json_sha256": C.sha256_file(product / "summary.json"),
                "tasks": {task: {} for task in TASKS},
                "inputs": {
                    "s1": {"corpus_tree_sha256": self.s1_hash},
                    "rules": {
                        "folder": str(self.rules),
                        "name": "{task}.json",
                        "files": rule_files,
                    },
                },
            },
        )
        (product / "FROZEN").write_text(digest + "\n")
        S1._make_read_only(final)
        assert S3.verify(product)["ok"]
        return product

    def config(
        self,
        *,
        arms=("s2_rules", "s3_rules_corr"),
        tasks=THREE,
        seeds=(1, 2),
        repeats=1,
        cell=None,
        products=None,
        **ft,
    ) -> Path:
        raw = json.loads(
            self.ecc.config(
                tasks=list(tasks), endpoints=((4, 4), (5, 4)), max_slots=6
            ).read_text()
        )
        raw["final_test"] = {
            "seeds": list(seeds),
            "repeats": repeats,
            "tasks": list(tasks),
            "run_arms": list(arms),
            "launcher": cell or [sys.executable, str(FAKE_CELL)],
            "products": products
            or {"s1": str(self.s1), "s2": str(self.s2), "s3": str(self.s3)},
            "arms": ARMS,
            "permutations": 2000,
            "bootstrap": 500,
            **ft,
        }
        path = self.root / "ft_config.json"
        path.write_text(json.dumps(raw, indent=2))
        return path

    def cli(self, *args: str, timeout: float = 240) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(FINAL), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )

    def go(
        self, config: Path, *extra: str, run_id: str = "ft1"
    ) -> subprocess.CompletedProcess:
        proc = self.cli(
            "run", "--config", str(config), "--run-id", run_id, "--go", *extra
        )
        assert proc.returncode in (0, 1), proc.stdout + proc.stderr
        return proc

    def run_root(self, run_id: str = "ft1") -> Path:
        return self.ecc.runs / run_id

    def state(self, job: str, run_id: str = "ft1") -> dict:
        return json.loads(
            (self.run_root(run_id) / "state" / "jobs" / f"{job}.json").read_text()
        )

    def record(self, job: str, run_id: str = "ft1") -> dict:
        return json.loads(
            (self.run_root(run_id) / "cells" / job / "episode.json").read_text()
        )

    def progress(self, run_id: str = "ft1") -> list[dict]:
        return [
            json.loads(line)
            for line in (self.run_root(run_id) / "progress.jsonl")
            .read_text()
            .splitlines()
        ]


def _stage(fe, config: Path, args: str = "") -> FT.FinalTest:
    cfg = FT.load_config(config)
    ns = FT.argparse.Namespace(arms=None, tasks=None, seeds=None, repeats=0, limit=0)
    run_cfg = FT.stage_cfg(FT.apply_cli(cfg, ns))
    tasks = FT.run_tasks(run_cfg)
    layout = C.RunLayout(fe.root / "probe_run")
    inputs = FT.snapshot_inputs(
        layout, FT.read_inputs(run_cfg, run_cfg["final_test"]["run_arms"], tasks), tasks
    )
    return FT.FinalTest(
        run_cfg,
        layout,
        FT.build_jobs(run_cfg, run_cfg["final_test"]["run_arms"], tasks),
        inputs,
    )


FAKE_GPT6 = FAKES / "fake_gpt6_cell.py"
GPT6 = {"planner": "gpt6", "memory": "cloud"}
ALL_ARMS = {**ARMS, "gpt6_only": GPT6}
OLD_KNOBS = {
    "arm",
    "planner",
    "escalation",
    "memory",
    "memory_dir",
    "timeout_s",
    "plan",
    "checkin",
    "errors",
    "rung",
    "rule_source",
    "corrections",
}


@pytest.fixture
def gfe(fe):
    """FinalEnv whose configs define the GPT-6-alone arm and launch the fake GPT-6 cell."""

    def config(*, arms=("gpt6_only", "qwen_only"), **ft):
        path = fe.config(arms=arms, cell=[sys.executable, str(FAKE_GPT6)], **ft)
        raw = json.loads(path.read_text())
        # the run arms' definitions, the GPT-6-alone arm included
        raw["final_test"]["arms"] = ALL_ARMS
        path.write_text(json.dumps(raw, indent=2))
        return path

    fe.gpt6_config = config
    return fe
