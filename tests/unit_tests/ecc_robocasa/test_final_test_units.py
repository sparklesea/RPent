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

"""Evaluation schedule, scoring and model costs."""

from __future__ import annotations

import itertools
import statistics

import pytest

from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import final_test as FT
from scripts.ecc_robocasa import scoring

TASKS = [
    ("atomic", "CloseFridge"),
    ("atomic", "OpenDrawer"),
    ("composite_seen", "PreSoakPan"),
]


def _cfg(**ft):
    return {"final_test": {**FT.FT_DEFAULTS, **ft}}


def test_jobs_cover_every_cell_and_arm_with_a_cells_arms_adjacent():
    arms = ["s2_rules", "fixed_rule", "base_hybrid"]
    cfg = _cfg(seeds=[1, 2, 3], repeats=2)
    jobs = FT.build_jobs(cfg, arms, TASKS)
    assert len(jobs) == len(TASKS) * 3 * 2 * len(arms)
    assert len({j.job_id for j in jobs}) == len(jobs)
    assert [j.order for j in jobs] == list(range(len(jobs)))
    for start in range(0, len(jobs), len(arms)):
        block = jobs[start : start + len(arms)]
        assert len({j.meta["cell"] for j in block}) == 1
        assert sorted(j.meta["arm"] for j in block) == sorted(arms)
        assert [j.meta["arm_position"] for j in block] == list(range(len(arms)))
    # seed-major: every task of seed 1 (repeat 1) before seed 2
    assert [j.seed for j in jobs[: len(TASKS) * len(arms)]] == [1] * len(TASKS) * len(
        arms
    )
    assert jobs[0].job_id.split("__")[1] == "CloseFridge_s1_r1"


def test_exact_mcnemar_values():
    assert FT.binom_two_sided(0, 0) == 1.0
    assert FT.binom_two_sided(0, 5) == pytest.approx(2 / 32)
    assert FT.binom_two_sided(1, 8) == pytest.approx(2 * (1 + 9) / 512)
    assert FT.binom_two_sided(8, 1) == FT.binom_two_sided(1, 8)
    assert FT.binom_two_sided(5, 5) == 1.0


def test_task_weighted_rates_follow_target50():
    outcomes = {
        ("atomic", "A1"): [True, True, False],  # 2/3
        ("atomic", "A2"): [True],  # 1
        ("composite_seen", "S1"): [False, False],  # 0
        ("composite_unseen", "U1"): [True, False],  # 1/2
    }
    tw = FT.task_weighted(outcomes)
    assert tw["atomic"] == pytest.approx(100 * (2 / 3 + 1) / 2)
    assert tw["composite_seen"] == 0 and tw["composite_unseen"] == 50
    assert tw["overall"] == pytest.approx(
        100 * (2 / 3 + 1 + 0 + 0.5) / 4
    )  # mean over tasks, not over splits
    assert (tw["tasks"], tw["atomic_tasks"]) == (4, 2)


def _record(arm, task, seed, success, split="atomic", **extra):
    return {
        "arm": arm,
        "task": task,
        "split": split,
        "seed": seed,
        "rep": 1,
        "job_id": f"{arm}__{task}_s{seed}_r1",
        "valid": True,
        "evidence_ok": True,
        "success": success,
        **extra,
    }


def _brute_force(diffs):
    stat = abs(statistics.fmean(diffs))
    hits = total = 0
    for signs in itertools.product((1, -1), repeat=len(diffs)):
        total += 1
        hits += (
            abs(statistics.fmean(s * d for s, d in zip(signs, diffs))) >= stat - 1e-12
        )
    return hits / total


def test_paired_comparison_on_constructed_cells():
    records = []
    # task T1: A wins both seeds; T2: B wins seed 1, tie seed 2; T3: tie; T4 composite: A wins
    for seed, (a, b) in enumerate([(True, False), (True, False)], 1):
        records += [_record("A", "T1", seed, a), _record("B", "T1", seed, b)]
    records += [_record("A", "T2", 1, False), _record("B", "T2", 1, True)]
    records += [_record("A", "T2", 2, True), _record("B", "T2", 2, True)]
    records += [_record("A", "T3", 1, False), _record("B", "T3", 1, False)]
    records += [
        _record("A", "T4", 1, True, "composite_seen"),
        _record("B", "T4", 1, False, "composite_seen"),
    ]
    # not scored: invalid in B, and an evidence mismatch in A
    records += [
        _record("A", "T5", 1, True),
        {**_record("B", "T5", 1, False), "valid": False},
    ]
    records += [
        {**_record("A", "T6", 1, True), "evidence_ok": False},
        _record("B", "T6", 1, False),
    ]
    p = FT.paired(records, "A", "B", permutations=1000, bootstrap=2000, seed=1)
    assert p["cells"] == 6
    q = p["all"]
    assert (q["a_only"], q["b_only"]) == (3, 1)
    assert q["mcnemar_p"] == pytest.approx(FT.binom_two_sided(3, 1))
    assert (q["tasks"], q["tasks_a_better"], q["tasks_b_better"]) == (4, 2, 1)
    diffs = [1.0, -0.5, 0.0, 1.0]
    assert q["task_weighted_diff_pct"] == pytest.approx(100 * statistics.fmean(diffs))
    assert q["permutation"]["p"] == pytest.approx(_brute_force(diffs))
    low, high = q["bootstrap_ci_pct"]
    assert low <= q["task_weighted_diff_pct"] <= high
    assert p["composite_seen"]["cells"] == 1 and p["atomic"]["cells"] == 5
    included = FT.paired(
        records, "A", "B", permutations=10, bootstrap=0, seed=1, include_mismatch=True
    )
    assert included["cells"] == 7


def test_arm_summary_counts_gpt6_calls_errors_and_cost():
    def ep(reasons, errors, qwen, usd_q, usd_g):
        return {
            "gpt_calls": sum(reasons.values()),
            "gpt_calls_by_reason": reasons,
            "errors_trigger": errors,
            "qwen": {"calls": qwen, "usd": usd_q},
            "gpt6": {"usd": usd_g},
        }

    records = [
        _record(
            "A",
            "T1",
            1,
            True,
            episode=ep({"plan": 1, "checkin": 2}, 0, 20, 0.1, 1.0),
            usd=1.1,
            usd_all_tries=1.1,
            error_runs={"errored_results": 2, "max_run": 2},
        ),
        _record(
            "A",
            "T2",
            1,
            False,
            episode=ep({"plan": 1, "checkin": 4, "errors": 1}, 1, 40, 0.2, 2.0),
            usd=2.2,
            usd_all_tries=3.0,
            error_runs={"errored_results": 3, "max_run": 3},
        ),
        {**_record("A", "T3", 1, False), "valid": False, "usd_all_tries": 0.5},
    ]
    records[0]["episode"]["elapsed_s"] = 100
    records[1]["episode"]["elapsed_s"] = 500
    paper = FT.arm_summary(records[:2], "A")["paper"]
    assert paper["success_pct"] == 50
    assert paper["table_ii"] == {
        "episodes": 1,
        "gpt_calls": 3,
        "gpt_cost_usd": 1,
        "elapsed_s": 100,
    }
    assert paper["table_iii"] == {
        "episodes": 2,
        "gpt_calls": 4.5,
        "gpt_cost_usd": 1.5,
        "elapsed_s": 300,
    }
    s = FT.arm_summary(records, "A")
    assert s["paper"]["success_pct"] is None
    assert (s["scored"], s["successes"], s["invalid"]) == (2, 1, 1)
    assert s["gpt6_calls_per_episode"] == pytest.approx(4.5)
    assert s["gpt6_calls_per_episode_by_reason"] == {
        "checkin": 3.0,
        "errors": 0.5,
        "plan": 1.0,
    }
    assert s["qwen_calls_per_episode"] == 30
    assert s["usd_per_episode"] == pytest.approx(1.65) and s[
        "usd_per_success"
    ] == pytest.approx(3.3)
    assert s["usd_all_launches"] == pytest.approx(4.6)
    assert s["errors_trigger"]["turns"] == 1 and s["errors_trigger"]["episodes"] == 1
    assert s["errors_trigger"]["episodes_with_errored_run_ge"] == {
        "2": 2,
        "3": 1,
        "4": 0,
    }
    assert (
        s["task_weighted_pct"]["overall"] == 50.0
    )  # T3 (invalid) is not a scored cell
    strict = FT.arm_summary(records, "A", invalid_as_failure=True)
    assert (
        strict["task_weighted_pct"]["overall"] == pytest.approx(100 / 3)
        and strict["scored"] == 2
    )
    text = FT.format_score(
        FT.score(
            records + [_record("B", "T1", 1, False)],
            ["A", "B"],
            [("A", "B")],
            permutations=100,
            bootstrap=100,
            seed=1,
        )
    )
    assert "A vs B: 1 cells scored in both" in text and "McNemar p = " in text


def test_the_example_config_section_is_valid():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")
    section = tomllib.loads(FT.EXAMPLE_CONFIG)["final_test"]
    cfg = {"final_test": FT.C._deep_merge(FT.FT_DEFAULTS, section)}
    FT.validate_final_test(cfg)
    assert section["seeds"] == FT.FT_DEFAULTS["seeds"] == [1, 2]
    assert section["repeats"] == FT.FT_DEFAULTS["repeats"] == 2
    assert set(section["arms"]) == {
        "s2_rules",
        "base_hybrid",
        "qwen_only",
        "gpt6_plan_k12",
    }
    assert set(section["products"]) <= set(FT.FT_DEFAULTS["products"])
    assert set(section["scheduler"]) <= set(FT.C.DEFAULTS["scheduler"])


def test_qwen_only_checks_model_and_counts_requests(tmp_path):
    worker = {"model": "openai-chat:qwen", "reasoning_effort": "none"}
    usage = {"worker_calls": 7, "source": "run.log"}
    C.atomic_write_json(
        tmp_path / "result.json",
        {"valid": True, "planner": {"backend": "api", **worker}},
    )
    check = FT.alone_evidence(tmp_path, worker, usage, senior=False)
    assert check["ok"] and check["counts"]["requests"] == 7
    wrong = FT.alone_evidence(
        tmp_path, {**worker, "model": "other"}, usage, senior=False
    )
    assert not wrong["ok"]
    assert not scoring.scored({"valid": True})
