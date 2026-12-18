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

"""Baseline launch variables and usage accounting."""

from __future__ import annotations

import hashlib
import json

import pytest

from scripts.ecc_robocasa import baseline_evidence as BE
from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import final_test as FT
from tests.unit_tests.ecc_robocasa.launch_support import (  # noqa: F401
    _knobs,
    launch,
)

pytest.importorskip("pydantic_ai")

BASELINE_ARMS = {
    "hsp_plan": {"planner": "hsp_plan", "memory": "s1"},
    "brace": {"planner": "brace", "memory": "s1", "slo_ms": 33542},
    "cope": {"planner": "cope", "memory": "s1", "gate_retry": "wrapper"},
}
#: What a baseline launch may add to the hybrid launch of the same cell.
BASELINE_ENV = {
    "RPENT_BASELINE",
    "RPENT_BASELINE_TASK",
    "RPENT_BRACE_SLO_MS",
    "RPENT_COPE_GATE_RETRY",
    "RPENT_ROUTER_SPEC",
}


def test_knobs_carry_each_methods_frozen_config(tmp_path):
    hsp = FT.baseline_knobs(BASELINE_ARMS["hsp_plan"])
    assert hsp == {"name": "hsp_plan", **BE.method_config("hsp_plan")}
    brace = FT.baseline_knobs(BASELINE_ARMS["brace"])
    assert (
        brace["params"]["slo_ms"] == 33542
        and brace["params"]["hparams"]["slo_ms"] == 33542
    )
    cope = FT.baseline_knobs(BASELINE_ARMS["cope"])
    assert cope["spec"]["mode"] == "qg4" and cope["spec"]["gate_retry"] == "wrapper"
    assert cope["gate_template_sha256"] == (
        "d0a5e4555a1caa4169c496f860646cad20c6888ba62ca86bc4ea30c213d125f5"
    )
    spec = tmp_path / "router.json"
    arm = {
        "planner": "routellm",
        "memory": "s1",
        "router_spec": str(spec),
        "router_spec_sha256": "",
    }
    base = FT.baseline_knobs(arm)
    assert base["decision"] is None and FT.routellm_problems({"baseline": base})
    spec.write_text(json.dumps({"decision": "placeholder"}))
    digest = hashlib.sha256(spec.read_bytes()).hexdigest()
    base = FT.baseline_knobs({**arm, "router_spec_sha256": digest})
    assert base["decision"] == "placeholder"
    assert "placeholder" in " ".join(FT.routellm_problems({"baseline": base}))
    spec.write_text(json.dumps({"decision": "placeholder", "changed": True}))
    assert "has sha256" in " ".join(FT.routellm_problems({"baseline": base}))


def _baseline_knobs(arm: dict) -> dict:
    knobs = _knobs(
        "hybrid", baseline=FT.baseline_knobs(arm), plan=None, checkin=None, errors=None
    )
    return {**knobs, "planner": arm["planner"], "escalation": True}


@pytest.mark.parametrize("name", ["hsp_plan", "brace", "cope"])
def test_baseline_switches_replace_hybrid_controls(launch, name):  # noqa: F811
    proc, on = launch(_baseline_knobs(BASELINE_ARMS[name]))
    assert proc.returncode == 0, proc.stderr
    assert f"baseline={name}" in proc.stdout
    env = on["env"]
    assert (env["RPENT_BASELINE"], env["RPENT_BASELINE_TASK"]) == (name, "CloseFridge")
    assert (
        env["RPENT_ESCALATION"] == "1"
        and env["RPENT_ESCALATION_SENIOR_MAX_IMAGES"] == "40"
    )
    want = {
        "brace": {"RPENT_BRACE_SLO_MS": "33542"},
        "cope": {"RPENT_COPE_GATE_RETRY": "wrapper"},
    }
    assert {
        k: env[k]
        for k in BASELINE_ENV - {"RPENT_BASELINE", "RPENT_BASELINE_TASK"}
        if k in env
    } == (want.get(name, {}))
    proc, off = launch(_knobs("hybrid"))
    assert proc.returncode == 0, proc.stderr
    differing = {
        k
        for k in set(on["env"]) | set(off["env"])
        if on["env"].get(k) != off["env"].get(k)
    }
    # Only the hybrid uses RACE's stall and veto settings.
    assert off["env"]["RPENT_ESCALATION_STALL"] == "off"
    assert off["env"]["RPENT_ESCALATION_MAX_VETOES"] == "0"
    assert (
        "RPENT_ESCALATION_STALL" not in env and "RPENT_ESCALATION_MAX_VETOES" not in env
    )
    assert differing == {
        "RPENT_ESCALATION_STALL",
        "RPENT_ESCALATION_MAX_VETOES",
        "RPENT_BASELINE",
        "RPENT_BASELINE_TASK",
        *want.get(name, {}),
    }, differing
    assert on["argv"] == off["argv"]


def test_inherited_baseline_variables_never_reach_another_cell(launch):  # noqa: F811
    for knobs in (_knobs("hybrid"), _knobs("qwen"), _knobs("gpt6")):
        proc, dump = launch(knobs, overrides=dict.fromkeys(BASELINE_ENV, "cope"))
        assert proc.returncode == 0, proc.stderr
        assert not [k for k in BASELINE_ENV if k in dump["env"]]
    proc, dump = launch(
        _baseline_knobs(BASELINE_ARMS["hsp_plan"]),
        overrides={"RPENT_COPE_GATE_RETRY": "none", "RPENT_BRACE_SLO_MS": "1"},
    )
    assert proc.returncode == 0, proc.stderr
    assert (
        "RPENT_COPE_GATE_RETRY" not in dump["env"]
        and "RPENT_BRACE_SLO_MS" not in dump["env"]
    )


def test_usage_reads_gate_and_router_rows_as_the_workers(tmp_path):
    log = tmp_path / "escalation.jsonl"
    rows = [
        {"config": {}},
        {"request": 1, "role": "worker", "input_tokens": 10, "output_tokens": 1},
        {"request": 1, "role": "gate", "input_tokens": 20, "output_tokens": 2},
        {"request": 2, "role": "router", "input_tokens": 30, "output_tokens": 3},
        {
            "request": 2,
            "role": "senior",
            "input_tokens": 40,
            "cached_input_tokens": 4,
            "output_tokens": 5,
        },
        {"request": 3, "role": "gate", "error": "x", "input_tokens": 9},
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert C.usage_from_escalation(log) == {
        "worker_in": 60,
        "worker_out": 6,
        "worker_calls": 3,
        "senior_in": 40,
        "senior_cached": 4,
        "senior_out": 5,
        "senior_calls": 1,
    }


def test_fast_mode_uses_search_outcome_and_only_selected_credentials(launch, tmp_path):  # noqa: F811
    arm = {"planner": "hybrid", "rule": "s2", "memory": "s1", "fast_mode": True}
    cfg = launch.cfg
    cfg["final_test"] = {"arms": {"fast": arm}}
    job = C.Job("fast", "CloseFridge", "atomic", 1, 0, {"arm": "fast"})
    rule = {
        "plan": True,
        "checkin": 6,
        "errors": 2,
        "rung": 6,
        "sha256": "abc",
        "solved_in_search": True,
        "rule_source": "first_success",
    }
    inputs = {
        "memory": {"s1": {"snapshot": str(launch.corpus)}},
        "rules": {job.task: rule},
    }

    def resolve():
        return FT.resolve_knobs(cfg, inputs, job, {"atomic": 1800})

    proc, dump = launch(resolve())
    assert proc.returncode == 0 and "openai-chat:qwen3.6-35b-a3b" in dump["argv"]
    rule.update(solved_in_search=False, rule_source="fallback_all_failed")
    credentials = tmp_path / "credentials.env"
    credentials.write_text(
        "SENIOR_BASE_URL=https://senior.invalid\nSENIOR_API_KEY=test\n"
    )
    proc, dump = launch(resolve())
    assert proc.returncode == 0 and "openai:gpt-6-astra" in dump["argv"]
    assert dump["env"]["RPENT_ESCALATION"] == "0"
    rule["rule_source"] = "fallback_infra_blocked"
    with pytest.raises(ValueError, match="completed search"):
        resolve()
    credentials.write_text("WORKER_API_KEY=test\n")
    proc, _ = launch(_knobs("qwen"))
    assert proc.returncode == 0, proc.stderr
