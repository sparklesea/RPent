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

"""BRACE triggers, progress and evidence replay."""

from __future__ import annotations

import json
import time

import pytest
from pydantic_ai.messages import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)

from robots.robocasa import baselines as lb
from rpent.planner.brace import (
    BraceModel,
    BraceParams,
)
from scripts.ecc_robocasa import baseline_evidence as BE
from tests.unit_tests.rpent.planner.baselines.world import (
    AGENT_TOOLS,
    PLAN_JSON,
    START,
    TASK,
    Scripted,
    World,
    drive,
    note_of,
    rows,
    tool_defs,
)


def _model(tmp_path, worker, senior, params=None):
    return BraceModel(
        worker.model,
        senior.model,
        templates=lb.BRACE_TEMPLATES,
        scorer=lb.progress_scorer(TASK),
        params=params,
        log_path=tmp_path / "escalation.jsonl",
        task=TASK,
        observe=lb.observe,
        act_tools=lb.ACT_TOOLS,
    )


def _expected(params=None):
    want = BE.expected_for("brace", worker="qwen", senior="gpt6", task=TASK)
    if params is not None:
        want["params"] = params.config()
    return want


def _marks(tmp_path, kind):
    return [r for r in rows(tmp_path / "escalation.jsonl") if r.get("brace") == kind]


def _slow_senior(seconds):
    def reply(messages):
        time.sleep(seconds)
        return ModelResponse(parts=[TextPart(PLAN_JSON)])

    return reply


def test_periodic_triggers_churn_failure_and_giveup(tmp_path):
    """SLO 250 ms against a 0.3 s planner: every planner call violates it, so the next
    periodic trigger is deferred (churn), the one after replans again."""
    senior = Scripted([], name="gpt6", default=_slow_senior(0.3))
    worker = Scripted(
        [*START]
        + ["move_to"] * 24
        + [
            ("finish", {"status": "stuck", "summary": "no"}),
            "move_to",
            ("finish", {"status": "stuck", "summary": "no"}),
        ],
        name="qwen",
        default="move_to",
    )
    _, responses = drive(
        _model(tmp_path, worker, senior), World(), 41, params=tool_defs(*AGENT_TOOLS)
    )
    decisions = _marks(tmp_path, "decision")
    shown = [
        (d["t"], d["trigger_type"], d["decision"]["mode"], d["decision"]["reason"])
        for d in decisions
    ]
    assert shown[:3] == [
        (0, "periodic", "partial_replan", "default"),
        (10, "periodic", "defer_replan", "churn"),
        (20, "periodic", "partial_replan", "default"),
    ]
    assert shown[3][1:] == (
        "failure",
        "defer_replan",
        "churn",
    )  # the give-up, right after a slow call
    senior_rows = [
        r for r in rows(tmp_path / "escalation.jsonl") if r.get("role") == "senior"
    ]
    assert [r["reason"] for r in senior_rows] == ["brace_partial", "brace_partial"]
    assert all(r["latency_s"] >= 0.3 for r in senior_rows)
    # The planner's update is in the worker's request right after it, and in the shared history.
    assert "[BRACE plan update 1 (mode partial_replan, trigger periodic)]" in note_of(
        worker.seen[2]
    )
    assert any(
        "[BRACE plan update" in p.content
        for p in responses[2].parts
        if isinstance(p, TextPart)
    )
    # The planner prompt is added to the shared conversation, which holds the scene's images;
    # the planner may call only the corpus file tools.
    first_prompt = note_of(senior.seen[0])
    assert "[A] TASK" in first_prompt and "Pick the cucumber" in first_prompt
    assert '"obj_inside_cab":false' in first_prompt and first_prompt.startswith(
        "[harness]"
    )
    assert "robot0_base_pos=[0.85,-0.93,0.7]" in first_prompt
    assert any(
        isinstance(x, BinaryContent)
        for m in senior.seen[0]
        if isinstance(m, ModelRequest)
        for part in m.parts
        if isinstance(part, UserPromptPart) and isinstance(part.content, list)
        for x in part.content
    )
    assert senior.tools[0] == ["read_text_file", "list_dir"]
    assert _marks(tmp_path, "giveup_passed")
    assert [
        p.tool_name for p in responses[-1].parts if isinstance(p, ToolCallPart)
    ] == ["finish"]
    check = BE.check(tmp_path / "escalation.jsonl", _expected())
    assert check["ok"], check["problems"]
    counts = check["counts"]["baseline"]
    assert counts["planner_calls"] == 2 and counts["slo_violations"] == 2
    assert counts["by_mode"] == {"partial_replan": 2, "defer_replan": 2}


def test_failure_trigger_after_repeated_action_errors(tmp_path):
    senior = Scripted([], name="gpt6", default=f"text:{PLAN_JSON}")
    worker = Scripted([*START], name="qwen", default="move_to")
    drive(_model(tmp_path, worker, senior), World(error_at=(3, 4)), 10)
    decisions = _marks(tmp_path, "decision")
    assert [(d["t"], d["trigger_type"]) for d in decisions] == [
        (0, "periodic"),
        (4, "failure"),
    ]
    assert decisions[1]["decision"]["mode"] == "partial_replan"
    check = BE.check(tmp_path / "escalation.jsonl", _expected())
    assert check["ok"], check["problems"]


def test_tampered_decisions_are_mismatches(tmp_path):
    senior = Scripted([], name="gpt6", default=_slow_senior(0.3))
    worker = Scripted([*START], name="qwen", default="move_to")
    drive(_model(tmp_path, worker, senior), World(), 24)
    genuine = rows(tmp_path / "escalation.jsonl")

    def problems(edited):
        path = tmp_path / "edited.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in edited))
        result = BE.check(path, _expected())
        assert not result["ok"]
        return " ".join(result["problems"])

    def edit_decision(index, change):
        out, seen = [], 0
        for r in genuine:
            if r.get("brace") == "decision":
                if seen == index:
                    r = change(json.loads(json.dumps(r)))
                seen += 1
            out.append(r)
        return out

    def flip(r):
        r["decision"]["mode"] = "partial_replan"
        r["decision"]["reason"] = "default"
        r["planner_called"] = True
        return r

    assert "differs from the controller" in problems(edit_decision(1, flip))

    def fake_latency(r):
        r["telemetry"]["lat_total_ms"] = 10.0
        r["telemetry"]["churn"] = False
        return r

    assert "lat_total_ms" in problems(edit_decision(1, fake_latency))
    no_periodic = [
        r for r in genuine if not (r.get("brace") == "decision" and r.get("t") == 10)
    ]
    assert "no periodic trigger at t=[10]" in problems(no_periodic)
    extra_call = genuine + [
        {
            "request": 30,
            "role": "senior",
            "reason": "brace_full",
            "model": "gpt6",
            "latency_s": 1.0,
        }
    ]
    assert "without a planner decision" in problems(extra_call)


def test_a_planner_call_cut_by_the_planner_timeout_replays(tmp_path):
    """The planner timeout cancels the run during a GPT-6 call: the wrapper logs it, the replay ends there."""
    import asyncio

    def cancelled(messages):
        raise asyncio.CancelledError

    senior = Scripted(
        [f"text:{PLAN_JSON}", cancelled], name="gpt6", default=f"text:{PLAN_JSON}"
    )
    worker = Scripted([*START], name="qwen", default="move_to")
    with pytest.raises(asyncio.CancelledError):
        drive(_model(tmp_path, worker, senior, BraceParams(slo_ms=10**6)), World(), 30)
    last = rows(tmp_path / "escalation.jsonl")[-1]
    assert (
        last["role"] == "senior" and last["cancelled"] is True and "error" not in last
    )
    want = _expected(BraceParams(slo_ms=10**6))
    check = BE.check(tmp_path / "escalation.jsonl", want)
    assert check["ok"], check["problems"]
    assert check["counts"]["baseline"]["cancelled"] is True
    # Without the cancelled row the log just stops after the decision: a mismatch,
    # unless the runner saw the planner time out.
    cut = [r for r in rows(tmp_path / "escalation.jsonl") if not r.get("cancelled")]
    path = tmp_path / "cut.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in cut))
    assert not BE.check(path, want)["ok"]
    assert BE.check(path, want, timed_out=True)["ok"]


def test_task_progress_feeds_the_controller(tmp_path):
    """RoboCasa reports task progress: a raised required predicate is progress, so the
    controller's no-progress count restarts (BRACE's deadlock hazard reads it)."""
    senior = Scripted([], name="gpt6", default=f"text:{PLAN_JSON}")
    worker = Scripted([*START], name="qwen", default="move_to")
    drive(
        _model(tmp_path, worker, senior, BraceParams(slo_ms=10**6)),
        World(progress_at={12: {"obj_inside_cab": True}}),
        26,
    )
    decisions = _marks(tmp_path, "decision")
    progress = [d["telemetry"]["progress"] for d in decisions]
    assert progress[:3] == [0.0, 0.0, 1.0], progress
    assert [d["state_after"]["no_progress_steps"] for d in decisions[:3]] == [1, 2, 0]
    check = BE.check(
        tmp_path / "escalation.jsonl", _expected(BraceParams(slo_ms=10**6))
    )
    assert check["ok"], check["problems"]
