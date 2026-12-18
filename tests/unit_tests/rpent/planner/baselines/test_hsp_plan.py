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

"""HSP-Plan execution, failure thresholds and evidence replay."""

from __future__ import annotations

import json

import pytest
from pydantic_ai.messages import (
    BinaryContent,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)

from robots.robocasa import baselines as lb
from rpent.planner.hsp_plan import HspParams, HspPlanModel
from scripts.ecc_robocasa import baseline_evidence as BE
from tests.unit_tests.rpent.planner.baselines.world import (
    AGENT_TOOLS,
    INVALID_PROBLEM,
    MEMORY_TEXT,
    START,
    TASK,
    VALID_PROBLEM,
    Scripted,
    World,
    drive,
    note_of,
    rows,
    tool_defs,
)


def _model(tmp_path, worker, senior, params=None):
    return HspPlanModel(
        worker.model,
        senior.model,
        templates=lb.HSP_TEMPLATES,
        domain=lb.hsp_domain(),
        params=params,
        log_path=tmp_path / "escalation.jsonl",
        task=TASK,
        observe=lb.observe,
        act_tools=lb.ACT_TOOLS,
    )


def _expected(params=None):
    want = BE.expected_for("hsp_plan", worker="qwen", senior="gpt6", task=TASK)
    if params is not None:
        want["params"] = params.config()
    return want


def _check(tmp_path, params=None):
    return BE.check(tmp_path / "escalation.jsonl", _expected(params))


def _marks(tmp_path, kind=None):
    return [
        r
        for r in rows(tmp_path / "escalation.jsonl")
        if "hsp_plan" in r and (kind is None or r["hsp_plan"] == kind)
    ]


def _calls(tmp_path, role):
    return [r for r in rows(tmp_path / "escalation.jsonl") if r.get("role") == role]


def _tools(responses):
    return [
        p.tool_name for r in responses for p in r.parts if isinstance(p, ToolCallPart)
    ]


def _returns(messages, tool):
    return [
        "".join(map(str, p.content)) if isinstance(p.content, list) else str(p.content)
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart) and p.tool_name == tool
    ]


def _has_image(messages):
    return any(
        isinstance(x, BinaryContent)
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart) and isinstance(p.content, list)
        for x in p.content
    )


def test_plan_revision_execution_report_and_replan(tmp_path):
    senior = Scripted(
        [f"text:{INVALID_PROBLEM}", f"text:{VALID_PROBLEM}", f"text:{VALID_PROBLEM}"],
        name="gpt6",
    )
    worker = Scripted(
        [
            *START,  # memory, then the initial scene: the escalation's plan rule
            # sub-goal 1: (pick cucumber counter)
            ("rldx_skill", {"prompt": "pick the cucumber"}),
            "text:[SUBGOAL DONE] the cucumber is lifted",
            # sub-goal 2: (navigate counter cabinet)
            ("navigate_to", {"xy": [1.2, -1.6]}),
            ("navigate_to", {"xy": [1.2, -1.7]}),
            "text:[SUBGOAL FAILED] the path to the cabinet is blocked",
            ("rldx_skill", {"prompt": "place the cucumber in the cabinet"}),
            ("finish", {"status": "success", "summary": "done"}),
        ],
        name="qwen",
    )
    _, responses = drive(
        _model(tmp_path, worker, senior),
        World(success_at=4),
        13,
        params=tool_defs(*AGENT_TOOLS),
    )
    assert _tools(responses) == [
        "read_text_file",
        "view_env_state",
        "rldx_skill",
        "navigate_to",
        "navigate_to",
        "rldx_skill",
        "finish",
    ]
    assert [r["reason"] for r in _calls(tmp_path, "senior")] == [
        "hsp_plan",
        "hsp_revise",
        "hsp_replan",
    ]
    verify = _marks(tmp_path, "verify")
    assert [v["ok"] for v in verify] == [False, True, True]
    assert "unknown predicate 'on'" in verify[0]["feedback"]
    assert verify[1]["plan"] == [
        "(pick cucumber counter)",
        "(navigate counter cabinet)",
        "(place cucumber cabinet)",
    ]
    first, revise, replan = senior.seen
    text = note_of  # the planner prompt is added to the newest request
    assert "unknown predicate 'on'" in text(revise) and "(on cucumber table)" in text(
        revise
    )
    assert "(define (domain robocasa-kitchen)" in text(first)
    assert "Pick the cucumber from the counter" in text(first)
    # The shared conversation: the executor's memory read and the scene's images are in it,
    # and the planner may call only the corpus file tools.
    assert any(MEMORY_TEXT in r for r in _returns(first, "read_text_file"))
    assert _has_image(first) and "3 more round(s) of reads" in text(first)
    assert senior.tools == [["read_text_file", "list_dir"]] * 3
    assert "Failure: reported (" in text(
        replan
    ) and "path to the cabinet is blocked" in text(replan)
    assert "Full scene-graph memory" in text(
        replan
    ) and "grasp_after(rldx_skill) = obj" in text(replan)
    assert "progress(obj_inside_cab) = false" in text(first)
    assert "base_at(agent) = [0.85, -0.93]" in text(first)
    # Bounded context: sub-goal 2's first executor request sees the task message and
    # sub-goal 1's last action and result only.
    sub2 = worker.seen[4]
    seen_tools = [
        p.tool_name
        for m in sub2
        if isinstance(m, ModelResponse)
        for p in m.parts
        if isinstance(p, ToolCallPart)
    ]
    assert seen_tools == ["rldx_skill"], seen_tools
    assert "Current verified sub-goal 2 of 3: (navigate counter cabinet)" in note_of(
        sub2
    )
    assert "Local scene graph" in note_of(sub2) and "eef_at(agent)" in note_of(sub2)
    assert "state.success is true" in note_of(worker.seen[-1])
    ends = [(m["index"], m["why"], m["steps"]) for m in _marks(tmp_path, "subgoal_end")]
    assert ends == [(1, "achieved", 1), (2, "reported", 2)]
    check = _check(tmp_path)
    assert check["ok"], check["problems"]
    base = check["counts"]["baseline"]
    assert (
        base["plans"],
        base["replans"],
        base["verify_failures"],
        base["subgoals_achieved"],
    ) == (2, 1, 1, 1)
    assert check["counts"]["senior_by_reason"] == {
        "hsp_plan": 1,
        "hsp_revise": 1,
        "hsp_replan": 1,
    }
    assert check["counts"]["worker_calls"] == len(_calls(tmp_path, "worker")) == 9


@pytest.mark.parametrize(
    ("world", "items", "why"),
    [
        (World(), ["move_to"] * 10, "step_limit"),
        (World(still_from=1), ["move_to"] * 10, "stagnation"),
        (World(error_at=(2,)), ["move_to"] * 10, "invalid_action"),
        (
            World(),
            ["move_to", "text:I think the cucumber is fine now."] + ["move_to"] * 10,
            "invalid_action",
        ),
        (
            World(),
            ["move_to", ("finish", {"status": "stuck", "summary": "no way"})]
            + ["move_to"] * 10,
            "giveup",
        ),
    ],
)
def test_failure_rules_fire_at_their_thresholds(tmp_path, world, items, why):
    params = HspParams(subgoal_steps=4, stagnation_steps=2)
    senior = Scripted([], name="gpt6", default=f"text:{VALID_PROBLEM}")
    worker = Scripted([*START, *items], name="qwen", default="move_to")
    _, responses = drive(_model(tmp_path, worker, senior, params), world, 10)
    assert all(
        any(isinstance(p, ToolCallPart) for p in r.parts) for r in responses
    )  # the run never stops early
    first_end = _marks(tmp_path, "subgoal_end")[0]
    assert first_end["why"] == why, first_end
    if why == "step_limit":
        assert first_end["steps"] == 4
    if why == "stagnation":
        assert first_end["unchanged"] == 2
    assert _marks(tmp_path, "replan_start")[0]["why"] == why
    check = _check(tmp_path, params)
    assert check["ok"], check["problems"]


def test_tampered_logs_are_mismatches(tmp_path):
    senior = Scripted(
        [f"text:{INVALID_PROBLEM}"], name="gpt6", default=f"text:{VALID_PROBLEM}"
    )
    worker = Scripted(
        [
            *START,
            "rldx_skill",
            "text:[SUBGOAL DONE] ok",
            "move_to",
            "move_to",
        ],
        name="qwen",
        default="move_to",
    )
    drive(_model(tmp_path, worker, senior), World(), 8)
    genuine = rows(tmp_path / "escalation.jsonl")
    assert BE.check(tmp_path / "escalation.jsonl", _expected())["ok"]

    def problems(edited):
        path = tmp_path / "edited.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in edited))
        result = BE.check(path, _expected())
        assert not result["ok"]
        return " ".join(result["problems"])

    assert "verify expected" in problems(
        [r for r in genuine if r.get("hsp_plan") != "verify"]
    )
    assert "replayed" in problems(
        [dict(r, steps=9) if r.get("hsp_plan") == "subgoal_end" else r for r in genuine]
    )
    checkin = {
        "request": 9,
        "role": "senior",
        "reason": "checkin",
        "model": "gpt6",
        "latency_s": 1.0,
    }
    assert "reason 'checkin'" in problems(genuine + [checkin])
    bumped = [
        dict(
            r,
            config={
                **r["config"],
                "params": {**r["config"]["params"], "max_replans": 9},
            },
        )
        if "config" in r
        else r
        for r in genuine
    ]
    assert "config row params" in problems(bumped)


def test_a_plan_cut_by_the_planner_timeout_replays(tmp_path):
    import asyncio

    def cancelled(messages):
        raise asyncio.CancelledError

    senior = Scripted([f"text:{VALID_PROBLEM}", cancelled], name="gpt6")
    worker = Scripted([*START, "text:[SUBGOAL FAILED] no cucumber"], name="qwen")
    with pytest.raises(asyncio.CancelledError):
        drive(_model(tmp_path, worker, senior), World(), 6)
    last = rows(tmp_path / "escalation.jsonl")[-1]
    assert (
        last["role"] == "senior"
        and last["reason"] == "hsp_replan"
        and last["cancelled"] is True
    )
    check = _check(tmp_path)
    assert check["ok"], check["problems"]
    cut = [r for r in rows(tmp_path / "escalation.jsonl") if not r.get("cancelled")]
    path = tmp_path / "cut.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in cut))
    assert not BE.check(path, _expected())["ok"]
    assert BE.check(path, _expected(), timed_out=True)["ok"]
