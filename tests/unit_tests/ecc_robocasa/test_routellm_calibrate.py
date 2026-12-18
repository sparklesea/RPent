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

"""Calibration uses the live router inputs and excludes held-out seeds."""

from __future__ import annotations

import json

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    ToolReturnPart,
    UserPromptPart,
)

from rpent.planner import routellm
from rpent.planner.api_loop import _serialize_response
from scripts.ecc_robocasa import routellm_calibrate as CAL
from tests.unit_tests.rpent.planner.baselines.world import (
    AGENT_TOOLS,
    START,
    TASK,
    Scripted,
    World,
    drive,
    note_of,
    tool_defs,
)


def transcript(messages):
    """The conversation as ``api_loop`` records it (user text, assistant turns, tool results)."""
    out = []
    for message in messages:
        if isinstance(message, ModelResponse):
            out.append(_serialize_response(message))
        elif isinstance(message, ModelRequest):
            for part in message.parts:
                if isinstance(part, ToolReturnPart):
                    out.append(
                        {
                            "role": "tool",
                            "name": part.tool_name,
                            "tool_call_id": part.tool_call_id,
                            "content": routellm.result_text(part.content),
                        }
                    )
                elif isinstance(part, UserPromptPart) and isinstance(part.content, str):
                    out.append({"role": "user", "content": part.content})
    return out


def test_rebuilt_inputs_are_the_live_routers(tmp_path, monkeypatch):
    spec = tmp_path / "router.json"
    spec.write_text(
        json.dumps(
            {
                "decision": "llm_router_v1",
                "tau": 5,
                "prompt_sha256": routellm.router_template_sha256(),
            }
        )
    )
    monkeypatch.setenv(routellm.SPEC_ENV, str(spec))
    worker = Scripted(
        [
            START,
            "text:1",
            ("navigate_to", {"target": "counter"}),
            "text:2",
            [("move_to", {"xyz": [0.6, -0.9, 0.95]}), "view_env_state"],
            "text:1",
            ("rldx_skill", {"prompt": "pick the cucumber"}),
        ],
        name="qwen3.8-27b",
    )
    model = routellm.router_model(
        worker.model,
        Scripted([], name="gpt-6-astra").model,
        worker_settings={},
        senior_settings={},
        log_path=tmp_path / "escalation.jsonl",
        task=TASK,
    )
    messages, _ = drive(model, World(), 4, params=tool_defs(*AGENT_TOOLS))
    live = [
        note_of(seen)
        for seen in worker.seen
        if note_of(seen).startswith(routellm.ROUTER_PROMPT)
    ]
    assert len(live) == 3
    rebuilt = CAL.episode_contexts(transcript(messages), TASK)
    assert [c["message"] for c in rebuilt] == live
    assert [c["request"] for c in rebuilt] == [2, 3, 4]
    assert rebuilt[2]["view"]["action"].startswith('move_to({"xyz":[0.6,-0.9,0.95]})')
    assert rebuilt[0]["view"]["task_from"] == "task_language"


def _episode(root, task, rung, seed, *, assistant_turns, requests):
    try_dir = root / "tasks" / task / rung / "try1"
    try_dir.mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"stage": "s2", "seed": seed}))
    (try_dir.parent / "episode.json").write_text(
        json.dumps({"task": task, "seed": seed, "final_try": 1, "final_class": "valid"})
    )
    messages = [{"role": "user", "content": "start"}]
    for k in range(assistant_turns):
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"c{k}",
                        "name": "move_to",
                        "input": {"k": k},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "name": "move_to",
                "tool_call_id": f"c{k}",
                "content": json.dumps({"step": k + 1, "task_language": f"do {task}"}),
            }
        )
    doc = {
        "task_name": task,
        "split": "target",
        "seed": seed,
        "model": "openai-chat:qwen3.6-27b",
        "messages": messages,
    }
    (try_dir / f"transcript_{task}_target_s{seed}.json").write_text(json.dumps(doc))
    log = [{"config": {}}] + [
        {"request": r, "role": "worker"} for r in range(1, requests + 1)
    ]
    (try_dir / "escalation.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in log)
    )
    return try_dir


def test_contexts_sample_non_test_seeds_and_count_requests(tmp_path):
    run = tmp_path / "s2full_high"
    first = _episode(run, "OpenDrawer", "r1", 11, assistant_turns=4, requests=4)
    import shutil

    shutil.copytree(first, first.parent / "try2")
    record = first.parent / "episode.json"
    record.write_text(json.dumps(dict(json.loads(record.read_text()), final_try=2)))
    _episode(run, "OpenDrawer", "r2", 11, assistant_turns=0, requests=30)  # timed out
    _episode(run, "CloseFridge", "r1", 11, assistant_turns=3, requests=5)
    out = tmp_path / "contexts.jsonl"
    assert (
        CAL.main(
            [
                "contexts",
                "--run",
                str(run),
                "--seed",
                "11",
                "--n",
                "4",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    sampled = [json.loads(line) for line in out.read_text().splitlines()]
    meta = json.loads((tmp_path / "contexts.jsonl.meta.json").read_text())
    assert all(
        "/try2/" in s["episode"]
        for s in sampled
        if s["task"] == "OpenDrawer" and "/r1/" in s["episode"]
    )
    cached = dict(
        sampled[0], prompt_sha256=routellm.router_template_sha256(), model="worker"
    )
    assert CAL.checked_scores(sampled, [cached], "worker")
    for change in ({"model": "old"}, {"turn": 99}, {"message_sha256": "stale"}):
        with pytest.raises(ValueError, match="stale"):
            CAL.checked_scores(sampled, [dict(cached, **change)], "worker")
    assert len(sampled) == 4 and {s["request"] for s in sampled} <= {2, 3, 4}
    assert {s["episode"].split("/")[1] for s in sampled} == {
        "OpenDrawer",
        "CloseFridge",
    }
    assert (meta["episodes"], meta["episodes_with_turns"], meta["routable_turns"]) == (
        3,
        2,
        5,
    )
    assert meta["requests_per_episode"]["all_episodes"]["mean"] == pytest.approx(13.0)
    assert meta["turns_per_episode_in_sample"] == {"2": 2}
    assert "do OpenDrawer" in next(
        s["message"] for s in sampled if "OpenDrawer" in s["episode"]
    )
    with pytest.raises(SystemExit, match="exists"):
        CAL.main(["contexts", "--run", str(run), "--seed", "11", "--out", str(out)])
    with pytest.raises(SystemExit, match="test seed"):
        CAL.main(
            [
                "contexts",
                "--run",
                str(run),
                "--seed",
                "2",
                "--out",
                str(tmp_path / "x.jsonl"),
            ]
        )
    with pytest.raises(SystemExit, match="the design's cap"):
        CAL.main(
            [
                "contexts",
                "--run",
                str(run),
                "--seed",
                "11",
                "--n",
                "401",
                "--out",
                str(tmp_path / "y.jsonl"),
            ]
        )
    liar = _episode(run, "CloseFridge", "r2", 11, assistant_turns=2, requests=2)
    doc = json.loads((liar / "transcript_CloseFridge_target_s11.json").read_text())
    doc["seed"] = 1
    (liar / "transcript_CloseFridge_target_s11.json").write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="seed 1"):
        CAL.main(
            [
                "contexts",
                "--run",
                str(run),
                "--seed",
                "11",
                "--out",
                str(tmp_path / "z.jsonl"),
            ]
        )
