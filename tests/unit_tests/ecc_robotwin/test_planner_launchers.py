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

"""RoboTwin planner launchers must accept the API planner's robot context."""

import asyncio
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import FunctionModel

from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner import base, escalation
from scripts.ecc_robotwin import rpent_brace, rpent_plan_timed


@pytest.mark.parametrize(
    "launcher, factory, flag, model_type",
    [
        (
            rpent_brace,
            rpent_brace.brace_from_env,
            "RPENT_BRACE",
            rpent_brace.BRACEEventModel,
        ),
        (
            rpent_plan_timed,
            rpent_plan_timed.plan_timed_from_env,
            "RPENT_PLAN_TIMED",
            rpent_plan_timed.PlanTimedModel,
        ),
    ],
)
def test_build_robotwin_planner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, launcher, factory, flag, model_type
) -> None:
    monkeypatch.setenv(flag, "1")
    monkeypatch.setenv("RPENT_ESCALATION", "1")
    monkeypatch.setenv("RPENT_ESCALATION_MODEL", "offline")
    monkeypatch.setenv("RPENT_ESCALATION_KEY_ENV", "TEST_SENIOR_KEY")
    monkeypatch.setenv("TEST_SENIOR_KEY", "fake")
    monkeypatch.delenv("RPENT_BASELINE", raising=False)
    monkeypatch.setenv("RPENT_COERCE_TOOL_ARGS", "0")
    monkeypatch.setattr(
        base, "build_api_model", lambda *a, **kw: FunctionModel(lambda m, i: None)
    )
    original = Mock(wraps=escalation.escalation_from_env)
    monkeypatch.setattr(launcher, "_original_escalation_from_env", original)
    monkeypatch.setattr(escalation, "escalation_from_env", factory)

    planner = base.build_planner(
        "api",
        output_dir=tmp_path,
        recipe_tag="test",
        robot_name="robotwin",
        model="offline",
        dashboard_events=NullDashboardEventSink(),
    )

    assert original.call_args.kwargs["robot_name"] == "robotwin"
    assert isinstance(planner._model, model_type)

    history = [
        ModelRequest(
            parts=[
                ToolReturnPart("read_text_file", "{}"),
                ToolReturnPart("view_env_state", "{}"),
            ]
        )
    ]
    requests = []

    def respond(messages, info):
        requests.append(messages[-1].parts[-1].content)
        return ModelResponse(parts=[ToolCallPart("move_to", {})])

    planner._model.senior = FunctionModel(respond)

    def ask():
        return asyncio.run(
            planner._model.request(history, None, ModelRequestParameters())
        )

    assert ask().parts[0].tool_name == "move_to"
    if launcher is rpent_brace:
        planner._model.since_senior = planner._model.checkin
    else:
        planner._model._next_time_replan = 0
    assert ask().parts[0].tool_name == "move_to"
    assert len(requests) == 2 and requests[0] != requests[1]
