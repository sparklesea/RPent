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

"""Shared tool results, model messages and response streaming for API planners."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import AsyncIterator, Mapping
from datetime import datetime
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponseStreamEvent,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters, StreamedResponse


def parse_result(part: ToolReturnPart) -> dict:
    """A tool return's JSON object (the first dict, or JSON-object string, in its content)."""
    content = part.content if isinstance(part.content, list) else [part.content]
    for item in content:
        if isinstance(item, dict):
            return item
        if isinstance(item, str):
            try:
                value = json.loads(item)
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    return {}


def is_act(tool: str, result: Mapping[str, Any]) -> bool:
    """Whether a result is a state-changing call's: its ``log.command.action`` is ``tool``."""
    log = result.get("log")
    command = log.get("command") if isinstance(log, dict) else None
    return isinstance(command, dict) and command.get("action") == tool


def result_error(result: Mapping[str, Any]) -> str | None:
    """Return error text from either a top-level or Toolkit-wrapped step result.

    Real Toolkit stateful tools capture ``{"step": ..., "log": {"command": ..., "result": <raw>}}``,
    so an action error returned without raising lives under ``result["log"]["result"]["error"]``.
    """
    err = result.get("error")
    if err:
        return str(err)
    log = result.get("log")
    if isinstance(log, Mapping):
        if log.get("error"):
            return str(log["error"])
        inner = log.get("result")
        if isinstance(inner, Mapping) and inner.get("error"):
            return str(inner["error"])
    return None


def object_roots(params: ModelRequestParameters) -> ModelRequestParameters:
    """Restore object-typed tool roots for strict OpenAI-compatible endpoints.

    The API planner relaxes numeric leaves for providers that quote numbers,
    and that relaxation also widens the root to ``["object", "string"]``.
    OpenAI Responses rejects any function whose parameters root is not an
    object, so the senior receives the same tools with an object root.
    """

    def fix(tool):
        schema = tool.parameters_json_schema
        if schema.get("type") == "object":
            return tool
        return dataclasses.replace(
            tool, parameters_json_schema={**schema, "type": "object"}
        )

    return dataclasses.replace(
        params,
        function_tools=[fix(t) for t in params.function_tools],
        output_tools=[fix(t) for t in params.output_tools],
    )


def with_note(messages: list[ModelMessage], note: str) -> list[ModelMessage]:
    """Return a copy of ``messages`` with ``note`` added to the newest request."""
    out = list(messages)
    for index in range(len(out) - 1, -1, -1):
        if isinstance(out[index], ModelRequest):
            out[index] = dataclasses.replace(
                out[index], parts=[*out[index].parts, UserPromptPart(note)]
            )
            return out
    return [*out, ModelRequest(parts=[UserPromptPart(note)])]


@dataclasses.dataclass
class ReplayStream(StreamedResponse):
    """Present an already completed response through the streaming interface."""

    _response: ModelResponse = dataclasses.field(kw_only=True)

    def __post_init__(self) -> None:
        self._usage = self._response.usage
        self.provider_response_id = self._response.provider_response_id
        self.provider_details = self._response.provider_details
        self.finish_reason = self._response.finish_reason

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        for index, part in enumerate(self._response.parts):
            yield self._parts_manager.handle_part(vendor_part_id=index, part=part)

    async def close_stream(self) -> None:
        pass

    @property
    def model_name(self) -> str:
        return self._response.model_name or ""

    @property
    def provider_name(self) -> str | None:
        return self._response.provider_name

    @property
    def provider_url(self) -> str | None:
        return self._response.provider_url

    @property
    def timestamp(self) -> datetime:
        return self._response.timestamp
