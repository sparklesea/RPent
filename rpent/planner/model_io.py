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
import re
import time
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponseStreamEvent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

from rpent.planner.tool_results import result_object


def read_memory(path: str | None) -> str:
    if not path or not Path(path).is_file():
        return ""
    return Path(path).read_text(encoding="utf-8")


def finish_args(response: ModelResponse) -> dict | None:
    for part in response.parts:
        if isinstance(part, ToolCallPart) and part.tool_name == "finish":
            try:
                return part.args_as_dict()
            except ValueError:
                return {}
    return None


def reply_text(response: ModelResponse) -> str:
    return "\n".join(p.content for p in response.parts if isinstance(p, TextPart))


def decision_object(text: str) -> dict | None:
    """Decode a router or selector response, optionally fenced as JSON."""
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    try:
        value = json.loads(fenced.group(1) if fenced else text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


SENIOR_LABEL = "[senior planner guidance]"


def label_guidance(messages: list[ModelMessage], name: str) -> list[ModelMessage]:
    """Mark senior responses so both models can tell guidance from work."""
    out = []
    for message in messages:
        if isinstance(message, ModelResponse) and (message.model_name or "").startswith(
            name
        ):
            message = dataclasses.replace(
                message, parts=[TextPart(SENIOR_LABEL), *message.parts]
            )
        out.append(message)
    return out


def merge_settings(
    base: ModelSettings | None,
    extra: Mapping[str, Any],
    *,
    senior: bool = False,
    selector: bool = False,
) -> ModelSettings:
    settings: dict[str, Any] = dict(base or {})
    if senior or selector:
        # The unified thinking flag is the worker's; the senior uses its own effort.
        settings.pop("thinking", None)
        settings.pop("extra_body", None)
    if selector:
        settings.pop("tool_choice", None)
        settings.pop("parallel_tool_calls", None)
    for key, value in extra.items():
        if key == "extra_body":
            settings["extra_body"] = {**(settings.get("extra_body") or {}), **value}
        else:
            settings[key] = value
    return settings  # type: ignore[return-value]


def parse_result(part: ToolReturnPart) -> dict:
    """A tool return's JSON object (the first dict, or JSON-object string, in its content)."""
    return result_object(part.content) or {}


def is_act(tool: str, result: Mapping[str, Any]) -> bool:
    """Whether a result is a state-changing call's: its ``log.command.action`` is ``tool``."""
    log = result.get("log")
    command = log.get("command") if isinstance(log, dict) else None
    return isinstance(command, dict) and command.get("action") == tool


def newest_images(messages: list[ModelMessage], keep: int) -> list[ModelMessage]:
    """Copy of ``messages`` with all but the ``keep`` newest images replaced by a note."""
    located = [
        (mi, pi, ii)
        for mi, message in enumerate(messages)
        if isinstance(message, ModelRequest)
        for pi, part in enumerate(message.parts)
        if isinstance(part, UserPromptPart) and isinstance(part.content, list)
        for ii, item in enumerate(part.content)
        if isinstance(item, BinaryContent) and item.media_type.startswith("image/")
    ]
    drop = set(located[: max(0, len(located) - keep)])
    if not drop:
        return messages
    out = list(messages)
    for mi in sorted({mi for mi, _, _ in drop}):
        parts = list(out[mi].parts)
        for pi, part in enumerate(parts):
            if any((mi, pi, ii) in drop for ii in range(len(part.content or ()))):
                parts[pi] = dataclasses.replace(
                    part,
                    content=[
                        "[earlier camera image omitted for the senior]"
                        if (mi, pi, ii) in drop
                        else item
                        for ii, item in enumerate(part.content)
                    ],
                )
        out[mi] = dataclasses.replace(out[mi], parts=parts)
    return out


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


class ReplayModel(WrapperModel):
    """Expose complete planner decisions as streams and record JSONL events."""

    log_path: Path | None
    log_errors = "strict"

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: Any = None,
    ) -> AsyncIterator[StreamedResponse]:
        # Routing and vetoes need the complete reply, so stream a finished one.
        response = await self.request(
            messages, model_settings, model_request_parameters
        )
        yield ReplayStream(
            model_request_parameters=model_request_parameters, _response=response
        )

    def _log(self, row: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open(
            "a", encoding="utf-8", errors=self.log_errors
        ) as stream:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


class LoggedModel(ReplayModel):
    """Baseline calls record cancellations, tool names and usage for offline replay."""

    log_errors = "backslashreplace"
    label_senior_history = True
    requests: int
    senior: Model
    senior_max_images: int | None
    senior_settings: dict[str, Any]
    worker_settings: dict[str, Any]

    async def _call(
        self,
        role: str,
        reason: Any,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
        *,
        classify: Callable[[ModelResponse], str | None] | None = None,
        attempt: int | None = None,
        annotate: Callable[[ModelResponse], Mapping[str, Any]] | None = None,
    ) -> ModelResponse:
        """The router runs on the worker. Only senior calls get the image cap."""
        senior = role == "senior"
        model = self.senior if senior else self.wrapped
        extra = self.senior_settings if senior else self.worker_settings
        if senior:
            params = object_roots(params)
            if self.senior_max_images is not None:
                messages = newest_images(messages, self.senior_max_images)
        # HSP-Plan and BRACE measure model latency after preparing the request.
        if not self.label_senior_history:
            settings = merge_settings(model_settings, extra, senior=senior)
        started = time.monotonic()
        record: dict[str, Any] = {
            "request": self.requests + 1,
            "role": role,
            "reason": reason,
            "model": model.model_name,
        }
        if attempt is not None:
            record["attempt"] = attempt
        try:
            if self.label_senior_history:
                messages = label_guidance(messages, self.senior.model_name)
                settings = merge_settings(model_settings, extra, senior=senior)
            response = await model.request(messages, settings, params)
        except Exception as exc:
            self._log(
                record
                | {
                    "latency_s": round(time.monotonic() - started, 3),
                    "error": f"{type(exc).__name__}: {exc}"[:2000],
                }
            )
            raise
        except BaseException:
            # Cancelled (the planner timeout) or interrupted: the call never returned.
            self._log(
                record
                | {
                    "latency_s": round(time.monotonic() - started, 3),
                    "cancelled": True,
                }
            )
            raise
        latency = round(time.monotonic() - started, 3)
        self.last_latency_s = latency
        if classify is not None:
            record["reason"] = classify(response)
        usage = response.usage
        self._log(
            record
            | {
                "latency_s": latency,
                "input_tokens": usage.input_tokens,
                "cached_input_tokens": usage.cache_read_tokens,
                "output_tokens": usage.output_tokens,
                "tools": [
                    p.tool_name for p in response.parts if isinstance(p, ToolCallPart)
                ],
                **dict(annotate(response) if annotate is not None else {}),
            }
        )
        return response
