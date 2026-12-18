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

"""Sample, group and validate COPE candidate actions."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import math
import re
import string
import time
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

from rpent.planner.model_io import is_act, parse_result

QG4 = "qg4"
GATE_RETRIES = ("wrapper", "none")
CHOOSE_DRAFT = "choose_draft"
#: Tool errors a verify turn returns for ``choose_draft`` without an offered code;
#: pydantic-ai's default retry budget for the agent's own tools.
MAX_CHOICE_ERRORS = 1
DEFAULT_SAMPLES = 4
#: Draft codes are letters; at most this many samples (codes A-H).
MAX_SAMPLES = 8
DEFAULT_COORD_TOL_M = 0.02
DEFAULT_SAMPLE_TIMEOUT_S = 120.0
#: Arguments compared by distance (within the tolerance), per tool.
COORDINATE_FIELDS: Mapping[str, tuple[str, ...]] = {
    "move_to": ("xyz",),
    "scripted_grasp": ("xyz",),
    "move_delta": ("dxyz",),
    "navigate_to": ("xy",),
}
WINDOW_ARGS_CHARS = 200
REASON_CHARS = 160
#: Error text kept in a spec row's window entry.
LOG_TEXT_CHARS = 2000
EMPTY_WINDOW = "- (none)"
_NUMBER = re.compile(r"^\s*-?\d+(\.\d+)?([eE][-+]?\d+)?\s*$")


@dataclasses.dataclass(frozen=True)
class SpecConfig:
    """COPE uses a fixed tool schema across decisions, even with fewer valid drafts."""

    gate_retry: str
    samples: int = DEFAULT_SAMPLES
    coord_tol_m: float = DEFAULT_COORD_TOL_M
    sample_timeout_s: float = DEFAULT_SAMPLE_TIMEOUT_S

    def __post_init__(self) -> None:
        if self.gate_retry not in GATE_RETRIES:
            raise ValueError(f"gate_retry must be one of {GATE_RETRIES}")
        if not 1 <= self.samples <= MAX_SAMPLES:
            raise ValueError(f"samples must be 1-{MAX_SAMPLES}")
        if not self.coord_tol_m >= 0 or not self.sample_timeout_s > 0:
            raise ValueError("coord_tol_m must be >= 0 and sample_timeout_s > 0")

    def choice_codes(self) -> list[str]:
        return list(string.ascii_uppercase[: self.samples])

    def as_row(self) -> dict[str, Any]:
        """Keep legacy window keys for existing benchmark log readers."""
        return {
            **dataclasses.asdict(self),
            "mode": QG4,
            "k0": None,
            "k_min": None,
            "k_max": None,
            "draft_time": "count",
            "aimd_scope": None,
            "aimd_match": None,
            "choice_enum": "fixed",
        }


def tool_returns(messages: Sequence[ModelMessage]) -> list[ToolReturnPart]:
    """Every tool return in the history, oldest first."""
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


def tool_calls(messages: Sequence[ModelMessage]) -> dict[str, ToolCallPart]:
    """The history's tool calls by ``tool_call_id``."""
    return {
        part.tool_call_id: part
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    }


def compact(value: Any) -> str:
    """Compact JSON (no spaces, non-ASCII kept)."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str)


def raw_args(part: ToolCallPart) -> str:
    """A call's arguments as the model wrote them, in compact JSON (unparsable: as sent)."""
    if isinstance(part.args, str):
        try:
            value = json.loads(part.args) if part.args.strip() else {}
        except ValueError:
            return part.args
        return compact(value)
    return compact(part.args or {})


def _first(*values: Any) -> Any:
    return next((v for v in values if v not in (None, "")), None)


def window_entries(
    messages: Sequence[ModelMessage], start: int
) -> list[dict[str, Any]]:
    """The act calls among the tool returns from index ``start`` on, as spec rows record them.

    ``progress`` lists the ``task_progress`` keys whose value differs from the
    state right before the call: the newest earlier act call's state. Before
    the first act call, the look at the highest ``step`` seen stands in (the
    initial state). Looks never replace an act call's state, so a look at an
    older step (such as ``view_env_state(step=2)``) is never the baseline.
    """
    calls = tool_calls(messages)
    entries = []
    before: dict | None = None
    acted = False  # whether ``before`` is an act call's state
    highest = -1  # the highest step of a look that stood in
    for index, part in enumerate(tool_returns(messages)):
        result = parse_result(part)
        progress = result.get("task_progress")
        act = is_act(part.tool_name, result)
        step = result.get("step")
        if not isinstance(step, int) or isinstance(step, bool):
            step = None
        if index >= start and act:
            log = result["log"]
            outcome = log.get("result") if isinstance(log.get("result"), dict) else {}
            error = _first(outcome.get("error"), result.get("error"))
            reason = (
                None if error else _first(outcome.get("reason"), result.get("reason"))
            )
            call = calls.get(part.tool_call_id)
            changed = None
            if isinstance(progress, dict) and isinstance(before, dict):
                changed = {
                    key: [before.get(key), progress.get(key)]
                    for key in [*before, *(k for k in progress if k not in before)]
                    if before.get(key) != progress.get(key)
                }
            entries.append(
                {
                    "tool_call_id": part.tool_call_id,
                    "tool": part.tool_name,
                    "args": raw_args(call) if call is not None else None,
                    "ok": outcome.get("ok"),
                    "error": str(error)[:LOG_TEXT_CHARS] if error else None,
                    "reason": str(reason)[:LOG_TEXT_CHARS] if reason else None,
                    "progress": changed,
                    "success": result.get("success"),
                    "elapsed_s": _first(
                        log.get("elapsed_s"), result.get("agent_elapsed_s")
                    ),
                }
            )
        if not isinstance(progress, dict):
            continue
        if act:
            before, acted = progress, True
        elif not acted and step is not None and step > highest:
            before, highest = progress, step
    return entries


def window_line(entry: Mapping[str, Any]) -> str:
    """One act call of the verdict message: tool and args, then the result's fields."""
    args = entry["args"] if entry.get("args") is not None else "{}"
    fields = [f"{entry['tool']} {args[:WINDOW_ARGS_CHARS]}"]
    if entry.get("ok") is not None:
        fields.append(f"ok={compact(entry['ok'])}")
    if entry.get("error"):
        fields.append(f"error: {entry['error'][:REASON_CHARS]}")
    elif entry.get("reason"):
        fields.append(f"reason: {entry['reason'][:REASON_CHARS]}")
    if entry.get("progress"):
        fields.append(
            "progress: "
            + ", ".join(
                f"{key} {compact(a)}→{compact(b)}"
                for key, (a, b) in entry["progress"].items()
            )
        )
    if entry.get("success") is not None:
        fields.append(f"success={compact(entry['success'])}")
    if isinstance(entry.get("elapsed_s"), (int, float)) and not isinstance(
        entry["elapsed_s"], bool
    ):
        fields.append(f"{entry['elapsed_s']:.1f} s")
    return "- " + " | ".join(fields)


# -- drafts: the worker's sampled next calls, grouped --


def call_rows(parts: Sequence[ToolCallPart]) -> list[dict[str, str]]:
    """Calls as spec rows record a sample's or a draft's ``sequence``: tool and compact args."""
    return [{"tool": part.tool_name, "args": raw_args(part)} for part in parts]


@dataclasses.dataclass(frozen=True)
class Draft:
    """One group of samples: the first member's calls, in order, as the worker wrote them."""

    code: str
    #: The first call; ``rest`` holds the later calls of a multi-call sample.
    part: ToolCallPart
    samples: tuple[int, ...]
    #: ``samples``, or ``giveup`` for the worker's intercepted finish.
    source: str = "samples"
    rest: tuple[ToolCallPart, ...] = ()

    @property
    def parts(self) -> tuple[ToolCallPart, ...]:
        """Every call of the draft, in order: all of them run when it is chosen."""
        return (self.part, *self.rest)

    @property
    def freq(self) -> int:
        return len(self.samples) if self.source == "samples" else 1

    def as_row(self) -> dict[str, Any]:
        """The spec row's draft: ``tool`` and ``args`` of its first call, ``sequence`` of all."""
        return {
            "code": self.code,
            "tool": self.part.tool_name,
            "args": raw_args(self.part),
            "sequence": call_rows(self.parts),
            "freq": self.freq,
            "samples": list(self.samples),
            "source": self.source,
        }


def _canon(value: Any) -> Any:
    """Numbers as floats (numeric strings too), JSON-array strings as lists, recursively.

    Booleans stay distinct from numbers (``true`` is not ``1``).
    """
    if value is None:
        return value
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        if _NUMBER.match(value):
            return float(value)
        if value.strip().startswith("["):
            try:
                parsed = json.loads(value)
            except ValueError:
                return value
            return _canon(parsed) if isinstance(parsed, list) else value
        return value
    if isinstance(value, list):
        return [_canon(item) for item in value]
    if isinstance(value, dict):
        return {key: _canon(item) for key, item in value.items()}
    return value


def canonical_args(part: ToolCallPart) -> dict[str, Any]:
    """A call's arguments for grouping, after the leading-zero repair.

    Arguments that still do not parse come back as pydantic-ai's
    ``{"INVALID_JSON": <text>}``, so they match only the identical text.
    """
    from rpent.planner.tool_args import _repaired

    return _canon(_repaired(part).args_as_dict())


def _point(value: Any) -> list[float] | None:
    if isinstance(value, list) and value and all(isinstance(v, float) for v in value):
        return value
    return None


def same_call(
    a: ToolCallPart, b: ToolCallPart, tol_m: float = DEFAULT_COORD_TOL_M
) -> bool:
    """Same tool and arguments; a coordinate argument may differ by up to ``tol_m``.

    An argument given (even at its default) differs from one left out; arguments
    that do not parse must be identical strings.
    """
    if a.tool_name != b.tool_name:
        return False
    ca, cb = canonical_args(a), canonical_args(b)
    if set(ca) != set(cb):
        return False
    coords = COORDINATE_FIELDS.get(a.tool_name, ())
    for key, value in ca.items():
        pa, pb = (_point(value), _point(cb[key])) if key in coords else (None, None)
        if pa is not None and pb is not None and len(pa) == len(pb):
            if math.dist(pa, pb) > tol_m + 1e-9:
                return False
        elif value != cb[key]:
            return False
    return True


def same_calls(
    a: Sequence[ToolCallPart],
    b: Sequence[ToolCallPart],
    tol_m: float = DEFAULT_COORD_TOL_M,
) -> bool:
    """As many calls, in the same order, each pair :func:`same_call`."""
    return len(a) == len(b) and all(same_call(x, y, tol_m) for x, y in zip(a, b))


def group_samples(
    samples: Sequence[tuple[int, Sequence[ToolCallPart]]],
    tol_m: float = DEFAULT_COORD_TOL_M,
) -> list[Draft]:
    """Drafts A, B, ... from ``(sample index, calls)`` pairs, most frequent first.

    A sample is its reply's calls, all of them in order (at least one). It
    joins the first group whose first member makes :func:`same_calls`; ties in
    size go to the group with the lower first sample index.
    """
    groups: list[list[tuple[int, tuple[ToolCallPart, ...]]]] = []
    for index, parts in sorted(
        ((i, tuple(calls)) for i, calls in samples), key=lambda item: item[0]
    ):
        for group in groups:
            if same_calls(group[0][1], parts, tol_m):
                group.append((index, parts))
                break
        else:
            groups.append([(index, parts)])
    groups.sort(key=lambda group: (-len(group), group[0][0]))
    return [
        Draft(
            string.ascii_uppercase[n],
            group[0][1][0],
            tuple(i for i, _ in group),
            rest=group[0][1][1:],
        )
        for n, group in enumerate(groups)
    ]


def window_lines(window: Sequence[Mapping[str, Any]]) -> list[str]:
    """A verify message's window: one line per act call, or ``- (none)``."""
    return [window_line(entry) for entry in window] or [EMPTY_WINDOW]


def draft_lines(drafts: Sequence[Draft], sampled: int) -> list[str]:
    """A verify message's drafts: the header, then one line per draft.

    ``sampled`` is the number of samples sent (the frequencies' denominator).
    """
    header = f"Qwen's next call, sampled {sampled} time{'s' if sampled != 1 else ''}:"
    return [header, *(draft_line(draft, sampled) for draft in drafts)]


def draft_line(draft: Draft, sampled: int) -> str:
    """One draft of the verdict message: code, frequency, then every call in order.

    The calls of a multi-call draft are joined by ``then``; each is its tool and
    its arguments as the worker wrote them (compact JSON, uncut).
    """
    calls = " then ".join(f"{p.tool_name} {raw_args(p)}" for p in draft.parts)
    return f"{draft.code} {draft.freq}/{sampled} {calls}"


def choose_draft_tool(codes: Sequence[str], description: str) -> ToolDefinition:
    """Offer the fixed set of draft codes to the senior."""
    return ToolDefinition(
        name=CHOOSE_DRAFT,
        description=description,
        parameters_json_schema={
            "type": "object",
            "properties": {"code": {"type": "string", "enum": list(codes)}},
            "required": ["code"],
            "additionalProperties": False,
        },
    )


def tools_sha256(params: ModelRequestParameters) -> str:
    """sha256 of the tool definitions a request sends (names, descriptions, schemas)."""
    tools = [
        [t.name, t.description, t.parameters_json_schema, t.strict]
        for t in [*params.function_tools, *params.output_tools]
    ]
    return hashlib.sha256(
        json.dumps(tools, sort_keys=True, default=str).encode()
    ).hexdigest()


def _call_row(part: ToolCallPart) -> dict[str, Any]:
    return {
        "tool": part.tool_name,
        "args": raw_args(part),
        "tool_call_id": part.tool_call_id,
    }


def choice_error(
    response: ModelResponse, offered: Sequence[str]
) -> tuple[ModelResponse, RetryPromptPart, dict[str, Any]] | None:
    """Retry an invalid code once, preserving the tool call ID and offered choices."""
    parts = response.parts
    calls = [i for i, part in enumerate(parts) if isinstance(part, ToolCallPart)]
    if not calls or parts[calls[0]].tool_name != CHOOSE_DRAFT:
        return None
    call = parts[calls[0]]
    code = call.args_as_dict().get("code")
    if isinstance(code, str) and code in offered:
        return None
    named = (
        f"Code {code[:40]!r} was not offered."
        if isinstance(code, str)
        else "No code was given."
    )
    if len(offered) == 1:
        valid = f"The only valid code is {offered[0]}: call choose_draft with it."
    else:
        valid = (
            f"The valid codes are {', '.join(offered)}: call choose_draft with one "
            f"of them."
        )
    error = RetryPromptPart(
        f"{named} {valid}", tool_name=CHOOSE_DRAFT, tool_call_id=call.tool_call_id
    )
    sent = dataclasses.replace(response, parts=parts[: calls[0] + 1])
    return (
        sent,
        error,
        {
            **_call_row(call),
            "error": error.content,
            "dropped": [_call_row(parts[i]) for i in calls[1:]],
            "text": reply_text(response)[:LOG_TEXT_CHARS],
        },
    )


def reply_calls(response: ModelResponse) -> list[ToolCallPart]:
    """A reply's tool calls in order (a sample's whole call sequence)."""
    return [part for part in response.parts if isinstance(part, ToolCallPart)]


def reply_text(response: ModelResponse) -> str:
    """A reply's text parts, one per line."""
    return "\n".join(p.content for p in response.parts if isinstance(p, TextPart))


async def send_samples(
    sampler: Model,
    messages: list[ModelMessage],
    settings: ModelSettings | None,
    params: ModelRequestParameters,
    count: int,
    timeout_s: float,
) -> tuple[list[dict[str, Any]], float]:
    """Send one request ``count`` times in parallel: a log entry per sample, and the batch's latency.

    Entry ``i`` is the ``i``-th request launched: its first tool call (``tool``,
    ``args``), the number of calls, every call in order (``sequence``, the
    sample), the text, thinking characters, tokens, latency and error. A failed
    sample, or one still running after ``timeout_s`` (then cancelled), has an
    ``error`` and no reply. The caller pops the private keys ``_parts`` (the
    calls) and ``_reply`` (the reply) before logging.
    """

    async def sample(index: int) -> dict[str, Any]:
        started = time.monotonic()
        entry: dict[str, Any] = {"i": index}
        try:
            response = await sampler.request(messages, settings, params)
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        else:
            made = reply_calls(response)
            entry.update(
                tool=made[0].tool_name if made else None,
                args=raw_args(made[0]) if made else None,
                calls=len(made),
                sequence=call_rows(made),
                text=reply_text(response),
                thinking_chars=sum(
                    len(p.content)
                    for p in response.parts
                    if isinstance(p, ThinkingPart)
                ),
                input_tokens=response.usage.input_tokens,
                cached_input_tokens=response.usage.cache_read_tokens,
                output_tokens=response.usage.output_tokens,
                error=None,
                _parts=tuple(made),
                _reply=response,
            )
        entry["latency_s"] = round(time.monotonic() - started, 3)
        return entry

    started = time.monotonic()
    tasks = [asyncio.ensure_future(sample(i)) for i in range(count)]
    try:
        await asyncio.wait(tasks, timeout=timeout_s)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    latency = round(time.monotonic() - started, 3)
    entries = [
        {"i": index, "error": f"timed out after {timeout_s:g} s", "latency_s": latency}
        if task.cancelled()
        else task.result()
        for index, task in enumerate(tasks)
    ]
    return entries, latency


def drafts_of(
    entries: list[dict[str, Any]], tol_m: float
) -> tuple[list[Draft], dict[int, ModelResponse]]:
    """Group sampled entries into drafts; tag each entry with its draft's code.

    Pops the private keys of :func:`send_samples` and returns the replies by
    sample index (samples that returned, with or without a call).
    """
    drafts = group_samples(
        [(e["i"], e["_parts"]) for e in entries if e.get("_parts")], tol_m
    )
    codes = {i: draft.code for draft in drafts for i in draft.samples}
    replies = {}
    for entry in entries:
        entry.pop("_parts", None)
        if (reply := entry.pop("_reply", None)) is not None:
            replies[entry["i"]] = reply
        entry["code"] = codes.get(entry["i"])
    return drafts, replies
