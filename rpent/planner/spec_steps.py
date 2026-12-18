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

"""Render COPE selection prompts and parse the local gate response."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.settings import ModelSettings

from rpent.planner import spec_verify as spec_

SELECT = "select"
FALLBACK = "fallback"
SELECT_ROLE = (
    "[b4 selection] Each step, a small model (Qwen) proposes up to 4 candidate next "
    "calls for the robot. Select the one that should run next. You select only; you "
    "cannot write your own call."
)
QG4_SELECT_HEADER = "Since the last selection, these state-changing calls ran:"
SELECT_FIRST = "No state-changing calls have run yet."
SELECT_FOOTER = "Call choose_draft with the code of the candidate that should run next."
#: ``choose_draft``'s description in ``b4``.
SELECT_DESCRIPTION = (
    "Select which of Qwen's candidate calls runs next. It runs as Qwen's call, "
    "exactly as listed."
)
#: ``qg4``'s decision paths: the gate picked a candidate; the senior selected because
#: the gate chose 0, gave no parsable selection, one out of range, or failed; or no
#: sample made a call (no gate, no senior).
GATE_PICK = "gate_pick"
GATE_ZERO = "gate_zero"
GATE_UNPARSABLE = "gate_unparsable"
GATE_OUT_OF_RANGE = "gate_out_of_range"
GATE_ERROR = "gate_error"
NO_CANDIDATES = "no_candidates"
QG4_PATHS = (
    GATE_PICK,
    GATE_ZERO,
    GATE_UNPARSABLE,
    GATE_OUT_OF_RANGE,
    GATE_ERROR,
    NO_CANDIDATES,
)
#: The paths on which the senior selects, as in ``b4``.
SELECT_PATHS = (GATE_ZERO, GATE_UNPARSABLE, GATE_OUT_OF_RANGE, GATE_ERROR)
#: ``qg4``: the gate's pick runs (GATE), else the senior's selection as in ``b4``.
QG4_VERDICTS = ("GATE", "SELECT", "FALLBACK", "NO_DRAFTS", "ERROR")
#: ``qg4``'s gate message, the one place of its wording: the header, a blank line,
#: then one candidate line per candidate (its text, cut, and every call in order).
GATE_HEADER = (
    "[gate] Below are up to 4 candidate next steps proposed for the robot. Judge "
    "each against the task goal, the current robot state and the remaining step "
    "budget. Select a candidate only if it is safe and useful now. If no candidate "
    "is acceptable, select 0. Do not propose a new action and do not call any tool. "
    'Reply with JSON only: {"selection": <candidate number, or 0>, "reason": '
    '"<short reason>"}'
)
GATE_CANDIDATE = "Candidate {n}: {text} / calls: {calls}"
GATE_CALL = "{tool}({args})"
GATE_CALLS_JOIN = "; "
#: A candidate's text, and each of its calls' arguments (compact JSON, as the verify
#: message's window shows a call), in the gate message.
GATE_TEXT_CHARS = 2000
GATE_ARGS_CHARS = 1000
#: The gate reply kept in a step row (long enough that every reply of the gate smoke is whole).
GATE_REPLY_CHARS = 4000
#: How the gate's selection was read (a step row's ``gate["parse"]``; None without one):
#: from the first JSON object that decodes, or rescued when no object decodes.
PARSE_STRICT = "strict"
PARSE_RESCUED = "rescued"
GATE_PARSES = (PARSE_STRICT, PARSE_RESCUED)
#: A string ``selection``: ASCII digits only (no sign, space or other digits).
_DIGITS = re.compile(r"[0-9]+")
#: The rescue's ``"selection"\s*:\s*"?\s*(-?[0-9]+)(?![0-9.eE])\s*"?``: ASCII digits, not
#: the start of a decimal or an exponent. ``\s*"?\s*`` is written ``\s*(?:"\s*)?`` (the
#: same strings, but a long run of spaces costs linear time, not quadratic), and the
#: trailing ``\s*"?``, which always matches, is left out: neither changes where a match
#: starts or what it captures.
_RESCUE = re.compile(r'"selection"\s*:\s*(?:"\s*)?(-?[0-9]+)(?![0-9.eE])')
_BRACES = re.compile(r"[{}]")


def without_retry(model: Model) -> Model:
    """``model`` without its retry wrappers: samples are sent once (no backoff piles up)."""
    from rpent.planner.retry import RetryingModel

    while isinstance(model, RetryingModel):
        model = model.wrapped
    return model


def retry_stats(model: Model) -> tuple[int, float]:
    """Retries and backoff seconds so far of ``model``'s retry wrappers (0 and 0.0 without one)."""
    from rpent.planner.retry import RetryingModel

    retries, wait_s = 0, 0.0
    while isinstance(model, RetryingModel):
        retries, wait_s = retries + model.retry_count, wait_s + model.retry_wait_s
        model = model.wrapped
    return retries, wait_s


def merge_settings(base: ModelSettings | None, extra: dict[str, Any]) -> ModelSettings:
    """``base`` with a model's own settings on top; ``extra_body`` is merged, not replaced."""
    settings: dict[str, Any] = dict(base or {})
    for key, value in extra.items():
        if key == "extra_body":
            settings["extra_body"] = {**(settings.get("extra_body") or {}), **value}
        else:
            settings[key] = value
    return settings  # type: ignore[return-value]


def select_params(
    params: ModelRequestParameters, codes: Sequence[str]
) -> ModelRequestParameters:
    """The worker's request parameters with ``choose_draft`` (enum ``codes``) as the only tool."""
    tool = spec_.choose_draft_tool(codes, SELECT_DESCRIPTION)
    return dataclasses.replace(params, function_tools=[tool])


def selection_message(
    window: Sequence[dict[str, Any]],
    drafts: Sequence[spec_.Draft],
    sampled: int,
    *,
    first: bool,
) -> str:
    """Show the state-changing calls since the last local or cloud selection."""
    lines = [SELECT_ROLE]
    if first and not window:
        lines.append(SELECT_FIRST)
    else:
        lines += [QG4_SELECT_HEADER, *spec_.window_lines(window)]
    lines += [*spec_.draft_lines(drafts, sampled), SELECT_FOOTER]
    return "\n".join(lines)


def selected_code(
    response: ModelResponse, offered: Sequence[str]
) -> tuple[str | None, str | None]:
    """The offered code a selection reply chose with its first call, or None and why not."""
    calls = [part for part in response.parts if isinstance(part, ToolCallPart)]
    if not calls:
        return None, "no tool call"
    if calls[0].tool_name != spec_.CHOOSE_DRAFT:
        return None, f"first call is {calls[0].tool_name}"
    try:
        code = calls[0].args_as_dict().get("code")
    except (ValueError, AttributeError):
        code = None
    if not isinstance(code, str) or code not in offered:
        return None, f"code {code!r} not offered"
    return code, None


def gate_message(
    candidates: Sequence[ModelResponse],
) -> tuple[str, list[dict[str, Any]]]:
    """``qg4``'s gate message for candidates 1..k (each a sample's whole reply), and its cuts.

    A candidate's text is cut at :data:`GATE_TEXT_CHARS`, each call's arguments
    at :data:`GATE_ARGS_CHARS`. Each cut is one entry: the candidate, ``field``
    (``text``, or ``args`` of the reply's call number ``call``, from 0) and the
    full length in ``chars``.
    """
    lines, cuts = [], []
    for n, reply in enumerate(candidates, 1):
        text = spec_.reply_text(reply).strip()
        if len(text) > GATE_TEXT_CHARS:
            cuts.append(
                {"candidate": n, "field": "text", "call": None, "chars": len(text)}
            )
        calls = []
        for j, part in enumerate(spec_.reply_calls(reply)):
            args = spec_.raw_args(part)
            if len(args) > GATE_ARGS_CHARS:
                cuts.append(
                    {"candidate": n, "field": "args", "call": j, "chars": len(args)}
                )
            calls.append(
                GATE_CALL.format(tool=part.tool_name, args=args[:GATE_ARGS_CHARS])
            )
        lines.append(
            GATE_CANDIDATE.format(
                n=n, text=text[:GATE_TEXT_CHARS], calls=GATE_CALLS_JOIN.join(calls)
            )
        )
    return "\n".join([GATE_HEADER, "", *lines]), cuts


def gate_template_sha256() -> str:
    """sha256 of the gate message's wording, formats and cuts (the config row's ``gate_template_sha256``)."""
    template = [
        GATE_HEADER,
        GATE_CANDIDATE,
        GATE_CALL,
        GATE_CALLS_JOIN,
        GATE_TEXT_CHARS,
        GATE_ARGS_CHARS,
    ]
    return hashlib.sha256(json.dumps(template).encode()).hexdigest()


def gate_request(
    params: ModelRequestParameters, settings: ModelSettings
) -> tuple[ModelRequestParameters, ModelSettings]:
    """The gate's parameters and settings: the worker's, without any tool or tool choice."""
    tools = {"function_tools": [], "output_tools": [], "native_tools": []}
    gate_settings = {k: v for k, v in settings.items() if k != "tool_choice"}
    return (
        dataclasses.replace(params, **tools, allow_text_output=True),
        gate_settings,  # type: ignore[return-value]
    )


def parse_gate(text: str) -> tuple[int | None, str | None, str | None]:
    """The gate's choice in its reply's ``text``: the selection, the reason and how they were read.

    Strict: the first JSON object in ``text`` (tried at each ``{`` in order)
    decides by its ``selection``, an integer (a JSON integer, or a string of
    ASCII digits, as Qwen quotes numbers; no ``selection`` or any other value
    gives none), with its ``reason`` when that is a string. Rescued: only when
    no object decodes (an object nested too deeply to decode counts as none,
    as does Qwen's JSON with a single-quoted reason), the first
    ``"selection": n`` (an optional minus and ASCII digits, quoted or not, not
    followed by a digit, ``.``, ``e`` or ``E``) inside braces (the brace depth
    before it, counted from the start of ``text`` and never below 0, is
    positive) gives the selection, without a reason. Either way a digit string
    longer than Python converts gives none. The rescue is one pass over
    ``text``, so a long reply with many braces stays fast.

    Returns the selection (None: none), the reason, and the route that read
    the selection (:data:`PARSE_STRICT` or :data:`PARSE_RESCUED`; None without
    a selection).
    """
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            found, _ = decoder.raw_decode(text, start)
        except RecursionError:  # too deep to decode: no object, as for a malformed one
            break
        except ValueError:
            start = text.find("{", start + 1)
            continue
        raw, reason = found.get("selection"), found.get("reason")
        selection = None
        if isinstance(raw, int) and not isinstance(raw, bool):
            selection = raw
        elif isinstance(raw, str) and _DIGITS.fullmatch(raw):
            selection = _integer(raw)
        return (
            selection,
            reason if isinstance(reason, str) else None,
            PARSE_STRICT if selection is not None else None,
        )
    selection = _rescued(text)
    return selection, None, PARSE_RESCUED if selection is not None else None


def _rescued(text: str) -> int | None:
    """The first ``"selection": n`` inside braces in ``text`` (:func:`parse_gate`), else None.

    The depth is carried from one match to the next, so each brace is counted once.
    """
    depth, counted = 0, 0
    for match in _RESCUE.finditer(text):
        for brace in _BRACES.finditer(text, counted, match.start()):
            depth = depth + 1 if brace.group() == "{" else max(depth - 1, 0)
        counted = match.start()
        if depth > 0:
            return _integer(match.group(1))
    return None


def _integer(digits: str) -> int | None:
    """``int(digits)``, or None beyond the interpreter's digit limit."""
    try:
        return int(digits)
    except ValueError:
        return None


def gate_path(selection: int | None, candidates: int) -> str:
    """The step's path after the gate answered: a pick of 1..``candidates``, or why not."""
    if selection is None:
        return GATE_UNPARSABLE
    if selection == 0:
        return GATE_ZERO
    return GATE_PICK if 1 <= selection <= candidates else GATE_OUT_OF_RANGE


def new_row(mode: str) -> dict[str, Any]:
    """Initialize the step before collecting samples."""
    return {
        "mode": mode,
        "samples": [],
        "drafts_latency_s": None,
        "drafts": [],
        "unanimous": None,
        "verdict": None,
        "code": None,
        "fallback": None,
        "taken": None,
        "errors": [],
    }


def record_samples(
    row: dict[str, Any],
    entries: list[dict[str, Any]],
    latency: float,
    spec: spec_.SpecConfig,
) -> tuple[list[spec_.Draft], dict[int, ModelResponse]]:
    """Group a step's samples into drafts and record them, with unanimity (all samples, one call)."""
    drafts, replies = spec_.drafts_of(entries, spec.coord_tol_m)
    row.update(
        samples=entries,
        drafts_latency_s=latency,
        drafts=[draft.as_row() for draft in drafts],
        unanimous=len(drafts) == 1 and drafts[0].freq == spec.samples,
    )
    row["errors"] += [
        f"sample {e['i']}: {e['error']}" for e in entries if e.get("error")
    ]
    return drafts, replies


def taken_row(reply: ModelResponse, sample: int | None) -> dict[str, Any]:
    """What the step returned: the sample (None: the worker's own request) and its calls."""
    calls = spec_.reply_calls(reply)
    return {
        "sample": sample,
        "tool": calls[0].tool_name if calls else None,
        "args": spec_.raw_args(calls[0]) if calls else None,
        "calls": len(calls),
        "sequence": spec_.call_rows(calls),
        "tool_call_ids": [part.tool_call_id for part in calls],
    }
