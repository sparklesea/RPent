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

"""Worker-led planning with shared history and event-triggered senior calls.

The RACE preset uses initial planning, consecutive errors and periodic
check-ins. The standalone wrapper also supports motion stalls, finish
vetoes and a senior share cap.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.settings import ModelSettings

from rpent.planner.model_io import (
    SENIOR_LABEL,
    ReplayModel,
    label_guidance,
    merge_settings,
    newest_images,
    object_roots,
    parse_result,
    reply_text,
    with_note,
)
from rpent.planner.model_io import read_memory as _read_corrections
from rpent.planner.tool_results import tool_failed

MOTION_TOOLS = frozenset(
    {
        "move_to",
        "move_pose",
        "move_to_pair",
        "action_pair",
        "pi0_pick",
        "pi0_doubled",
        "pick",
        "rotate_pitch",
        "rotate_wrist",
    }
)
STALL_WINDOW = 4
STALL_SPAN_M = 0.01
STALL_MODES = ("off",)
PLAN_FALLBACK_REQUEST = 6


def _results(messages: list[ModelMessage]) -> Iterator[tuple[str, dict]]:
    """Yield (tool name, parsed JSON result) for tool returns, oldest first."""
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if not isinstance(part, ToolReturnPart):
                continue
            yield part.tool_name, parse_result(part)


def plan_ready(
    results: Iterable[tuple[str, dict]],
    requests: int,
    fallback: int = PLAN_FALLBACK_REQUEST,
) -> bool:
    """Plan after reading memory and the initial scene, or at the fallback request."""
    if requests + 1 >= fallback:
        return True
    names = {name for name, result in results if not tool_failed(name, result)}
    return "view_env_state" in names and not names.isdisjoint(
        {"read_text_file", "read_memory"}
    )


def _eef(result: dict) -> list[float] | None:
    state = result.get("state")
    pos = state.get("robot0_eef_pos") if isinstance(state, dict) else None
    if isinstance(pos, list) and len(pos) == 3:
        return [float(v) for v in pos]
    return None


def _giveup(response: ModelResponse) -> dict | None:
    for part in response.parts:
        if isinstance(part, ToolCallPart) and part.tool_name == "finish":
            try:
                args = part.args_as_dict()
            except ValueError:
                args = {}
            if str(args.get("status", "")).lower() != "success":
                return args
    return None


def load_plan_memory(paths: list[str]) -> str:
    """The listed files in full, each under a ``=== <parent>/<name> ===`` heading."""
    blocks = []
    for raw in paths:
        path = Path(raw)
        name = f"{path.parent.name}/{path.name}"
        try:
            blocks.append(f"=== {name} ===\n{path.read_text(errors='replace').strip()}")
        except OSError:
            blocks.append(f"=== {name} === (not present)")
    return "\n\n".join(blocks)


def _has_tool_call(response: ModelResponse) -> bool:
    return any(isinstance(part, ToolCallPart) for part in response.parts)


class EscalationModel(ReplayModel):
    """Route each request to the worker, or to the senior on an escalation event."""

    def __init__(
        self,
        worker: Model,
        senior: Model,
        *,
        worker_settings: dict[str, Any] | None = None,
        senior_settings: dict[str, Any] | None = None,
        checkin: int = 12,
        max_share: float = 0.2,
        max_vetoes: int = 3,
        plan: bool = True,
        errors: int = 2,
        corrections: str = "",
        log_path: Path | None = None,
        senior_max_images: int | None = None,
        plan_memory: str | None = None,
        stall: str | None = None,
    ) -> None:
        super().__init__(worker)
        if checkin < 1 or not 0 < max_share <= 1 or max_vetoes < 0 or errors < 1:
            raise ValueError("invalid escalation budget")
        if stall is not None and stall not in STALL_MODES:
            raise ValueError(
                f"stall must be one of {STALL_MODES} (or unset), got {stall!r}"
            )
        self.senior = senior
        self.worker_settings = worker_settings or {}
        self.senior_settings = senior_settings or {}
        self.checkin = checkin
        self.max_share = max_share
        self.max_vetoes = max_vetoes
        self.errors = errors
        self.corrections = corrections.strip()
        self.log_path = log_path
        self.senior_max_images = senior_max_images
        self.plan_memory = plan_memory
        self.requests = 0
        self.senior_requests = 0
        self.since_senior = 0
        # Without a plan turn, the senior first joins on another event.
        self.planned = not plan
        self.vetoes = 0
        # Tool results already reviewed by the senior do not trigger again.
        self.reviewed_results = 0
        self.stall = stall
        # The first row states the routing this run uses, so an experiment can
        # check its switches from the log alone.
        config_row: dict[str, Any] = {
            "worker": worker.model_name,
            "senior": senior.model_name,
            "plan": plan,
            "checkin": checkin,
            "errors": errors,
            "max_share": max_share,
            "max_vetoes": max_vetoes,
            "corrections_chars": len(self.corrections),
            "corrections_sha256": (
                hashlib.sha256(self.corrections.encode("utf-8")).hexdigest()
                if self.corrections
                else None
            ),
            "senior_max_images": senior_max_images,
            "plan_memory_chars": len(plan_memory) if plan_memory else 0,
        }
        if stall is not None:
            config_row["stall"] = stall
        self._log({"config": config_row})

    def _trigger(self, messages: list[ModelMessage]) -> str | None:
        results = list(_results(messages))
        if not self.planned:
            return "plan" if plan_ready(results, self.requests) else None
        if self.senior_requests >= self.max_share * (self.requests + 1):
            return None
        fresh = results[self.reviewed_results :]
        if self.stall is None:
            moves = [p for name, r in fresh if name in MOTION_TOOLS if (p := _eef(r))]
            if len(moves) >= STALL_WINDOW:
                window = moves[-STALL_WINDOW:]
                center = [sum(axis) / len(window) for axis in zip(*window)]
                if max(math.dist(p, center) for p in window) < STALL_SPAN_M:
                    return "stall"
        if len(fresh) >= self.errors and all(
            tool_failed(name, r) for name, r in fresh[-self.errors :]
        ):
            return "errors"
        if self.since_senior >= self.checkin:
            return "checkin"
        return None

    def _corrections_note(self) -> str:
        if not self.corrections:
            return ""
        return (
            "\nCloud correction memory for this task (your diagnoses and fixes from "
            "earlier episodes; apply an entry only when its situation matches):\n"
            + self.corrections
        )

    def _senior_note(
        self,
        reason: str,
        proposal: dict | None = None,
    ) -> str:
        why = {
            "plan": "memory and the initial scene have been read; set the overall strategy",
            "stall": "the last robot motions barely moved the end effector",
            "errors": "the last tool calls returned errors",
            "checkin": "periodic review of the worker's progress",
            "giveup": "the worker proposed to end the episode without success",
        }[reason]
        note = (
            "[harness] You are the senior planner. A faster worker model runs most "
            f"turns of this shared episode; you take this turn because {why}. Review "
            "the progress and the latest images, state the corrected plan in a few "
            "sentences for the worker, then make the next tool call yourself. Do not "
            "reply with text only."
        )
        note += self._corrections_note()
        if proposal is not None:
            summary = str(proposal.get("summary", ""))[:1200]
            note += (
                f"\nThe worker proposed finish(status={proposal.get('status')!r}): "
                f"{summary}\nIf the task can still be completed, keep working; "
                "otherwise call finish yourself."
            )
        if reason == "plan" and self.plan_memory:
            note += (
                "\nThe task memory for this run follows in full: references from an "
                "earlier solved episode of this task and cross-task lessons. Treat it "
                "as a procedural prior and re-ground every object, fixture and "
                "coordinate from the live observations. Write the plan for the worker "
                "as short numbered steps (the skill or primitive, the object or "
                "fixture, and how to confirm the step from task_progress), then make "
                "the first tool call yourself.\n\n" + self.plan_memory
            )
        return note

    async def _call(
        self,
        role: str,
        reason: str | None,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ModelResponse:
        senior = role == "senior"
        model = self.senior if senior else self.wrapped
        extra = dict(self.senior_settings if senior else self.worker_settings)
        if senior:
            params = object_roots(params)
            if self.senior_max_images is not None:
                messages = newest_images(messages, self.senior_max_images)
        started = time.monotonic()
        record: dict[str, Any] = {
            "request": self.requests + 1,
            "role": role,
            "reason": reason,
            "model": model.model_name,
        }
        if role == "worker" and reason and reason.startswith("after_"):
            # Older logs omit this marker and reset K after the entire turn.
            record["counts_toward_checkin"] = True
        if senior and self.corrections:
            record["corrections_chars"] = len(self.corrections)
        merged = merge_settings(model_settings, extra, senior=senior)
        try:
            response = await model.request(
                label_guidance(messages, self.senior.model_name),
                merged,
                params,
            )
        except Exception as exc:
            self._log(
                record
                | {
                    "latency_s": round(time.monotonic() - started, 3),
                    "error": f"{type(exc).__name__}: {exc}"[:2000],
                }
            )
            raise
        usage = response.usage
        self._log(
            record
            | {
                "latency_s": round(time.monotonic() - started, 3),
                "input_tokens": usage.input_tokens,
                "cached_input_tokens": usage.cache_read_tokens,
                "output_tokens": usage.output_tokens,
                "tools": [
                    p.tool_name for p in response.parts if isinstance(p, ToolCallPart)
                ],
            }
        )
        return response

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        reason = self._trigger(messages)
        if reason is None:
            response = await self._call(
                "worker", None, messages, model_settings, model_request_parameters
            )
            proposal = _giveup(response)
            if proposal is None or self.vetoes >= self.max_vetoes:
                self._advance(messages, senior=False)
                return response
            self.vetoes += 1
            self._log(
                {
                    "request": self.requests + 1,
                    "role": "worker",
                    "veto": self.vetoes,
                    "proposal": proposal,
                }
            )
            reason = "giveup"
        else:
            proposal = None

        note = self._senior_note(reason, proposal)
        if reason == "plan" and self.plan_memory:
            self._log(
                {
                    "request": self.requests + 1,
                    "plan_memory_chars": len(self.plan_memory),
                }
            )
        response = await self._call(
            "senior",
            reason,
            with_note(messages, note),
            model_settings,
            model_request_parameters,
        )
        self.planned = True
        handed_back = not _has_tool_call(response)
        if handed_back:
            # A text-only reply would end the run; hand the guidance to the worker.
            guidance = reply_text(response)
            worker_note = f"{SENIOR_LABEL} {guidance}"
            worker = await self._call(
                "worker",
                f"after_{reason}",
                with_note(messages, worker_note),
                model_settings,
                model_request_parameters,
            )
            response = dataclasses.replace(
                worker, parts=[TextPart(f"{SENIOR_LABEL} {guidance}"), *worker.parts]
            )
        self._advance(messages, senior=True)
        if handed_back:
            # The worker acted within this same planner turn, after the senior.
            self.since_senior = 1
        return response

    def _advance(
        self,
        messages: list[ModelMessage],
        *,
        senior: bool,
    ) -> None:
        self.requests += 1
        if senior:
            self.senior_requests += 1
            self.since_senior = 0
            self.reviewed_results = sum(1 for _ in _results(messages))
        else:
            self.since_senior += 1


def escalation_from_env(
    worker: Model,
    *,
    output_dir: str | Path,
    reasoning_effort: str,
    robot_name: str = "robocasa",
) -> Model:
    """Wrap ``worker`` when ``RPENT_ESCALATION=1``; otherwise return it unchanged."""
    unsupported = [
        key
        for key in (
            "RPENT_ESCALATION_VLA_TAKEOVER",
            "RPENT_ESCALATION_TAKEOVER",
            "RPENT_ESCALATION_STOP_VERDICT",
            "RPENT_ESCALATION_WORKER_CORRECTIONS",
            "RPENT_WORKER_ADAPTIVE_THINK",
            "RPENT_QWEN_ROUTER",
            "RPENT_CANDIDATE_SELECTION",
            "RPENT_ESCALATION_TIME_REPLAN_S",
        )
        if os.environ.get(key) not in (None, "", "0")
    ]
    if unsupported:
        raise ValueError(
            f"Archived experiment switches: {unsupported}. Use revision 0780c23."
        )
    if os.environ.get("RPENT_ESCALATION") != "1":
        return worker
    from rpent.planner.base import build_api_model
    from rpent.planner.prompt_cache import prompt_cache_from_env
    from rpent.planner.retry import retry_from_env

    model_id = os.environ.get("RPENT_ESCALATION_MODEL")
    key_env = os.environ.get("RPENT_ESCALATION_KEY_ENV")
    if not model_id or not key_env or not os.environ.get(key_env):
        raise ValueError(
            "RPENT_ESCALATION=1 requires RPENT_ESCALATION_MODEL and a non-empty "
            "credential named by RPENT_ESCALATION_KEY_ENV"
        )
    senior = retry_from_env(
        prompt_cache_from_env(
            build_api_model(
                model_id,
                os.environ.get("RPENT_ESCALATION_BASE_URL") or None,
                api_key=os.environ[key_env],
            )
        )
    )
    worker_settings = worker_settings_for(worker, reasoning_effort)
    senior_settings = {
        "openai_reasoning_effort": os.environ.get(
            "RPENT_ESCALATION_REASONING_EFFORT", "low"
        ),
        # Reasoning item ids do not survive turns written by the other model.
        "openai_send_reasoning_ids": False,
    }
    if os.environ.get("RPENT_BASELINE"):
        return _baseline(
            worker,
            senior,
            worker_settings,
            senior_settings,
            output_dir,
            robot_name=robot_name,
        )
    return EscalationModel(
        worker,
        senior,
        worker_settings=worker_settings,
        senior_settings=senior_settings,
        **_lite_triggers(),
        checkin=int(os.environ.get("RPENT_ESCALATION_CHECKIN", "12")),
        max_share=float(os.environ.get("RPENT_ESCALATION_MAX_SHARE", "0.2")),
        plan=os.environ.get("RPENT_ESCALATION_PLAN", "1") != "0",
        errors=int(os.environ.get("RPENT_ESCALATION_ERRORS", "2")),
        corrections=_read_corrections(os.environ.get("RPENT_CLOUD_CORRECTIONS")),
        log_path=Path(output_dir) / "escalation.jsonl",
        senior_max_images=(
            int(os.environ["RPENT_ESCALATION_SENIOR_MAX_IMAGES"])
            if os.environ.get("RPENT_ESCALATION_SENIOR_MAX_IMAGES")
            else None
        ),
        plan_memory=(
            load_plan_memory(plan_files.split(os.pathsep))
            if (plan_files := os.environ.get("RPENT_ESCALATION_PLAN_FILES"))
            else None
        ),
    )


def worker_settings_for(worker: Model, reasoning_effort: str) -> dict[str, Any]:
    """The worker's own request settings: Qwen's thinking is switched off at reasoning effort ``none``."""
    settings: dict[str, Any] = {}
    if reasoning_effort == "none" and "qwen" in worker.model_name.lower():
        settings["extra_body"] = {"enable_thinking": False}
    return settings


def _lite_triggers() -> dict[str, Any]:
    """The lightweight trigger settings that are set (none: the keyword arguments are left out)."""
    out: dict[str, Any] = {}
    vetoes = os.environ.get("RPENT_ESCALATION_MAX_VETOES")
    if vetoes:
        if not vetoes.isdigit():
            raise ValueError(
                f"RPENT_ESCALATION_MAX_VETOES must be a whole number, got {vetoes!r}"
            )
        out["max_vetoes"] = int(vetoes)
    stall = os.environ.get("RPENT_ESCALATION_STALL")
    if stall:
        if stall not in STALL_MODES:
            raise ValueError(
                f"RPENT_ESCALATION_STALL must be one of {STALL_MODES}, got {stall!r}"
            )
        out["stall"] = stall
    return out


def _baseline(
    worker: Model,
    senior: Model,
    worker_settings: dict[str, Any],
    senior_settings: dict[str, Any],
    output_dir: str | Path,
    *,
    robot_name: str = "robocasa",
) -> Model:
    """The published method ``RPENT_BASELINE`` names, in place of the escalation routing."""
    clashes = [
        name
        for name in (
            "RPENT_CLOUD_CORRECTIONS",
            "RPENT_ESCALATION_PLAN_FILES",
            "RPENT_ESCALATION_STALL",
        )
        if os.environ.get(name) not in (None, "", "0")
    ]
    if os.environ.get("RPENT_ESCALATION_MAX_VETOES"):
        clashes.append("RPENT_ESCALATION_MAX_VETOES")
    if clashes:
        raise ValueError(
            f"RPENT_BASELINE replaces the escalation routing; unset {clashes}"
        )
    from rpent.planner.baselines import baseline_model

    images = os.environ.get("RPENT_ESCALATION_SENIOR_MAX_IMAGES")
    return baseline_model(
        os.environ["RPENT_BASELINE"],
        worker,
        senior,
        worker_settings=worker_settings,
        senior_settings=senior_settings,
        log_path=Path(output_dir) / "escalation.jsonl",
        task=os.environ.get("RPENT_BASELINE_TASK", ""),
        robot=os.environ.get("RPENT_BASELINE_ROBOT", robot_name),
        senior_max_images=int(images) if images else None,
    )
