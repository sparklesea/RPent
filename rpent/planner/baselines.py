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

"""Published planner-executor baselines on the worker/senior pair (opt-in).

``RPENT_BASELINE`` (with ``RPENT_ESCALATION=1``, which builds the senior) replaces
the escalation routing by one of the published methods:

- ``hsp_plan``: HSP-Plan (You et al., IEEE ARSO 2026), :mod:`rpent.planner.hsp_plan`;
- ``brace``: BRACE without its optional E-RECAP module (Liu et al., ICML 2026),
  :mod:`rpent.planner.brace`;
- ``cope``: collaborative online candidate evaluation (4 worker candidates, the worker as a gate,
  the senior only when the gate picks none), :mod:`rpent.planner.cope`;
- ``routellm``: a per-request router between the worker and the senior,
  :mod:`rpent.planner.routellm` (plumbing only: it refuses to run until a
  router specification is given).

The worker (``--model``) executes with the robot's tools; the senior
(``RPENT_ESCALATION_MODEL``) is called only by the method's own rules. It gets
the memory corpus as the escalation senior does: the planner call is a
request on the shared conversation (the agent's messages and request
parameters, so the robot's instructions, the memory files read and every tool
result) with the method's planner prompt added to the newest request, and it may
call the corpus file tools (:data:`READ_TOOLS`), which the agent executes, before
it answers in text (:meth:`BaselineModel.planner_turn`). Like the escalation
senior's requests, a planner request keeps only the newest
``RPENT_ESCALATION_SENIOR_MAX_IMAGES`` images when that is set. Both methods
make their first planner call by the escalation's plan rule (:func:`plan_due`).
Every model call is logged to
``escalation.jsonl`` with the escalation wrapper's row schema (``request``,
``role``, ``reason``, ``model``, ``latency_s`` and the token counts), so the
cost and latency accounting reads both alike; the method's own events are rows
without a ``request`` key. ``RPENT_BASELINE_TASK`` names the task (RoboCasa: the
Target50 task); the robot package (``robots.<robot>.baselines``) supplies
the prompts, the HSP-Plan domain and how a tool result is read
(:class:`Observation`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings

from rpent.planner.escalation import (
    PLAN_FALLBACK_REQUEST,
    _results,
    plan_ready,
)
from rpent.planner.model_io import (
    LoggedModel,
    parse_result,
)
from rpent.planner.model_io import finish_args as finish_args
from rpent.planner.model_io import reply_text as reply_text
from rpent.planner.model_io import with_note as with_note
from rpent.planner.tool_results import result_error as result_error

#: The methods ``RPENT_BASELINE`` selects (``hsp_plan_sens``: HSP-Plan's pre-registered sensitivity variant).
BASELINES = ("hsp_plan", "brace", "hsp_plan_sens", "cope", "routellm")
#: Images of one observation that :func:`latest_images` returns (agentview, navview, wrist).
OBSERVATION_IMAGES = 3
#: The corpus file tools a planner call may use (``rpent/memory/tools.py``; read-only there).
READ_TOOLS = frozenset({"read_text_file", "list_dir"})
#: The text part that marks a planner's file reads in the shared history.
PLANNER_LABEL = "[baseline planner: reading files]"
#: Template keys of the read budget lines every method's prompt set defines.
READ_TEMPLATE_KEYS = ("reads", "no_reads")
#: The largest BRACE SLO ``RPENT_BRACE_SLO_MS`` may set (one hour).
MAX_SLO_MS = 3_600_000
MOVE_M = 0.01
FINGERS_M = 0.003


def gripper_width(state: Mapping[str, Any]) -> float | None:
    q = state.get("robot0_gripper_qpos")
    if (
        isinstance(q, list)
        and len(q) == 2
        and all(isinstance(x, (int, float)) for x in q)
    ):
        return abs(float(q[0])) + abs(float(q[1]))
    return None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclasses.dataclass
class Event:
    """One tool outcome seen in the history: a tool return or an argument-validation retry."""

    kind: str  # "return" | "retry"
    tool: str
    result: dict
    call_id: str | None = None


def events(messages: list[ModelMessage]) -> list[Event]:
    """Tool returns (parsed JSON objects) and retry prompts, oldest first."""
    out: list[Event] = []
    for message in messages:
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if isinstance(part, ToolReturnPart):
                out.append(
                    Event(
                        "return",
                        part.tool_name,
                        parse_result(part),
                        part.tool_call_id,
                    )
                )
            elif isinstance(part, RetryPromptPart) and part.tool_name:
                out.append(Event("retry", part.tool_name, {}, part.tool_call_id))
    return out


def plan_due(
    messages: list[ModelMessage],
    requests: int,
    fallback: int = PLAN_FALLBACK_REQUEST,
) -> bool:
    """The escalation's ``plan`` rule: memory and the initial scene were read, or request ``fallback``."""
    return plan_ready(_results(messages), requests, fallback)


@dataclasses.dataclass
class PlannerCall:
    """One planner call of a method: its prompt and the senior requests it has taken.

    Attributes:
        text: The method's planner prompt (added to the newest request).
        reason: The reason of its senior rows.
        reads_left: Rounds of file reads the call may still hand to the agent.
        extra: Fields its senior rows carry.
        round: Senior requests taken so far.
        latency_s: Their summed latency (the end-to-end planner latency).
    """

    text: str
    reason: str
    reads_left: int
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)
    round: int = 0
    latency_s: float = 0.0


@dataclasses.dataclass(frozen=True)
class Observation:
    """What a baseline reads from a tool result that shows a recorded environment step.

    Attributes:
        step: The recorded step's index.
        success: The task's success predicate at that step.
        state: The robot's proprioceptive state (end effector, gripper, ...).
        language: The task instruction.
        progress: Intermediate task-progress values, when the robot reports them.
        extra: Further step facts the robot exposes (for example the scene's object names).
    """

    step: int
    success: bool
    state: Mapping[str, Any]
    language: str = ""
    progress: Mapping[str, Any] | None = None
    extra: Mapping[str, Any] = dataclasses.field(default_factory=dict)


#: Reads one parsed tool result; ``None`` when it shows no recorded step.
Observer = Callable[[Mapping[str, Any]], "Observation | None"]


def latest_images(
    messages: list[ModelMessage], keep: int = OBSERVATION_IMAGES
) -> list[BinaryContent]:
    """The images of the newest observation in the history (at most ``keep``)."""
    for message in reversed(messages):
        if not isinstance(message, ModelRequest):
            continue
        for part in reversed(message.parts):
            if isinstance(part, UserPromptPart) and isinstance(part.content, list):
                images = [
                    item
                    for item in part.content
                    if isinstance(item, BinaryContent)
                    and item.media_type.startswith("image/")
                ]
                if images:
                    return images[:keep]
    return []


def _read_calls(response: ModelResponse) -> list[ToolCallPart]:
    return [
        p
        for p in response.parts
        if isinstance(p, ToolCallPart) and p.tool_name in READ_TOOLS
    ]


def labeled(response: ModelResponse, label: str) -> ModelResponse:
    """``response`` with a leading text part (kept in the shared history and the transcript)."""
    return dataclasses.replace(response, parts=[TextPart(label), *response.parts])


class BaselineModel(LoggedModel):
    """The worker as the executor; the senior for the method's planner calls; the shared log.

    Subclasses set ``self.t`` (their prompt templates, including ``reads`` and
    ``no_reads``) and implement :meth:`route`, which answers one agent request
    and returns the response the agent receives.
    """

    label_senior_history = False
    #: The ``baseline`` value of the config row.
    name = ""
    #: The key of the method's event rows (``name`` when empty).
    mark_key = ""

    def __init__(
        self,
        worker: Model,
        senior: Model,
        *,
        worker_settings: dict[str, Any] | None = None,
        senior_settings: dict[str, Any] | None = None,
        log_path: Path | None = None,
        task: str = "",
        observe: Observer,
        act_tools: frozenset[str] = frozenset(),
        corpus_path: Callable[[str], bool] | None = None,
        config: Mapping[str, Any] | None = None,
        senior_max_images: int | None = None,
    ) -> None:
        super().__init__(worker)
        if senior_max_images is not None and senior_max_images < 1:
            raise ValueError(
                f"senior_max_images must be positive, got {senior_max_images}"
            )
        #: Newest images a senior request keeps (the escalation senior's cap); None: all.
        self.senior_max_images = senior_max_images
        self.observe = observe
        #: Whether a file-tool path is the memory corpus or the guides (robot-specific).
        self.corpus_path = corpus_path
        #: Tools that act on the robot: only their errors and rejected arguments are action failures.
        self.act_tools = act_tools
        self.senior = senior
        self.worker_settings = worker_settings or {}
        self.senior_settings = senior_settings or {}
        self.log_path = log_path
        self.task = task
        self.requests = 0
        #: Requests the worker answered (a planner's file reads are not executor steps).
        self.worker_steps = 0
        #: Tool call ids of the planner's file reads (their results are not the executor's).
        self.planner_ids: set[str] = set()
        self.last_latency_s = 0.0
        self.last_obs: Observation | None = None
        self.success = False
        self.task_language = ""
        self._scanned = 0
        self._pending = False
        self._signature: tuple | None = None
        self._steps_seen: set[int] = set()
        self._handoff = False
        self._log(
            {
                "config": {
                    "baseline": self.name,
                    "worker": worker.model_name,
                    "senior": senior.model_name,
                    "senior_effort": self.senior_settings.get(
                        "openai_reasoning_effort"
                    ),
                    "task": task,
                    **dict(config or {}),
                    # Only when set, so a row without the cap is the row earlier code wrote.
                    **(
                        {"senior_max_images": senior_max_images}
                        if senior_max_images is not None
                        else {}
                    ),
                }
            }
        )

    # -- the agent's interface -------------------------------------------------

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        self._handoff = False
        response = await self.route(messages, model_settings, model_request_parameters)
        if not self._handoff:
            self.worker_steps += 1
        self.requests += 1
        return response

    async def route(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ModelResponse:
        raise NotImplementedError

    # -- model calls -------------------------------------------------------------

    def fresh_events(self, messages: list[ModelMessage]) -> list[Event]:
        """Skip tool calls already scanned and reads issued by the planner."""
        found = events(messages)
        fresh = [e for e in found[self._scanned :] if e.call_id not in self.planner_ids]
        self._scanned = len(found)
        return fresh

    def observe_change(self, obs: Observation) -> bool:
        """Record the latest observation but count each environment step once."""
        self.last_obs = obs
        self.success = obs.success
        if obs.language:
            self.task_language = obs.language
        if obs.step in self._steps_seen:
            return False
        self._steps_seen.add(obs.step)
        before = self._signature
        self._signature = (
            tuple(obs.state.get("robot0_eef_pos") or ()),
            tuple(obs.state.get("robot0_base_pos") or ()),
            gripper_width(obs.state),
            json.dumps(obs.progress, sort_keys=True, default=str),
            obs.success,
        )
        after = self._signature
        if before is None or before[3:] != after[3:]:
            return True
        for a, b in zip(before[:2], after[:2], strict=True):
            if a and len(a) == len(b) and math.dist(a, b) >= MOVE_M:
                return True
        return (
            before[2] is not None
            and after[2] is not None
            and abs(before[2] - after[2]) >= FINGERS_M
        )

    async def call_worker(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
        *,
        reason: Any = None,
        classify: Any = None,
    ) -> ModelResponse:
        """One executor call; ``classify(response)`` may replace ``reason`` once the reply is known."""
        return await self._call(
            "worker", reason, messages, model_settings, params, classify=classify
        )

    async def planner_turn(
        self,
        call: PlannerCall,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        params: ModelRequestParameters,
    ) -> ModelResponse | str:
        """One senior request of ``call``: the planner's reply text, or its file reads for the agent.

        The request is the shared conversation with the planner prompt and the read
        budget (templates ``reads`` / ``no_reads``) added to the newest request, and
        the agent's parameters with only :data:`READ_TOOLS`. While reads are left, a
        reply with read calls is returned to the agent (labeled :data:`PLANNER_LABEL`,
        other parts dropped) and the call continues at the next request; otherwise the
        reply's text is the planner's answer (read calls then are not executed).
        With ``senior_max_images``, only the newest that many images are sent, as in
        the escalation senior's requests.
        """
        if call.reads_left > 0:
            budget = self.t["reads"].format(reads_left=call.reads_left)
        else:
            budget = self.t["no_reads"]
        reads_allowed = call.reads_left > 0

        def annotate(response: ModelResponse) -> dict[str, Any]:
            reads = _read_calls(response) if reads_allowed else []
            return {**call.extra, "planner_round": call.round, "reads": len(reads)}

        sent = with_note(messages, f"{call.text}\n\n{budget}")
        reads_only = dataclasses.replace(
            params,
            function_tools=[t for t in params.function_tools if t.name in READ_TOOLS],
            output_tools=[],
            allow_text_output=True,
        )
        response = await self._call(
            "senior", call.reason, sent, model_settings, reads_only, annotate=annotate
        )
        call.latency_s += self.last_latency_s
        call.round += 1
        reads = _read_calls(response)
        if reads and reads_allowed:
            call.reads_left -= 1
            self.planner_ids.update(p.tool_call_id for p in reads)
            self._handoff = True
            return dataclasses.replace(
                response, parts=[TextPart(PLANNER_LABEL), *reads]
            )
        return reply_text(response)

    def mark(self, kind: str, **fields: Any) -> None:
        """A method event (no ``request`` key: the call accounting skips it)."""
        self._log({self.mark_key or self.name: kind, "at": self.requests + 1, **fields})


def baseline_model(
    name: str,
    worker: Model,
    senior: Model,
    *,
    worker_settings: dict[str, Any],
    senior_settings: dict[str, Any],
    log_path: Path,
    task: str,
    robot: str = "robocasa",
    senior_max_images: int | None = None,
) -> WrapperModel:
    """The wrapper of ``RPENT_BASELINE=name`` with the robot's frozen prompts and parameters.

    ``RPENT_BRACE_SLO_MS`` sets BRACE's latency SLO (milliseconds; default
    :attr:`rpent.planner.brace.BraceParams.slo_ms`); the config row records it.
    BRACE's progress quantity is the robot's ``progress_scorer(task)`` when the
    robot module has one, else its ``progress_score``. ``cope`` reads
    ``RPENT_COPE_GATE_RETRY`` (:func:`rpent.planner.cope.cope_model`) and
    ``routellm`` ``RPENT_ROUTER_SPEC`` (:func:`rpent.planner.routellm.router_model`).
    ``senior_max_images`` caps the images of every senior request.
    """
    if name not in BASELINES:
        raise ValueError(
            f"RPENT_BASELINE must be one of {list(BASELINES)}, got {name!r}"
        )
    if not task:
        raise ValueError(
            "RPENT_BASELINE needs RPENT_BASELINE_TASK (the task the episode runs)"
        )
    if name == "cope":
        from rpent.planner.cope import cope_model

        return cope_model(
            worker,
            senior,
            worker_settings=worker_settings,
            senior_settings=senior_settings,
            log_path=log_path,
            task=task,
            senior_max_images=senior_max_images,
        )
    if name == "routellm":
        from rpent.planner.routellm import router_model

        return router_model(
            worker,
            senior,
            worker_settings=worker_settings,
            senior_settings=senior_settings,
            log_path=log_path,
            task=task,
            senior_max_images=senior_max_images,
        )
    import importlib

    rb = importlib.import_module(f"robots.{robot}.baselines")
    common = {
        "worker_settings": worker_settings,
        "senior_settings": senior_settings,
        "log_path": log_path,
        "task": task,
        "observe": rb.observe,
        "act_tools": rb.ACT_TOOLS,
        "corpus_path": rb.corpus_path,
        "senior_max_images": senior_max_images,
    }
    if name == "hsp_plan_sens":
        from rpent.planner.hsp_plan import HspPlanSensModel

        return HspPlanSensModel(
            worker, senior, templates=rb.HSP_TEMPLATES, domain=rb.hsp_domain(), **common
        )
    if name == "hsp_plan":
        from rpent.planner.hsp_plan import HspPlanModel

        return HspPlanModel(
            worker, senior, templates=rb.HSP_TEMPLATES, domain=rb.hsp_domain(), **common
        )
    from rpent.planner.brace import BraceModel, BraceParams

    params = BraceParams()
    slo = os.environ.get("RPENT_BRACE_SLO_MS")
    if slo is not None:
        if not slo.isdigit() or not 0 < int(slo) <= MAX_SLO_MS:
            raise ValueError(
                f"RPENT_BRACE_SLO_MS must be whole milliseconds in 1..{MAX_SLO_MS}, got {slo!r}"
            )
        params = dataclasses.replace(params, slo_ms=int(slo))
    scorer = (
        rb.progress_scorer(task)
        if hasattr(rb, "progress_scorer")
        else rb.progress_score
    )
    return BraceModel(
        worker,
        senior,
        templates=rb.BRACE_TEMPLATES,
        scorer=scorer,
        params=params,
        **common,
    )
