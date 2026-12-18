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

"""One hybrid RC-ECC episode: Qwen worker plus GPT-6 senior (rule search and evaluation).

- the call rules (GPT-6 plan turn, check-in every K requests, N consecutive tool
  errors) and the ECC rule's six-rung ladder;
- the environment ``hybrid_cell.sh`` needs (it sources the credentials file itself);
- the escalation evidence check: a finished episode's ``escalation.jsonl`` must
  show the configured plan, K and N;
- the per-episode record: outcome, GPT-6 calls by reason, how often the errors
  trigger fired, Qwen and GPT-6 tokens and list-price cost.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import runner
from scripts.ecc_robocasa.common import read_rows as read_rows

SPLIT = "target"
SENIOR_REASONS = ("plan", "stall", "errors", "checkin", "giveup")
#: The plan turn comes at this request at the latest (``PLAN_FALLBACK_REQUEST``).
PLAN_FALLBACK_REQUEST = 6
#: The Target50 protocol's planner time per episode (the ported cell launcher).
TARGET50_TIMEOUT_S = {"atomic": 1800, "composite_seen": 3600, "composite_unseen": 3600}


@dataclass(frozen=True)
class Rule:
    """When the worker calls GPT-6: plan turn on/off, check-in every K, N errors in a row."""

    plan: bool
    checkin: int
    errors: int

    def __post_init__(self) -> None:
        if not isinstance(self.plan, bool):
            raise ValueError(f"plan must be true/false, got {self.plan!r}")
        for name in ("checkin", "errors"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

    def config_name(self, rung: int) -> str:
        """The rung label of ``scripts/ecc/run_ecc_stage2.py`` (``config_name``), e.g. ``c2_gptplan_K12_N4``."""
        return f"c{rung}_{'gptplan' if self.plan else 'qwenplan'}_K{self.checkin}_N{self.errors}"

    def as_json(self) -> dict[str, Any]:
        """The rule as ``scripts/ecc/run_ecc_stage2.py``'s rule files store it."""
        return {
            "gpt_plan": self.plan,
            "checkin_K": self.checkin,
            "errors_N": self.errors,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> Rule:
        return cls(
            plan=value["gpt_plan"], checkin=value["checkin_K"], errors=value["errors_N"]
        )


#: RoboCasa search order, with check-ins every 12 or 6 worker requests.
LEADER_LADDER = (
    Rule(False, 12, 4),
    Rule(True, 12, 4),
    Rule(False, 6, 4),
    Rule(True, 6, 4),
    Rule(True, 6, 3),
    Rule(True, 6, 2),
)


def parse_ladder(value: Sequence[Any] | None) -> tuple[Rule, ...]:
    """Rungs from the config: ``[{plan = "gpt"|"qwen", checkin = K, errors = N}, ...]``."""
    if not value:
        return LEADER_LADDER
    rungs = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError(f"ladder rung must be a table, got {item!r}")
        plan = item.get("plan")
        if plan in ("gpt", "gpt-6", "GPT-6"):
            plan = True
        elif plan in ("qwen", "Qwen"):
            plan = False
        rungs.append(
            Rule(plan=plan, checkin=item.get("checkin"), errors=item.get("errors"))
        )
    if len(set(rungs)) != len(rungs):
        raise ValueError("ladder rungs repeat a configuration")
    return tuple(rungs)


def model_name(model_id: str) -> str:
    """``openai-chat:qwen3.6-27b`` -> ``qwen3.6-27b`` (the name escalation.jsonl logs)."""
    return model_id.split(":", 1)[1] if ":" in model_id else model_id


# the launcher's environment


def hybrid_env(
    cfg: Mapping[str, Any],
    *,
    split: str,
    try_n: int,
    endpoint: C.Endpoint,
    rule: Rule,
    timeout_s: int,
    parent: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Everything ``hybrid_cell.sh`` needs; it sources the credentials file itself."""
    senior = cfg["senior"]
    if split not in TARGET50_TIMEOUT_S:
        raise ValueError(f"unknown split {split!r}")
    env = runner.launch_env(cfg, endpoint, try_n, parent)
    env.update(
        ECC_RC_PLAN="1" if rule.plan else "0",
        ECC_RC_CHECKIN=str(rule.checkin),
        ECC_RC_ERRORS=str(rule.errors),
        ECC_RC_TIMEOUT_S=str(int(timeout_s)),
    )
    for key in ("stall", "max_vetoes"):
        if key in senior:
            env[f"ECC_RC_{key.upper()}"] = str(senior[key])
    return env


def expected_routing(
    cfg: Mapping[str, Any],
    rule: Rule,
) -> dict[str, Any]:
    """Expected launcher and routing parameters for the recorded run."""
    out: dict[str, Any] = {
        "plan": rule.plan,
        "checkin": rule.checkin,
        "errors": rule.errors,
        "max_share": float(cfg["senior"]["max_share"]),
        "corrections_chars": 0,
        "corrections_sha256": None,
        "worker": model_name(str(cfg["worker"]["model"])),
        "senior": model_name(str(cfg["senior"]["model"])),
    }
    for key in ("stall", "max_vetoes"):
        if key in cfg["senior"]:
            out[key] = cfg["senior"][key]
    return out


def config_row_problems(
    config: Mapping[str, Any], expected: Mapping[str, Any]
) -> list[str]:
    """Differences between the wrapper's config row and the rule the episode was launched with."""
    problems = []
    for key in ("plan", "checkin", "errors", "corrections_chars"):
        if config.get(key) != expected.get(key):
            problems.append(
                f"config row {key}={config.get(key)!r}, expected {expected.get(key)!r}"
            )
    try:
        share = float(config.get("max_share"))
    except (TypeError, ValueError):
        share = -1.0
    if not math.isclose(share, float(expected["max_share"])):
        problems.append(
            f"config row max_share={config.get('max_share')!r}, expected {expected['max_share']}"
        )
    if expected.get("corrections_sha256") != config.get("corrections_sha256"):
        problems.append("config row has unexpected cloud corrections")
    for key in ("worker", "senior"):
        if expected.get(key) and config.get(key) != expected[key]:
            problems.append(
                f"config row {key}={config.get(key)!r}, expected {expected[key]!r}"
            )
    if "max_vetoes" in expected and config.get("max_vetoes") != expected["max_vetoes"]:
        problems.append(
            f"config row max_vetoes={config.get('max_vetoes')!r}, expected {expected['max_vetoes']!r}"
        )
    if config.get("stall") != expected.get("stall"):
        problems.append(
            f"config row stall={config.get('stall')!r}, expected {expected.get('stall')!r}"
        )
    for key in (
        "takeover",
        "vla_takeover",
        "worker_corrections",
        "worker_adaptive_think",
        "time_replan_s",
        "time_replan_clock",
        "stop_verdict",
    ):
        if config.get(key):
            problems.append(f"unexpected archived setting {key}")
    if config.get("plan_memory_chars"):
        problems.append("the plan turn is memory-fed; ECC uses the plain plan turn")
    return problems


def check_escalation(
    path: Path,
    expected: Mapping[str, Any],
    *,
    require_config_row: bool = True,
    result_valid: bool = True,
) -> dict[str, Any]:
    """Check one episode's ``escalation.jsonl`` against the rule it was launched with.

    The wrapper's routing state (planned, senior share, requests since the senior)
    is replayed from the logged requests, so every logged turn is checked against
    the expected plan switch, K and share cap: a check-in after fewer than K worker
    requests, a worker turn where a check-in was due, a plan turn with the plan
    off, no plan turn by request 6 with it on, or a control turn are mismatches.
    The config row (written by the wrapper at construction) must match exactly;
    it is the only record of N. Every senior row must carry the expected
    ``corrections_chars`` (absent when there are none). Episodes that ended
    without a valid result may have no log at all.
    Returns ``{"ok", "problems", "evidence", "counts"}``.
    """
    problems: list[str] = []
    reasons = SENIOR_REASONS
    counts: dict[str, Any] = {
        "requests": 0,
        "worker_calls": 0,
        "worker_errors": 0,
        "senior_calls": 0,
        "senior_errors": 0,
        "senior_by_reason": dict.fromkeys(reasons, 0),
        "errors_trigger": 0,
        "vetoes": 0,
        "after_guidance_calls": 0,
    }
    evidence: dict[str, Any] = {"log": path.is_file(), "config_row": None}
    if not path.is_file():
        if result_valid:
            problems.append(
                "no escalation.jsonl although the episode has a valid result: the senior was off"
            )
        return {
            "ok": not problems,
            "problems": problems,
            "evidence": evidence,
            "counts": counts,
        }
    rows, bad = read_rows(path)
    if bad:
        evidence["unparsable_lines"] = bad
    plan, checkin = bool(expected["plan"]), int(expected["checkin"])
    max_share = float(expected["max_share"])
    want_chars = int(expected.get("corrections_chars") or 0)

    configs = [r["config"] for r in rows if isinstance(r.get("config"), dict)]
    if configs:
        evidence["config_row"] = configs[0]
        if len(configs) != 1:
            problems.append(f"{len(configs)} config rows (one wrapper per episode)")
        problems.extend(config_row_problems(configs[0], expected))
    elif require_config_row:
        problems.append(
            "escalation.jsonl has no config row (core without the config log?)"
        )

    by_request: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        if any(
            k in row for k in ("stop_verdict_from_checkin", "vla_takeover", "takeover")
        ):
            problems.append("log contains an archived intervention")
        if "veto" in row:
            counts["vetoes"] += 1
            if "max_vetoes" in expected and counts["vetoes"] > int(
                expected["max_vetoes"]
            ):
                problems.append(
                    f"veto {counts['vetoes']} at request {row.get('request')} exceeds max_vetoes="
                    f"{expected['max_vetoes']}"
                )
            continue
        role, request = row.get("role"), row.get("request")
        if role is None and ("config" in row or "plan_memory_chars" in row):
            continue
        if role not in ("worker", "senior") or type(request) is not int or request < 1:
            problems.append(f"unexpected role {role!r} or request {request!r}")
            continue
        entry = by_request.setdefault(request, {"worker": [], "senior": []})
        entry[role].append(row)
        failed = "error" in row or bool(row.get("cancelled"))
        if role == "senior":
            counts["senior_errors" if failed else "senior_calls"] += 1
            if not failed and row.get("reason") in reasons:
                counts["senior_by_reason"][row["reason"]] += 1
            if row.get("corrections_chars", 0) != want_chars:
                problems.append(
                    f"senior request {request}: corrections_chars "
                    f"{row.get('corrections_chars', 0)}, expected {want_chars}"
                )
            if expected.get("senior") and row.get("model") != expected["senior"]:
                problems.append(
                    f"senior request {request} went to model {row.get('model')!r}"
                )
        else:
            counts["worker_errors" if failed else "worker_calls"] += 1
            if str(row.get("reason") or "").startswith("after_"):
                counts["after_guidance_calls"] += 1
            if expected.get("worker") and row.get("model") != expected["worker"]:
                problems.append(
                    f"worker request {request} went to model {row.get('model')!r}"
                )
    counts["errors_trigger"] = counts["senior_by_reason"]["errors"]
    counts["requests"] = max(by_request) if by_request else 0

    planned, seniors, since = not plan, 0, 0
    k_low, k_high, plan_at = 0, None, None
    numbers = sorted(by_request)
    missing = sorted(set(range(1, counts["requests"] + 1)) - set(numbers))
    if missing:
        problems.append(f"requests missing from the log: {missing[:10]}")

    def worker_turn(request: int, capped: bool) -> None:
        nonlocal k_low
        if not planned:
            if plan and request >= PLAN_FALLBACK_REQUEST:
                problems.append(
                    f"no plan turn by request {request} although the plan turn is on"
                )
            return
        if capped:
            return
        if since >= checkin:
            problems.append(
                f"request {request}: {since} worker requests since the senior and below the "
                f"share cap, but no check-in (K={checkin})"
            )
        k_low = max(k_low, since + 1)

    for request in numbers:
        entry = by_request[request]
        after_senior = int(any(w.get("counts_toward_checkin") for w in entry["worker"]))
        capped = seniors >= max_share * request
        plain = [w for w in entry["worker"] if not w.get("reason")]
        after = [w["reason"] for w in entry["worker"] if w.get("reason")]
        if len(plain) > 1 or len(entry["senior"]) > 1 or len(after) > 1:
            problems.append(f"duplicate calls at request {request}")
        if after and (
            not entry["senior"]
            or after[0] != f"after_{entry['senior'][0].get('reason')}"
        ):
            problems.append(f"unexpected worker handoff at request {request}")
        if entry["senior"]:
            senior = entry["senior"][0]
            reason = senior.get("reason")
            if reason == "plan":
                if not plan:
                    problems.append(
                        f"plan turn at request {request} although the plan turn is off"
                    )
                elif planned:
                    problems.append(f"second plan turn at request {request}")
                plan_at = request
            elif reason == "giveup":
                worker_turn(request, capped)  # the trigger chose the worker first
            elif reason in ("stall", "errors", "checkin"):
                if not planned:
                    problems.append(
                        f"{reason} turn at request {request} before the plan turn"
                    )
                if capped:
                    problems.append(
                        f"{reason} turn at request {request} above the share cap {max_share}"
                    )
                if reason == "stall" and expected.get("stall") == "off":
                    problems.append(
                        f"stall turn at request {request} with the stall trigger off"
                    )
                if reason == "checkin":
                    if since < checkin:
                        problems.append(
                            f"check-in at request {request} after {since} worker requests (K={checkin})"
                        )
                    k_high = since if k_high is None else min(k_high, since)
            else:
                problems.append(
                    f"senior turn with reason {reason!r} at request {request}"
                )
            if "error" in senior or senior.get("cancelled"):
                break  # the senior call failed: the episode ended here
            seniors += 1
            since = after_senior
            planned = True
        elif plain:
            worker_turn(request, capped)
            if "error" in plain[0] or plain[0].get("cancelled"):
                break
            since += 1
    evidence.update(
        plan_turn_at=plan_at,
        checkin_bounds=[k_low, k_high],
        checkin_gaps_seen=k_high is not None,
    )
    return {
        "ok": not problems,
        "problems": problems,
        "evidence": evidence,
        "counts": counts,
    }


# the episode record


def transcript_summary(try_dir: Path) -> dict[str, Any]:
    """Finish status and turns from RPent's transcript (empty after a planner timeout)."""
    out: dict[str, Any] = {"finish_status": None, "turns": None}
    for path in sorted(try_dir.glob("transcript_*.json")):
        record = C.read_json(path, {}) or {}
        finish = record.get("finish") if isinstance(record.get("finish"), dict) else {}
        stats = record.get("stats") if isinstance(record.get("stats"), dict) else {}
        out["finish_status"] = finish.get("status")
        out["finish_summary"] = str(finish.get("summary") or "")[:600] or None
        out["turns"] = stats.get("turns_used")
    if out["turns"] is None:
        try:
            text = (try_dir / "run.log").read_text(errors="replace")
            out["turns"] = len(re.findall(r"=== turn \d+/\d+ ===", text)) or None
        except OSError:
            pass
    return out


def episode_record(
    try_dir: Path,
    check: Mapping[str, Any],
    *,
    final: Mapping[str, Any],
    usage: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply the scheduler's verdict even if the simulator reported success."""
    outcome = C.read_outcome(try_dir)
    counts = check.get("counts") or {}
    return {
        "valid": final["class"] == "valid",
        "success": bool(final.get("success")) if final["class"] == "valid" else None,
        "termination_reason": outcome.get("termination_reason"),
        "elapsed_s": outcome.get("elapsed_s"),
        **transcript_summary(try_dir),
        "requests": counts.get("requests", 0),
        "gpt_calls": counts.get("senior_calls", 0),
        "gpt_calls_by_reason": counts.get("senior_by_reason", {}),
        "gpt_errors": counts.get("senior_errors", 0),
        "errors_trigger": counts.get("errors_trigger", 0),
        "vetoes": counts.get("vetoes", 0),
        # Only for a baseline arm (baseline_evidence.check): the method's replayed events.
        **({"baseline": counts["baseline"]} if "baseline" in counts else {}),
        "qwen": {
            "calls": usage.get("worker_calls", 0),
            "input_tokens": usage.get("worker_in", 0),
            "output_tokens": usage.get("worker_out", 0),
            "usd": round(float(usage.get("worker_usd") or 0.0), 4),
        },
        "gpt6": {
            "calls": usage.get("senior_calls", 0),
            "input_tokens": usage.get("senior_in", 0),
            "cached_input_tokens": usage.get("senior_cached", 0),
            "output_tokens": usage.get("senior_out", 0),
            "usd": round(float(usage.get("senior_usd") or 0.0), 4),
        },
        "usd": round(float(usage.get("usd") or 0.0), 4),
        "usage_source": usage.get("source"),
        "evidence": {
            "ok": check.get("ok"),
            "problems": list(check.get("problems") or [])[:20],
            **(check.get("evidence") or {}),
        },
    }


def read_config_row(try_dir: Path) -> dict[str, Any] | None:
    rows, _ = read_rows(try_dir / "escalation.jsonl")
    return next((r["config"] for r in rows if isinstance(r.get("config"), dict)), None)


class RoutingScheduler(C.Scheduler):
    """Check each active routing configuration as soon as the log is available."""

    stop_on_mismatch = True

    def check_launch(self, job: C.Job, last: dict[str, Any]) -> None:
        try:
            check = self.stage.evidence(job, last["n"], last["usage"])
        except Exception as exc:  # noqa: BLE001 - unreadable evidence fails the check
            check = {
                "ok": False,
                "problems": [f"evidence check failed: {type(exc).__name__}: {exc}"],
                "counts": {},
            }
        last["evidence"] = check
        if not check["ok"]:
            self._mismatch(
                job.job_id,
                last,
                check["problems"],
                "finished launch",
                stop=self.stop_on_mismatch,
            )

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._config_checked: set[str] = set()

    def poll(self) -> None:
        super().poll()
        stop = self.stop_on_mismatch
        for job_id, last in self.running(self.all_states()):
            if last["dir"] in self._config_checked or last.get("status") != "running":
                continue
            try:
                problems = self.stage.config_row_problems(
                    self.jobs[job_id], Path(last["dir"])
                )
            except Exception as exc:  # noqa: BLE001 - checked again when the launch ends
                self.log(
                    {
                        "event": "config_row_unreadable",
                        "job": job_id,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            if problems is None:
                continue
            self._config_checked.add(last["dir"])
            if problems:
                self._mismatch(
                    job_id,
                    last,
                    problems,
                    "config row of a running launch",
                    stop=stop,
                )
                if stop and last.get("pid") and C.pid_alive(int(last["pid"])):
                    C.kill_group(
                        int(last["pid"]), grace_s=float(self.sched["kill_grace_s"])
                    )
