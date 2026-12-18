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

"""Configuration, budgets and experiment identity for the reflection stage."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import hybrid_episode as H
from scripts.ecc_robocasa import reflect as R

REPO_ROOT = Path(__file__).resolve().parents[2]


STAGE = "s3"
PRODUCT_SCHEMA = "rc-ecc-s3-product/1"
#: Target50 cells (atomic 1-10, composite 1-5) and stage 1's seed 0 are never RSI scenes.
RESERVED_SEEDS = frozenset(range(0, 11))

S3_DEFAULTS: dict[str, Any] = {
    "seed": 12,
    "sessions": R.SESSIONS,
    "attempts_per_session": R.ATTEMPTS,
    # true: a session's attempts run at once with the session's memory, reflected on in order after it
    "parallel_attempts": False,
    "tasks": [],  # empty: all 50 Target50 tasks in manifest order
    "s1_product": "",  # <runs>/s1_full/product (verified with stage1.verify)
    # The frozen stage-2 product folder (<S2 run>/product), verified with stage2.verify; or, for
    # smokes only, s2_rules: a folder of <Task>.json rule files (run_ecc_stage2's schema), recorded as unfrozen.
    "s2_product": "",
    "s2_rules": "",
    "s2_rule_name": "{task}.json",
    "timeout_s_by_split": {},  # default: the Target50 protocol (atomic 1800 s, composite 3600 s)
    "infra_retries": 2,  # relaunches of one episode after an invalid result
    "render_retries": 6,  # relaunches of one episode after rendered noise
    # Runaway guard over episodes and reflections (0: scheduler.cost_ceiling_usd).
    "cost_ceiling_usd": 0,
    "launcher": [],  # episode launcher argv prefix (default: hybrid_cell.sh, as stage 2)
    # run_ecc_stage3's module constants (MAX_ENTRIES, FIELD_CHARS, FAILS_TO_DROP, CONTEXT_*)
    "max_entries": 8,
    "field_chars": 500,
    "fails_to_drop": 2,
    "context_before": 3,
    "context_after": 6,
    "interventions_chars": 40000,
    "summary_chars": 600,
    "reflection": {
        "model": "",  # default: senior.model (the senior's GPT-6)
        "reasoning_effort": "",  # default: senior.reasoning_effort (low)
        "max_output_tokens": 8192,
        "timeout_s": 900,  # one call, the client's retries included
        "empty_retries": 3,  # requests again after a reply without text
        "max_calls": 3,  # calls per episode before the run stops (errors, not refusals)
        "retry_delay_s": 120,
        "max_parallel": 16,
        "cmd": [],  # default: reflect_call.sh
    },
}
#: stage3 keys that define the experiment (paths, caps and launch commands do not).
EXPERIMENT_KEYS = (
    "seed",
    "sessions",
    "attempts_per_session",
    "timeout_s_by_split",
    "max_entries",
    "field_chars",
    "fails_to_drop",
    "context_before",
    "context_after",
    "interventions_chars",
    "summary_chars",
)
REFLECTION_EXPERIMENT_KEYS = (
    "model",
    "reasoning_effort",
    "max_output_tokens",
    "empty_retries",
)
#: Stage 3 v2's switches and their defaults (the stage 3 above). They are read with these
#: defaults instead of being merged into the config, so a config without them loads, hashes
#: and snapshots exactly as before; each one is part of the experiment only when it differs.
V2_DEFAULTS: dict[str, Any] = {
    "session_seeds": [],  # []: every session on stage3.seed; else one seed per session
    "scene_free": False,  # scene-independent entries: prompt, check, one rewrite request
    "scene_free_allowed_numbers": [],  # task-level constants exempt from the decimals rule
    "cross_scene_verify": False,  # verified only by a success on another seed than the text's
    "stop_rule": "first_success",  # or "cross_scene"
    "unneeded_sessions": 2,  # cross_scene stop: all-success sessions in a row without GPT-6
}
STOP_RULES = ("first_success", "cross_scene")
#: Why a task stopped under stop_rule "cross_scene" (record.json ``stop_reason``).
STOP_REASONS = ("verified", "no_correction_needed", "budget", "infra_exhausted")


def v2_settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The stage-3 v2 switches of ``cfg`` with their defaults filled in."""
    s3 = cfg["stage3"]
    return {k: copy.deepcopy(s3.get(k, d)) for k, d in V2_DEFAULTS.items()}


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


def load_config(path: Path | str) -> dict[str, Any]:
    """The common config plus the ``[stage3]`` section's defaults, validated."""
    cfg = C.load_config(path)
    cfg["stage3"] = C._deep_merge(S3_DEFAULTS, cfg.get("stage3") or {})
    s3 = cfg["stage3"]
    code_dir = cfg["paths"].get("code_dir") or str(REPO_ROOT)
    if not s3["launcher"]:
        s3["launcher"] = ["bash", "{code_dir}/scripts/ecc_robocasa/hybrid_cell.sh"]
    if not s3["reflection"]["cmd"]:
        s3["reflection"]["cmd"] = [
            "bash",
            "{code_dir}/scripts/ecc_robocasa/reflect_call.sh",
        ]
    for key in ("launcher",):
        s3[key] = [str(x).replace("{code_dir}", code_dir) for x in s3[key]]
    s3["reflection"]["cmd"] = [
        str(x).replace("{code_dir}", code_dir) for x in s3["reflection"]["cmd"]
    ]
    for key in ("s1_product", "s2_product", "s2_rules"):
        if isinstance(s3[key], str) and s3[key].startswith("~"):
            s3[key] = str(Path(s3[key]).expanduser())
    validate(cfg)
    return cfg


def validate(cfg: Mapping[str, Any]) -> None:
    s3 = cfg["stage3"]
    seed = s3["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("stage3.seed must be a nonnegative integer")
    s2_seed = int((cfg.get("stage2") or {}).get("seed", 11))
    if seed in RESERVED_SEEDS or seed == s2_seed:
        raise ValueError(
            f"stage3.seed {seed} is a Target50 cell, stage 1's seed or stage 2's seed "
            f"({s2_seed}); stage 3 explores its own seed (12)"
        )
    for key in ("sessions", "attempts_per_session"):
        if not isinstance(s3[key], int) or s3[key] < 1:
            raise ValueError(f"stage3.{key} must be a positive integer")
    if not isinstance(s3["parallel_attempts"], bool):
        raise ValueError("stage3.parallel_attempts must be true or false")
    for key in ("infra_retries", "render_retries"):
        if not isinstance(s3[key], int) or s3[key] < 0:
            raise ValueError(f"stage3.{key} must be a nonnegative integer")
    R.Settings.from_config(s3)
    refl = s3["reflection"]
    for key in ("timeout_s", "max_calls", "max_parallel", "max_output_tokens"):
        if not isinstance(refl[key], int) or refl[key] < 1:
            raise ValueError(f"stage3.reflection.{key} must be a positive integer")
    for split, value in (s3["timeout_s_by_split"] or {}).items():
        if split not in H.TARGET50_TIMEOUT_S or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"stage3.timeout_s_by_split: bad entry {split} = {value!r}"
            )
    validate_v2(cfg, s2_seed)


def validate_v2(cfg: Mapping[str, Any], s2_seed: int) -> None:
    """The stage-3 v2 switches: types, the session seeds and the switches they need."""
    s3, v2 = cfg["stage3"], v2_settings(cfg)
    seeds = v2["session_seeds"]
    if not isinstance(seeds, list) or any(
        not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in seeds
    ):
        raise ValueError("stage3.session_seeds must be a list of nonnegative integers")
    if seeds:
        if len(seeds) != s3["sessions"]:
            raise ValueError(
                f"stage3.session_seeds has {len(seeds)} seeds for {s3['sessions']} sessions"
            )
        if len(set(seeds)) != len(seeds):
            raise ValueError(
                "stage3.session_seeds must be distinct (one scene per session)"
            )
        if seeds[0] != s3["seed"]:
            raise ValueError(
                f"stage3.session_seeds[0] ({seeds[0]}) must equal stage3.seed ({s3['seed']})"
            )
        s1_seed = int((cfg.get("stage1") or {}).get("seed", 0))
        bad = sorted(set(seeds) & (RESERVED_SEEDS | {s1_seed, s2_seed}))
        if bad:
            raise ValueError(
                f"stage3.session_seeds {bad}: Target50 cells (atomic 1-10, composite 1-5), stage 1's "
                f"seed ({s1_seed}) and stage 2's seed ({s2_seed}) are never stage-3 scenes"
            )
    for key in ("scene_free", "cross_scene_verify"):
        if not isinstance(v2[key], bool):
            raise ValueError(f"stage3.{key} must be true or false")
    allowed = v2["scene_free_allowed_numbers"]
    if not isinstance(allowed, list) or any(
        not isinstance(x, str) or not re.fullmatch(r"-?\d+(?:\.\d+)?", x)
        for x in allowed
    ):
        raise ValueError(
            'stage3.scene_free_allowed_numbers must be a list of numbers as strings, e.g. ["0.95"]'
        )
    if v2["cross_scene_verify"] and len(set(seeds)) < 2:
        raise ValueError(
            "stage3.cross_scene_verify needs stage3.session_seeds (one seed per session): on one "
            "scene no entry could be verified on another"
        )
    if v2["stop_rule"] not in STOP_RULES:
        raise ValueError(f"stage3.stop_rule must be one of {list(STOP_RULES)}")
    if v2["stop_rule"] == "cross_scene" and not v2["cross_scene_verify"]:
        raise ValueError(
            'stage3.stop_rule = "cross_scene" needs stage3.cross_scene_verify'
        )
    n = v2["unneeded_sessions"]
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= s3["sessions"]:
        raise ValueError(
            "stage3.unneeded_sessions must be an integer from 1 to stage3.sessions"
        )


def budget(cfg: Mapping[str, Any]) -> int:
    s3 = cfg["stage3"]
    return int(s3["sessions"]) * int(s3["attempts_per_session"])


def timeout_for(cfg: Mapping[str, Any], split: str) -> int:
    return int(
        {**H.TARGET50_TIMEOUT_S, **(cfg["stage3"]["timeout_s_by_split"] or {})}[split]
    )


def reflection_model(cfg: Mapping[str, Any]) -> tuple[str, str]:
    refl = cfg["stage3"]["reflection"]
    return (
        str(refl["model"] or cfg["senior"]["model"]),
        str(refl["reasoning_effort"] or cfg["senior"]["reasoning_effort"]),
    )


def experiment_settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The ``[stage3]`` values that define the experiment.

    ``parallel_attempts`` is listed only when on, and stage 3 v2's switches
    only when they differ from their defaults, so a run without them has the
    settings and hash it had before the switches existed.
    """
    s3 = cfg["stage3"]
    out = {k: s3[k] for k in EXPERIMENT_KEYS}
    if s3["parallel_attempts"]:
        out["parallel_attempts"] = True
    out.update({k: v for k, v in v2_settings(cfg).items() if v != V2_DEFAULTS[k]})
    return out


def experiment_hash(cfg: Mapping[str, Any]) -> str:
    s3 = cfg["stage3"]
    return C.canonical_hash(
        {
            "worker": cfg["worker"],
            # K comes from the task's rule, not senior.checkin.
            "senior": {k: v for k, v in cfg["senior"].items() if k != "checkin"},
            "episode": cfg["episode"],
            "stage3": experiment_settings(cfg),
            "reflection": {k: s3["reflection"][k] for k in REFLECTION_EXPERIMENT_KEYS},
        }
    )


def settings(cfg: Mapping[str, Any]) -> R.Settings:
    return R.Settings.from_config(cfg["stage3"])


def senior_usd(usage: Mapping[str, Any] | None, pricing: Mapping[str, float]) -> float:
    """List price of one GPT-6 reply's usage (the senior's prices)."""
    if not usage:
        return 0.0
    cached = int(usage.get("cached_input_tokens") or 0)
    return (
        (int(usage.get("input_tokens") or 0) - cached)
        * pricing["senior_input_per_mtok"]
        + cached * pricing["senior_cached_input_per_mtok"]
        + int(usage.get("output_tokens") or 0) * pricing["senior_output_per_mtok"]
    ) / 1e6
