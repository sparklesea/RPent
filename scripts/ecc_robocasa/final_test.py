#!/usr/bin/env python3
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

"""Evaluate Target50 planners on held-out seeds.

Use example-config to generate the arm definitions. The default plan command
checks the frozen memory, rules and launcher before run --go starts workers.
Each task, seed and repetition forms a paired cell across the chosen arms.
The score command reads completed records without starting a simulator.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rpent.planner.tool_results import (  # noqa: E402
    result_object,
    tool_failed,
    transcript_value,
)
from scripts.ecc_robocasa import baseline_evidence as BE  # noqa: E402
from scripts.ecc_robocasa import common as C  # noqa: E402
from scripts.ecc_robocasa import cope_evidence as CE  # noqa: E402
from scripts.ecc_robocasa import hybrid_episode as HE  # noqa: E402
from scripts.ecc_robocasa import runner  # noqa: E402
from scripts.ecc_robocasa import stage1 as S1  # noqa: E402
from scripts.ecc_robocasa.scoring import (  # noqa: E402, F401
    _num,
    arm_summary,
    baseline_summary,
    binom_two_sided,
    bootstrap_ci,
    format_score,
    paired,
    score,
    scored,
    sign_flip_test,
    task_weighted,
)

STAGE = "final_test"
SPLIT = S1.SPLIT  # RoboCasa environment split of every Target50 cell
#: The launcher switch a Qwen-alone arm needs (the Target50 launcher's ABL_ESCALATION=0).
QWEN_SWITCH = "ECC_RC_ESCALATION"
#: The launcher switch a GPT-6-alone arm needs (with QWEN_SWITCH=0).
ALONE_SWITCH = "ECC_RC_SENIOR_ALONE"
#: Images per request of a GPT-6-alone arm: the senior's cap (the gateway rejects 64-80).
GPT6_MAX_IMAGES = 40
#: Planner types without the escalation wrapper.
ALONE_PLANNERS = ("qwen", "gpt6")
#: What RPent logs when the image cap and the reasoning-id switch are on (rpent/planner/api_loop.py).
IMAGE_CAP_LOG = "history images: at most {n} per request (RPENT_MAX_HISTORY_IMAGES)"
NO_IDS_LOG = "earlier response item ids are not sent back (RPENT_SEND_REASONING_IDS=0)"

FT_DEFAULTS: dict[str, Any] = {
    "seeds": [1, 2],
    "repeats": 2,
    "tasks": [],  # empty: all 50 Target50 tasks in manifest order
    "run_arms": [],  # empty: every arm in [final_test.arms]
    "order_seed": 20261027,
    "cell_order": "seed_major",  # or "shuffled"
    "timeout_s_by_split": {},  # default: the Target50 manifest (atomic 1800 s, composite 3600 s)
    "infra_retries": 2,
    "render_retries": 6,
    "evidence_policy": "stop",  # stop | warn
    "require_config_row": True,  # the escalation log's config row is the only record of N
    "launcher": [],  # episode launcher argv prefix (default: hybrid_cell.sh, as in stage 2)
    "products": {"s1": "", "s2": "", "s2_rules": ""},
    "s2_rule_name": "{task}.json",
    "allow_off_ladder_rules": False,
    "allow_product_mismatch": False,
    "endpoints": [],  # replaces [[endpoints]] for this stage when set
    "scheduler": {},  # overrides of [scheduler] for this stage
    "pairs": [],
    "permutations": 100000,
    "bootstrap": 10000,
    "stats_seed": 1,
    "arms": {},
}
#: final_test keys that define the experiment: the run keeps the values it was created with.
FT_EXPERIMENT_KEYS = (
    "seeds",
    "repeats",
    "tasks",
    "run_arms",
    "order_seed",
    "cell_order",
    "timeout_s_by_split",
    "s2_rule_name",
    "allow_off_ladder_rules",
    "allow_product_mismatch",
    "arms",
)
ARM_KEYS = {
    "planner",
    "memory",
    "rule",
    "plan",
    "checkin",
    "errors",
    "corrections",
    "note",
    "max_images",
    "reasoning_ids",
    "slo_ms",
    "gate_retry",
    "router_spec",
    "router_spec_sha256",
}
#: The keys a baseline arm may set besides ``planner``, ``memory``, ``corrections`` and ``note``.
BASELINE_ARM_KEYS = {
    "hsp_plan": (),
    "hsp_plan_sens": (),
    "brace": ("slo_ms",),
    "cope": ("gate_retry",),
    "routellm": ("router_spec", "router_spec_sha256"),
}
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,39}")

EXAMPLE_CONFIG = """\
# RC-ECC final test (scripts/ecc_robocasa/final_test.py). Add to the stage 2 config, outside the repository.
[final_test]
seeds = [1, 2]                     # held-out Target50 seeds (S1 explored seed 0, S2 seed 11)
repeats = 2                        # episodes per (task, seed) per arm
tasks = []                         # empty: all 50 Target50 tasks
run_arms = ["s2_rules"]   # which defined arms run (empty: all defined)
order_seed = 20261027              # seeded arm order within every cell
cell_order = "seed_major"          # seed 1 of every task first, then seed 2, ... ("shuffled": seeded)
# timeout_s_by_split = { atomic = 1800, composite_seen = 3600, composite_unseen = 3600 }   # default: Target50
infra_retries = 2                  # relaunches after an invalid result (never counted as a failure)
render_retries = 6
evidence_policy = "stop"           # a launch whose escalation log does not match its arm stops new launches
pairs = []
# launcher = ["bash", "/path/to/RPent/scripts/ecc_robocasa/hybrid_cell.sh"]   # the default

[final_test.products]              # frozen products; each must pass its stage's verify
s1 = "/path/to/robocasa/ecc/s1_full/product"    # corpus/ (memory "s1")
s2 = "/path/to/robocasa/ecc/s2_full/product"    # rules/<Task>.json (rule "s2"), searched on this S1 corpus
[final_test.scheduler]             # overrides of [scheduler] for this stage
cost_ceiling_usd = 1500

[final_test.arms.s2_rules]         # stage-2 rule, stage-1 memory, no corrections
planner = "hybrid"
memory = "s1"
rule = "s2"
[final_test.arms.base_hybrid]      # the Target50 base arm: GPT-6 plan, check-in every 5, cloud memory
planner = "hybrid"
memory = "cloud"
rule = "fixed"
plan = true
checkin = 5
errors = 2

[final_test.arms.qwen_only]        # Qwen alone with the cloud memory (the Target50 Qwen-only arm)
planner = "qwen"
memory = "cloud"

# [final_test.arms.gpt6_only]      # GPT-6 (senior.model at senior.reasoning_effort) on every turn, cloud memory
# planner = "gpt6"
# memory = "cloud"
# max_images = 40                  # images per request (the gateway rejects 64-80); the senior's cap
# reasoning_ids = false            # send no ids of earlier response items, as the senior's requests

[final_test.arms.gpt6_plan_k12]    # ladder rung 2 for every task
planner = "hybrid"
memory = "s1"
rule = "fixed"
plan = true
checkin = 12
errors = 4
"""


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


def load_config(path: Path | str) -> dict[str, Any]:
    """The shared config (``common.load_config``) with a validated ``final_test`` section."""
    cfg = C.load_config(path)
    cfg["final_test"] = C._deep_merge(FT_DEFAULTS, cfg.get("final_test") or {})
    ft = cfg["final_test"]
    for key, value in ft["products"].items():
        if isinstance(value, str) and value.startswith("~"):
            ft["products"][key] = str(Path(value).expanduser())
    validate_final_test(cfg)
    return cfg


def validate_arm(name: str, arm: Mapping[str, Any]) -> None:
    """Refuse an arm whose keys do not describe exactly one planner configuration."""
    if not NAME_RE.fullmatch(name) or "__" in name:
        raise ValueError(
            f"arm name {name!r}: letters, digits, '_', '.', '-' (no '__'), at most 40"
        )
    unknown = set(arm) - ARM_KEYS
    if unknown:
        raise ValueError(f"arm {name}: unknown keys {sorted(unknown)}")
    planner = arm.get("planner")
    if planner not in ("hybrid", *ALONE_PLANNERS, *BE.BASELINE_PLANNERS):
        raise ValueError(
            f"arm {name}: planner must be one of "
            f"{['hybrid', *ALONE_PLANNERS, *BE.BASELINE_PLANNERS]}"
        )
    if planner in BE.BASELINE_PLANNERS:
        own = {"planner", "memory", "corrections", "note", *BASELINE_ARM_KEYS[planner]}
        extra = sorted(set(arm) - own)
        if extra or arm.get("corrections", "none") != "none":
            raise ValueError(
                f"arm {name}: a {planner} arm routes by its own method: memory and "
                f"{list(BASELINE_ARM_KEYS[planner]) or 'nothing else'} only "
                f"(no {extra or ['corrections']})"
            )
        validate_baseline_arm(name, planner, arm)
    alone_keys = sorted(k for k in ("max_images", "reasoning_ids") if k in arm)
    if planner != "gpt6" and alone_keys:
        raise ValueError(f"arm {name}: {alone_keys} apply to a GPT-6-alone arm only")
    images = arm.get("max_images", GPT6_MAX_IMAGES)
    if not isinstance(images, int) or isinstance(images, bool) or images < 1:
        raise ValueError(f"arm {name}: max_images must be a positive integer")
    if not isinstance(arm.get("reasoning_ids", False), bool):
        raise ValueError(f"arm {name}: reasoning_ids must be true or false")
    memory = arm.get("memory")
    if not isinstance(memory, str) or not (
        memory in ("s1", "cloud") or os.path.isabs(memory)
    ):
        raise ValueError(
            f"arm {name}: memory must be 's1', 'cloud' or an absolute corpus path"
        )
    if arm.get("corrections", "none") != "none":
        raise ValueError(f"arm {name}: Stage 3 corrections require revision 0780c23")
    if planner in BE.BASELINE_PLANNERS:
        return
    fixed = sorted(k for k in ("plan", "checkin", "errors") if k in arm)
    if planner in ALONE_PLANNERS:
        if "rule" in arm or fixed:
            who = "Qwen-alone" if planner == "qwen" else "GPT-6-alone"
            raise ValueError(
                f"arm {name}: a {who} arm has no senior: no rule, plan/checkin/errors or corrections"
            )
        return
    if arm.get("rule") == "s2":
        if fixed:
            raise ValueError(
                f"arm {name}: rule 's2' takes plan, K and N from each task's rule; drop {fixed}"
            )
    elif arm.get("rule") == "fixed":
        if fixed != ["checkin", "errors", "plan"]:
            raise ValueError(f"arm {name}: rule 'fixed' needs plan, checkin and errors")
        HE.Rule(
            plan=arm["plan"], checkin=arm["checkin"], errors=arm["errors"]
        )  # validates
    else:
        raise ValueError(f"arm {name}: a hybrid arm needs rule 's2' or 'fixed'")


def validate_baseline_arm(name: str, planner: str, arm: Mapping[str, Any]) -> None:
    """A baseline arm's method keys: BRACE's SLO, COPE's gate retry, RouteLLM's router spec."""
    from rpent.planner.baselines import MAX_SLO_MS

    slo = arm.get("slo_ms", 1)
    if not isinstance(slo, int) or isinstance(slo, bool) or not 0 < slo <= MAX_SLO_MS:
        raise ValueError(
            f"arm {name}: slo_ms must be whole milliseconds in 1..{MAX_SLO_MS}"
        )
    if planner == "cope" and arm.get("gate_retry") not in ("wrapper", "none"):
        raise ValueError(
            f"arm {name}: a cope arm needs gate_retry 'wrapper' or 'none' (no default)"
        )
    if planner == "routellm":
        spec, digest = arm.get("router_spec"), arm.get("router_spec_sha256")
        if not isinstance(spec, str) or not os.path.isabs(spec):
            raise ValueError(
                f"arm {name}: a routellm arm needs router_spec, an absolute path"
            )
        if not isinstance(digest, str) or (
            digest and not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise ValueError(
                f"arm {name}: router_spec_sha256 must be the spec file's sha256 "
                "(empty until the spec exists: run refuses)"
            )


def routellm_problems(knobs: Mapping[str, Any]) -> list[str]:
    """Why a RouteLLM job cannot launch: its router spec file missing, changed or not implemented."""
    base = knobs.get("baseline") or {}
    if base.get("name") != "routellm":
        return []
    want, path = base.get("router_spec_sha256"), base.get("router_spec")
    if not want:
        return [
            f"router spec {path}: no router_spec_sha256 in the arm (the spec is not frozen)"
        ]
    if not path or not Path(path).is_file():
        return [f"router spec {path} does not exist"]
    got = C.sha256_file(Path(path))
    if got != want:
        return [f"router spec {path} has sha256 {got}, the arm froze {want}"]
    try:
        from rpent.planner import routellm

        spec, _ = routellm.load_router_spec(path)
        routellm.decision_for(spec)
    except Exception as exc:  # noqa: BLE001 - reported as the refusal reason
        return [f"router spec {path}: {exc}"]
    if spec.get("decision") != base.get("decision"):
        return [
            f"router spec {path} names decision {spec.get('decision')!r}, the knobs {base.get('decision')!r}"
        ]
    return []


def validate_final_test(cfg: Mapping[str, Any]) -> None:
    ft = cfg["final_test"]
    seeds = ft["seeds"]
    if (
        not isinstance(seeds, list)
        or not seeds
        or not all(
            isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in seeds
        )
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError(
            "final_test.seeds must be a list of distinct nonnegative integers"
        )
    if 0 in seeds:
        raise ValueError(
            "final_test.seeds must not contain 0: stage 1 explored seed 0's scenes"
        )
    if (
        not isinstance(ft["repeats"], int)
        or isinstance(ft["repeats"], bool)
        or ft["repeats"] < 1
    ):
        raise ValueError("final_test.repeats must be a positive integer")
    if ft["cell_order"] not in ("seed_major", "shuffled"):
        raise ValueError("final_test.cell_order must be 'seed_major' or 'shuffled'")
    if ft["evidence_policy"] not in ("stop", "warn"):
        raise ValueError("final_test.evidence_policy must be 'stop' or 'warn'")
    for key in ("infra_retries", "render_retries"):
        if not isinstance(ft[key], int) or ft[key] < 0:
            raise ValueError(f"final_test.{key} must be a nonnegative integer")
    if ft.get("s2_products") or ft.get("share_own_gpus"):
        raise ValueError(
            "Named search products and sharing busy GPUs require revision 0780c23"
        )
    unknown_splits = set(ft["timeout_s_by_split"]) - set(C.SPLITS)
    if unknown_splits:
        raise ValueError(
            f"final_test.timeout_s_by_split: unknown splits {sorted(unknown_splits)}"
        )
    arms = ft["arms"]
    if not isinstance(arms, Mapping):
        raise ValueError("final_test.arms must be a table of arm tables")
    for name, arm in arms.items():
        validate_arm(name, arm)
    unknown = [a for a in ft["run_arms"] if a not in arms]
    if unknown:
        raise ValueError(f"final_test.run_arms names undefined arms {unknown}")
    for pair in ft["pairs"]:
        if not (
            isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0] != pair[1]
        ) or not all(a in arms for a in pair):
            raise ValueError(
                f"final_test.pairs: {pair!r} is not two different defined arms"
            )


def stage_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The config this stage runs with: ``final_test.scheduler`` and ``.endpoints`` applied."""
    out = copy.deepcopy(dict(cfg))
    ft = out["final_test"]
    out["scheduler"] = C._deep_merge(out["scheduler"], ft["scheduler"])
    if ft["endpoints"]:
        out["endpoints"] = copy.deepcopy(ft["endpoints"])
    C.validate_config(out)
    return out


def cell_argv(cfg: Mapping[str, Any]) -> list[str]:
    code = cfg["paths"].get("code_dir") or str(REPO_ROOT)
    argv = cfg["final_test"]["launcher"] or [
        "bash",
        "{code_dir}/scripts/ecc_robocasa/hybrid_cell.sh",
    ]
    return [str(item).replace("{code_dir}", code) for item in argv]


def launcher_script(cfg: Mapping[str, Any]) -> Path:
    """The launcher's script: the first ``.sh``/``.py`` argument (after an interpreter), else argv[0]."""
    argv = cell_argv(cfg)
    return Path(next((a for a in argv if Path(a).suffix in (".sh", ".py")), argv[0]))


def launcher_switches(cfg: Mapping[str, Any]) -> set[str]:
    """Find launcher flag names outside comment lines. Episode logs verify the actual mode."""
    try:
        lines = launcher_script(cfg).read_text(errors="replace").splitlines()
    except OSError:
        return set()
    return {
        flag
        for line in lines
        if not line.lstrip().startswith("#")
        for flag in re.findall(r"\bECC_RC_[A-Z0-9_]+\b", line)
    }


def unsupported_alone_arms(
    cfg: Mapping[str, Any], arms: list[str], switches: set[str]
) -> list[str]:
    required = {"qwen": {QWEN_SWITCH}, "gpt6": {QWEN_SWITCH, ALONE_SWITCH}}
    planners = cfg["final_test"]["arms"]
    return [
        arm
        for arm in arms
        if not required.get(planners[arm]["planner"], set()) <= switches
    ]


def baseline_arms(cfg: Mapping[str, Any], arms: list[str]) -> list[str]:
    """Run arms with a published baseline planner."""
    return [
        a
        for a in arms
        if cfg["final_test"]["arms"][a]["planner"] in BE.BASELINE_PLANNERS
    ]


def config_row_supported() -> bool:
    """Whether the escalation wrapper this runner imports writes the config row (stage 2's check)."""
    from scripts.ecc_robocasa import stage2 as S2

    return S2.config_row_supported()


def experiment(cfg: Mapping[str, Any]) -> dict[str, Any]:
    ft = cfg["final_test"]
    return {
        "worker": cfg["worker"],
        "senior": cfg["senior"],
        "episode": cfg["episode"],
        "final_test": {k: copy.deepcopy(ft[k]) for k in FT_EXPERIMENT_KEYS},
    }


def run_tasks(cfg: Mapping[str, Any]) -> list[tuple[str, str]]:
    """``final_test.tasks`` (empty: all) as ``(split, task)`` in Target50 order."""
    all_tasks = C.load_target50(cfg["paths"]["code_dir"])
    wanted = list(cfg["final_test"]["tasks"])
    unknown = sorted(set(wanted) - {task for _, task in all_tasks})
    if unknown:
        raise SystemExit(f"unknown tasks: {unknown}")
    return [row for row in all_tasks if not wanted or row[1] in wanted]


def apply_cli(cfg: Mapping[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """The config with the command line's experiment choices written in (they reach the manifest)."""
    cfg = copy.deepcopy(dict(cfg))
    ft = cfg["final_test"]
    if getattr(args, "seeds", None):
        ft["seeds"] = [int(s) for s in args.seeds.split(",") if s]
    if getattr(args, "repeats", 0):
        ft["repeats"] = int(args.repeats)
    arms = [
        a
        for a in (
            args.arms.split(",") if getattr(args, "arms", None) else ft["run_arms"]
        )
        if a
    ]
    ft["run_arms"] = arms or list(ft["arms"])
    if not ft["run_arms"]:
        raise SystemExit("no arms: define [final_test.arms.<name>]")
    if len(set(ft["run_arms"])) != len(ft["run_arms"]):
        raise SystemExit(f"arms repeated: {ft['run_arms']}")
    if getattr(args, "tasks", None):
        ft["tasks"] = [t for t in args.tasks.split(",") if t]
    tasks = run_tasks(cfg)
    if getattr(args, "limit", 0):
        tasks = tasks[: args.limit]
    ft["tasks"] = [task for _, task in tasks]
    validate_final_test(cfg)
    return cfg


# ---------------------------------------------------------------------------
# inputs: products, rules and read-only snapshots
# ---------------------------------------------------------------------------


#: A stage-2 rung name (``Rule.config_name``), e.g. ``c4_gptplan_K3_N4``.
RUNG_NAME = re.compile(r"c(\d+)_(gptplan|qwenplan)_K(\d+)_N(\d+)")


def ladder_names(ladder: Sequence[HE.Rule]) -> list[str]:
    return [rule.config_name(rung) for rung, rule in enumerate(ladder, 1)]


def ladder_from_names(names: Any) -> tuple[HE.Rule, ...]:
    """The rungs of a rule file's own ``ladder``: the names of its search's rungs, rung 1 first."""
    if not isinstance(names, list) or not names:
        raise ValueError(f"ladder {names!r} is not a list of rung names")
    rungs = []
    for rung, name in enumerate(names, 1):
        match = RUNG_NAME.fullmatch(str(name))
        if not match or int(match.group(1)) != rung:
            raise ValueError(f"ladder entry {name!r} is not the name of rung {rung}")
        rungs.append(
            HE.Rule(
                plan=match.group(2) == "gptplan",
                checkin=int(match.group(3)),
                errors=int(match.group(4)),
            )
        )
    return tuple(rungs)


def product_ladder(doc: Mapping[str, Any] | None) -> tuple[HE.Rule, ...] | None:
    """The ladder a frozen stage-2 product was searched with (its RULES.json ``ladder`` rows), or None."""
    rows = (doc or {}).get("ladder")
    if not rows:
        return None
    rungs = []
    for rung, row in enumerate(rows, 1):
        try:
            rule = HE.Rule.from_json(row)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"RULES.json ladder row {row!r}: {exc}") from None
        if row.get("rung") != rung or row.get("config") != rule.config_name(rung):
            raise ValueError(
                f"RULES.json ladder row {row!r} is not rung {rung} ({rule.config_name(rung)})"
            )
        rungs.append(rule)
    return tuple(rungs)


def parse_rule(
    doc: Any,
    *,
    ladder: Sequence[HE.Rule] | None = None,
    allow_off_ladder: bool = False,
) -> dict[str, Any]:
    """(plan, K, N) and rung of one stage-2 rule file (``rule.gpt_plan/checkin_K/errors_N``).

    The rung is the rule's place on the ladder of the search that wrote it: ``ladder`` (its product's
    RULES.json), else the rule file's own ``ladder`` (the names stage 2 writes into every rule file), else
    the default ladder (rule files without one). The product's ladder and the file's own must agree.
    """
    if not isinstance(doc, Mapping) or not isinstance(doc.get("rule"), Mapping):
        raise ValueError('no "rule" object')
    try:
        rule = HE.Rule.from_json(doc["rule"])
    except KeyError as exc:
        raise ValueError(f"the rule has no {exc}") from None
    own = ladder_from_names(doc["ladder"]) if doc.get("ladder") is not None else None
    if ladder is not None and own is not None and tuple(ladder) != own:
        raise ValueError(
            f"the rule file's ladder {ladder_names(own)} disagrees with its product's {ladder_names(ladder)}"
        )
    rungs = tuple(ladder) if ladder is not None else own or HE.LEADER_LADDER
    rung = rungs.index(rule) + 1 if rule in rungs else None
    if rung is None and not allow_off_ladder:
        raise ValueError(f"{rule} is not a rung of the stage-2 ladder")
    named = doc.get("config")
    if named is not None and rung is not None and named != rule.config_name(rung):
        raise ValueError(
            f"config name {named!r} disagrees with the rule ({rule.config_name(rung)})"
        )
    if doc.get("rung") is not None and rung is not None and doc["rung"] != rung:
        raise ValueError(f"rung {doc['rung']!r} disagrees with the rule (rung {rung})")
    return {
        "plan": rule.plan,
        "checkin": rule.checkin,
        "errors": rule.errors,
        "rung": rung,
    }


def memory_label(value: str) -> str:
    return (
        value
        if value in ("s1", "cloud")
        else "path_" + hashlib.sha256(value.encode()).hexdigest()[:10]
    )


def memory_source(cfg: Mapping[str, Any], value: str) -> dict[str, Any]:
    """Where an arm's memory corpus comes from, and its tree hash."""
    if value == "s1":
        product = cfg["final_test"]["products"]["s1"]
        if not product:
            raise SystemExit("an arm uses memory 's1': set final_test.products.s1")
        product = Path(product)
        check = S1.verify(product)
        if not check.get("ok"):
            raise SystemExit(f"the stage-1 product {product} does not verify: {check}")
        doc = C.read_json(product / "PRODUCT.json") or {}
        return {
            "kind": "s1",
            "source": str(product / doc["corpus"]),
            "product": str(product),
            "product_json_sha256": C.sha256_file(product / "PRODUCT.json"),
            "tree_sha256": doc["corpus_tree_sha256"],
        }
    source = Path(cfg["paths"]["cloud_corpus"] if value == "cloud" else value)
    if not (source / "global" / "GLOBAL_MEMORY.md").is_file():
        raise SystemExit(f"memory {value!r}: no corpus at {source}")
    return {
        "kind": value if value == "cloud" else "path",
        "source": str(source),
        "tree_sha256": C.tree_hash(C.tree_files(source)),
    }


def _product_source(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Load frozen Stage 2 rules, or an explicitly supplied folder of rules."""
    from scripts.ecc_robocasa import stage2 as S2

    ft = cfg["final_test"]
    products = ft["products"]
    if products["s2_rules"]:
        if products["s2"]:
            raise SystemExit("set final_test.products.s2 or .s2_rules, not both")
        return {
            "kind": "folder",
            "folder": str(products["s2_rules"]),
            "name": ft["s2_rule_name"],
            "doc": None,
        }
    if not products["s2"]:
        raise SystemExit(
            "an arm uses rule 's2': set final_test.products.s2 (the frozen product)"
        )
    product = Path(products["s2"])
    check = S2.verify(product)
    if not check.get("ok"):
        raise SystemExit(f"the s2 product {product} does not verify: {check}")
    doc = C.read_json(product / "RULES.json") or {}
    return {
        "kind": "product",
        "product": str(product),
        "product_json_sha256": C.sha256_file(product / "RULES.json"),
        "folder": str(product / doc["rules"]),
        "name": "{task}.json",
        "doc": doc,
    }


def product_chain(
    inputs: Mapping[str, Any],
    s2_doc: Mapping[str, Any] | None,
) -> list[str]:
    """Check that Stage 2 used the selected Stage 1 corpus."""
    s1 = (inputs["memory"].get("s1") or {}).get("tree_sha256")
    problems = []
    if s2_doc is not None and s1:
        used = (s2_doc.get("s1_product") or {}).get("corpus_tree_sha256")
        if used != s1:
            problems.append(
                f"the S2 rules were searched on S1 corpus {str(used)[:12]}, not {s1[:12]}"
            )
    return problems


def read_rules(
    source: Mapping[str, Any],
    tasks: list[tuple[str, str]],
    *,
    allow_off_ladder: bool,
    search_seed: int | None = None,
    ladder: Sequence[HE.Rule] | None = None,
) -> dict[str, dict[str, Any]]:
    """Each task's stage-2 rule file in ``source``: plan, K, N, rung, path and sha256.

    ``ladder`` is the product's own (``product_ladder``); without it each rule file's own ladder is used.
    """
    rules: dict[str, dict[str, Any]] = {}
    problems = []
    for _, task in tasks:
        path = Path(source["folder"]) / source["name"].format(task=task)
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            rule = parse_rule(doc, ladder=ladder, allow_off_ladder=allow_off_ladder)
            seed = doc.get("search_seed")
            for value in (seed, search_seed):
                if value is not None and (type(value) is not int or value < 0):
                    raise ValueError(f"invalid search seed {value!r}")
            if seed is not None and search_seed is not None and seed != search_seed:
                raise ValueError(
                    f"search seed {seed} disagrees with product seed {search_seed}"
                )
        except (OSError, ValueError) as exc:
            problems.append(f"{task}: {exc}")
            continue
        rules[task] = {
            **rule,
            "search_seed": seed if seed is not None else search_seed,
            "source": str(path),
            "sha256": C.sha256_file(path),
            "solved_in_search": doc.get("solved_in_search"),
            "rule_source": doc.get("rule_source"),
        }
    if problems:
        raise SystemExit(
            f"stage-2 rules in {source['folder']}: " + "; ".join(problems[:10])
        )
    return rules


def _rules_ladder(
    doc: Mapping[str, Any] | None, where: str
) -> tuple[HE.Rule, ...] | None:
    try:
        return product_ladder(doc)
    except ValueError as exc:
        raise SystemExit(f"{where}: {exc}") from None


def read_inputs(
    cfg: Mapping[str, Any], arms: list[str], tasks: list[tuple[str, str]]
) -> dict[str, Any]:
    """Read the selected memory and search products without modifying them."""
    ft = cfg["final_test"]
    defs = [ft["arms"][name] for name in arms]
    inputs: dict[str, Any] = {
        "memory": {},
        "rules": {},
        "sources": {},
    }
    for value in sorted({d["memory"] for d in defs}):
        inputs["memory"][memory_label(value)] = {
            "arm_value": value,
            **memory_source(cfg, value),
        }
    s2_doc = None
    allow_off = bool(ft["allow_off_ladder_rules"])
    if any(d.get("rule") == "s2" for d in defs):
        source = _product_source(cfg)
        s2_doc = source.pop("doc")
        inputs["sources"]["s2"] = source
        inputs["rules"] = read_rules(
            source,
            tasks,
            allow_off_ladder=allow_off,
            ladder=_rules_ladder(s2_doc, "products.s2"),
            search_seed=(s2_doc or {}).get("seed"),
        )
    chain = product_chain(inputs, s2_doc)
    if chain and not ft["allow_product_mismatch"]:
        raise SystemExit(
            "the stage products do not chain (allow_product_mismatch accepts it): "
            + "; ".join(chain)
        )
    inputs["chain_problems"] = chain
    return inputs


def check_search_seeds(
    ft: Mapping[str, Any], inputs: Mapping[str, Any], jobs: list[C.Job]
) -> None:
    """Reject evaluation on the seed used to search a scheduled task."""
    unknown = set()
    for job in jobs:
        name = job.meta["arm"]
        arm = ft["arms"][name]
        if arm.get("rule") != "s2":
            continue
        rule = inputs["rules"][job.task]
        seed = rule.get("search_seed")
        if "search_seed" not in rule and rule.get("snapshot"):
            # Snapshots from before seed tracking still contain the original rule file.
            seed = (C.read_json(Path(rule["snapshot"])) or {}).get("search_seed")
        if seed is None:
            unknown.add(name)
        elif seed == job.seed:
            raise SystemExit(
                f"arm {name}, task {job.task}: evaluation would reuse search seed {seed}"
            )
    if unknown:
        print(
            f"WARNING: missing search seed for some rules in {sorted(unknown)}. Check the search logs.",
            file=sys.stderr,
        )


def inputs_dir(layout: C.RunLayout) -> Path:
    return layout.root / "inputs"


def inputs_record(layout: C.RunLayout) -> Path:
    return layout.root / "inputs.json"


def snapshot_inputs(
    layout: C.RunLayout, inputs: dict[str, Any], tasks: list[tuple[str, str]]
) -> dict[str, Any]:
    """Copy every input into ``<run>/inputs`` read-only and check the copies' hashes."""
    base = inputs_dir(layout)
    if base.exists():  # a creation that did not finish
        S1._make_writable(base)
        shutil.rmtree(base)
    for label, info in inputs["memory"].items():
        dest = base / "memory" / C.safe_name(label)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(info["source"], dest, symlinks=False)
        if C.tree_hash(C.tree_files(dest)) != info["tree_sha256"]:
            raise SystemExit(f"memory {label}: the copy's hash differs from the source")
        validation = S1.validate_corpus(dest, tasks)
        if validation["errors"]:
            raise SystemExit(
                f"memory {label}: tasks do not load: {json.dumps(validation['errors'])[:1500]}"
            )
        info.update(snapshot=str(dest), selected=validation["selected"])
    for task, info in inputs["rules"].items():
        dest = base / "rules" / f"{C.safe_name(task)}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(info["source"], dest)
        if C.sha256_file(dest) != info["sha256"]:
            raise SystemExit(f"rules {task}: the copy's hash differs from the source")
        info["snapshot"] = str(dest)
    S1._make_read_only(base)
    inputs["tree_sha256"] = C.tree_hash(C.tree_files(base))
    C.atomic_write_json(inputs_record(layout), inputs)
    inputs_record(layout).chmod(0o444)
    return inputs


def verify_snapshot(layout: C.RunLayout, inputs: Mapping[str, Any]) -> list[str]:
    """Problems with ``<run>/inputs`` against the hash recorded when the run was created."""
    base = inputs_dir(layout)
    if not base.is_dir():
        return ["inputs/ is missing"]
    problems = []
    if C.tree_hash(C.tree_files(base)) != inputs.get("tree_sha256"):
        problems.append("inputs/ changed since the run was created")
    writable = [p for p in base.rglob("*") if p.stat().st_mode & stat.S_IWUSR]
    if writable:
        problems.append(f"{len(writable)} inputs/ entries are writable")
    return problems


# ---------------------------------------------------------------------------
# cells, jobs, knobs
# ---------------------------------------------------------------------------


def cell_name(task: str, seed: int, rep: int) -> str:
    return f"{task}_s{seed}_r{rep}"


def job_name(arm: str, task: str, seed: int, rep: int) -> str:
    return f"{arm}__{cell_name(task, seed, rep)}"


def _key(*parts: Any) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def arm_order(
    order_seed: int, arms: list[str], task: str, seed: int, rep: int
) -> list[str]:
    """The seeded order of the arms within one cell (sha256 keys: the same on every platform)."""
    return sorted(arms, key=lambda arm: _key(order_seed, task, seed, rep, arm))


def build_jobs(
    cfg: Mapping[str, Any], arms: list[str], tasks: list[tuple[str, str]]
) -> list[C.Job]:
    """Schedule every selected arm on the same tasks, seeds and repeats."""
    ft = cfg["final_test"]
    cells = [
        (split, task, seed, rep)
        for rep in range(1, ft["repeats"] + 1)
        for seed in ft["seeds"]
        for split, task in tasks
    ]
    if ft["cell_order"] == "shuffled":
        cells.sort(key=lambda c: _key(ft["order_seed"], "cell", c[1], c[2], c[3]))
    jobs = []
    for index, (split, task, seed, rep) in enumerate(cells):
        for position, arm in enumerate(
            arm_order(ft["order_seed"], arms, task, seed, rep)
        ):
            jobs.append(
                C.Job(
                    job_id=job_name(arm, task, seed, rep),
                    task=task,
                    split=split,
                    seed=seed,
                    order=len(jobs),
                    meta={
                        "arm": arm,
                        "rep": rep,
                        "cell": cell_name(task, seed, rep),
                        "cell_index": index,
                        "arm_position": position,
                    },
                )
            )
    return jobs


def timeouts(cfg: Mapping[str, Any]) -> dict[str, int]:
    """Planner timeout per split: the Target50 manifest unless the config overrides it."""
    manifest = json.loads(
        (Path(cfg["paths"]["code_dir"]) / C.TARGET50_MANIFEST).read_text()
    )
    out = {s: int(manifest["splits"][s]["timeout_seconds"]) for s in C.SPLITS}
    out.update({s: int(v) for s, v in cfg["final_test"]["timeout_s_by_split"].items()})
    return out


def resolve_knobs(
    cfg: Mapping[str, Any],
    inputs: Mapping[str, Any],
    job: C.Job,
    timeout_s: Mapping[str, int],
) -> dict[str, Any]:
    """What one episode runs with."""
    arm = cfg["final_test"]["arms"][job.meta["arm"]]
    label = memory_label(arm["memory"])
    knobs: dict[str, Any] = {
        "arm": job.meta["arm"],
        "planner": arm["planner"],
        "escalation": arm["planner"] in ("hybrid", *BE.BASELINE_PLANNERS),
        "memory": label,
        "memory_dir": inputs["memory"][label]["snapshot"],
        "timeout_s": int(timeout_s[job.split]),
        "plan": None,
        "checkin": None,
        "errors": None,
        "rung": None,
        "rule_source": None,
    }
    if arm["planner"] in BE.BASELINE_PLANNERS:
        # Only for a baseline arm: the method and its frozen parameters and prompt hashes.
        knobs["baseline"] = baseline_knobs(arm)
    if arm["planner"] == "gpt6":
        # The only planner: the senior's model, effort and route.
        knobs.update(
            model=str(cfg["senior"]["model"]),
            reasoning_effort=str(cfg["senior"]["reasoning_effort"]),
            max_images=int(arm.get("max_images", GPT6_MAX_IMAGES)),
            reasoning_ids=bool(arm.get("reasoning_ids", False)),
        )
    if arm["planner"] == "hybrid":
        if arm["rule"] == "s2":
            rule = inputs["rules"][job.task]
            source = f"s2 {rule['sha256'][:16]}"
        else:
            rule = {
                "plan": arm["plan"],
                "checkin": arm["checkin"],
                "errors": arm["errors"],
            }
            source = "fixed"
        triple = HE.Rule(
            plan=rule["plan"], checkin=rule["checkin"], errors=rule["errors"]
        )
        knobs.update(
            plan=triple.plan,
            checkin=triple.checkin,
            errors=triple.errors,
            # A stage-2 rule's rung on its own product's ladder (read_rules); a fixed rule's on the default ladder.
            rung=rule["rung"]
            if arm["rule"] == "s2"
            else HE.LEADER_LADDER.index(triple) + 1
            if triple in HE.LEADER_LADDER
            else None,
            rule_source=source,
        )
    return knobs


def baseline_knobs(arm: Mapping[str, Any]) -> dict[str, Any]:
    """A baseline arm's method, frozen parameters and hashes (a RouteLLM arm: its router spec).

    A RouteLLM arm's decision is read from its spec file when that exists with the
    frozen sha256; otherwise it is None and ``run`` refuses (:func:`routellm_problems`).
    """
    planner = arm["planner"]
    if planner == "routellm":
        path, digest = str(arm["router_spec"]), str(arm.get("router_spec_sha256") or "")
        spec: dict[str, Any] = {}
        if digest and Path(path).is_file() and C.sha256_file(Path(path)) == digest:
            try:
                loaded = json.loads(Path(path).read_text())
                spec = loaded if isinstance(loaded, dict) else {}
            except (OSError, ValueError):
                spec = {}
        out = {
            "name": planner,
            "decision": spec.get("decision"),
            "router_spec_sha256": digest or None,
            "router_spec": path,
        }
        # the shared design: the threshold and the prompt
        if spec.get("decision") == "llm_router_v1":
            out.update(tau=spec.get("tau"), prompt_sha256=spec.get("prompt_sha256"))
        return out
    return {
        "name": planner,
        **BE.method_config(
            planner,
            slo_ms=arm.get("slo_ms") if planner == "brace" else None,
            gate_retry=arm.get("gate_retry") if planner == "cope" else None,
        ),
    }


def knobs_rule(knobs: Mapping[str, Any]) -> HE.Rule:
    return HE.Rule(plan=knobs["plan"], checkin=knobs["checkin"], errors=knobs["errors"])


def cell_env(
    cfg: Mapping[str, Any],
    job: C.Job,
    n: int,
    endpoint: C.Endpoint,
    knobs: Mapping[str, Any],
    parent: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The launcher's environment (``hybrid_episode.hybrid_env``); it sources the credentials itself."""
    if knobs["escalation"] and not knobs.get("baseline"):
        rule = knobs_rule(knobs)
    else:  # Qwen or GPT-6 alone, or a baseline (it routes by its own method): the values are unused
        rule = HE.Rule(plan=True, checkin=int(cfg["senior"]["checkin"]), errors=2)
    env = HE.hybrid_env(
        cfg,
        split=job.split,
        try_n=n,
        endpoint=endpoint,
        rule=rule,
        timeout_s=int(knobs["timeout_s"]),
        parent=parent,
    )
    if not knobs["escalation"] or knobs.get("baseline"):
        env.pop("ECC_RC_STALL", None)
        env.pop("ECC_RC_MAX_VETOES", None)
    env[QWEN_SWITCH] = "1" if knobs["escalation"] else "0"
    base = knobs.get("baseline")
    if base:
        env[BE.SWITCH] = str(base["name"])
        if base["name"] == "brace":
            env["ECC_RC_BRACE_SLO_MS"] = str(int(base["params"]["slo_ms"]))
        elif base["name"] == "cope":
            env["ECC_RC_COPE_GATE_RETRY"] = str(base["spec"]["gate_retry"])
        elif base["name"] == "routellm":
            env["ECC_RC_ROUTER_SPEC"] = str(base["router_spec"])
            env["ECC_RC_ROUTER_SPEC_SHA256"] = str(base["router_spec_sha256"] or "")
    if knobs["planner"] == "gpt6":
        env.update(
            {
                ALONE_SWITCH: "1",
                "ECC_RC_MAX_IMAGES": str(knobs["max_images"]),
                "ECC_RC_REASONING_IDS": "1" if knobs["reasoning_ids"] else "0",
            }
        )
    return env


# ---------------------------------------------------------------------------
# evidence and error runs
# ---------------------------------------------------------------------------


def tool_category(content: Any, name: str = "") -> str:
    """Skip argument-validation retries and count errors as the live trigger does."""
    value = transcript_value(content)
    if (
        isinstance(value, list)
        and value
        and all(
            isinstance(v, dict) and {"type", "loc", "msg"} <= v.keys() for v in value
        )
    ):
        return "retry"
    result = result_object(value)
    if result is None:
        return "unknown"
    return "err" if tool_failed(name, result) else "ok"


def error_runs(try_dir: Path) -> dict[str, Any] | None:
    """Errored tool results and their longest run in a row (retries skipped), from the transcript.

    The senior resets the trigger's count, so a run of length L means N <= L could
    have fired at most; this is the counterfactual behind the N rungs. None when
    the transcript holds no turn (a planner timeout keeps only the first message).
    """
    for path in sorted(try_dir.glob("transcript_*.json"))[-1:]:
        doc = C.read_json(path)
        messages = doc.get("messages") if isinstance(doc, Mapping) else None
        if not isinstance(messages, list) or not any(
            isinstance(m, Mapping) and m.get("role") == "assistant" for m in messages
        ):
            return None
        errored = best = run = 0
        for message in messages:
            if not isinstance(message, Mapping) or message.get("role") != "tool":
                continue
            category = tool_category(message.get("content"), message.get("name", ""))
            if category == "retry":
                continue
            run = run + 1 if category == "err" else 0
            errored += category == "err"
            best = max(best, run)
        return {"errored_results": errored, "max_run": best}
    return None


def qwen_alone_evidence(try_dir: Path) -> dict[str, Any]:
    """A Qwen-alone launch must not build the escalation wrapper (no escalation.jsonl)."""
    problems = []
    if (try_dir / "escalation.jsonl").exists():
        problems.append(
            "escalation.jsonl exists, but this arm runs Qwen alone (the launcher kept the senior)"
        )
    return {
        "ok": not problems,
        "problems": problems,
        "evidence": {
            "log": (try_dir / "escalation.jsonl").exists(),
            "config_row": None,
        },
        "counts": {
            "requests": 0,
            "senior_calls": 0,
            "senior_by_reason": dict.fromkeys(HE.SENIOR_REASONS, 0),
            "errors_trigger": 0,
        },
    }


def senior_alone_usage(try_dir: Path, pricing: Mapping[str, float]) -> dict[str, Any]:
    """Tokens and list-price USD of a GPT-6-alone launch, which writes no escalation log.

    RPent's transcript stats count every returned request, a last reply without a
    tool call included; after a planner timeout the transcript keeps no stats and
    the last ``[usage]`` line of ``run.log`` is used (it misses only such a last
    reply). Every request is a GPT-6 request, priced as the senior's: cached
    input at the cached price.
    """
    stats: Mapping[str, Any] = {}
    for path in sorted(try_dir.glob("transcript_*.json"))[-1:]:
        doc = C.read_json(path, {})
        if isinstance(doc, Mapping) and isinstance(doc.get("stats"), Mapping):
            if "requests" in doc["stats"]:
                stats = doc["stats"]
    if stats:
        source = "transcript"
        tokens_in = int(stats.get("total_input_tokens") or 0)
        cached = int(stats.get("cache_read_tokens") or 0)
        tokens_out = int(stats.get("total_output_tokens") or 0)
        requests = int(stats.get("requests") or 0)
    else:
        source = "run.log"
        log = C.usage_from_run_log(try_dir / "run.log")
        tokens_in, tokens_out, requests = (
            log["input_tokens"],
            log["output_tokens"],
            log["requests"],
        )
        cached = sum(int(s.get("cache_read_tokens") or 0) for s in log["sessions"])
    usd = (
        (tokens_in - cached) * pricing["senior_input_per_mtok"]
        + cached * pricing["senior_cached_input_per_mtok"]
        + tokens_out * pricing["senior_output_per_mtok"]
    ) / 1e6
    return {
        "source": source,
        "planner": "gpt6",
        "worker_in": 0,
        "worker_out": 0,
        "worker_calls": 0,
        "senior_in": tokens_in,
        "senior_cached": cached,
        "senior_out": tokens_out,
        "senior_calls": requests,
        "worker_usd": 0.0,
        "senior_usd": usd,
        "usd": usd,
    }


def senior_alone_evidence(
    try_dir: Path, knobs: Mapping[str, Any], pricing: Mapping[str, float]
) -> dict[str, Any]:
    """A GPT-6-alone launch: no escalation wrapper, RPent ran the senior's model with the image cap.

    With a valid result, ``result.json`` must name the api planner with the
    senior's model and effort, and ``run.log`` must show the image cap (and, with
    ``reasoning_ids`` off, the reasoning-id switch) RPent logs when it builds the
    planner. Every returned request counts as a GPT-6 call (reason ``planner``).
    """
    log = try_dir / "escalation.jsonl"
    problems = []
    if log.exists():
        problems.append(
            "escalation.jsonl exists, but this arm runs GPT-6 alone (the launcher kept the escalation wrapper)"
        )
    planner: Mapping[str, Any] = {}
    if C.read_outcome(try_dir).get("valid"):
        result = C.read_json(try_dir / "result.json", {}) or {}
        if isinstance(result.get("planner"), Mapping):
            planner = result["planner"]
        for key, want in (
            ("backend", "api"),
            ("model", knobs["model"]),
            ("reasoning_effort", knobs["reasoning_effort"]),
        ):
            if planner.get(key) != want:
                problems.append(
                    f"result.json planner {key}={planner.get(key)!r}, expected {want!r}"
                )
        try:
            text = (try_dir / "run.log").read_text(errors="replace")
        except OSError:
            text = ""
        if IMAGE_CAP_LOG.format(n=knobs["max_images"]) not in text:
            problems.append(
                f"run.log does not show the {knobs['max_images']}-image cap (RPENT_MAX_HISTORY_IMAGES)"
            )
        if not knobs["reasoning_ids"] and NO_IDS_LOG not in text:
            problems.append(
                "run.log does not show that response item ids are off (RPENT_SEND_REASONING_IDS)"
            )
    usage = senior_alone_usage(try_dir, pricing)
    calls = int(usage["senior_calls"])
    return {
        "ok": not problems,
        "problems": problems,
        "evidence": {
            "log": log.exists(),
            "config_row": None,
            "planner": dict(planner),
            "usage_source": usage["source"],
        },
        "counts": {
            "requests": calls,
            "senior_calls": calls,
            "senior_by_reason": {
                **dict.fromkeys(HE.SENIOR_REASONS, 0),
                "planner": calls,
            },
            "errors_trigger": 0,
        },
    }


def is_alone_usage(usage: Any) -> bool:
    """Whether a launch's recorded usage was priced as a GPT-6-alone launch."""
    return isinstance(usage, Mapping) and usage.get("planner") == "gpt6"


class FinalTest(C.Stage):
    name = STAGE

    def __init__(
        self,
        cfg: Mapping[str, Any],
        layout: C.RunLayout,
        jobs: list[C.Job],
        inputs: Mapping[str, Any],
    ):
        self.cfg = cfg
        self.layout = layout
        self._jobs = jobs
        self.inputs = inputs
        self.code_dir = Path(cfg["paths"]["code_dir"])
        limits = timeouts(cfg)
        self.knobs = {
            job.job_id: resolve_knobs(cfg, inputs, job, limits) for job in jobs
        }
        self.by_id = {job.job_id: job for job in jobs}

    @property
    def cells_dir(self) -> Path:
        return self.layout.root / "cells"

    def jobs(self) -> list[C.Job]:
        return list(self._jobs)

    def job_dir(self, job: C.Job) -> Path:
        return self.cells_dir / C.safe_name(job.job_id)

    def try_dir(self, job: C.Job, n: int) -> Path:
        return self.job_dir(job) / f"try{n}"

    def record_path(self, job: C.Job) -> Path:
        return self.job_dir(job) / "episode.json"

    def budget_launches(self) -> int:
        return len(self._jobs)

    def alone(self, job_id: str) -> bool:
        """Whether the job runs GPT-6 alone (its usage is priced as the senior's)."""
        return self.knobs[job_id]["planner"] == "gpt6"

    def try_usage(self, job_id: str, entry: Mapping[str, Any]) -> dict[str, Any] | None:
        """Usage of one launch: as recorded, except GPT-6-alone launches, priced from their files.

        ``common.Scheduler`` records every launch with ``common.episode_usage``,
        which prices a launch without an escalation log at the worker's price.
        """
        usage = entry.get("usage")
        if not self.alone(job_id) or is_alone_usage(usage):
            return usage
        if not Path(entry["dir"]).exists():
            return usage
        return senior_alone_usage(Path(entry["dir"]), self.cfg["pricing"])

    def total_cost(self, states: Mapping[str, Mapping[str, Any]]) -> float:
        """``common.total_cost`` with GPT-6-alone launches priced as the senior's."""
        usd = 0.0
        for job_id, state in states.items():
            for entry in state["tries"]:
                usage = self.try_usage(job_id, entry)
                if (
                    usage is None
                    and entry.get("status") in ("launching", "running")
                    and Path(entry["dir"]).exists()
                ):
                    usage = C.episode_usage(Path(entry["dir"]), self.cfg["pricing"])
                usd += float((usage or {}).get("usd") or 0.0)
        return usd

    def expected(self, job: C.Job) -> dict[str, Any] | None:
        """What the escalation log must show (``hybrid_episode.expected_routing``); None for Qwen alone."""
        knobs = self.knobs[job.job_id]
        if not knobs["escalation"]:
            return None
        if knobs.get("baseline"):
            return BE.expected(self.cfg, knobs, job.task)
        return HE.expected_routing(
            self.cfg,
            knobs_rule(knobs),
        )

    def prepare_try(self, job: C.Job, n: int) -> None:
        """Check frozen memory and routing inputs before launching."""
        knobs = self.knobs[job.job_id]
        if not (Path(knobs["memory_dir"]) / "global" / "GLOBAL_MEMORY.md").is_file():
            raise RuntimeError(f"memory snapshot {knobs['memory_dir']} is missing")
        if problems := routellm_problems(knobs):
            raise RuntimeError("; ".join(problems))
        row: dict[str, Any] = {
            "event": "inputs",
            "job": job.job_id,
            "try": n,
            "memory": knobs["memory"],
        }
        self.job_dir(job).mkdir(parents=True, exist_ok=True)
        C.atomic_write_json(
            self.job_dir(job) / f"try{n}.expect.json",
            {"knobs": knobs, "expected": self.expected(job), "at": C.now_iso()},
        )
        C.append_jsonl(self.layout.progress, row)

    def launch(
        self, job: C.Job, n: int, endpoint: C.Endpoint
    ) -> tuple[list[str], dict[str, str]]:
        knobs = self.knobs[job.job_id]
        argv = [
            *cell_argv(self.cfg),
            job.split,
            job.task,
            str(job.seed),
            str(self.try_dir(job, n)),
            str(knobs["memory_dir"]),
        ]
        return argv, cell_env(self.cfg, job, n, endpoint, knobs)

    def evidence(self, job: C.Job, n: int) -> dict[str, Any]:
        """Check launch ``n`` of ``job`` against its arm; the result is kept next to the launch.

        As in stage 2: the escalation log (``hybrid_episode.check_escalation``; a
        launch without a valid result may have no log), and the memory snapshot it
        read is unchanged.
        """
        try_dir = self.try_dir(job, n)
        expected = self.expected(job)
        if self.alone(job.job_id):
            result = senior_alone_evidence(
                try_dir, self.knobs[job.job_id], self.cfg["pricing"]
            )
        elif expected is None:
            result = qwen_alone_evidence(try_dir)
        elif self.knobs[job.job_id].get("baseline"):
            outcome = C.read_outcome(try_dir)
            result = BE.check(
                try_dir / "escalation.jsonl",
                expected,
                require_config_row=bool(self.cfg["final_test"]["require_config_row"]),
                result_valid=bool(outcome.get("valid")),
                timed_out=outcome.get("termination_reason") == "planner_timeout",
                done_at=BE.env_done_requests(try_dir),
                gate_max_retries=CE.api_retries(self.cfg["episode"].get("env") or {}),
            )
        else:
            result = HE.check_escalation(
                try_dir / "escalation.jsonl",
                expected,
                require_config_row=bool(self.cfg["final_test"]["require_config_row"]),
                result_valid=bool(C.read_outcome(try_dir).get("valid")),
            )
        label = self.knobs[job.job_id]["memory"]
        if (
            C.tree_hash(C.tree_files(self.knobs[job.job_id]["memory_dir"]))
            != self.inputs["memory"][label]["tree_sha256"]
        ):
            result["problems"].append(
                f"the memory snapshot {label} changed during the run"
            )
            result["ok"] = False
        C.atomic_write_json(self.job_dir(job) / f"try{n}.evidence.json", result)
        return result

    def config_row_problems(self, job: C.Job, try_dir: Path) -> list[str] | None:
        """Problems of a running launch's config row; None while the log has no config row yet."""
        log = try_dir / "escalation.jsonl"
        expected = self.expected(job)
        if expected is None:
            return (
                ["escalation.jsonl appeared, but this arm runs Qwen alone"]
                if log.exists()
                else None
            )
        config = HE.read_config_row(try_dir)
        if config is None:
            return None
        if self.knobs[job.job_id].get("baseline"):
            return BE.config_problems(config, expected)
        return HE.config_row_problems(config, expected)

    def on_final(self, job: C.Job, state: dict[str, Any]) -> None:
        """Write the job's episode record (an error is logged; the next runner writes it)."""
        if self.record_path(job).exists():
            return
        try:
            record = self.episode_record(job, state)
        except Exception as exc:  # noqa: BLE001 - logged; the next runner writes it
            C.append_jsonl(
                self.layout.progress,
                {
                    "event": "record_error",
                    "job": job.job_id,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            return
        C.atomic_write_json(self.record_path(job), record)

    def episode_record(self, job: C.Job, state: Mapping[str, Any]) -> dict[str, Any]:
        """Outcome, routing evidence, GPT-6 calls, cost and file-tool access of the scored launch."""
        final = state["final"]
        last = state["tries"][final["try"] - 1]
        try_dir = Path(last["dir"])
        knobs = self.knobs[job.job_id]
        valid = final["class"] == "valid"
        check: dict[str, Any] = {}
        if valid:
            check = C.read_json(
                self.job_dir(job) / f"try{final['try']}.evidence.json"
            ) or self.evidence(job, final["try"])
        usages = [self.try_usage(job.job_id, t) for t in state["tries"]]
        episode = (
            HE.episode_record(
                try_dir,
                self.cfg["pricing"],
                check,
                usage=usages[final["try"] - 1] if self.alone(job.job_id) else None,
            )
            if try_dir.exists()
            else {}
        )
        outcome = C.read_outcome(try_dir) if try_dir.exists() else {}
        memory = (
            outcome.get("memory") if isinstance(outcome.get("memory"), Mapping) else {}
        )
        shared = [
            self.layout.root,
            Path(self.cfg["paths"].get("runs_dir") or self.layout.root.parent),
            Path(self.cfg["paths"]["cloud_corpus"]),
            *(Path(v) for v in self.cfg["final_test"]["products"].values() if v),
        ]
        return {
            "job_id": job.job_id,
            "arm": job.meta["arm"],
            "cell": job.meta["cell"],
            "task": job.task,
            "split": job.split,
            "seed": job.seed,
            "rep": job.meta["rep"],
            "arm_position": job.meta["arm_position"],
            "final": dict(final),
            "class": final["class"],
            "valid": valid,
            "success": bool(valid and final.get("success")),
            "evidence_ok": bool(check.get("ok")) if valid else None,
            "knobs": knobs,
            "episode": episode,
            "usage": usages[final["try"] - 1],
            "usd": round(float((usages[final["try"] - 1] or {}).get("usd") or 0.0), 6),
            "usd_all_tries": round(
                sum(float((u or {}).get("usd") or 0.0) for u in usages), 6
            ),
            "error_runs": error_runs(try_dir) if try_dir.exists() else None,
            "tries": [
                {
                    "try": t["n"],
                    "class": t.get("class"),
                    "cause": t.get("cause"),
                    "endpoint": t.get("endpoint"),
                    "termination_reason": (t.get("outcome") or {}).get(
                        "termination_reason"
                    ),
                }
                for t in state["tries"]
            ],
            "memory_audit": {
                k: memory.get(k)
                for k in ("audit_status", "selected_files", "read_files")
            },
            "file_tool_audit": HE.file_tool_audit(
                try_dir,
                own=self.job_dir(job),
                memory=Path(knobs["memory_dir"]),
                code_dir=self.code_dir,
                shared=shared,
            )
            if try_dir.exists()
            else None,
            "final_try_dir": str(try_dir),
            "recorded_at": C.now_iso(),
        }


class FinalScheduler(HE.RoutingScheduler):
    """``common.Scheduler`` with the routing check of stage 2.

    A running launch's config row is checked as soon as it appears (a wrongly
    configured launch is stopped at once); every finished launch the runner did
    not stop is checked in full. A mismatch makes the launch an infrastructure
    error and writes STOP (``final_test.evidence_policy = "stop"``), so it is
    relaunched, after the cause is fixed and STOP removed, and never scored.
    """

    stage: FinalTest

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.stop_on_mismatch = self.cfg["final_test"]["evidence_policy"] == "stop"
        self._usage_priced = 0.0

    def save(self, state: dict[str, Any]) -> None:
        """Save a job's state; finished GPT-6-alone launches keep their usage priced as the senior's.

        ``common.Scheduler.finish_try`` records ``common.episode_usage`` (the
        worker's price for a launch without an escalation log) and saves before it
        calls ``on_final``, so the state, the record and the cost guard all get the
        senior's price.
        """
        if self.stage.alone(state["job_id"]):
            for entry in state["tries"]:
                if entry.get("status") == "done" and not is_alone_usage(
                    entry.get("usage")
                ):
                    usage = self.stage.try_usage(state["job_id"], entry)
                    if usage is not None:
                        entry["usage"] = usage
        super().save(state)

    def _price_running_alone(self) -> None:
        """Give running GPT-6-alone launches a usage snapshot priced as the senior's.

        The cost guard (``common.total_cost``) prices a running launch from its
        files at the worker's price unless the launch carries a usage, which it then
        takes as it is; ``finish_try`` replaces the snapshot when the launch ends.
        """
        if time.time() - self._usage_priced < float(self.sched["cost_check_s"]):
            return
        self._usage_priced = time.time()
        for job_id in self.jobs:
            if not self.stage.alone(job_id):
                continue
            state = self.state(job_id)
            last = state["tries"][-1] if state["tries"] else None
            if not last or last.get("status") != "running":
                continue
            if Path(last["dir"]).exists():
                last["usage"] = {
                    **senior_alone_usage(Path(last["dir"]), self.cfg["pricing"]),
                    "partial": True,
                }
                self.save(state)

    def poll(self) -> None:
        super().poll()
        self._price_running_alone()

    def finish_try(
        self, job_id: str, state: dict[str, Any], exit_code: int | None
    ) -> None:
        last = state["tries"][-1]
        try_dir = Path(last["dir"])
        if try_dir.exists() and not C.killed_marker(try_dir).exists():
            key = f"{job_id}#{last['n']}"
            try:  # noise frames first: the base class goes on from this count
                _, self.render_checked[key] = C.check_render(
                    try_dir, self.render_checked.get(key, 0)
                )
            except ImportError:
                pass
            try:
                check = self.stage.evidence(self.jobs[job_id], last["n"])
            except Exception as exc:  # noqa: BLE001 - an unreadable log is a mismatch, not a crash
                check = {
                    "ok": False,
                    "problems": [f"evidence check failed: {type(exc).__name__}: {exc}"],
                    "counts": {},
                }
            last["evidence"] = {"ok": check["ok"], "problems": check["problems"][:20]}
            if not check["ok"]:
                self._mismatch(
                    job_id,
                    last,
                    check["problems"],
                    "finished launch",
                    stop=self.stop_on_mismatch,
                )
        super().finish_try(job_id, state, exit_code)


# ---------------------------------------------------------------------------
# reading a run
# ---------------------------------------------------------------------------


def make_manifest(
    cfg: Mapping[str, Any],
    run_id: str,
    tasks: list[tuple[str, str]],
    jobs: list[C.Job],
    inputs: Mapping[str, Any],
    knobs: Mapping[str, Any],
) -> dict[str, Any]:
    code = C.code_identity(cfg["paths"]["code_dir"])
    ft = cfg["final_test"]
    return {
        "schema": "rc-ecc-run/1",
        "stage": STAGE,
        "run_id": run_id,
        "created_at": C.now_iso(),
        "config_path": cfg["_path"],
        "config_sha256": C.config_hash(cfg),
        "experiment": experiment(cfg),
        "experiment_sha256": C.canonical_hash(experiment(cfg)),
        "knobs_sha256": C.canonical_hash(knobs),
        "inputs_tree_sha256": inputs.get("tree_sha256"),
        "code": code,
        "split": SPLIT,
        "run_arms": ft["run_arms"],
        "arms": {a: ft["arms"][a] for a in ft["run_arms"]},
        "seeds": ft["seeds"],
        "repeats": ft["repeats"],
        "timeout_s_by_split": timeouts(cfg),
        "tasks": [{"split": s, "task": t} for s, t in tasks],
        "jobs": [
            {
                "job_id": j.job_id,
                "arm": j.meta["arm"],
                "task": j.task,
                "split": j.split,
                "seed": j.seed,
                "rep": j.meta["rep"],
                "order": j.order,
            }
            for j in jobs
        ],
        "launcher": cell_argv(cfg),
        "endpoints": cfg["endpoints"],
        "scheduler": cfg["scheduler"],
        "history": [
            {
                "at": C.now_iso(),
                "event": "created",
                "code_tree_sha256": code["tree_sha256"],
            }
        ],
    }


def load_run(
    cfg: Mapping[str, Any], args: argparse.Namespace
) -> tuple[C.RunLayout, dict[str, Any], FinalTest, dict[str, Any]]:
    """An existing run: its manifest, inputs and stage.

    The run keeps the final_test values it was created with (the manifest's
    ``experiment``); the config supplies the machine values, guards and endpoints.
    """
    layout = runner.run_layout(cfg, args)
    manifest = C.read_json(layout.manifest)
    if manifest is None:
        raise SystemExit(f"no run at {layout.root}")
    if manifest.get("stage") != STAGE:
        raise SystemExit(f"{layout.root} is a {manifest.get('stage')} run, not {STAGE}")
    inputs = C.read_json(inputs_record(layout))
    if inputs is None:
        raise SystemExit(f"{layout.root}: inputs.json is missing")
    run_cfg = copy.deepcopy(dict(cfg))
    for key in FT_EXPERIMENT_KEYS:
        run_cfg["final_test"][key] = copy.deepcopy(
            manifest["experiment"]["final_test"][key]
        )
    run_cfg = stage_cfg(run_cfg)
    jobs = build_jobs(run_cfg, run_cfg["final_test"]["run_arms"], run_tasks(run_cfg))
    if [j.job_id for j in jobs] != [j["job_id"] for j in manifest["jobs"]]:
        raise SystemExit(
            "the manifest's jobs cannot be rebuilt from its arms, seeds and tasks"
        )
    return layout, manifest, FinalTest(run_cfg, layout, jobs, inputs), run_cfg


def episode_records(layout: C.RunLayout, stage: FinalTest) -> list[dict[str, Any]]:
    """Every final job's record (written by ``on_final``; rebuilt when missing)."""
    out = []
    for job in stage.jobs():
        state = C.job_state(layout, job)
        if state.get("final"):
            out.append(
                C.read_json(stage.record_path(job)) or stage.episode_record(job, state)
            )
    return out


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def _probe_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Inputs as the dry run shows them (snapshot paths are placeholders)."""
    out = {
        "memory": {
            label: {**info, "snapshot": f"<run>/inputs/memory/{label}"}
            for label, info in inputs["memory"].items()
        },
        "rules": dict(inputs["rules"]),
    }
    return out


def _per_rung(rules: Mapping[str, Mapping[str, Any]]) -> str:
    rungs: dict[str, int] = {}
    for rule in rules.values():
        rungs[str(rule["rung"])] = rungs.get(str(rule["rung"]), 0) + 1
    return ", ".join(f"{k}: {v}" for k, v in sorted(rungs.items()))


def print_plan(cfg: Mapping[str, Any], args: argparse.Namespace) -> int:
    """The dry run: every input, arm and job --go would use; creates and starts nothing."""
    C.require(cfg, "paths.code_dir", "paths.cloud_corpus", "paths.runs_dir")
    run_cfg = stage_cfg(apply_cli(cfg, args))
    ft = run_cfg["final_test"]
    tasks, arms = run_tasks(run_cfg), ft["run_arms"]
    print(
        f"RC-ECC final test plan (dry run; add --go to launch)\n  config   {run_cfg['_path']}"
    )
    print(
        f"  config sha256 {C.config_hash(run_cfg)[:16]}  experiment sha256 {C.canonical_hash(experiment(run_cfg))[:16]}"
    )
    code = C.code_identity(run_cfg["paths"]["code_dir"])
    print(
        f"  code     {run_cfg['paths']['code_dir']}  commit {code['commit']} ({code['commit_source']})  "
        f"tree {code['tree_sha256'][:16]} ({code['files']} files)"
    )
    inputs = read_inputs(run_cfg, arms, tasks)
    for label, info in inputs["memory"].items():
        print(f"  memory {label}: {info['source']}  tree {info['tree_sha256'][:16]}")
    if inputs["rules"]:
        print(
            f"  s2 rules {inputs['sources']['s2']['folder']} ({inputs['sources']['s2']['kind']}): "
            f"{len(inputs['rules'])} tasks; per rung {_per_rung(inputs['rules'])}"
        )
    for problem in inputs["chain_problems"]:
        print(f"  WARNING  {problem} (accepted: allow_product_mismatch)")
    jobs = build_jobs(run_cfg, arms, tasks)
    check_search_seeds(ft, inputs, jobs)
    by_split: dict[str, int] = {}
    for split, _ in tasks:
        by_split[split] = by_split.get(split, 0) + 1
    n_cells = len(jobs) // len(arms)
    print(
        f"  cells    {len(tasks)} tasks ({', '.join(f'{k} {v}' for k, v in by_split.items())}) x seeds {ft['seeds']} x "
        f"{ft['repeats']} repeat(s) = {n_cells} cells; {len(arms)} arms; {len(jobs)} episodes; "
        f"order {ft['cell_order']} (seed {ft['order_seed']})"
    )
    if any(ft[k] != FT_DEFAULTS[k] for k in ("seeds", "repeats")):
        print("  custom evaluation schedule (Table I uses seeds 1 and 2 twice each)")
    print(f"  timeouts {timeouts(run_cfg)} s, {run_cfg['episode']['max_turns']} turns")
    for arm in arms:
        print(f"  arm {arm}: {json.dumps(ft['arms'][arm], sort_keys=True)}")
    sched = run_cfg["scheduler"]
    ceiling = C.launch_ceiling(
        sched, len(jobs), len(jobs), ft["infra_retries"], ft["render_retries"]
    )
    runner.print_resources(run_cfg, args, ceiling)
    script = launcher_script(run_cfg)
    print(
        f"  launcher {' '.join(cell_argv(run_cfg))} ({'exists' if script.is_file() else 'MISSING'})"
    )
    alone_arms = [a for a in arms if ft["arms"][a]["planner"] in ALONE_PLANNERS]
    switches = launcher_switches(run_cfg)
    missing = unsupported_alone_arms(run_cfg, arms, switches)
    if missing:
        print(
            f"  WARNING  arms {missing} run one planner alone, but the launcher lacks the "
            f"{QWEN_SWITCH} / {ALONE_SWITCH} switch: --go refuses"
        )
    base_arms = baseline_arms(run_cfg, arms)
    if base_arms:
        print(
            f"  baseline arms {base_arms}: launcher switch {BE.SWITCH} "
            f"{'present' if BE.SWITCH in switches else 'MISSING (--go refuses)'}; "
            f"wrappers {'present' if BE.supported() else 'MISSING (--go refuses)'}"
        )
    if len(alone_arms) < len(arms) and ft["require_config_row"]:
        try:
            supported = config_row_supported()
        except Exception as exc:  # noqa: BLE001 - dry run reports and goes on
            supported = f"not checked ({type(exc).__name__})"
        print(f"  config row required; this code writes it: {supported}")
    if args.run_id or getattr(args, "run_root", None):
        layout = runner.run_layout(run_cfg, args)
        print(
            f"  run root {layout.root} ({'exists: --go resumes it' if layout.manifest.exists() else 'new'})"
        )
    else:
        layout = C.RunLayout(Path(run_cfg["paths"]["runs_dir"]) / "<run-id>")
    stage = FinalTest(run_cfg, layout, jobs, _probe_inputs(inputs))
    runner.print_launch(run_cfg, stage, jobs[0])
    for arm in base_arms:
        job = next(j for j in jobs if j.meta["arm"] == arm)
        _, env = stage.launch(job, 1, runner.preview_endpoint(run_cfg))
        flags = (
            "ECC_RC_BRACE_SLO_MS",
            "ECC_RC_COPE_GATE_RETRY",
            "ECC_RC_ROUTER_SPEC",
            "ECC_RC_ROUTER_SPEC_SHA256",
        )
        print(f"  {arm}", *(f"{key}={env[key]}" for key in flags if key in env))
        if problems := routellm_problems(stage.knobs[job.job_id]):
            print(
                f"  WARNING  {arm} cannot launch (--go refuses): {'; '.join(problems)}"
            )
    return 0


def cmd_run(cfg: Mapping[str, Any], args: argparse.Namespace) -> int:
    if not args.go:
        return print_plan(cfg, args)
    runner.require_runtime(cfg, "paths.cloud_corpus")
    layout = runner.run_layout(cfg, args)
    lock = C.acquire_lock(layout)  # noqa: F841 - keep the lock until the runner exits
    resume = layout.manifest.exists()
    if resume:
        layout, manifest, stage, run_cfg = load_run(cfg, args)
    else:
        run_cfg = stage_cfg(apply_cli(cfg, args))
    ft = run_cfg["final_test"]
    if not launcher_script(run_cfg).is_file():
        raise SystemExit(
            f"the cell launcher {launcher_script(run_cfg)} does not exist (final_test.launcher)"
        )
    alone_arms = [
        a for a in ft["run_arms"] if ft["arms"][a]["planner"] in ALONE_PLANNERS
    ]
    switches = launcher_switches(run_cfg)
    missing = unsupported_alone_arms(run_cfg, ft["run_arms"], switches)
    if missing:
        raise SystemExit(
            f"arms {missing} run one planner alone, but {launcher_script(run_cfg)} lacks the {QWEN_SWITCH} / "
            f"{ALONE_SWITCH} switch (it would run them as hybrid episodes)"
        )
    base_arms = baseline_arms(run_cfg, ft["run_arms"])
    if base_arms and BE.SWITCH not in switches:
        raise SystemExit(
            f"arms {base_arms} run a published baseline, but {launcher_script(run_cfg)} lacks the "
            f"{BE.SWITCH} switch (it would run them as hybrid episodes)"
        )
    if base_arms and not BE.supported():
        raise SystemExit(
            f"arms {base_arms} run a published baseline, but this code has no baseline wrappers"
        )
    for arm in base_arms:
        if run_cfg["final_test"]["arms"][arm]["planner"] == "routellm":
            knobs = {"baseline": baseline_knobs(run_cfg["final_test"]["arms"][arm])}
            if problems := routellm_problems(knobs):
                raise SystemExit(
                    f"arm {arm} (RouteLLM) cannot run: {'; '.join(problems)}"
                )
    if (
        len(alone_arms) < len(ft["run_arms"])
        and ft["require_config_row"]
        and not config_row_supported()
    ):
        raise SystemExit(
            "this code's escalation wrapper writes no config row, so N cannot be checked; use a code dir "
            "with it or set final_test.require_config_row = false"
        )
    if resume:
        code = C.code_identity(run_cfg["paths"]["code_dir"])
        problems = []
        if C.canonical_hash(experiment(run_cfg)) != manifest["experiment_sha256"]:
            problems.append(
                "worker/senior/episode settings differ from the run's manifest"
            )
        asked = experiment(stage_cfg(apply_cli(cfg, args)))["final_test"]
        changed = sorted(
            k
            for k in FT_EXPERIMENT_KEYS
            if asked[k] != manifest["experiment"]["final_test"][k]
        )
        if changed:
            problems.append(
                f"final_test {', '.join(changed)} differ from the run's manifest (a new "
                "run needs a new run id; resume with the config and --arms/--tasks/"
                "--seeds/--repeats/--limit it was created with)"
            )
        if C.canonical_hash(stage.knobs) != manifest["knobs_sha256"]:
            problems.append("the episodes' knobs differ from the manifest")
        problems += verify_snapshot(layout, stage.inputs)
        if not problems:
            check_search_seeds(ft, stage.inputs, stage.jobs())
        runner.resume(layout, manifest, code, args.allow_code_change, problems)
    else:
        tasks, arms = run_tasks(run_cfg), ft["run_arms"]
        origins = runner.checked_origins(run_cfg)
        jobs = build_jobs(run_cfg, arms, tasks)
        inputs = read_inputs(run_cfg, arms, tasks)
        check_search_seeds(ft, inputs, jobs)
        stage = FinalTest(run_cfg, layout, jobs, snapshot_inputs(layout, inputs, tasks))
        manifest = make_manifest(
            run_cfg, layout.root.name, tasks, stage.jobs(), inputs, stage.knobs
        )
        manifest.update(origins)
        runner.save_new(run_cfg, layout, manifest)
    result = runner.run(stage, args, ft, FinalScheduler)
    return 0 if result in ("done", "stopped") else 1


def cmd_status(cfg: Mapping[str, Any], args: argparse.Namespace) -> int:
    """Progress bar, per-split and per-arm overview, endpoints, guards, evidence and cost."""
    layout, manifest, stage, run_cfg = load_run(cfg, args)
    states = runner.status_states(stage)
    total, final = len(states), sum(1 for s in states.values() if s["final"])
    print(
        f"RC-ECC final test {manifest['run_id']}  {C.progress_bar(final, total)} episodes final"
    )
    rows = C.status_rows(states)
    print(
        f"  {'split':<17} {'final':>9} {'running':>8} {'queued':>7} {'solved':>7} {'retries':>8} {'exhausted':>10}"
    )
    for split in [s for s in C.SPLITS if s in rows]:
        r = rows[split]
        print(
            f"  {split:<17} {r['final']:>4}/{r['total']:<4} {r['running']:>8} {r['queued']:>7} {r['solved']:>7} "
            f"{r['infra_tries'] + r['render_tries']:>8} {r['infra_exhausted']:>10}"
        )
    mismatches: dict[str, Any] = {}
    try:
        for line in layout.progress.read_text().splitlines():
            row = json.loads(line)
            if row.get("event") == "evidence_mismatch":
                mismatches[row["job"]] = row
    except (OSError, ValueError):
        pass
    print(f"  {'arm':<17} {'final':>9} {'running':>8} {'solved':>7} {'mismatch':>9}")
    for arm in manifest["run_arms"]:
        mine = {j: s for j, s in states.items() if stage.by_id[j].meta["arm"] == arm}
        print(
            f"  {arm:<17} {sum(1 for s in mine.values() if s['final']):>4}/{len(mine):<4} "
            f"{sum(1 for s in mine.values() if s['tries'] and s['tries'][-1].get('status') == 'running'):>8} "
            f"{sum(1 for s in mine.values() if (s['final'] or {}).get('success')):>7} "
            f"{sum(1 for j in mine if j in mismatches):>9}"
        )
    for line in runner.status_lines(stage, states, run_cfg["final_test"]):
        print(f"  {line}")
    if mismatches:
        print(f"  evidence mismatches: {', '.join(sorted(mismatches)[:6])}")
    print(f"  cost so far (list price, all launches): ${stage.total_cost(states):.2f}")
    return 0


def cmd_stop(cfg: Mapping[str, Any], args: argparse.Namespace) -> int:
    _, _, stage, _ = load_run(cfg, args)
    return runner.stop(stage, args.now)


def cmd_score(cfg: Mapping[str, Any], args: argparse.Namespace) -> int:
    layout, manifest, stage, run_cfg = load_run(cfg, args)
    ft = run_cfg["final_test"]
    arms = manifest["run_arms"]
    pairs = (
        [tuple(p.split(":", 1)) for p in args.pair]
        if args.pair
        else [tuple(p) for p in ft["pairs"]]
    )
    if not pairs and len(arms) == 2:
        pairs = [(arms[0], arms[1])]
    for a, b in pairs:
        if a not in arms or b not in arms or a == b:
            raise SystemExit(f"--pair {a}:{b}: two different run arms of {arms}")
    records = episode_records(layout, stage)
    doc = score(
        records,
        arms,
        pairs,
        permutations=int(ft["permutations"]),
        bootstrap=int(ft["bootstrap"]),
        seed=int(ft["stats_seed"]),
        include_mismatch=args.include_mismatch,
        invalid_as_failure=args.invalid_as_failure,
    )
    doc.update(
        run_id=manifest["run_id"],
        episodes_final=len(records),
        episodes_total=len(stage.jobs()),
    )
    print(
        f"RC-ECC final test {manifest['run_id']}  {C.progress_bar(len(records), len(stage.jobs()))} episodes final"
    )
    print(format_score(doc))
    if args.json:
        C.atomic_write_json(Path(args.json), doc)
        print(f"wrote {args.json}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = runner.commands(ap, "final_test")
    p = sub.add_parser(
        "score", help="per-arm success, GPT-6 calls and cost; paired tests"
    )
    runner.common_args(p)
    p.add_argument(
        "--pair",
        action="append",
        help="A:B, repeatable (default: final_test.pairs, or the two run arms)",
    )
    p.add_argument("--json", help="also write the score document to this file")
    p.add_argument(
        "--include-mismatch",
        action="store_true",
        help="also score episodes whose escalation log did not match their arm (evidence_policy = warn)",
    )
    p.add_argument(
        "--invalid-as-failure",
        action="store_true",
        help="count episodes still invalid after their retries as failed cells in the rates (pairs stay valid-only)",
    )
    sub.add_parser("example-config", help="print a [final_test] config section")
    args = ap.parse_args(argv)
    if args.cmd is None:
        ap.print_help()
        return 2
    if args.cmd == "example-config":
        print(EXAMPLE_CONFIG, end="")
        return 0
    if args.cmd == "plan":
        args.cmd, args.go = "run", False
    cfg = load_config(C.config_path(args.config))
    return {"run": cmd_run, "status": cmd_status, "stop": cmd_stop, "score": cmd_score}[
        args.cmd
    ](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
