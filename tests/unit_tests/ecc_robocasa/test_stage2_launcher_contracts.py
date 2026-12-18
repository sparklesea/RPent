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

"""Run the real shell launcher with a local argument recorder."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import hybrid_episode as H
from tests.unit_tests.ecc_robocasa.launch_support import (
    HYBRID,
    launcher_files,
    record_launch,
)


@pytest.fixture
def launch(tmp_path):
    """Run hybrid_cell.sh with the runner's own environment builder, as stage2.py launches it."""
    cfg, venv, corpus = launcher_files(tmp_path)

    def run(
        rule=H.Rule(False, 12, 4),
        split="atomic",
        task="CloseFridge",
        *,
        overrides=None,
    ):
        endpoint = C.endpoints_from_config(cfg)[0]
        env = H.hybrid_env(
            cfg,
            split=split,
            try_n=1,
            endpoint=endpoint,
            rule=rule,
            timeout_s=H.TARGET50_TIMEOUT_S[split],
            parent={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
        )
        return record_launch(tmp_path, HYBRID, split, task, 11, corpus, env, overrides)

    run.cfg, run.venv, run.corpus = cfg, venv, corpus
    yield run
    for path in (corpus, corpus / "global", corpus / "task-specific"):
        path.chmod(0o755)


def test_plan_on_leaves_the_switch_unset_and_rules_reach_rpent(launch):
    proc, dump, _ = launch(
        H.Rule(True, 6, 2), split="composite_seen", task="PreSoakPan"
    )
    assert proc.returncode == 0, proc.stderr
    env = dump["env"]
    assert (
        "RPENT_ESCALATION_PLAN" not in env
    )  # on, as in the Target50 launcher without ABL_PLAN=0
    assert (env["RPENT_ESCALATION_CHECKIN"], env["RPENT_ESCALATION_ERRORS"]) == (
        "6",
        "2",
    )
    assert dump["argv"][dump["argv"].index("--planner-timeout-s") + 1] == "3600"


def test_rpent_cli_parses_the_launch_as_an_evaluation_with_read_only_memory(launch):
    from rpent.cli.main import _build_argparser
    from rpent.robots import get_robot_spec

    proc, dump, out = launch()
    assert proc.returncode == 0, proc.stderr
    parser = _build_argparser()
    spec = get_robot_spec("robocasa")
    spec.add_cli_args(parser, use_dashboard=False)
    args = parser.parse_args(dump["argv"][1:])
    assert not args.explore and args.seed == 11 and args.memory_profile == "local"
    assert (args.planner_timeout_s, args.max_turns) == (1800, 100)
    config = spec.parse_config(args)
    assert config.recipe_tag == "CloseFridge_target_s11"
    assert Path(config.output_dir) == out
    # Evaluation builds RoboCasa's task-bounded memory manager, which is read-only.
    from robots.robocasa.memory import RoboCasaMemoryManager, TaskMemory

    selection = TaskMemory.load(
        launch.corpus, "CloseFridge", profile="local", split="target"
    )
    manager = RoboCasaMemoryManager(selection)
    assert manager._memory_access == "read_only"
    write = manager.get_common_tool_bindings()["write_text_file"][1]
    with pytest.raises(PermissionError, match="writing to memory is denied"):
        write(path=str(launch.corpus / "global" / "NOTE.md"), content="x")


def test_qwen_alone_switch_turns_the_senior_off(launch):
    """ECC_RC_ESCALATION=0 (final-test Qwen-alone arms) is the launcher's ABL_ESCALATION=0."""
    proc, dump, _ = launch(
        overrides={
            "ECC_RC_ESCALATION": "0",
            "ECC_RC_STALL": "",
            "ECC_RC_MAX_VETOES": "",
        }
    )
    assert proc.returncode == 0, proc.stderr
    assert dump["env"]["RPENT_ESCALATION"] == "0"
    assert "RPENT_CLOUD_CORRECTIONS" not in dump["env"]
    assert "senior=off" in proc.stdout
    proc, dump, _ = launch(overrides={"ECC_RC_ESCALATION": "1"})
    assert proc.returncode == 0 and dump["env"]["RPENT_ESCALATION"] == "1"
    assert "senior=off" not in proc.stdout


def test_search_launch_matches_routing_evidence(launch):
    launch.cfg["senior"].update(
        max_share=1.0, max_vetoes=0, stall="off", reasoning_effort="high"
    )
    proc, dump, _ = launch()
    assert proc.returncode == 0, proc.stderr
    expected = H.expected_routing(launch.cfg, H.Rule(False, 12, 4))
    for key in ("max_share", "max_vetoes", "stall"):
        assert dump["env"][f"RPENT_ESCALATION_{key.upper()}"] == str(expected[key])
    assert dump["env"]["RPENT_ESCALATION_REASONING_EFFORT"] == "high"
