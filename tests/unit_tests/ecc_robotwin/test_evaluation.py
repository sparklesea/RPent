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


"""Exercise the evaluation CLIs without a simulator or an API server."""

import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest

from scripts.ecc import run_escalation_batch80 as batch
from scripts.ecc_robotwin import (
    evaluation,
    run_collab_eval,
    run_ecc_stage1,
    run_ecc_stage2,
    run_ecc_stage2_random,
)
from scripts.ecc_robotwin.twin_runtime import load_tasks, write_json

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
RULE = {"gpt_plan": True, "checkin_K": 6, "errors_N": 3}


def test_libero_counts_only_selected_started_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNNER_SCRIPT", "run_ecc_rules.sh")
    monkeypatch.setenv("RULES_DIR", str(tmp_path))
    write_json(tmp_path / "10_task_t0.json", {"search_seed": 0, "rule": RULE})
    argv = ["batch", str(tmp_path), "--only", "libero_10_task:0"]
    monkeypatch.setattr(sys, "argv", argv + ["--seeds", "1,0"])
    with pytest.raises(ValueError, match="overlaps"):
        batch.main()
    assert not (tmp_path / "batch.json").exists()
    monkeypatch.setattr(sys, "argv", argv)
    write_json(
        tmp_path / "stale/result.json",
        {"suite": "libero_10_task", "task": 0, "success": True, "started": True},
    )
    calls = []

    def launch(out, suite, task, *args):
        calls.append(task)
        out.mkdir(exist_ok=True)
        return {
            "suite": suite,
            "task": task,
            "started": len(calls) > 1,
            "success": False,
            "returncode": 1,
            "api_retries": 0,
            "turns": None,
        }

    monkeypatch.setattr(batch, "launch", launch)
    with pytest.raises(SystemExit, match="1"):
        batch.main()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["pending"] == summary["planned"] == 1
    assert summary["finished"] == summary["success"] == 0
    batch.main()
    batch.main()
    assert calls == [0, 0]
    assert json.loads((tmp_path / "summary.json").read_text())["by_task"] == {
        "libero_10_task:0": "0/1"
    }


def test_fast_mode_retains_other_suites_and_frozen_rules(tmp_path):
    for suite in batch.SUITES:
        path = tmp_path / f"{suite.removeprefix('libero_')}_t0.json"
        write_json(path, {"search_seed": 0, "rule": RULE})
        env = {
            "PATH": os.environ["PATH"],
            "SUITE": suite,
            "TASK": "0",
            "RULES_DIR": str(tmp_path),
            "RACE_A3B_MODEL": "offline",
        }
        cmd = [
            SCRIPTS / "race_paper.sh",
            "--libero-fast",
            sys.executable,
            SCRIPTS / "ecc/rule.py",
        ]
        k = 1 if suite.startswith(("libero_10_", "libero_goal_")) else 6
        assert (
            subprocess.check_output(cmd, env=env, text=True).strip()
            == f"1 {k} 3 offline"
        )
        assert json.loads(path.read_text())["rule"] == RULE


@pytest.fixture
def offline(tmp_path, monkeypatch):
    task = load_tasks(2)[0]["task_name"]
    memory = tmp_path / "memory/robotwin"
    for name in [task, f"robotwin_{task}_demo_randomized"]:
        for suffix in [".json", "_recipe.jsonl"]:
            write_json(memory / "task-specific" / f"{name}_s0{suffix}", {})
    write_json(
        tmp_path / "rules" / f"{task}.json",
        {
            "search_seed": load_tasks(1)[0]["seed"],
            "task": task,
            "config": "test",
            "rule": RULE,
        },
    )
    fake = tmp_path / "rpent"
    fake.write_text("""#!/bin/sh
echo "$@"
[ -n "$SUCCESS" ] || exit 1
echo '{"steps":[{"result":{"episode_status":{"eval_success":'"$SUCCESS"'}}}]}' > "$OUTPUT_DIR/states.json"
echo '{"role":"senior","input_tokens":1000,"cached_input_tokens":100,"output_tokens":70}' > "$OUTPUT_DIR/escalation.jsonl"
echo '{"elapsed_s":9.5}' > "$OUTPUT_DIR/transcript_test.json"
case "$*" in *--explore*)
  mkdir -p "$OUTPUT_DIR/sessions/session_001"
  mv "$OUTPUT_DIR/states.json" "$OUTPUT_DIR/sessions/session_001/"
esac
""")
    fake.chmod(0o755)
    monkeypatch.setenv("RPENT_REPO_ROOT", str(tmp_path))
    for key in ("RPENT_BIN", "RPENT_PYTHON"):
        monkeypatch.setenv(key, str(fake))
    for key in ("RPENT_API_KEY", "INFINI_API_KEY"):
        monkeypatch.setenv(key, "offline")
        monkeypatch.setenv(
            key.replace("API_KEY", "BASE_URL"), "https://offline.invalid"
        )
    monkeypatch.setenv("RACE_WORKER_MODEL", "openai-chat:qwen3.8-27b")
    monkeypatch.delenv("SUCCESS", raising=False)
    starts = []

    def start(gpu, *args):
        starts.append(gpu)
        return None, "offline"

    for module in [evaluation, run_ecc_stage1, run_ecc_stage2, run_ecc_stage2_random]:
        monkeypatch.setattr(module, "start_shared_vla", start)
        monkeypatch.setattr(module, "stop_shared_vla", lambda proc: None)
    return (
        str(memory),
        ["--assets-path", str(tmp_path), "--model-path", str(tmp_path), "--gpus", "0"],
        starts,
    )


@pytest.mark.parametrize(
    "method",
    ["collab", "qwen", "gpt", "brace", "plan_timed"],
)
def test_retry_only_when_environment_result_missing(
    method, offline, tmp_path, monkeypatch
):
    memory, flags, starts = offline
    module = import_module(f"scripts.ecc_robotwin.run_{method}_eval")
    out = tmp_path / "test"
    if method in ("qwen", "gpt"):
        args = [memory]
    elif method == "collab":
        args = [str(tmp_path / "rules"), memory, memory]
    else:
        args = ["--qwen-memory-dir", memory, "--gpt-memory-source", memory]
    argv = [
        method,
        str(out),
        *args,
        *flags,
        "--task-limit",
        "1",
        "--entry-indexes",
        "2",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert module.main() == 1
    status = json.loads((out / "status.json").read_text())
    assert status["finished_count"] == 0 and status["pending_count"] == 1
    monkeypatch.setenv("SUCCESS", "false")
    assert module.main() == 0
    monkeypatch.setenv("SUCCESS", "true")
    assert module.main() == 0
    assert starts == ["0", "0"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["success"] == summary["pending_count"] == 0 and summary["runs"] == 1
    if method != "gpt":
        assert (
            "--model openai-chat:qwen3.8-27b"
            in next(out.glob("*/stdout.log")).read_text()
        )
    if method == "collab":
        monkeypatch.setattr(sys, "argv", argv[:-1] + ["1"])
        with pytest.raises(ValueError, match="overlaps"):
            module.main()
        assert len(starts) == 2


@pytest.mark.parametrize("search", [run_ecc_stage2, run_ecc_stage2_random])
def test_search_controls_match_evaluation(search, offline, tmp_path, monkeypatch):
    memory, flags, starts = offline
    monkeypatch.setenv("SUCCESS", "true")
    monkeypatch.setenv("RPENT_ESCALATION_MAX_SHARE", "1")
    monkeypatch.setenv("RPENT_ESCALATION_STALL", "off")
    monkeypatch.setenv("RPENT_ESCALATION_MAX_VETOES", "0")
    task = load_tasks(1)[0]
    monkeypatch.setattr(search, "load_tasks", lambda *args: [task])
    rules = str(tmp_path / "frozen")
    monkeypatch.setattr(
        sys, "argv", ["search", str(tmp_path / "search"), rules, memory, *flags]
    )
    assert search.main() == 0
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collab",
            str(tmp_path / "test"),
            rules,
            memory,
            memory,
            *flags,
            "--task-limit",
            "1",
            "--entry-indexes",
            "2",
        ],
    )
    assert run_collab_eval.main() == 0
    summary = json.loads((tmp_path / "test/summary.json").read_text())
    assert summary["avg_gpt_calls_per_success"] == summary["success"] == 1
    assert summary["paper"]["table_ii"]["gpt_cost_usd"] == pytest.approx(0.0126)
    assert summary["paper"]["table_ii"]["elapsed_s"] == 9.5
    assert json.loads((tmp_path / "search/summary.json").read_text())[
        "cloud_usd"
    ] == pytest.approx(0.0126)
    monkeypatch.setenv("RPENT_ESCALATION_MAX_SHARE", "0.2")
    with pytest.raises(ValueError, match="routing controls differ"):
        run_collab_eval.main()
    assert len(starts) == 2


def test_state_without_action_result_and_legacy_steps(tmp_path):
    state = {"episode_status": {"eval_success": False}}
    path = tmp_path / "states.json"
    write_json(path, {"steps": [{"state": state}]})
    assert run_collab_eval.parse_episode(tmp_path)["environment_success"] is False
    write_json(
        path,
        {
            "steps": [
                {"state": state},
                {"result": {"episode_status": {"eval_success": True}}},
            ]
        },
    )
    assert run_collab_eval.parse_episode(tmp_path)["solved"]
    write_json(path, {"steps": [{"state": {"episode_status": None}}]})
    assert run_collab_eval.parse_episode(tmp_path)["environment_success"] is None


def test_exploration_retries_only_missing_sessions(offline, tmp_path, monkeypatch):
    memory, flags, starts = offline
    root = tmp_path / "exploration"
    task = load_tasks(0)[0]["task_name"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "explore",
            str(root),
            str(tmp_path / "corpus"),
            "--source-memory",
            memory,
            "--only",
            task,
            *flags,
        ],
    )
    assert run_ecc_stage1.main() == 1
    assert json.loads((root / "status.json").read_text())["pending_count"] == 1
    monkeypatch.setenv("SUCCESS", "false")
    assert run_ecc_stage1.main() == 0
    assert (
        json.loads(next(root.glob("*/result.json")).read_text())["environment_success"]
        is False
    )
    assert run_ecc_stage1.main() == 0
    assert starts == ["0", "0"]
    assert next((root / ".attempts").glob("*/stdout.log")).exists()


def test_libero_refuses_unlabelled_results_and_partial_usage(tmp_path):
    output = tmp_path / "01_test_task0_seed1"
    write_json(output / "result.json", {"started": True, "success": True})
    with pytest.raises(ValueError, match="policy"):
        batch.run_one(tmp_path, 1, "test", 0, policy={"planner": "cloud"})
    (output / "escalation.jsonl").write_text('{"role": "senior",')
    assert batch.outcome(output)["gpt_cost_usd"] is None
