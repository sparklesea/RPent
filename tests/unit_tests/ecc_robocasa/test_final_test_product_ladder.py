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

"""A Stage 2 rule keeps its position on the ladder used during search."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.ecc_robocasa import common as C
from scripts.ecc_robocasa import final_test as FT
from scripts.ecc_robocasa import hybrid_episode as HE
from scripts.ecc_robocasa import stage2 as S2

#: K=6 also appears at a different position on the default ladder.
K63 = (
    HE.Rule(False, 6, 4),
    HE.Rule(True, 6, 4),
    HE.Rule(False, 3, 4),
    HE.Rule(True, 3, 4),
    HE.Rule(True, 3, 3),
    HE.Rule(True, 3, 2),
)


def _rows(ladder):
    return [
        {"rung": i, "config": r.config_name(i), **r.as_json()}
        for i, r in enumerate(ladder, 1)
    ]


def _rule_file(ladder, rung, *, own_ladder=True):
    rule = ladder[rung - 1]
    doc = {
        "task": "CloseFridge",
        "rule": rule.as_json(),
        "config": rule.config_name(rung),
        "rung": rung,
    }
    if own_ladder:
        doc["ladder"] = FT.ladder_names(ladder)
    return doc


@pytest.mark.parametrize("rung", range(1, 7))
def test_a_k63_rule_takes_its_rung_from_its_product_or_its_own_ladder(rung):
    doc = _rule_file(K63, rung)
    want = {
        "plan": K63[rung - 1].plan,
        "checkin": K63[rung - 1].checkin,
        "errors": K63[rung - 1].errors,
        "rung": rung,
    }
    assert FT.parse_rule(doc, ladder=FT.product_ladder({"ladder": _rows(K63)})) == want
    assert FT.parse_rule(doc) == want  # the rule file's own ladder
    with pytest.raises(ValueError, match="disagrees|not a rung"):
        FT.parse_rule(
            _rule_file(K63, rung, own_ladder=False)
        )  # K=3 is absent from the default ladder and K=6 sits elsewhere.


@pytest.mark.parametrize("rung", range(1, 7))
def test_rules_of_the_leaders_ladder_read_as_before(rung):
    doc = _rule_file(HE.LEADER_LADDER, rung)
    want = FT.parse_rule(_rule_file(HE.LEADER_LADDER, rung, own_ladder=False))
    assert want["rung"] == rung
    assert (
        FT.parse_rule(
            doc, ladder=FT.product_ladder({"ladder": _rows(HE.LEADER_LADDER)})
        )
        == want
    )
    assert FT.parse_rule(doc) == want


def test_a_rule_file_whose_ladder_disagrees_with_its_product_is_refused():
    with pytest.raises(ValueError, match="disagrees with its product"):
        FT.parse_rule(_rule_file(K63, 2), ladder=HE.LEADER_LADDER)
    with pytest.raises(ValueError, match="not the name of rung"):
        FT.parse_rule({**_rule_file(K63, 2), "ladder": ["c2_gptplan_K6_N4"]})
    bad = _rows(K63)
    bad[1]["config"] = "c2_gptplan_K12_N4"
    with pytest.raises(ValueError, match="is not rung 2"):
        FT.product_ladder({"ladder": bad})
    assert FT.product_ladder({}) is None and FT.product_ladder(None) is None


def test_read_rules_labels_each_product_on_its_own_ladder(tmp_path):
    tasks = [("atomic", "CloseFridge"), ("atomic", "OpenDrawer")]
    for name, ladder, rungs in (
        ("k63", K63, (3, 6)),
        ("old", HE.LEADER_LADDER, (1, 4)),
    ):
        folder = tmp_path / name
        folder.mkdir()
        for (_, task), rung in zip(tasks, rungs):
            (folder / f"{task}.json").write_text(
                json.dumps({**_rule_file(ladder, rung), "task": task})
            )
        source = {"folder": str(folder), "name": "{task}.json"}
        rules = FT.read_rules(
            source,
            tasks,
            allow_off_ladder=False,
            ladder=FT.product_ladder({"ladder": _rows(ladder)}),
        )
        assert [rules[t]["rung"] for _, t in tasks] == list(rungs)
        assert [
            (rules[t]["plan"], rules[t]["checkin"], rules[t]["errors"])
            for _, t in tasks
        ] == [
            (ladder[r - 1].plan, ladder[r - 1].checkin, ladder[r - 1].errors)
            for r in rungs
        ]


def test_search_seed_metadata_must_agree(tmp_path):
    path = tmp_path / "CloseFridge.json"
    source = {"folder": str(tmp_path), "name": "{task}.json"}
    tasks = [("atomic", "CloseFridge")]
    path.write_text(json.dumps({**_rule_file(K63, 1), "task": "OpenDrawer"}))
    with pytest.raises(SystemExit, match="another task"):
        FT.read_rules(source, tasks, allow_off_ladder=False)
    path.write_text(json.dumps({**_rule_file(K63, 1), "search_seed": 7}))
    with pytest.raises(SystemExit, match="disagrees with product seed 11"):
        FT.read_rules(source, tasks, allow_off_ladder=False, search_seed=11)
    path.write_text(json.dumps({**_rule_file(K63, 1), "search_seed": True}))
    with pytest.raises(SystemExit, match="invalid search seed"):
        FT.read_rules(source, tasks, allow_off_ladder=False)


@pytest.fixture
def stage(tmp_path):
    cfg = S2.stage2_config(
        C.load_config(Path(S2.__file__).with_name("config.example.toml"))
    )
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    product = {
        "corpus": str(corpus),
        "corpus_tree_sha256": C.tree_hash({}),
        "product_json_sha256": "hash",
    }
    return S2.Stage2(cfg, C.RunLayout(tmp_path), [("atomic", "CloseFridge")], product)


def test_first_valid_success_and_held_out_seed(stage):
    task = stage.jobs()[0].task
    assert [(r.plan, r.checkin, r.errors) for r in stage.ladder] == [
        (False, 12, 4),
        (True, 12, 4),
        (False, 6, 4),
        (True, 6, 4),
        (True, 6, 3),
        (True, 6, 2),
    ]
    jobs = stage.jobs()
    states = {job.job_id: {} for job in jobs}
    first = states[jobs[0].job_id]
    assert stage.decision(task, states) is None and not stage.eligible(jobs[1], states)
    first["final"] = {"class": "infra_exhausted"}
    assert stage.decision(task, states) == ("blocked", 1)
    for job in jobs:
        assert stage.eligible(job, states)
        states[job.job_id]["final"] = {"class": "valid", "success": False}
    assert stage.decision(task, states) == ("fallback_all_failed", 6)
    first["final"]["success"] = True
    assert stage.decision(task, states) == ("first_success", 1)
    assert not stage.eligible(jobs[1], states)
    expected = HE.expected_routing(stage.cfg, stage.ladder[0])
    assert HE.config_row_problems({**expected, "time_replan_s": 5}, expected)
    ft = {"arms": {"race": {"rule": "s2"}}}
    job = C.Job("eval", task, "atomic", 11, 0, meta={"arm": "race"})
    with pytest.raises(SystemExit, match="reuse search seed 11"):
        FT.check_search_seeds(ft, {"rules": {task: {"search_seed": 11}}}, [job])


def test_invalid_routing_cannot_count_as_a_ladder_success(stage):
    cfg, layout = stage.cfg, stage.layout
    pool = C.ServerPool(cfg, layout, {}, lambda e: None)
    scheduler = S2.LadderScheduler(
        cfg, layout, stage, pool, infra_retries=0, render_retries=0
    )
    job = stage.jobs()[0]
    out = stage.try_dir(job, 1)
    # The simulator succeeded, but the routing log is missing.
    C.atomic_write_json(out / "result.json", {"valid": True, "success": True})
    state = scheduler.state(job.job_id)
    state["tries"].append({"dir": str(out), "n": 1})
    scheduler.finish_try(job.job_id, state, 0)

    record = C.read_json(stage.record_path(job.task, 1))
    assert record["final_class"] == "infra_exhausted"
    assert record["valid"] is False and record["success"] is None
    rule = stage.build_rule(job.task, "fallback_infra_blocked", stage.fallback)
    assert rule["episodes"] == 0 and rule["launches"] == 1
