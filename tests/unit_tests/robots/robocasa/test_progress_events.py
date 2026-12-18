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

"""BRACE task progress on RoboCasa Target50."""

from __future__ import annotations

import json
from pathlib import Path

from robots.robocasa.progress import REQ, UNLISTED, score

REPO = Path(__file__).resolve().parents[4]


def test_every_target50_task_has_a_progress_rule():
    manifest = json.loads(
        (REPO / "robots" / "robocasa" / "eval" / "target50_v2.json").read_text()
    )
    tasks = {
        task if isinstance(task, str) else task["task"]
        for split in manifest["splits"].values()
        for task in split["tasks"]
    }
    assert len(tasks) == 50
    assert set(REQ) | UNLISTED == tasks
    assert not set(REQ) & UNLISTED


def test_score_counts_satisfied_required_predicates():
    progress = {"obj_on_stove": True, "kettle_on_site": False, "burner_on": True}
    assert score("KettleBoiling", progress) == 2
    assert score("KettleBoiling", None) == 0
    assert score("OpenDrawer", {"joint_p": "open"}) == 0
