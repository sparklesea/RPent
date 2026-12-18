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

"""Resolve a frozen LIBERO-Pro rule for one evaluation episode."""

import json
import os
import warnings
from pathlib import Path

FAST_SUITES = {
    "libero_10_task",
    "libero_10_swap",
    "libero_goal_task",
    "libero_goal_swap",
}


def evaluation_rule(suite: str, task: int, seed: int) -> dict:
    tag = f"{suite.removeprefix('libero_')}_t{task}"
    path = Path(os.environ["RULES_DIR"]) / f"{tag}.json"
    doc = json.loads(path.read_text())
    if doc.get("task", tag) != tag:
        raise ValueError(f"Wrong task in {path}")
    if doc.get("search_seed") is None:
        warnings.warn(f"{path}: legacy rule has no search seed", stacklevel=2)
    elif int(doc["search_seed"]) == seed:
        raise ValueError(f"{tag}: evaluation overlaps search seed {seed}")
    rule = doc["rule"]
    fast = os.getenv("RACE_LIBERO_FAST") == "1"
    model = os.getenv("RACE_WORKER_MODEL") or doc.get(
        "worker_model", "openai-chat:qwen3.6-27b"
    )
    return {
        "gpt_plan": int(rule["gpt_plan"]),
        "checkin_K": 1 if fast and suite in FAST_SUITES else int(rule["checkin_K"]),
        "errors_N": int(rule["errors_N"]),
        "worker_model": model,
    }


if __name__ == "__main__":
    params = evaluation_rule(
        os.environ["SUITE"], int(os.environ["TASK"]), int(os.getenv("SEED") or 1)
    )
    print(
        params["gpt_plan"],
        params["checkin_K"],
        params["errors_N"],
        params["worker_model"],
    )
