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

"""Check task memory replacement and the exploration seed."""

from __future__ import annotations

from pathlib import Path

import pytest

from robots.robocasa.memory import (
    RoboCasaExplorationMemoryManager,
    TaskMemory,
    local_task_files,
    selection_errors,
    task_files,
)

TASK = "OpenDrawer"
OTHER = "StirVegetables"
CELL = f"{TASK}_target_s0"
FAMILY = f"task-family/task-family_robocasa_target_t{TASK}.md"


@pytest.fixture(autouse=True)
def _replace_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RPENT_MEMORY_MERGE_REPLACE", raising=False)


def _cell(
    memory_root: Path,
    run: Path,
    *,
    task: str = TASK,
    audit: str | None = '{"by": "explorer"}\n',
    recipe: bool = True,
    family_task: str | None = TASK,
    global_id: str = "global",
) -> Path:
    """Write one seed-0 cell: run-dir audit and recipe, inbox drafts and notes."""
    tag = f"{task}_target_s0"
    run.mkdir(parents=True, exist_ok=True)
    if audit is not None:
        (run / f"{tag}.json").write_text(audit)
    if recipe:
        (run / f"{tag}_recipe.jsonl").write_text('{"action": "rldx_arm"}\n')
    inbox = memory_root / "_internal" / "inbox" / tag
    (inbox / "wip").mkdir(parents=True, exist_ok=True)
    (inbox / "wip" / "notes.md").write_text("attempt 1: handle missed\n")
    evidence = (
        f"evidence:\n  cells: [{tag}]\n  attempts: 2\n  solved_seeds: [0]\n"
        "confidence: single-shot\n"
    )
    if family_task is not None:
        (inbox / "family.md").write_text(
            "---\nscope: task-family\nsuite: robocasa\nregime: target\n"
            f"task_id: {family_task}\ntask_language: Synthetic task\n"
            + evidence
            + "---\nThe explorer's own technique.\n"
        )
    (inbox / f"{global_id}.md").write_text(
        "---\nscope: global\nkind: strategy\ntitle: Explorer lesson\n"
        "applies_when: Offline test only\n" + evidence + "---\nA cross-task lesson.\n"
    )
    return run


def _snapshot(root: Path, task: str) -> dict[str, bytes]:
    return {
        name: (root / name).read_bytes()
        for name in task_files(task)
        if (root / name).exists()
    }


def _tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "merge.lock"
    }


def _manager(root: Path, task: str = TASK) -> RoboCasaExplorationMemoryManager:
    return RoboCasaExplorationMemoryManager(root, task_name=task, split="target")


def _selection(root: Path, task: str = TASK) -> set[str]:
    return set(TaskMemory.load(root, task, profile="local", split="target").selected)


def test_a_solved_cell_replaces_the_published_task_memory(
    tmp_path, make_corpus, monkeypatch
):
    monkeypatch.setenv("RPENT_MEMORY_MERGE_REPLACE", "1")
    root = make_corpus(tmp_path / "corpus")
    published = _snapshot(root, TASK)
    other = _snapshot(root, OTHER)
    run = _cell(root, tmp_path / "run")

    result = _manager(root).merge_memory(cell_tag=CELL, run_state_dir=run, solved=True)

    native = local_task_files(TASK, "target")
    assert result["task_memory"] == "replaced" and result["kept_reason"] is None
    assert (result["task"], result["task-family"], result["global"]) == (1, 1, 1)
    assert result["replaced"] == 2  # the published pair and the task note
    archive = root / "_internal" / "replaced" / f"{TASK}_s0"
    assert result["archived"] == [
        f"_internal/replaced/{TASK}_s0/{Path(name).name}" for name in published
    ]
    assert {path.name: path.read_bytes() for path in archive.iterdir()} == {
        Path(name).name: data for name, data in published.items()
    }
    assert not any((root / name).exists() for name in task_files(TASK))
    selection = TaskMemory.load(root, TASK, profile="local", split="target")
    assert set(selection.selected) == {
        *native[:2],
        FAMILY,
        "global/GLOBAL_MEMORY.md",
        "global/global.md",
    }
    assert result["selected"] == list(selection.selected)
    assert selection.contents[native[0]] == '{"by": "explorer"}\n'
    assert selection.contents[FAMILY].endswith("The explorer's own technique.\n")
    assert selection_errors(selection.metadata(), TASK, "target") == []
    # Another task keeps its published memory and gains only the global note.
    assert _snapshot(root, OTHER) == other
    assert _selection(root, OTHER) == {
        *task_files(OTHER),
        "global/GLOBAL_MEMORY.md",
        "global/global.md",
    }


def test_an_unsolved_cell_keeps_the_published_task_memory(tmp_path, make_corpus):
    root = make_corpus(tmp_path / "corpus")
    published = _snapshot(root, TASK)
    run = _cell(root, tmp_path / "run")

    result = _manager(root).merge_memory(
        cell_tag=CELL, run_state_dir=run, solved=False, replace=True
    )

    assert result["task_memory"] == "kept" and result["kept_reason"] == "unsolved"
    assert result["replaced"] == 0 and result["archived"] == []
    assert _snapshot(root, TASK) == published
    native_pair = local_task_files(TASK, "target")[:2]
    assert not any((root / name).exists() for name in native_pair)
    # Its task note is held back; its global note merges by the default rules.
    assert result["held"] == ["family.md"]
    assert (root / "_internal" / "held" / CELL / "family.md").is_file()
    assert not (root / FAMILY).exists()
    assert result["global"] == 1
    assert _selection(root) == {
        *task_files(TASK),
        "global/GLOBAL_MEMORY.md",
        "global/global.md",
    }
    assert not (root / "_internal" / "replaced").exists()


def test_replace_mode_publishes_only_seed_zero(tmp_path, make_corpus, monkeypatch):
    root = make_corpus(tmp_path / "corpus")
    before = _tree(root)
    monkeypatch.setenv("RPENT_MEMORY_MERGE_REPLACE", "1")

    with pytest.raises(ValueError, match="--seed 0"):
        RoboCasaExplorationMemoryManager(
            root,
            task_name=TASK,
            split="target",
            memory_access="inbox_write",
            inbox_cell_tag=f"{TASK}_target_s3",
        )
    with pytest.raises(ValueError, match="seed-0 cell"):
        _manager(root).merge_memory(
            cell_tag=f"{TASK}_target_s3", run_state_dir=tmp_path / "run", solved=True
        )
    assert _tree(root) == before


TASKS = (TASK, OTHER, "CloseFridge", "TurnOnStove", "OpenCabinet", "CoffeeSetupMug")
