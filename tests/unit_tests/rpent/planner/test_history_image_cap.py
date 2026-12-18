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

"""History pruning respects both the image and byte limits."""

from __future__ import annotations

from typing import Any

from pydantic_ai import BinaryContent
from pydantic_ai.messages import (
    ModelRequest,
    UserPromptPart,
)

from rpent.planner.api_loop import _prune_history_images

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 64


def frame(tag: int) -> BinaryContent:
    return BinaryContent(data=PNG + bytes([tag]), media_type="image/png")


def history(n: int) -> list[ModelRequest]:
    return [
        ModelRequest(parts=[UserPromptPart(content=[f"step {i}", frame(i)])])
        for i in range(n)
    ]


def kept_tags(messages: list[Any]) -> list[int]:
    return [
        item.data[-1]
        for message in messages
        for item in message.parts[0].content
        if isinstance(item, BinaryContent)
    ]


def test_the_cap_keeps_the_newest_images_in_order(monkeypatch):
    monkeypatch.delenv("RPENT_MAX_HISTORY_IMAGE_MIB", raising=False)
    monkeypatch.setenv("RPENT_MAX_HISTORY_IMAGES", "3")
    messages = history(10)
    pruned = _prune_history_images(messages)
    assert kept_tags(pruned) == [7, 8, 9]
    dropped = [
        item
        for message in pruned[:7]
        for item in message.parts[0].content
        if isinstance(item, str) and "omitted" in item
    ]
    assert len(dropped) == 7  # every older frame is replaced by the note, text kept
    assert [m.parts[0].content[0] for m in pruned] == [f"step {i}" for i in range(10)]
    assert kept_tags(messages) == list(range(10))  # the history itself is not modified


def test_the_cap_and_the_byte_budget_both_apply(monkeypatch):
    big = BinaryContent(data=b"x" * (3 * 1024 * 1024), media_type="image/png")
    messages = [ModelRequest(parts=[UserPromptPart(content=[big])]) for _ in range(4)]
    monkeypatch.delenv("RPENT_MAX_HISTORY_IMAGE_MIB", raising=False)
    monkeypatch.setenv("RPENT_MAX_HISTORY_IMAGES", "40")
    # the 4 MiB default keeps the 2 newest 3 MiB frames; the cap of 40 does not add any
    assert (
        sum(
            isinstance(i, BinaryContent)
            for m in _prune_history_images(messages)
            for i in m.parts[0].content
        )
        == 2
    )
    monkeypatch.setenv(
        "RPENT_MAX_HISTORY_IMAGES", "1"
    )  # a hard cap, also below the 2-frame minimum
    assert (
        sum(
            isinstance(i, BinaryContent)
            for m in _prune_history_images(messages)
            for i in m.parts[0].content
        )
        == 1
    )
    monkeypatch.setenv(
        "RPENT_MAX_HISTORY_IMAGE_MIB", "0"
    )  # no byte budget: the cap alone
    monkeypatch.setenv("RPENT_MAX_HISTORY_IMAGES", "3")
    assert kept_tags(_prune_history_images(history(6))) == [3, 4, 5]


# -- on the wire ----------------------------------------------------------------------------
