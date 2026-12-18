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

"""Tool result parsing shared by the live planners and offline transcript scoring."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


def transcript_value(content: Any) -> Any:
    """Undo the JSON encoding applied when saving a tool return."""
    if isinstance(content, str):
        try:
            return json.loads(content)
        except ValueError:
            return None
    return content


def result_object(content: Any) -> dict | None:
    """Read the first object in a tool return, including JSON text parts."""
    for item in content if isinstance(content, list) else [content]:
        item = transcript_value(item)
        if isinstance(item, dict):
            return item
    return None


def result_error(result: Mapping[str, Any]) -> str | None:
    """Return error text from either a top-level or Toolkit-wrapped step result.

    Real Toolkit stateful tools capture ``{"step": ..., "log": {"command": ..., "result": <raw>}}``,
    so an action error returned without raising lives under ``result["log"]["result"]["error"]``.
    """
    err = result.get("error")
    if err:
        return str(err)
    log = result.get("log")
    if isinstance(log, Mapping):
        if log.get("error"):
            return str(log["error"])
        inner = log.get("result")
        if isinstance(inner, Mapping) and inner.get("error"):
            return str(inner["error"])
    return None


def tool_failed(name: str, result: dict) -> bool:
    """A successful state read can contain an earlier action's error."""
    if name == "view_env_state":
        return bool(result.get("error"))
    return bool(result_error(result))
