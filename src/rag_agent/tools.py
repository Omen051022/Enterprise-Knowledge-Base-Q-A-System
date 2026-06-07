from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ToolSpec:
    name: str
    description: str
    fn: Callable[..., Any]


@dataclass
class ToolResult:
    tool: str
    ok: bool
    output: Any
    meta: dict[str, Any]
