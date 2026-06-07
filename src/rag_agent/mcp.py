"""MCP (Model Context Protocol) compatibility layer.

Exposes agent tools via standard MCP JSON-RPC 2.0 endpoints:
  - tools/list   : enumerate available tools with JSON Schema parameters
  - tools/call   : invoke a tool by name with arguments
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class MCPToolParam:
    name: str
    type: str = "string"
    description: str = ""
    required: bool = False


@dataclass
class MCPToolDef:
    """MCP-compliant tool definition with JSON Schema input schema."""
    name: str
    description: str
    inputSchema: dict[str, Any] = field(default_factory=dict)
    _fn: Callable[..., Any] | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.inputSchema,
        }


class MCPRegistry:
    """Central registry of MCP tools."""

    def __init__(self) -> None:
        self._tools: dict[str, MCPToolDef] = {}

    def register(
        self,
        name: str,
        description: str,
        fn: Callable[..., Any],
        params: list[MCPToolParam] | None = None,
    ) -> None:
        props = {}
        required = []
        for p in (params or []):
            props[p.name] = {"type": p.type, "description": p.description}
            if p.required:
                required.append(p.name)
        self._tools[name] = MCPToolDef(
            name=name,
            description=description,
            inputSchema={
                "type": "object",
                "properties": props,
                "required": required,
            },
            _fn=fn,
        )

    def list_tools(self) -> list[dict]:
        return [t.to_dict() for t in self._tools.values()]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict:
        tool = self._tools.get(name)
        if not tool or not tool._fn:
            return {
                "content": [{"type": "text", "text": f"Tool not found: {name}"}],
                "isError": True,
            }
        try:
            result = tool._fn(**arguments)
            text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            return {
                "content": [{"type": "text", "text": text}],
                "isError": False,
            }
        except Exception as e:
            return {
                "content": [{"type": "text", "text": str(e)}],
                "isError": True,
            }
