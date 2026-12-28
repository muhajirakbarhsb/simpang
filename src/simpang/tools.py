"""Import an agent's tools: from an MCP server (tools/list only) or from a YAML/JSON file.

simpang never calls a tool. Tool names, descriptions and schemas are untrusted text from a third party: they are
stored as data, normalised, length-capped, and must never be pasted into an LLM prompt as instructions.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import httpx
import yaml
from pydantic import BaseModel, Field

PROTOCOL_VERSION = "2025-06-18"
MAX_DESCRIPTION_CHARS = 2000
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NAME = re.compile(r"^[A-Za-z0-9_.\-/]{1,128}$")


class Tool(BaseModel):
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    server: str | None = None  # which MCP server it came from (for two-stage routing later)

    @property
    def option_id(self) -> str:
        return f"{self.server}/{self.name}" if self.server else self.name


class ToolSet(BaseModel):
    source: str
    tools: list[Tool]

    def names(self) -> list[str]:
        return [t.option_id for t in self.tools]


def _clean(text: Any) -> str:
    text = _CONTROL.sub("", str(text or "")).strip()
    return text[:MAX_DESCRIPTION_CHARS]


def _to_tool(raw: dict[str, Any], server: str | None) -> Tool:
    name = str(raw.get("name", "")).strip()
    if not _NAME.match(name):
        raise ValueError(f"invalid tool name {name!r}")
    schema = raw.get("inputSchema") or raw.get("input_schema") or raw.get("parameters") or {}
    return Tool(name=name, description=_clean(raw.get("description")), input_schema=schema, server=server)


def from_file(path: str | Path, server: str | None = None) -> ToolSet:
    """Accepts `{tools: [...]}`, a bare list, or an MCP `tools/list` result (`{result: {tools: [...]}}`)."""
    data = yaml.safe_load(Path(path).read_text())
    if isinstance(data, dict) and "result" in data:
        data = data["result"]
    if isinstance(data, dict):
        server = server or data.get("server")
        data = data.get("tools", [])
    tools = [_to_tool(t, server) for t in data]
    _no_duplicates(tools)
    return ToolSet(source=str(path), tools=tools)


def _no_duplicates(tools: list[Tool]) -> None:
    seen: set[str] = set()
    for t in tools:
        if t.option_id in seen:
            raise ValueError(f"duplicate tool {t.option_id!r}")
        seen.add(t.option_id)


def _parse_response(resp: httpx.Response) -> dict[str, Any]:
    """Streamable HTTP servers answer with JSON or with an SSE stream carrying the JSON-RPC message."""
    resp.raise_for_status()
    if resp.headers.get("content-type", "").startswith("text/event-stream"):
        for line in resp.text.splitlines():
            if line.startswith("data:"):
                msg = json.loads(line[5:].strip())
                if "result" in msg or "error" in msg:
                    return msg
        raise ValueError("no JSON-RPC response in event stream")
    return resp.json()


def from_mcp(url: str, server: str | None = None, timeout: float = 30.0,
             transport: httpx.BaseTransport | None = None) -> ToolSet:
    """List tools of a Streamable HTTP MCP server. Token (if any) from SIMPANG_MCP_TOKEN; never logged or stored."""
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    if token := os.environ.get("SIMPANG_MCP_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    with httpx.Client(timeout=timeout, follow_redirects=False, transport=transport) as http:
        init = http.post(url, headers=headers, json={
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                       "clientInfo": {"name": "simpang", "version": "0.0.1"}},
        })
        msg = _parse_response(init)
        if "error" in msg:
            raise RuntimeError(f"initialize failed: {msg['error']}")
        if sid := init.headers.get("mcp-session-id"):
            headers["Mcp-Session-Id"] = sid
        http.post(url, headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})

        tools: list[Tool] = []
        cursor: str | None = None
        for page in range(1, 101):  # hard stop against a server that never ends pagination
            params = {"cursor": cursor} if cursor else {}
            msg = _parse_response(http.post(url, headers=headers, json={
                "jsonrpc": "2.0", "id": page + 1, "method": "tools/list", "params": params}))
            if "error" in msg:
                raise RuntimeError(f"tools/list failed: {msg['error']}")
            result = msg.get("result", {})
            tools += [_to_tool(t, server) for t in result.get("tools", [])]
            cursor = result.get("nextCursor")
            if not cursor:
                break
    _no_duplicates(tools)
    return ToolSet(source=url, tools=tools)


def save(toolset: ToolSet, path: str | Path) -> None:
    data = {"source": toolset.source, "tools": [t.model_dump(exclude_none=True) for t in toolset.tools]}
    Path(path).write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
