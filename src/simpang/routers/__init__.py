"""Routers: anything that picks one option for a user turn. `get_router("claude:claude-opus-5-5")` etc."""

from __future__ import annotations

from simpang.routers.base import Decision, Router


def get_router(spec: str) -> Router:
    """`keyword`, `laya[:multilingual|english]`, `claude[:model-id]`."""
    name, _, arg = spec.partition(":")
    if name == "keyword":
        from simpang.routers.keyword import KeywordRouter

        return KeywordRouter()
    if name == "laya":
        from simpang.routers.laya import LayaRouter

        return LayaRouter(variant=arg or "multilingual")
    if name == "claude":
        from simpang.routers.claude import ClaudeRouter

        return ClaudeRouter(model=arg or "claude-opus-5-5")
    raise ValueError(f"unknown router {spec!r} (keyword, laya[:variant], claude[:model])")


__all__ = ["Decision", "Router", "get_router"]
