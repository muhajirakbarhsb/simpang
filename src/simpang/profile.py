"""Model profiles: load, validate and evaluate their rules (the preflight check)."""

from __future__ import annotations

import ast
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, HttpUrl

Level = Literal["block", "warn", "suggest"]
_VARS = ("precision", "vram_gib", "options", "context_tokens", "server", "method")


class Rule(BaseModel):
    when: str
    level: Level
    message: str
    source: HttpUrl


class Profile(BaseModel):
    id: str
    name: str
    status: Literal["tunable", "eval_only"]
    checked: date
    source: HttpUrl
    question_types: list[Literal["choice", "noul", "score"]]
    limits: dict[str, Any] = Field(default_factory=dict)
    tuning: dict[str, Any] = Field(default_factory=dict)
    confidence: dict[str, Any] = Field(default_factory=dict)
    rules: list[Rule] = Field(default_factory=list)


class Finding(BaseModel):
    level: Level
    message: str
    source: str


def load_profile(path: str | Path) -> Profile:
    profile = Profile.model_validate(yaml.safe_load(Path(path).read_text()))
    for rule in profile.rules:
        _compile(rule.when)  # fail at load time, not at job time
    return profile


_ALLOWED = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Compare,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Name, ast.Load, ast.Constant,
)


def _compile(expr: str) -> Any:
    """Rules are data from YAML: allow only comparisons/boolean logic over known variables."""
    tree = ast.parse(expr.replace("true", "True").replace("false", "False"), mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError(f"unsupported syntax in rule {expr!r}: {type(node).__name__}")  # noqa: TRY004
        if isinstance(node, ast.Name) and node.id not in (*_VARS, "True", "False"):
            raise ValueError(f"unknown variable {node.id!r} in rule {expr!r}")
    return compile(tree, "<rule>", "eval")


def check(profile: Profile, **job: Any) -> list[Finding]:
    """Evaluate every rule against a planned job. Unset variables make a rule not apply."""
    env = {v: job.get(v) for v in _VARS}
    found: list[Finding] = []
    for rule in profile.rules:
        try:
            hit = bool(eval(_compile(rule.when), {"__builtins__": {}}, env))  # restricted by _compile
        except TypeError:  # comparing None: the variable was not given
            hit = False
        if hit:
            found.append(Finding(level=rule.level, message=rule.message, source=str(rule.source)))
    order = {"block": 0, "warn": 1, "suggest": 2}
    return sorted(found, key=lambda f: order[f.level])
