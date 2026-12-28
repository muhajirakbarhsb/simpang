"""Model profiles: load, validate and evaluate their rules (the preflight check)."""

from __future__ import annotations

import ast
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, HttpUrl, model_validator

# simpang is for *small decision models*: non-generative models that score a fixed set of options.
MAX_PARAMS_B = 10.0

Level = Literal["block", "warn", "suggest"]
_VARS = ("precision", "vram_gib", "options", "context_tokens", "server", "method", "variant")


class Rule(BaseModel):
    when: str
    level: Level
    message: str
    source: HttpUrl
    verified: bool = True  # False = not confirmed in a primary source

    @model_validator(mode="after")
    def _unverified_never_blocks(self) -> Rule:
        if self.level == "block" and not self.verified:
            raise ValueError(f"rule {self.when!r}: an unverified rule may warn or suggest, not block")
        return self


class Variant(BaseModel):
    name: str
    params_b: float
    context_tokens: int | None = None
    notes: str | None = None


class Profile(BaseModel):
    id: str
    name: str
    status: Literal["tunable", "eval_only"]
    checked: date
    source: HttpUrl
    license: str | None = None
    architecture: str
    question_types: list[Literal["choice", "noul", "score"]]
    variants: list[Variant]
    limits: dict[str, Any] = Field(default_factory=dict)
    tuning: dict[str, Any] = Field(default_factory=dict)
    confidence: dict[str, Any] = Field(default_factory=dict)
    unverified: list[str] = Field(default_factory=list)  # claims we could not confirm yet
    rules: list[Rule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _small_models_only(self) -> Profile:
        big = [v.name for v in self.variants if v.params_b > MAX_PARAMS_B]
        if big:
            raise ValueError(
                f"{self.id}: variants {big} exceed {MAX_PARAMS_B:g}B; simpang covers small decision models only"
            )
        return self


class Finding(BaseModel):
    level: Level
    message: str
    source: str
    verified: bool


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
            found.append(Finding(level=rule.level, message=rule.message,
                                 source=str(rule.source), verified=rule.verified))
    order = {"block": 0, "warn": 1, "suggest": 2}
    return sorted(found, key=lambda f: order[f.level])
