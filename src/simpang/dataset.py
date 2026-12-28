"""Routing dataset: one record per user turn, with the tool options and the correct choice.

Every routing question always offers two special options, so the model is never forced to pick a tool:
`none` (no tool needed) and `clarify` (ask the user first).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from simpang.tools import ToolSet

NO_TOOL = "none"
CLARIFY = "clarify"
SPECIAL = {
    NO_TOOL: "No tool is needed; answer directly.",
    CLARIFY: "The request is ambiguous or missing information; ask the user before calling a tool.",
}
LabelSource = Literal["human", "trace", "synthetic_reviewed", "synthetic_unreviewed"]
Split = Literal["train", "validation", "test"]


class Example(BaseModel):
    id: str = ""
    state: str  # the user's message, optionally with short prior context
    label: str  # an option id: a tool, `none` or `clarify`
    label_source: LabelSource
    lang: str = Field(default="id", pattern=r"^([a-z]{2,3}(-[A-Za-z0-9]+)?|mixed)$")  # BCP-47 code or "mixed"
    split: Split | None = None
    tags: list[str] = Field(default_factory=list)  # e.g. ambiguous, typo, slang, multi-intent
    note: str | None = None

    @model_validator(mode="after")
    def _stable_id(self) -> Example:
        if not self.id:
            self.id = hashlib.sha1(self.state.strip().lower().encode()).hexdigest()[:12]
        return self


def options(toolset: ToolSet) -> dict[str, str]:
    """Option id → description, special options last. This is the `criteria` of a System One choice question."""
    opts = {t.option_id: t.description or t.name for t in toolset.tools}
    clash = set(opts) & set(SPECIAL)
    if clash:
        raise ValueError(f"tool names clash with reserved options: {sorted(clash)}")
    return opts | SPECIAL


def load(path: str | Path) -> list[Example]:
    lines = Path(path).read_text().splitlines()
    return [Example.model_validate_json(line) for line in lines if line.strip()]


def dump(examples: Iterable[Example], path: str | Path) -> None:
    Path(path).write_text("".join(e.model_dump_json(exclude_none=True) + "\n" for e in examples))


class Problem(BaseModel):
    id: str
    level: Literal["error", "warn"]
    message: str


def validate(examples: list[Example], toolset: ToolSet) -> list[Problem]:
    opts = options(toolset)
    out: list[Problem] = []
    seen: set[str] = set()
    for e in examples:
        if e.label not in opts:
            out.append(Problem(id=e.id, level="error", message=f"label {e.label!r} is not an option"))
        if e.id in seen:
            out.append(Problem(id=e.id, level="error", message="duplicate id or state"))
        seen.add(e.id)
        if e.split == "test" and e.label_source not in ("human", "trace"):
            out.append(Problem(id=e.id, level="error",
                               message="test examples need a human-checked or trace label"))
        if e.label_source == "synthetic_unreviewed":
            out.append(Problem(id=e.id, level="warn", message="synthetic label not reviewed yet"))
    labels = {e.label for e in examples}
    for special in SPECIAL:
        if examples and special not in labels:
            out.append(Problem(id="*", level="warn", message=f"no examples labelled {special!r}"))
    return out


def split(examples: list[Example], test: float = 0.2, validation: float = 0.1, seed: int = 13) -> list[Example]:
    """Assign splits, stratified by label. Existing splits are kept (a test example never moves)."""
    rng = random.Random(seed)
    by_label: dict[str, list[Example]] = {}
    for e in examples:
        if e.split is None:
            by_label.setdefault(e.label, []).append(e)
    for group in by_label.values():
        rng.shuffle(group)
        n_test, n_val = round(len(group) * test), round(len(group) * validation)
        for i, e in enumerate(group):
            e.split = "test" if i < n_test else "validation" if i < n_test + n_val else "train"
    return examples


def to_system_one(example: Example, toolset: ToolSet, instructions: str | None = None) -> dict:
    """One System One record: a `choice` question whose criteria are the tools plus the special options."""
    return {
        "state": example.state,
        "questions": [{
            "type": "choice",
            "instructions": instructions or "Which tool should the assistant use for the user's last message?",
            "criteria": options(toolset),
        }],
        "answers": [example.label],
    }


def export_system_one(examples: list[Example], toolset: ToolSet, path: str | Path) -> int:
    rows = [json.dumps(to_system_one(e, toolset), ensure_ascii=False) for e in examples]
    Path(path).write_text("\n".join(rows) + "\n")
    return len(rows)
