"""Evaluate routers on a labelled routing dataset and report accuracy, confidence intervals, cost and latency."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass

from simpang.dataset import CLARIFY, NO_TOOL, Example, options
from simpang.routers.base import Decision, Router
from simpang.tools import ToolSet


@dataclass
class Row:
    example_id: str
    label: str
    lang: str
    run: int  # 0 = original option order, 1.. = shuffled
    choice: str | None
    correct: bool
    confidence: float | None
    latency_ms: float
    cost_usd: float
    error: str | None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def run(router: Router, examples: list[Example], toolset: ToolSet, shuffles: int = 0, seed: int = 7) -> list[Row]:
    """Ask the router about every example, in the original option order and `shuffles` shuffled orders."""
    opts = options(toolset)
    rng = random.Random(seed)
    rows: list[Row] = []
    for r in range(shuffles + 1):
        order = list(opts)
        if r:
            rng.shuffle(order)
        ordered = {k: opts[k] for k in order}
        for e in examples:
            d: Decision = router.decide(e.state, ordered)
            rows.append(Row(e.id, e.label, e.lang, r, d.choice, d.choice == e.label, d.confidence,
                            d.latency_ms, d.cost_usd, d.error))
    return rows


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q * (len(xs) - 1)))]


def summarize(name: str, rows: list[Row]) -> dict:
    base = [r for r in rows if r.run == 0]
    n, k = len(base), sum(r.correct for r in base)
    lo, hi = wilson(k, n)

    def acc(sub: list[Row]) -> dict:
        kk = sum(r.correct for r in sub)
        return {"n": len(sub), "accuracy": kk / len(sub) if sub else None, "ci95": wilson(kk, len(sub))}

    per_label = defaultdict(list)
    per_lang = defaultdict(list)
    for r in base:
        per_label[r.label].append(r)
        per_lang[r.lang].append(r)

    # option-order sensitivity: share of examples whose answer changes across orders
    by_ex = defaultdict(set)
    for r in rows:
        by_ex[r.example_id].add(r.choice)
    runs = len({r.run for r in rows})
    flips = sum(len(s) > 1 for s in by_ex.values()) / len(by_ex) if runs > 1 and by_ex else None

    # confidence threshold sweep (only for routers that report confidence)
    sweep = []
    if base and all(r.confidence is not None for r in base):
        for t in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
            kept = [r for r in base if (r.confidence or 0) >= t]
            if kept:
                sweep.append({"threshold": t, "coverage": len(kept) / n,
                              "accuracy": sum(r.correct for r in kept) / len(kept)})

    lat = [r.latency_ms for r in base if r.error is None]
    return {
        "router": name,
        "n": n,
        "accuracy": k / n if n else None,
        "ci95": (lo, hi),
        "errors": sum(r.error is not None for r in base),
        "no_tool": acc(per_label.get(NO_TOOL, [])),
        "clarify": acc(per_label.get(CLARIFY, [])),
        "per_label": {lab: acc(rs) for lab, rs in sorted(per_label.items())},
        "per_lang": {lg: acc(rs) for lg, rs in sorted(per_lang.items())},
        "order_flip_rate": flips,
        "latency_ms": {"p50": statistics.median(lat) if lat else None, "p95": _pct(lat, 0.95) if lat else None},
        "cost_usd": {"total": sum(r.cost_usd for r in rows), "per_1000": 1000 * sum(r.cost_usd for r in base) / n if n else 0},
        "threshold_sweep": sweep,
    }


def _f(x: float | None, pct: bool = True) -> str:
    if x is None:
        return "–"
    return f"{100 * x:.1f}%" if pct else f"{x:.0f}"


def report_markdown(summaries: list[dict], dataset_name: str) -> str:
    lines = [f"# simpang eval: {dataset_name}", ""]
    n = summaries[0]["n"] if summaries else 0
    lines += [f"{n} test examples. Accuracy with a 95% Wilson interval; differences inside the intervals are noise.", ""]
    lines += ["| Router | Accuracy (95% CI) | No tool | Clarify | Order flips | p50 / p95 latency | Cost per 1,000 | Errors |",
              "|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        lo, hi = s["ci95"]
        lines.append(
            f"| {s['router']} | {_f(s['accuracy'])} ({_f(lo)}–{_f(hi)}) | {_f(s['no_tool']['accuracy'])} "
            f"| {_f(s['clarify']['accuracy'])} | {_f(s['order_flip_rate'])} "
            f"| {_f(s['latency_ms']['p50'], False)} / {_f(s['latency_ms']['p95'], False)} ms "
            f"| ${s['cost_usd']['per_1000']:.2f} | {s['errors']} |")
    for s in summaries:
        lines += ["", f"## {s['router']}", "", "| Label | n | Accuracy |", "|---|---|---|"]
        lines += [f"| {lab} | {a['n']} | {_f(a['accuracy'])} |" for lab, a in s["per_label"].items()]
        if len(s["per_lang"]) > 1:
            lines += ["", "| Language | n | Accuracy |", "|---|---|---|"]
            lines += [f"| {lg} | {a['n']} | {_f(a['accuracy'])} |" for lg, a in s["per_lang"].items()]
        if s["threshold_sweep"]:
            lines += ["", "| Confidence ≥ | Coverage | Accuracy |", "|---|---|---|"]
            lines += [f"| {t['threshold']} | {_f(t['coverage'])} | {_f(t['accuracy'])} |" for t in s["threshold_sweep"]]
    if n and n < 200:
        lines += ["", f"> Only {n} examples: the intervals are wide. The PRD target is 200+ human-checked prompts."]
    return "\n".join(lines) + "\n"


def rows_as_dicts(rows: list[Row]) -> list[dict]:
    return [asdict(r) for r in rows]
