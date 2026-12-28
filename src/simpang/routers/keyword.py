"""A no-dependency lexical baseline: the floor every model has to beat."""

from __future__ import annotations

import math
import re
import time
from collections import Counter

from simpang.routers.base import Decision, Router

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("_", " "))


class KeywordRouter(Router):
    name = "keyword"

    def decide(self, state: str, options: dict[str, str]) -> Decision:
        t0 = time.perf_counter()
        q = Counter(_tokens(state))
        docs = {k: Counter(_tokens(f"{k} {v}")) for k, v in options.items()}
        df = Counter(tok for d in docs.values() for tok in d)
        n = len(docs)
        scores = {
            k: sum(q[t] * math.log(1 + n / df[t]) for t in q if t in d) for k, d in docs.items()
        }
        best = max(sorted(scores), key=lambda k: scores[k])  # ties broken by name, not by option order
        if scores[best] == 0:
            best = "none" if "none" in options else best
        return Decision(choice=best, latency_ms=(time.perf_counter() - t0) * 1000)
