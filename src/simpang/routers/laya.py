"""Laya (non-autoregressive encoder decision model). `pip install "simpang[laya]"`.

Usage follows the model card (huggingface.co/convaiinnovations/laya): `Router().predict(text, questions, model=...)`.
The card does not document per-option probabilities for `choice`; they are recorded only if present.
"""

from __future__ import annotations

import time

from simpang.routers.base import Decision, Router

QUESTION = "tool"


class LayaRouter(Router):
    def __init__(self, variant: str = "multilingual", max_len: int | None = None):
        try:
            from laya import Router as _LayaRouter
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError('Laya is not installed: pip install "simpang[laya]"') from e
        self._router = _LayaRouter()
        self.variant = variant
        self.max_len = max_len
        self.name = f"laya:{variant}"

    def decide(self, state: str, options: dict[str, str]) -> Decision:
        questions = {QUESTION: {
            "type": "choice",
            "instructions": "Which tool should the assistant use for the user's last message?",
            "criteria": options,
        }}
        kwargs = {"model": self.variant}
        if self.max_len:
            kwargs["max_len"] = self.max_len
        t0 = time.perf_counter()
        try:
            res = self._router.predict(state, questions, **kwargs)
        except Exception as e:  # noqa: BLE001 - report, keep evaluating the rest
            return Decision(choice=None, error=f"{type(e).__name__}: {e}")
        ms = (time.perf_counter() - t0) * 1000
        ans = res.get("answers", {}).get(QUESTION, {})
        probs = next((ans[k] for k in ("probs", "probabilities", "distribution") if isinstance(ans.get(k), dict)), None)
        conf = ans.get("answer_confidence", ans.get("confidence"))  # probability of the chosen option
        if conf is None and probs and ans.get("choice") in probs:
            conf = probs[ans["choice"]]
        return Decision(choice=ans.get("choice"), confidence=conf, probs=probs, latency_ms=ms,
                        extra={"routing": res.get("routing", {}).get("model")})
