from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Decision:
    choice: str | None  # None = the router failed or refused
    confidence: float | None = None  # probability of `choice`, when the router gives one
    probs: dict[str, float] | None = None
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None
    extra: dict = field(default_factory=dict)


class Router(ABC):
    name: str

    @abstractmethod
    def decide(self, state: str, options: dict[str, str]) -> Decision:
        """Pick one key of `options` (option id -> description) for the user's message `state`."""
