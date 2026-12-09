from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Sequence

@dataclass(frozen=True)
class Choice:
    """Строго типизированный выбор одного класса из фиксированной схемы."""
    labels: Sequence[str]
    label: str
    probs: dict[str, float]          # распределение по классам
    confidence: float                # = probs[label], но храним явно
    raw_logprobs: dict[str, float] | None = None  # сырые logprobs (для SLM)

    def __post_init__(self):
        if self.label not in self.labels:
            raise ValueError(f"label {self.label!r} not in schema {list(self.labels)}")
        if set(self.probs) != set(self.labels):
            raise ValueError("probs must cover exactly the schema labels")
        s = sum(self.probs.values())
        if not (0.999 <= s <= 1.001):
            raise ValueError(f"probs must sum to 1, got {s:.4f}")

@dataclass(frozen=True)
class Binary:
    label: Literal[0, 1]
    prob: float
    confidence: float

@dataclass(frozen=True)
class Score:
    value: float
    confidence: float

Decision = Choice | Binary | Score