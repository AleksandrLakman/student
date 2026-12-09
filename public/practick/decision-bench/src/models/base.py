# src/models/base.py
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Sequence
import numpy as np
from src.schema import Choice

class DecisionModel(ABC):
    """Единый интерфейс для всех decision-моделей.
    Гарантия: predict_proba возвращает [N, C], строки суммируются в 1,
    порядок колонок = self.labels.
    """
    name: str = "base"
    labels: list[str] = []

    @abstractmethod
    def predict_proba(self, states: Sequence[str]) -> np.ndarray: ...

    def predict(self, states: Sequence[str]) -> list[Choice]:
        proba = self.predict_proba(states)
        out = []
        for row in proba:
            i = int(np.argmax(row))
            out.append(Choice(
                labels=self.labels,
                label=self.labels[i],
                probs={l: float(p) for l, p in zip(self.labels, row)},
                confidence=float(row[i]),
            ))
        return out

    def __call__(self, states: Sequence[str]) -> list[Choice]:
        return self.predict(states)