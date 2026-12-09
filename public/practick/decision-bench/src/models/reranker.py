# src/models/reranker.py
from __future__ import annotations
from typing import Sequence
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.models.base import DecisionModel

class RerankerClassifier(DecisionModel):
    """Кросс-энкодер: скор пары (state, label_prompt). Softmax по классам.
    Подходит для BGE-reranker / GLiClass-подобных моделей.
    """
    def __init__(self, model_name: str, labels: list[str], device: str = "cuda",
                 label_prompts: dict[str, str] | None = None):
        self.name = f"rerank:{model_name}"
        self.labels = labels
        self.label_prompts = label_prompts or {l: l for l in labels}
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=1).to(device).eval()

    @torch.no_grad()
    def predict_proba(self, states: Sequence[str]) -> np.ndarray:
        prompts = [self.label_prompts[l] for l in self.labels]
        pairs = [(s, p) for s in states for p in prompts]
        enc = self.tok([a for a, _ in pairs], [b for _, b in pairs],
                       truncation=True, padding=True, max_length=512,
                       return_tensors="pt").to(self.device)
        scores = self.model(**enc).logits.view(len(states), len(self.labels))
        # temperature=1 softmax; для BGE скоры уже логиты
        p = torch.softmax(scores, dim=-1).cpu().numpy()
        return p