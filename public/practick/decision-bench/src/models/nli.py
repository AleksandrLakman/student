# src/models/nli.py
from __future__ import annotations
from typing import Sequence
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.models.base import DecisionModel

class NLIZeroShot(DecisionModel):
    """DeBERTa-v3-NLI: превращаем классы в гипотезы 'This text is about {label}'.
    Вероятность entailment = вероятность класса. Классика zero-shot.
    """
    def __init__(self, model_name: str, labels: list[str], device: str = "cuda",
                 template: str = "This example is about {}."):
        self.name = f"nli:{model_name}"
        self.labels = labels
        self.template = template
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        # индексы entailment/contradiction ищем по config.id2label
        id2 = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.ent_idx = id2.get("entailment", 2)

    @torch.no_grad()
    def predict_proba(self, states: Sequence[str]) -> np.ndarray:
        hyps = [self.template.format(l) for l in self.labels]
        # строим все пары (state, hyp)
        pairs = [(s, h) for s in states for h in hyps]
        enc = self.tok([p[0] for p in pairs], [p[1] for p in pairs],
                       truncation=True, padding=True, max_length=512, return_tensors="pt").to(self.device)
        logits = self.model(**enc).logits
        entail = torch.softmax(logits, dim=-1)[:, self.ent_idx]  # [N*C]
        entail = entail.view(len(states), len(self.labels)).cpu().numpy()
        # нормируем в распределение (сумма entailment не = 1 сама по себе)
        return entail / entail.sum(axis=1, keepdims=True).clip(min=1e-12)