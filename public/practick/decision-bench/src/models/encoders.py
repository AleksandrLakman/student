# src/models/encoders.py
from __future__ import annotations
from typing import Sequence
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from src.models.base import DecisionModel

class EncoderClassifier(DecisionModel):

    
    """Энкодер + линейная голова. Один forward, softmax по классам.
    Используется и для full FT, и для инференса обученной модели.
    """
    def __init__(self, model_name: str, labels: list[str], device: str = "cuda"):
        self.name = f"encoder:{model_name}"
        self.labels = labels
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name).to(device)
        self.head = nn.Linear(self.backbone.config.hidden_size, len(labels)).to(device)
        self.backbone.eval(); self.head.eval()

    def train_mode(self):
        self.backbone.train(); self.head.train()
    def eval_mode(self):
        self.backbone.eval(); self.head.eval()

    def forward_logits(self, states: Sequence[str]) -> torch.Tensor:
        enc = self.tok(list(states), truncation=True, padding=True,
                       max_length=512, return_tensors="pt").to(self.device)
        out = self.backbone(**enc)
        cls = out.last_hidden_state[:, 0]  # [CLS]
        return self.head(cls)

    @torch.no_grad()
    def predict_proba(self, states: Sequence[str]) -> np.ndarray:
        self.eval_mode()
        logits = self.forward_logits(states)
        return torch.softmax(logits, dim=-1).cpu().numpy()

    def forward_logits_from_batch(self, batch: dict) -> torch.Tensor:
        out = self.backbone(**batch)
        return self.head(out.last_hidden_state[:, 0])

    @classmethod
    def load_checkpoint(cls, ckpt_path: str, device: str = "cuda") -> "EncoderClassifier":
        ckpt = torch.load(ckpt_path, map_location="cpu")
        obj = cls(ckpt["model_name"], ckpt["labels"], device=device)
        obj.load_state_dict(ckpt["state_dict"]); obj.eval_mode()
        return obj

class EmbeddingKNNBaseline(DecisionModel):
    """Zero-shot-ish бейзлайн: усреднённые эмбеддинги + kNN/LogReg поверх.
    Честно называем 'embedding baseline', а не zero-shot.
    """
    def __init__(self, model_name: str, labels: list[str], device: str = "cuda",
                 clf: str = "logreg"):
        self.name = f"emb-{clf}:{model_name}"
        self.labels = labels
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.clf = None
        self._kind = clf

    @torch.no_grad()
    def embed(self, states: Sequence[str]) -> np.ndarray:
        enc = self.tok(list(states), truncation=True, padding=True,
                       max_length=512, return_tensors="pt").to(self.device)
        out = self.model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return pooled.cpu().numpy()

    def fit(self, states: Sequence[str], y: Sequence[str]):
        from sklearn.linear_model import LogisticRegression
        from sklearn.neighbors import KNeighborsClassifier
        X = self.embed(states)
        y_idx = [self.labels.index(v) for v in y]
        if self._kind == "logreg":
            self.clf = LogisticRegression(max_iter=2000, multi_class="multinomial")
        elif self._kind == "knn":
            self.clf = KNeighborsClassifier(n_neighbors=15, metric="cosine", weights="distance")
        else:
            raise ValueError(self._kind)
        self.clf.fit(X, y_idx)
        return self

    def predict_proba(self, states: Sequence[str]) -> np.ndarray:
        X = self.embed(states)
        p = self.clf.predict_proba(X)
        # выравниваем колонки под self.labels (clf может не увидеть все классы)
        full = np.zeros((len(states), len(self.labels)), dtype=np.float32)
        for j, c in enumerate(self.clf.classes_):
            full[:, int(c)] = p[:, j]
        return full