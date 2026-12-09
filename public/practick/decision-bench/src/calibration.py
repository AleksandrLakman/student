# src/calibration.py
from __future__ import annotations
import numpy as np
from sklearn.isotonic import IsotonicRegression

def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(conf, bins) - 1
    total = len(conf); e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0: continue
        e += (m.sum() / total) * abs(correct[m].mean() - conf[m].mean())
    return float(e)

def brier(conf: np.ndarray, correct: np.ndarray) -> float:
    return float(np.mean((conf - correct) ** 2))

class TemperatureScaler:
    """Подбирает T на val, чтобы logits/T были откалиброваны. Не меняет argmax."""
    def __init__(self):
        self.T = 1.0
    def fit(self, logits: np.ndarray, y_true: np.ndarray):
        from scipy.optimize import minimize_scalar
        def nll(T):
            z = logits / T
            z = z - z.max(axis=1, keepdims=True)
            p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
            return -np.log(p[np.arange(len(y_true)), y_true] + 1e-12).mean()
        res = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
        self.T = float(res.x); return self
    def transform(self, logits: np.ndarray) -> np.ndarray:
        z = logits / self.T
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
        return p

class IsotonicCalibrator:
    def __init__(self): self.iso = IsotonicRegression(out_of_bounds="clip")
    def fit(self, conf: np.ndarray, correct: np.ndarray):
        self.iso.fit(conf, correct); return self
    def transform(self, conf: np.ndarray) -> np.ndarray:
        return self.iso.predict(conf)