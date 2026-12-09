# src/metrics.py
from __future__ import annotations
import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, average_precision_score, confusion_matrix)

def quality_metrics(y_true, y_pred, proba: np.ndarray, labels: list[str]) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    pm, rm, f1m, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    pw, rw, f1w, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": pm, "recall_macro": rm, "f1_macro": f1m,
        "precision_weighted": pw, "recall_weighted": rw, "f1_weighted": f1w,
        "per_class_f1": dict(zip(labels, f1.tolist())),
    }
    # AUC только если все классы присутствуют
    try:
        out["roc_auc_ovr_macro"] = roc_auc_score(
            y_true, proba, multi_class="ovr", average="macro", labels=labels)
        out["pr_auc_ovr_macro"] = average_precision_score(
            np.eye(len(labels))[[labels.index(y) for y in y_true]], proba,
            average="macro")
    except ValueError:
        out["roc_auc_ovr_macro"] = None
        out["pr_auc_ovr_macro"] = None
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return out