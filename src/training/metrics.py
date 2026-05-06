"""Classification metrics for skin lesion typing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data.taxonomy import CLASS_NAMES, CRITICAL_INDICES


@dataclass
class EpochMetrics:
    loss: float
    accuracy: float
    macro_auc: float
    macro_f1: float
    per_class_recall: dict[str, float]
    per_class_precision: dict[str, float]
    per_class_auc: dict[str, float]
    critical_recall_min: float
    confusion: np.ndarray

    def summary(self) -> dict[str, float]:
        return {
            "loss": self.loss,
            "accuracy": self.accuracy,
            "macro_auc": self.macro_auc,
            "macro_f1": self.macro_f1,
            "critical_recall_min": self.critical_recall_min,
            **{f"recall/{k}": v for k, v in self.per_class_recall.items()},
            **{f"auc/{k}": v for k, v in self.per_class_auc.items()},
        }


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    loss: float,
    num_classes: int = len(CLASS_NAMES),
) -> EpochMetrics:
    """y_true (N,), y_pred (N,), y_proba (N, C)."""
    accuracy = float((y_pred == y_true).mean())

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0, labels=list(range(num_classes))))
    per_class_recall = {
        CLASS_NAMES[i]: float(r)
        for i, r in enumerate(
            recall_score(y_true, y_pred, average=None, zero_division=0, labels=list(range(num_classes)))
        )
    }
    per_class_precision = {
        CLASS_NAMES[i]: float(p)
        for i, p in enumerate(
            precision_score(y_true, y_pred, average=None, zero_division=0, labels=list(range(num_classes)))
        )
    }

    per_class_auc: dict[str, float] = {}
    aucs: list[float] = []
    for c in range(num_classes):
        present = (y_true == c).any() and (y_true != c).any()
        if not present:
            per_class_auc[CLASS_NAMES[c]] = float("nan")
            continue
        try:
            a = float(roc_auc_score((y_true == c).astype(int), y_proba[:, c]))
        except ValueError:
            a = float("nan")
        per_class_auc[CLASS_NAMES[c]] = a
        if not np.isnan(a):
            aucs.append(a)
    macro_auc = float(np.mean(aucs)) if aucs else float("nan")

    critical_recalls = [per_class_recall[CLASS_NAMES[i]] for i in CRITICAL_INDICES]
    critical_recall_min = float(min(critical_recalls)) if critical_recalls else float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    return EpochMetrics(
        loss=loss,
        accuracy=accuracy,
        macro_auc=macro_auc,
        macro_f1=macro_f1,
        per_class_recall=per_class_recall,
        per_class_precision=per_class_precision,
        per_class_auc=per_class_auc,
        critical_recall_min=critical_recall_min,
        confusion=cm,
    )
