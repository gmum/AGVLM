"""Threshold-free ranking metrics beyond AUROC."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

__all__ = [
    "average_precision",
    "partial_auc_at_specificity",
    "precision_at_k",
    "recall_at_k",
    "sensitivity_at_specificity",
    "specificity_at_sensitivity",
    "top_k",
]

TOP_K = 10


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    keep = np.isfinite(y) & np.isfinite(score)
    y, score = y[keep], score[keep]
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    return float(average_precision_score(y, score))


def sensitivity_at_specificity(
    y: np.ndarray, score: np.ndarray, target_specificity: float
) -> float:
    """Highest sensitivity whose ROC specificity is at least the target."""
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    keep = np.isfinite(y) & np.isfinite(score)
    y, score = y[keep], score[keep]
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(y, score)
    specificity = 1.0 - fpr
    hits = np.flatnonzero(specificity >= target_specificity)
    return float(tpr[hits].max()) if hits.size else float("nan")


def specificity_at_sensitivity(
    y: np.ndarray, score: np.ndarray, target_sensitivity: float
) -> float:
    """Highest specificity whose ROC sensitivity is at least the target."""
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    keep = np.isfinite(y) & np.isfinite(score)
    y, score = y[keep], score[keep]
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(y, score)
    hits = np.flatnonzero(tpr >= target_sensitivity)
    return float((1.0 - fpr[hits]).max()) if hits.size else float("nan")


def partial_auc_at_specificity(
    y: np.ndarray, score: np.ndarray, target_specificity: float = 0.90
) -> float:
    """Standardised partial AUROC over the high-specificity region."""
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    keep = np.isfinite(y) & np.isfinite(score)
    y, score = y[keep], score[keep]
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(y, score)
    max_fpr = 1.0 - target_specificity
    if max_fpr <= 0:
        return float("nan")
    clipped = np.clip(fpr, 0.0, max_fpr)
    trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    area = float(trapezoid(tpr, clipped))
    return area / max_fpr


def top_k(n: int, k: int = TOP_K) -> int:
    return int(max(1, min(n, k)))


def recall_at_k(y: np.ndarray, score: np.ndarray, k: int = TOP_K) -> tuple[float, int]:
    """Recall among the ``k`` highest scores, plus the ``k`` used."""
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    keep = np.isfinite(y) & np.isfinite(score)
    y, score = y[keep], score[keep]
    n_pos = int((y == 1).sum())
    if y.size == 0 or n_pos == 0:
        return float("nan"), top_k(y.size, k)
    kk = top_k(y.size, k)
    order = np.argsort(-score, kind="stable")[:kk]
    return float((y[order] == 1).sum() / n_pos), kk


def precision_at_k(
    y: np.ndarray, score: np.ndarray, k: int = TOP_K
) -> tuple[float, int]:
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    keep = np.isfinite(y) & np.isfinite(score)
    y, score = y[keep], score[keep]
    if y.size == 0:
        return float("nan"), top_k(y.size, k)
    kk = top_k(y.size, k)
    order = np.argsort(-score, kind="stable")[:kk]
    return float((y[order] == 1).sum() / kk), kk
