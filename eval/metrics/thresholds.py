"""Threshold policies shared by every classification task."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve

__all__ = [
    "POLICIES",
    "threshold_at_sensitivity",
    "threshold_at_specificity",
    "threshold_for",
]

POLICIES: tuple[str, ...] = ("youden", "p50", "spec90", "spec95")


def _curve(y: np.ndarray, score: np.ndarray):
    return roc_curve(y, score)


def threshold_for(y: np.ndarray, score: np.ndarray, policy: str) -> float:
    """One threshold under *policy*; NaN when the label set is degenerate."""
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    keep = np.isfinite(y) & np.isfinite(score)
    y, score = y[keep], score[keep]
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    if policy == "p50":
        return float(np.median(score))
    if policy == "youden":
        fpr, tpr, thresholds = _curve(y, score)
        return float(thresholds[int(np.argmax(tpr - fpr))])
    if policy == "spec90":
        return threshold_at_specificity(y, score, 0.90)
    if policy == "spec95":
        return threshold_at_specificity(y, score, 0.95)
    raise ValueError(f"unknown threshold policy {policy!r}")


def threshold_at_specificity(y: np.ndarray, score: np.ndarray, target: float) -> float:
    """Smallest threshold whose ROC point has specificity >= *target*."""
    fpr, _, thresholds = _curve(y, score)
    specificity = 1.0 - fpr
    hits = np.flatnonzero(specificity >= target)
    if hits.size == 0:
        return float("nan")
    return float(thresholds[int(hits[-1])])


def threshold_at_sensitivity(y: np.ndarray, score: np.ndarray, target: float) -> float:
    """Largest threshold whose ROC point has sensitivity >= *target*."""
    _, tpr, thresholds = _curve(y, score)
    hits = np.flatnonzero(tpr >= target)
    if hits.size == 0:
        return float("nan")
    return float(thresholds[int(hits[0])])
