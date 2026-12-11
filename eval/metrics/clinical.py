"""Binary clinical operating-point metrics from one confusion matrix."""

from __future__ import annotations

import numpy as np

__all__ = [
    "binary_metrics_from_counts",
    "confusion_counts",
    "net_benefit",
]

_EPS = 1e-12


def confusion_counts(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[int, int, int, int]:
    """``(tp, tn, fp, fn)`` for binary arrays."""
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int(np.logical_and(y_true, y_pred).sum())
    tn = int(np.logical_and(~y_true, ~y_pred).sum())
    fp = int(np.logical_and(~y_true, y_pred).sum())
    fn = int(np.logical_and(y_true, ~y_pred).sum())
    return tp, tn, fp, fn


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if abs(float(den)) > _EPS else float("nan")


def net_benefit(tp: int, fp: int, n: int, threshold: float) -> float:
    """Net benefit at a decision threshold in probability units."""
    if n <= 0 or not np.isfinite(threshold) or not 0.0 <= threshold < 1.0:
        return float("nan")
    weight = threshold / (1.0 - threshold)
    return float(tp) / float(n) - float(fp) / float(n) * weight


def binary_metrics_from_counts(
    tp: int,
    tn: int,
    fp: int,
    fn: int,
    *,
    threshold: float = float("nan"),
    prevalence: float | None = None,
) -> dict[str, float]:
    """Every thresholded metric this project reports, safely on empty classes."""
    n = tp + tn + fp + fn
    sensitivity = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    precision = _safe_div(tp, tp + fp)
    npv = _safe_div(tn, tn + fn)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    f2 = _safe_div(5 * tp, 5 * tp + 4 * fn + fp)
    f05 = _safe_div(1.25 * tp, 1.25 * tp + 0.25 * fp + fn)
    accuracy = _safe_div(tp + tn, n)
    balanced = (
        float(np.nanmean([sensitivity, specificity]))
        if np.isfinite(sensitivity) and np.isfinite(specificity)
        else float("nan")
    )
    denom = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / np.sqrt(denom) if denom > 0 else float("nan")
    observed = accuracy
    expected = (
        ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
        if n > 0
        else float("nan")
    )
    kappa = _safe_div(observed - expected, 1.0 - expected)
    return {
        "threshold": float(threshold),
        "n_pred_pos": float(tp + fp),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "npv": npv,
        "f1": f1,
        "f2": f2,
        "f05": f05,
        "mcc": float(mcc),
        "kappa": float(kappa),
        "youden_j": sensitivity + specificity - 1.0
        if np.isfinite(sensitivity) and np.isfinite(specificity)
        else float("nan"),
        "lr_pos": _safe_div(sensitivity, 1.0 - specificity)
        if np.isfinite(specificity)
        else float("nan"),
        "lr_neg": _safe_div(1.0 - sensitivity, specificity)
        if np.isfinite(specificity)
        else float("nan"),
        "fpr": 1.0 - specificity if np.isfinite(specificity) else float("nan"),
        "fnr": 1.0 - sensitivity if np.isfinite(sensitivity) else float("nan"),
        "net_benefit": net_benefit(
            tp,
            fp,
            n,
            prevalence if prevalence is not None else _safe_div(tp + fn, n),
        ),
    }
