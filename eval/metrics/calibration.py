"""Calibration metrics for scores that are probabilities."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

__all__ = [
    "calibration_metrics",
    "expected_calibration_error",
    "is_probability",
]

_EPS = 1e-6


def is_probability(score: np.ndarray) -> bool:
    """Whether *score* lies in [0, 1] and can be read as a probability."""
    score = np.asarray(score, dtype=float)
    finite = score[np.isfinite(score)]
    if finite.size == 0:
        return False
    return bool(finite.min() >= 0.0 and finite.max() <= 1.0)


def expected_calibration_error(
    y: np.ndarray, score: np.ndarray, *, bins: int = 10
) -> float:
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    keep = np.isfinite(y) & np.isfinite(score)
    y, score = y[keep], score[keep]
    if y.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (score >= lower) & (score <= upper)
        else:
            mask = (score >= lower) & (score < upper)
        if not mask.any():
            continue
        gap = abs(float(score[mask].mean()) - float(y[mask].mean()))
        total += gap * float(mask.sum()) / float(y.size)
    return float(total)


def _calibration_line(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    clipped = np.clip(score, _EPS, 1.0 - _EPS)
    logits = np.log(clipped / (1.0 - clipped))
    if np.unique(y).size < 2 or np.unique(logits).size < 2:
        return float("nan"), float("nan")
    model = LogisticRegression(C=1e6, solver="lbfgs")
    try:
        model.fit(logits[:, None], y.astype(int))
    except ValueError:
        return float("nan"), float("nan")
    slope = float(np.asarray(model.coef_).reshape(-1)[0])
    intercept = float(np.asarray(model.intercept_).reshape(-1)[0])
    return slope, intercept


def calibration_metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    keep = np.isfinite(y) & np.isfinite(score)
    y, score = y[keep], score[keep]
    if y.size == 0 or not is_probability(score):
        return {
            "brier": float("nan"),
            "logloss": float("nan"),
            "ece": float("nan"),
            "cal_slope": float("nan"),
            "cal_intercept": float("nan"),
        }
    slope, intercept = _calibration_line(y, score)
    return {
        "brier": float(brier_score_loss(y.astype(int), score)),
        "logloss": float(log_loss(y.astype(int), score, labels=[0, 1])),
        "ece": expected_calibration_error(y, score),
        "cal_slope": slope,
        "cal_intercept": intercept,
    }
