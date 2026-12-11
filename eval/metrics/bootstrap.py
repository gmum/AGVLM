"""Shared study-level bootstrap helpers."""

from __future__ import annotations

import numpy as np

__all__ = ["bootstrap_indices", "bootstrap_metric", "percentile_ci"]


def bootstrap_indices(n: int, n_boot: int, *, seed: int = 0) -> np.ndarray:
    """``(n_boot, n)`` resampling indices, identical for every metric of a unit."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(int(n_boot), int(n)), dtype=np.int64)


def percentile_ci(values: np.ndarray, *, alpha: float = 0.05) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    return (
        float(np.percentile(values, 100 * alpha / 2)),
        float(np.percentile(values, 100 * (1 - alpha / 2))),
    )


def bootstrap_metric(
    y: np.ndarray,
    score: np.ndarray,
    metric,
    *,
    n_boot: int,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile CI for ``metric(y, score)`` over resampled studies."""
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    if n_boot <= 0 or y.size < 2:
        return float("nan"), float("nan")
    indices = bootstrap_indices(y.size, n_boot, seed=seed)
    values = np.empty(indices.shape[0], dtype=float)
    for i, index in enumerate(indices):
        try:
            values[i] = float(metric(y[index], score[index]))
        except ValueError:
            values[i] = np.nan
    return percentile_ci(values, alpha=alpha)
