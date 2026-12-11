"""Zero-shot scoring: fixed paper recipe."""

from __future__ import annotations

import numpy as np


def _aggregate(values: np.ndarray, mask: np.ndarray, how: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    counts = mask.sum(axis=-1)
    if how == "max":
        out = np.max(np.where(mask, values, -np.inf), axis=-1)
    elif how == "mean":
        out = np.where(mask, values, 0.0).sum(axis=-1) / np.maximum(counts, 1)
    else:
        raise ValueError(f"unknown aggregation {how!r}")
    return np.where(counts > 0, out, np.nan)


def _prob(negative: np.ndarray, positive: np.ndarray, scale: float) -> np.ndarray:
    logits = np.stack([negative, positive], axis=-1) * scale
    shifted = logits - np.nanmax(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp[..., 1] / exp.sum(axis=-1)


def abnormality_scores(
    cos_neg: np.ndarray,
    cos_pos: np.ndarray,
    pos_mask: np.ndarray,
    logit_scale: float,
) -> np.ndarray:
    positive = _aggregate(cos_pos, pos_mask, "max")
    return _prob(np.asarray(cos_neg), positive, float(logit_scale))


def disease_scores(
    cos_presence: np.ndarray,
    presence_mask: np.ndarray,
    cos_absence: np.ndarray,
    absence_mask: np.ndarray,
    logit_scale: float,
) -> np.ndarray:
    present = _aggregate(cos_presence, presence_mask, "mean")
    absent = _aggregate(cos_absence, absence_mask, "mean")
    return present - absent
