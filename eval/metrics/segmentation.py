"""Segmentation metrics: overlap, voxel classification and volume agreement."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

__all__ = [
    "binary_counts",
    "binary_metrics",
    "dice_score",
    "mean_dice",
    "metrics_from_counts",
    "micro_metrics",
    "per_organ_dice",
    "volume_weighted_dice",
]

_EPS = 1e-12


def binary_counts(pred: np.ndarray, target: np.ndarray) -> tuple[int, int, int, int]:
    """``(TP, FP, FN, TN)`` for two binary masks of the same shape."""
    pred = pred.astype(bool).ravel()
    target = target.astype(bool).ravel()
    tp = int(np.logical_and(pred, target).sum())
    fp = int(np.logical_and(pred, ~target).sum())
    fn = int(np.logical_and(~pred, target).sum())
    tn = int(np.logical_and(~pred, ~target).sum())
    return tp, fp, fn, tn


def _safe_div(num: float, den: float, *, empty: float = 0.0) -> float:
    return float(num) / float(den) if abs(float(den)) > _EPS else float(empty)


def metrics_from_counts(
    tp: int,
    fp: int,
    fn: int,
    *,
    volume: int,
    tn: int | None = None,
    pred_volume: int | None = None,
    detected: bool | None = None,
) -> dict[str, float]:
    """Binary metrics from pooled counts; empty/empty is perfect Dice."""
    dice_denom = 2 * tp + fp + fn
    union = tp + fp + fn
    dice = 1.0 if dice_denom == 0 else float(2 * tp / dice_denom)
    precision = 0.0 if tp + fp == 0 else float(tp / (tp + fp))
    recall = 0.0 if tp + fn == 0 else float(tp / (tp + fn))
    iou = 1.0 if union == 0 else float(tp / union)
    pred_volume = int(tp + fp) if pred_volume is None else int(pred_volume)
    gt_volume = int(volume)
    if gt_volume == 0 and pred_volume == 0:
        volume_similarity = 1.0
        abs_volume_error = 0.0
    else:
        volume_similarity = 1.0 - abs(pred_volume - gt_volume) / max(
            pred_volume + gt_volume, 1
        )
        abs_volume_error = float(abs(pred_volume - gt_volume))
    if detected is None:
        detected = bool(tp > 0 or (gt_volume == 0 and pred_volume == 0))
    values: dict[str, float] = {
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "f1": dice,
        "iou": iou,
        "volume": float(gt_volume),
        "pred_volume": float(pred_volume),
        "volume_similarity": float(volume_similarity),
        "abs_volume_error": float(abs_volume_error),
        "detection_rate": float(bool(detected)),
        "fp_volume": float(fp),
    }
    if tn is None:
        values.update(
            specificity=float("nan"),
            accuracy=float("nan"),
            balanced_accuracy=float("nan"),
            npv=float("nan"),
            mcc=float("nan"),
            kappa=float("nan"),
            f2=float("nan"),
            f05=float("nan"),
        )
        return values

    specificity = _safe_div(tn, tn + fp, empty=1.0)
    npv = _safe_div(tn, tn + fn, empty=1.0)
    n = tp + tn + fp + fn
    accuracy = _safe_div(tp + tn, n, empty=1.0)
    balanced = float(np.nanmean([recall, specificity]))
    mcc_denom = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / np.sqrt(mcc_denom) if mcc_denom > 0 else float("nan")
    expected = (
        ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
        if n > 0
        else float("nan")
    )
    kappa = _safe_div(accuracy - expected, 1.0 - expected, empty=float("nan"))
    values.update(
        specificity=specificity,
        accuracy=accuracy,
        balanced_accuracy=balanced,
        npv=npv,
        mcc=float(mcc),
        kappa=float(kappa),
        f2=_safe_div(5 * tp, 5 * tp + 4 * fn + fp),
        f05=_safe_div(1.25 * tp, 1.25 * tp + 0.25 * fp + fn),
    )
    return values


def binary_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Overlap metrics for one binary organ mask."""
    tp, fp, fn, tn = binary_counts(pred, target)
    return metrics_from_counts(tp, fp, fn, volume=tp + fn, tn=tn)


def dice_score(pred: np.ndarray, target: np.ndarray) -> float:
    """Binary Dice/DSC on flat bool/int arrays; 1.0 when both empty."""
    return binary_metrics(pred, target)["dice"]


def per_organ_dice(
    pred: np.ndarray,
    target: np.ndarray,
    num_organs: int,
) -> dict[int, float]:
    """Dice for dense ids ``1..num_organs`` (0 = background, ignored)."""
    out: dict[int, float] = {}
    for organ_id in range(1, num_organs + 1):
        if not np.any(target == organ_id) and not np.any(pred == organ_id):
            continue
        out[organ_id] = dice_score(pred == organ_id, target == organ_id)
    return out


def mean_dice(scores: dict[int, float]) -> float:
    if not scores:
        return float("nan")
    return float(np.mean(list(scores.values())))


def volume_weighted_dice(
    dice_by_organ: Mapping[int, float],
    volume_by_organ: Mapping[int, float],
) -> float:
    """Weight per-organ DSC by the organ's ground-truth voxel volume."""
    total = float(sum(volume_by_organ.values()))
    if total <= 0.0:
        return float("nan")
    weighted = sum(
        float(dice_by_organ[organ]) * float(volume_by_organ[organ])
        for organ in volume_by_organ
        if organ in dice_by_organ
    )
    return weighted / total


def micro_metrics(tp: int, fp: int, fn: int, tn: int | None = None) -> dict[str, float]:
    """Foreground micro metrics, pooled over every organ id in one study."""
    values = metrics_from_counts(tp, fp, fn, volume=tp + fn, tn=tn)
    out = {
        "dice_micro": values["dice"],
        "precision_micro": values["precision"],
        "recall_micro": values["recall"],
        "f1_micro": values["f1"],
        "iou_micro": values["iou"],
    }
    for name in (
        "specificity",
        "accuracy",
        "balanced_accuracy",
        "npv",
        "mcc",
        "kappa",
        "f2",
        "f05",
    ):
        out[f"{name}_micro"] = values[name]
    return out
