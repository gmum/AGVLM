"""Canonical metric field names shared by tasks, reports and the warehouse."""

from __future__ import annotations

from eval.metrics.thresholds import POLICIES

__all__ = [
    "CLASSIFICATION_FIELDS",
    "CLASSIFICATION_POLICY_METRICS",
    "CLASSIFICATION_RANKING_FIELDS",
    "UNPREFIXED_ALIASES",
    "SEGMENTATION_FIELDS",
    "SEGMENTATION_METRICS",
    "SEGMENTATION_STUDY_FIELDS",
    "classification_fields",
    "segmentation_fields",
]

CLASSIFICATION_RANKING_FIELDS: tuple[str, ...] = (
    "n",
    "n_pos",
    "n_neg",
    "prev",
    "auc",
    "auc_lo",
    "auc_hi",
    "ap",
    "ap_lo",
    "ap_hi",
    "pauc_spec90",
    "sens_at_spec90",
    "sens_at_spec90_lo",
    "sens_at_spec90_hi",
    "sens_at_spec95",
    "spec_at_sens90",
    "f1_lo",
    "f1_hi",
    "topk_k",
    "topk_recall",
    "topk_precision",
    "brier",
    "logloss",
    "ece",
    "cal_slope",
    "cal_intercept",
)

CLASSIFICATION_POLICY_METRICS: tuple[str, ...] = (
    "threshold",
    "n_pred_pos",
    "tp",
    "fp",
    "tn",
    "fn",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "npv",
    "f1",
    "f2",
    "f05",
    "mcc",
    "kappa",
    "youden_j",
    "lr_pos",
    "lr_neg",
    "fpr",
    "fnr",
    "net_benefit",
)

UNPREFIXED_ALIASES: dict[str, str] = {
    string: f"youden_{string}" for string in CLASSIFICATION_POLICY_METRICS
}


def _policy_fields() -> tuple[str, ...]:
    fields: list[str] = []
    for policy in POLICIES:
        fields.extend(f"{policy}_{metric}" for metric in CLASSIFICATION_POLICY_METRICS)
    return tuple(fields)


CLASSIFICATION_FIELDS: tuple[str, ...] = (
    *CLASSIFICATION_RANKING_FIELDS,
    *_policy_fields(),
    *UNPREFIXED_ALIASES,
    "tuned_in_sample",
)

SEGMENTATION_METRICS: tuple[str, ...] = (
    "dice",
    "precision",
    "recall",
    "f1",
    "iou",
    "specificity",
    "accuracy",
    "balanced_accuracy",
    "npv",
    "mcc",
    "kappa",
    "f2",
    "f05",
    "volume",
    "pred_volume",
    "volume_similarity",
    "abs_volume_error",
    "detection_rate",
    "fp_volume",
)

SEGMENTATION_STUDY_FIELDS: tuple[str, ...] = (
    "dice_volume_weighted",
    "dice_micro",
    "precision_micro",
    "recall_micro",
    "f1_micro",
    "iou_micro",
    "specificity_micro",
    "accuracy_micro",
    "balanced_accuracy_micro",
    "npv_micro",
    "mcc_micro",
    "kappa_micro",
    "f2_micro",
    "f05_micro",
    "fp_volume_absent",
    "n_absent_organs",
)

SEGMENTATION_FIELDS: tuple[str, ...] = (
    "n",
    *SEGMENTATION_METRICS,
    *(f"{name}_std" for name in SEGMENTATION_METRICS),
    "dice_min",
    "dice_p05",
    *SEGMENTATION_STUDY_FIELDS,
    *(f"{name}_std" for name in SEGMENTATION_STUDY_FIELDS),
)


def classification_fields() -> tuple[str, ...]:
    return CLASSIFICATION_FIELDS


def segmentation_fields() -> tuple[str, ...]:
    return SEGMENTATION_FIELDS
