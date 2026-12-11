"""Classification metrics: ranking, calibration and clinical operating points."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from eval.metrics import calibration, clinical, ranking, thresholds
from eval.metrics.bootstrap import bootstrap_indices, percentile_ci
from eval.metrics.fields import CLASSIFICATION_FIELDS, UNPREFIXED_ALIASES

BOOTSTRAP_N = 2000


def compute_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_score))


def find_best_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Youden's J = TPR - FPR."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    best = int(np.argmax(tpr - fpr))
    return float(thresholds[best])


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp, tn, fp, fn = clinical.confusion_counts(y_true, y_pred)
    return clinical.binary_metrics_from_counts(tp, tn, fp, fn)


def bootstrap_auc_ci(
    y: np.ndarray,
    score: np.ndarray,
    *,
    n_boot: int = BOOTSTRAP_N,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    keep = np.isfinite(y) & np.isfinite(score)
    y, score = y[keep], score[keep]
    if len(y) < 2 or y.min() == y.max() or n_boot <= 0:
        return float("nan"), float("nan")

    indices = bootstrap_indices(len(y), n_boot, seed=seed)
    stats = np.empty(len(indices), dtype=np.float64)
    for i, index in enumerate(indices):
        yb, sb = y[index], score[index]
        stats[i] = np.nan if yb.min() == yb.max() else compute_auc(yb, sb)
    return percentile_ci(stats, alpha=alpha)


def _nan_metrics() -> dict[str, float]:
    values = {field: float("nan") for field in CLASSIFICATION_FIELDS}
    values["n"] = 0.0
    return values


def _metric_cis(
    y: np.ndarray,
    score: np.ndarray,
    *,
    youden_threshold: float,
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    """Bootstrap CIs for the headline ranking/operating-point metrics."""
    if n_boot <= 0 or y.size < 2 or y.min() == y.max():
        return {
            "auc_lo": float("nan"),
            "auc_hi": float("nan"),
            "ap_lo": float("nan"),
            "ap_hi": float("nan"),
            "f1_lo": float("nan"),
            "f1_hi": float("nan"),
            "sens_at_spec90_lo": float("nan"),
            "sens_at_spec90_hi": float("nan"),
        }
    indices = bootstrap_indices(y.size, n_boot, seed=seed)
    auc = np.empty(len(indices))
    ap = np.empty(len(indices))
    f1 = np.empty(len(indices))
    sens90 = np.empty(len(indices))
    for i, index in enumerate(indices):
        yb, sb = y[index], score[index]
        if yb.min() == yb.max():
            auc[i] = ap[i] = f1[i] = sens90[i] = np.nan
            continue
        auc[i] = compute_auc(yb, sb)
        ap[i] = ranking.average_precision(yb, sb)
        pred = (sb >= youden_threshold).astype(int)
        tp, tn, fp, fn = clinical.confusion_counts(yb, pred)
        f1[i] = clinical.binary_metrics_from_counts(tp, tn, fp, fn)["f1"]
        sens90[i] = ranking.sensitivity_at_specificity(yb, sb, 0.90)
    auc_lo, auc_hi = percentile_ci(auc)
    ap_lo, ap_hi = percentile_ci(ap)
    f1_lo, f1_hi = percentile_ci(f1)
    sens_lo, sens_hi = percentile_ci(sens90)
    return {
        "auc_lo": auc_lo,
        "auc_hi": auc_hi,
        "ap_lo": ap_lo,
        "ap_hi": ap_hi,
        "f1_lo": f1_lo,
        "f1_hi": f1_hi,
        "sens_at_spec90_lo": sens_lo,
        "sens_at_spec90_hi": sens_hi,
    }


def unit_metrics(
    y: np.ndarray,
    score: np.ndarray,
    *,
    n_boot: int,
    seed: int,
    min_positives: int = 0,
    tune_threshold: bool = True,
) -> dict[str, float]:
    """Per-unit metrics; NaNs when the label set is degenerate."""
    keep = np.isfinite(y) & np.isfinite(score)
    y = np.asarray(y, dtype=float)[keep]
    score = np.asarray(score, dtype=float)[keep]
    n = int(y.size)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    out = _nan_metrics()
    out.update(
        n=float(n),
        n_pos=float(n_pos),
        n_neg=float(n_neg),
        prev=float(y.mean()) if n else float("nan"),
    )
    if n_pos < max(min_positives, 1) or n_pos == n or n_neg == 0:
        return out

    out["auc"] = compute_auc(y, score)
    out["ap"] = ranking.average_precision(y, score)
    out["pauc_spec90"] = ranking.partial_auc_at_specificity(y, score, 0.90)
    out["sens_at_spec90"] = ranking.sensitivity_at_specificity(y, score, 0.90)
    out["sens_at_spec95"] = ranking.sensitivity_at_specificity(y, score, 0.95)
    out["spec_at_sens90"] = ranking.specificity_at_sensitivity(y, score, 0.90)
    recall_k, k = ranking.recall_at_k(y, score)
    precision_k, _ = ranking.precision_at_k(y, score)
    out["topk_k"] = float(k)
    out["topk_recall"] = recall_k
    out["topk_precision"] = precision_k
    out.update(calibration.calibration_metrics(y, score))

    youden_threshold = float("nan")
    if tune_threshold:
        positivity = float(n_pos / n) if n else float("nan")
        for policy in thresholds.POLICIES:
            value = thresholds.threshold_for(y, score, policy)
            pred = (score >= value).astype(int)
            tp, tn, fp, fn = clinical.confusion_counts(y, pred)
            metrics = clinical.binary_metrics_from_counts(
                tp,
                tn,
                fp,
                fn,
                threshold=value,
                prevalence=positivity,
            )
            for name, metric_value in metrics.items():
                out[f"{policy}_{name}"] = metric_value
            if policy == "youden":
                youden_threshold = value
                for alias, source in UNPREFIXED_ALIASES.items():
                    out[alias] = out[source]
        out["tuned_in_sample"] = 1.0

    out.update(
        _metric_cis(
            y,
            score,
            youden_threshold=youden_threshold,
            n_boot=n_boot,
            seed=seed,
        )
    )
    return out


def mean_auc(rows: list[dict], key: str = "auc") -> float:
    values = [
        float(row[key])
        for row in rows
        if row.get(key) is not None and np.isfinite(float(row[key]))
    ]
    return float(np.mean(values)) if values else float("nan")
