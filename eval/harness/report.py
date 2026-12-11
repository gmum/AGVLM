"""Dual-stream reporting: key=value on stderr, human summary on stdout."""

from __future__ import annotations

import re
import sys
from typing import Any

from eval.metrics.fields import CLASSIFICATION_FIELDS, SEGMENTATION_FIELDS

REPORT_BEGIN = "=== EVAL_REPORT_BEGIN ==="
REPORT_END = "=== EVAL_REPORT_END ==="


def _field_order(row: dict[str, Any]) -> tuple[str, ...]:
    if row.get("task") == "segmentation" or "organ" in row:
        return SEGMENTATION_FIELDS
    return CLASSIFICATION_FIELDS


def emit(key: str, value: Any) -> str:
    """One machine-readable report line on stderr."""
    line = f"{key}={value}"
    print(line, file=sys.stderr, flush=True)
    return line


def fmt(value: float, *, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and not _finite(value)):
        return "nan"
    if isinstance(value, (int,)) or (isinstance(value, float) and value == int(value)
                                       and abs(value) < 1e12):
        if abs(float(value) - round(float(value))) < 1e-9 and abs(value) >= 1:
            return str(int(round(float(value))))
    return f"{float(value):.{digits}f}"


def _finite(value: float) -> bool:
    try:
        import math

        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def slug(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(name)).strip("_").lower()


def emit_rows(rows: list[dict[str, Any]], *, prefix: str = "metric") -> None:
    """Emit one compact line per metrics row (aggregates only, never per-study)."""
    for row in rows:
        evaluation = slug(row.get("evaluation") or row.get("task") or "row")
        unit = slug(row.get("unit") or row.get("organ") or "all")
        channel = row.get("channel")
        key = f"{prefix}.{evaluation}"
        if channel:
            key = f"{key}.{slug(channel)}"
        key = f"{key}.{unit}"
        fold = row.get("fold")
        if fold is not None:
            key = f"{key}.fold{fold}"
        parts: list[str] = []
        for field in (
            *_field_order(row),
            "auc_fold_mean",
            "auc_fold_std",
            "n_folds",
            "fold",
        ):
            if field not in row or row[field] is None:
                continue
            value = row[field]
            if isinstance(value, float):
                parts.append(f"{field}={fmt(value)}")
            else:
                parts.append(f"{field}={value}")
        if parts:
            print(f"{key} {' '.join(parts)}", file=sys.stderr, flush=True)


def print_human_report(
    *,
    model: str,
    task: str,
    checkpoint: str | None,
    n_studies: int,
    seed: int,
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    skipped: bool = False,
    reason: str | None = None,
) -> None:
    """Short human summary on stdout, means and a few extremes, not every unit."""
    rule = "=" * 72
    print(rule)
    print(f"eval  model={model}  task={task}  seed={seed}  n={n_studies}")
    if checkpoint:
        print(f"checkpoint: {checkpoint}")
    if skipped:
        print(f"SKIPPED: {reason}")
        print(rule)
        return

    for key, value in summary.items():
        if key.endswith("_seconds"):
            print(f"{key}: {fmt(float(value), digits=1)}s")
        elif isinstance(value, float):
            print(f"{key}: {fmt(value)}")
        else:
            print(f"{key}: {value}")

    _print_topk(
        [r for r in rows if r.get("evaluation") == "abnormality"],
        title="Abnormality AUROC",
    )
    _print_topk(
        [r for r in rows if r.get("evaluation") == "disease" and r.get("channel") == "scan"],
        title="Disease AUROC (scan)",
    )
    _print_topk(
        [r for r in rows if r.get("evaluation") == "disease" and r.get("channel") == "organ"],
        title="Disease AUROC (organ)",
    )
    _print_topk(
        [r for r in rows if r.get("task") == "segmentation"],
        title="Segmentation Dice",
        score_key="dice",
    )

    print()
    print("Report: stdout = this summary; stderr = key=value stream")
    print(rule)


def _print_topk(
    rows: list[dict[str, Any]],
    *,
    title: str,
    score_key: str = "auc",
    k: int = 5,
) -> None:
    subset = [
        r
        for r in rows
        if r.get("organ") != "__mean__"
        and r.get("fold") is None
        and r.get(score_key) is not None
        and _finite(float(r[score_key]))
    ]
    if not subset:
        return
    ordered = sorted(subset, key=lambda r: float(r[score_key]), reverse=True)
    unit_key = "unit" if "unit" in ordered[0] else "organ"
    print()
    print(f"{title}  (top/bottom {min(k, len(ordered))})")
    show = ordered if len(ordered) <= 2 * k else [*ordered[:k], None, *ordered[-k:]]
    for row in show:
        if row is None:
            print("  ...")
            continue
        print(f"  {float(row[score_key]):.3f}  {row.get(unit_key)}")
