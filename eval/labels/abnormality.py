"""Abnormality labels from Merlin structured reports."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable, Sequence
from glob import glob
from pathlib import Path

from shared.config import contract
from shared.data import load_organ_set

logger = logging.getLogger(__name__)

SCORED_ORGANS: tuple[str, ...] = tuple(load_organ_set(contract.ORGAN_SET).names)

MERLIN_DATA_ROOT = Path(
    os.environ.get(
        "MERLIN_DATA_ROOT",
        os.environ.get("DATA_ROOT", "/data/medical"),
    )
)
STRUCTURED_ROOT = MERLIN_DATA_ROOT / "Merlin_structured_reports"
MERLIN_TEST_CT = MERLIN_DATA_ROOT / "Merlin_test_1.5mm_iso"


def scored_units(labeled: Iterable[str], vocabulary: Sequence[str]) -> list[str]:
    """The organs to score for abnormality: ``vocabulary`` narrowed to ``labeled``."""
    present = set(labeled)
    return [name for name in vocabulary if name in present]


def resolve_ct_path(study_id: str, split: str) -> Path | None:
    if split == "test":
        candidate = MERLIN_TEST_CT / study_id / f"{study_id}_resampled.nii.gz"
    else:
        candidate = (
            MERLIN_DATA_ROOT
            / "Merlin_converted_v2"
            / split
            / "images"
            / study_id
            / f"{study_id}_resampled.nii.gz"
        )
    return candidate if candidate.is_file() else None


def resolve_mask_path(study_id: str, split: str) -> Path | None:
    if split == "test":
        candidate = MERLIN_TEST_CT / study_id / f"{study_id}_seg_resampled.nii.gz"
    else:
        candidate = (
            MERLIN_DATA_ROOT
            / "Merlin_converted_v2"
            / split
            / "masks"
            / study_id
            / f"{study_id}_seg_resampled.nii.gz"
        )
    return candidate if candidate.is_file() else None


def load_abnormality_labels(
    split: str,
) -> dict[str, dict[str, int]]:
    """``study_id -> {organ: 0|1}`` from structured reports."""
    report_dir = STRUCTURED_ROOT / split
    if not report_dir.is_dir():
        raise FileNotFoundError(f"Structured reports not found at {report_dir}")

    out: dict[str, dict[str, int]] = {}
    skipped = 0
    paths = sorted(glob(str(report_dir / "*.json")))
    for path in paths:
        try:
            with open(path) as handle:
                data = json.load(handle)
        except (json.JSONDecodeError, OSError):
            skipped += 1
            continue
        if not isinstance(data, dict) or "study_id" not in data:
            skipped += 1
            continue
        study_id = str(data["study_id"])
        labels_raw = data.get("labels") or {}
        labels: dict[str, int] = {}
        for organ, value in labels_raw.items():
            if isinstance(value, (int, float)):
                labels[str(organ)] = int(value)
        if not labels:
            skipped += 1
            continue
        out[study_id] = labels

    logger.info(
        "abnormality labels split=%s: %d studies (%d skipped of %d reports)",
        split,
        len(out),
        skipped,
        len(paths),
    )
    return out
