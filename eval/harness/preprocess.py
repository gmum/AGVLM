"""The evaluation side of the shared chain, with the cache in front."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from shared.data import cache_fingerprint
from shared.data.crop import CropFgConfig
from shared.data.preprocess import StudyPreprocessor
from shared.data.transforms import HU_MAX, HU_MIN
from shared.paths import resolve_path

__all__ = [
    "GEPAR_HU_MAX",
    "GEPAR_HU_MIN",
    "build_label_preprocessor",
    "build_preprocessor",
    "cache_directories",
    "plain_image",
    "raw_label_seg",
]

GEPAR_HU_MIN = 0.0
GEPAR_HU_MAX = 5000.0


def cache_directories(run_cfg: Any) -> list[str]:
    """The cache directories a run's entries live in, validation first."""
    if not run_cfg.data.cache_dir:
        return []
    root = resolve_path(str(run_cfg.data.cache_dir))
    fingerprint = cache_fingerprint(run_cfg.data.crop_fg)
    return [
        str(root / fingerprint / split) for split in ("val", "train")
    ]


def build_preprocessor(run_cfg: Any) -> StudyPreprocessor:
    """The preprocessor for a run's config: the shared chain, cache first."""
    roi = tuple(int(v) for v in run_cfg.model.img_size)
    return StudyPreprocessor(
        roi_size=(roi[0], roi[1], roi[2]),
        crop_fg=run_cfg.data.crop_fg,
        train=False,
        pad_to_roi=run_cfg.data.pad_to_roi,
        cache_dirs=cache_directories(run_cfg),
    )


def build_label_preprocessor(
    run_cfg: Any, label_space: str
) -> StudyPreprocessor:
    """The same chain, with the foreground crop taken from another vocabulary."""
    configured: CropFgConfig = run_cfg.data.crop_fg
    crop_fg = replace(
        configured,
        enable=True,
        source_key="label",
        organ_set=label_space,
    )
    roi = tuple(int(v) for v in run_cfg.model.img_size)
    hu_min, hu_max = HU_MIN, HU_MAX
    if label_space == "gepar":
        hu_min, hu_max = GEPAR_HU_MIN, GEPAR_HU_MAX
    return StudyPreprocessor(
        roi_size=(roi[0], roi[1], roi[2]),
        crop_fg=crop_fg,
        train=False,
        pad_to_roi=run_cfg.data.pad_to_roi,
        cache_dirs=[],
        hu_min=hu_min,
        hu_max=hu_max,
    )


def plain_image(data: dict[str, Any]) -> torch.Tensor:
    """The ``(1, D, H, W)`` image as a plain tensor, not a MetaTensor."""
    image = data["image"]
    return image.as_tensor() if hasattr(image, "as_tensor") else image


def raw_label_seg(data: dict[str, Any]) -> torch.Tensor:
    """The ``(D, H, W)`` label volume without remapping it to another cohort."""
    label = data["label"]
    if hasattr(label, "as_tensor"):
        label = label.as_tensor()
    if label.ndim == 4:
        label = label[0]
    if label.ndim != 3:
        raise ValueError(f"expected label (D,H,W), got {tuple(label.shape)}")
    return label.to(torch.int16)
