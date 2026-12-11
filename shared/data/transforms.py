"""The MONAI preprocessing chain, in two halves."""

from __future__ import annotations

from typing import Any

import numpy as np
from monai.transforms import (
    CastToTyped,
    CenterSpatialCropd,
    Compose,
    CropForegroundd,
    EnsureTyped,
    LoadImaged,
    RandFlipd,
    RandSpatialCropd,
    ScaleIntensityRanged,
    SpatialPadd,
    ToTensord,
)

from .crop import CropFgConfig

__all__ = [
    "HU_MAX",
    "HU_MIN",
    "KEYS",
    "build_crop_transform",
    "build_prefix_transform",
    "build_transform",
    "crop_steps",
    "load_steps",
    "prefix_steps",
    "to_dense_tensors",
]

HU_MIN = -1000.0
HU_MAX = 1000.0
KEYS = ("image", "label")

SPATIAL_AXES = (0, 1, 2)


def load_steps(
    hu_min: float = HU_MIN, hu_max: float = HU_MAX
) -> list[Any]:
    """The deterministic prefix shared by both crops."""
    return [
        LoadImaged(keys=KEYS, image_only=False, ensure_channel_first=True),
        CastToTyped(keys=["label"], dtype=np.int16),
        ScaleIntensityRanged(
            keys=["image"],
            a_min=float(hu_min),
            a_max=float(hu_max),
            b_min=0.0,
            b_max=1.0,
            clip=True,
        ),
    ]


def _body_selector(threshold: float) -> Any:
    """A ``CropForegroundd`` ``select_fn`` that follows the windowed body."""

    def select(x: Any) -> Any:
        chosen = np.asarray(x) > threshold
        return chosen if chosen.any() else np.ones(chosen.shape, dtype=bool)

    return select


def _foreground_selector(keep: list[int] | None) -> Any:
    """A ``CropForegroundd`` ``select_fn`` for the foreground the box may follow."""

    def select(x: Any) -> Any:
        chosen = np.isin(x, keep) if keep else np.asarray(x) > 0
        return chosen if chosen.any() else np.ones(chosen.shape, dtype=bool)

    return select


def prefix_steps(
    crop_fg: CropFgConfig | None = None,
    *,
    hu_min: float = HU_MIN,
    hu_max: float = HU_MAX,
) -> list[Any]:
    """The deterministic prefix: what the cache stores."""
    steps: list[Any] = load_steps(hu_min=hu_min, hu_max=hu_max)
    if crop_fg is not None and crop_fg.enable:
        if crop_fg.source_key == "image":
            if crop_fg.body_threshold is None:
                raise ValueError(
                    "a crop with source_key='image' needs body_threshold"
                )
            selector = _body_selector(crop_fg.body_threshold)
        else:
            keep = None
            if crop_fg.organ_set:
                from .organs import load_organ_set

                keep = sorted(load_organ_set(crop_fg.organ_set).ts_to_dense)
            selector = _foreground_selector(keep)
        steps.append(
            CropForegroundd(
                keys=KEYS,
                source_key=crop_fg.source_key,
                margin=crop_fg.margin,
                select_fn=selector,
                allow_smaller=True,
            )
        )
    return steps


def crop_steps(
    roi_size: tuple[int, int, int],
    train: bool,
    pad_to_roi: bool = False,
    flip_prob: float = 0.0,
) -> list[Any]:
    """The per-sample half: the crop and the augmentation."""
    steps: list[Any] = []
    if pad_to_roi:
        steps.append(SpatialPadd(keys=KEYS, spatial_size=roi_size))
    crop = RandSpatialCropd if train else CenterSpatialCropd
    steps.append(crop(keys=KEYS, roi_size=roi_size))
    if flip_prob > 0:
        for axis in SPATIAL_AXES:
            steps.append(
                RandFlipd(keys=KEYS, prob=flip_prob, spatial_axis=axis)
            )
    steps += [
        EnsureTyped(keys=KEYS),
        ToTensord(keys=KEYS),
    ]
    return steps


def build_prefix_transform(
    crop_fg: CropFgConfig | None = None,
    *,
    hu_min: float = HU_MIN,
    hu_max: float = HU_MAX,
) -> Compose:
    """The cached half of the chain."""
    return Compose(prefix_steps(crop_fg, hu_min=hu_min, hu_max=hu_max))


def build_crop_transform(
    roi_size: tuple[int, int, int],
    train: bool,
    pad_to_roi: bool = False,
    flip_prob: float = 0.0,
) -> Compose:
    """The half that runs per sample, after the cache read."""
    return Compose(crop_steps(roi_size, train, pad_to_roi, flip_prob))


def build_transform(
    roi_size: tuple[int, int, int],
    train: bool,
    crop_fg: CropFgConfig | None = None,
    pad_to_roi: bool = False,
    flip_prob: float = 0.0,
    *,
    hu_min: float = HU_MIN,
    hu_max: float = HU_MAX,
) -> Compose:
    """The full chain for one split, for a run that does not cache."""
    return Compose(
        prefix_steps(crop_fg, hu_min=hu_min, hu_max=hu_max)
        + crop_steps(roi_size, train, pad_to_roi, flip_prob)
    )


def to_dense_tensors(
    data: Any, ts_to_dense: dict[int, int] | None
) -> dict[str, Any]:
    """Convert a transformed sample to ``(1, D, H, W)`` float image + dense seg."""
    from .organs import dense_label

    image = data["image"]
    label = dense_label(data["label"], ts_to_dense)
    if hasattr(image, "as_tensor"):
        image = image.as_tensor()
    return {"image": image.float(), "seg": label[0]}
