"""One study, from the cache when it is there."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from .cached import PrefixCache
from .crop import CropFgConfig
from .transforms import HU_MAX, HU_MIN, build_crop_transform, build_prefix_transform

__all__ = ["StudyPreprocessor"]

Size3 = tuple[int, int, int]


class StudyPreprocessor:
    """The shared chain for one study, with the cache in front of it."""

    def __init__(
        self,
        roi_size: Size3,
        crop_fg: CropFgConfig | None = None,
        *,
        train: bool = False,
        pad_to_roi: bool = False,
        flip_prob: float = 0.0,
        cache_dirs: Sequence[str | Path] | None = None,
        hu_min: float = HU_MIN,
        hu_max: float = HU_MAX,
    ) -> None:
        self.roi_size = roi_size
        self._prefix = build_prefix_transform(
            crop_fg, hu_min=hu_min, hu_max=hu_max
        )
        self._crop = build_crop_transform(
            roi_size, train=train, pad_to_roi=pad_to_roi, flip_prob=flip_prob
        )
        self._cache = PrefixCache(list(cache_dirs)) if cache_dirs else None

    def __call__(
        self, image: str | Path, label: str | Path | None
    ) -> dict[str, Any]:
        """The cropped tensors for one study."""
        entry: dict[str, Any] | None = None
        if self._cache is not None and label is not None:
            entry = self._cache.get(image, label)
        if entry is None:
            payload: dict[str, Any] = {"image": str(image)}
            if label is not None:
                payload["label"] = str(label)
            entry = cast(dict[str, Any], self._prefix(payload))
        return self._crop(entry)
