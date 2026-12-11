"""Which labels the foreground crop may follow."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["CropFgConfig"]


@dataclass(frozen=True)
class CropFgConfig:
    """MONAI ``CropForegroundd`` applied before patching."""

    enable: bool = False
    margin: int = 20
    source_key: str = "label"
    organ_set: str | None = None
    body_threshold: float | None = None
