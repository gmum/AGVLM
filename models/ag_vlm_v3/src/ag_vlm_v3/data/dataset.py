"""The cached CT dataset used by ag-vlm-v3."""

from __future__ import annotations

from shared.data import CachedAbdominalDataset

__all__ = ["CachedV3Dataset"]


class CachedV3Dataset(CachedAbdominalDataset):
    """The shared cached dataset, unchanged."""
