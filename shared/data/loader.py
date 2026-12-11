"""The dataloader wiring, shared by every model."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .cached import CachedAbdominalDataset, cache_fingerprint
from .crop import CropFgConfig
from .dataset import AbdominalDataset, TokenOrderBuilder, study_batch

__all__ = ["DataSpec", "build_dataloaders", "seed_worker"]

Size3 = tuple[int, int, int]


@dataclass(frozen=True)
class DataSpec:
    """Everything the loader needs to know, in one place."""

    manifest_dir: Path
    organ_names: tuple[str, ...]
    roi_size: Size3
    crop_fg: CropFgConfig = field(default_factory=CropFgConfig)
    ts_to_dense: dict[int, int] = field(default_factory=dict)
    cache_dir: Path | None = None
    pad_to_roi: bool = False
    augment: bool = True
    flip_prob: float = 0.0
    tokenizer: TokenOrderBuilder | None = None
    batch_size: int = 20
    num_workers: int = 8
    seed: int = 0

    def manifest(self, split: str) -> Path:
        return Path(self.manifest_dir) / f"{split}.json"

    def cache(self, split: str) -> Path | None:
        """The cache directory for one split, under the fingerprint."""
        if self.cache_dir is None:
            return None
        return Path(self.cache_dir) / cache_fingerprint(self.crop_fg) / split


def seed_worker(worker_id: int, dataset: Any) -> None:
    """Seed one worker, so the pool's draws do not repeat each other."""
    info = torch.utils.data.get_worker_info()
    seed = (info.seed + worker_id) % 2**32 if info is not None else worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    setter = getattr(dataset, "set_random_state", None)
    if setter is not None:
        setter(seed)


def _dataset(spec: DataSpec, split: str) -> Any:
    random_crop = split == "train" and spec.augment
    common: dict[str, Any] = {
        "manifest_path": str(spec.manifest(split)),
        "organ_names": list(spec.organ_names),
        "roi_size": spec.roi_size,
        "train": random_crop,
        "ts_to_dense": spec.ts_to_dense,
        "crop_fg": spec.crop_fg,
        "tokenizer": spec.tokenizer,
        "pad_to_roi": spec.pad_to_roi,
        "flip_prob": spec.flip_prob if random_crop else 0.0,
    }
    cache = spec.cache(split)
    if cache is None:
        return AbdominalDataset(**common)
    return CachedAbdominalDataset(cache_dir=cache, **common)


def _loader(spec: DataSpec, split: str, shuffle: bool) -> DataLoader:
    dataset = _dataset(spec, split)
    generator = torch.Generator()
    generator.manual_seed(spec.seed)
    return DataLoader(
        dataset,
        batch_size=spec.batch_size,
        shuffle=shuffle,
        num_workers=spec.num_workers,
        pin_memory=False,
        collate_fn=study_batch,
        drop_last=shuffle,
        worker_init_fn=partial(seed_worker, dataset=dataset),
        generator=generator,
    )


def build_dataloaders(spec: DataSpec) -> tuple[DataLoader, DataLoader]:
    """The train and validation loaders for a run."""
    return _loader(spec, "train", shuffle=True), _loader(spec, "val", shuffle=False)
