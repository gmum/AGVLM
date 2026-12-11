"""Dataloader construction for the anatomy-guided model."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from shared.data import AbdominalDataset, CachedAbdominalDataset, OrganSet
from shared.data.cached import cache_fingerprint as _contract_fingerprint
from shared.data.loader import seed_worker

from ..config.paths import resolve_path
from ..config.schema import RunConfig
from .collate import adaptive_batch

__all__ = ["build_dataloaders", "cache_fingerprint"]


def cache_fingerprint(run: RunConfig) -> str:
    return _contract_fingerprint(run.data.crop_fg)


def _split_manifest(run: RunConfig, split: str) -> Path:
    if run.data.manifest_dir is None:
        raise ValueError(
            "data.manifest_dir is not set; pass it as an override, e.g. "
            "--options data.manifest_dir=<built manifest dir>"
        )
    return run.data.manifest_dir / f"{split}.json"


def _dataset(
    run: RunConfig,
    split: str,
    organ_set: OrganSet,
) -> Any:
    train = split == "train"
    common = {
        "manifest_path": str(_split_manifest(run, split)),
        "organ_names": list(organ_set.names),
        "roi_size": run.model.img_size,
        "train": train,
        "ts_to_dense": organ_set.ts_to_dense,
        "crop_fg": run.data.crop_fg,
        "tokenizer": None,
        "pad_to_roi": run.data.pad_to_roi,
        "flip_prob": run.data.flip_prob if train else 0.0,
    }
    cache_root = resolve_path(run.data.cache_dir) if run.data.cache_dir else None
    if cache_root is None:
        return AbdominalDataset(**common)

    contract = cache_root / cache_fingerprint(run)
    return CachedAbdominalDataset(cache_dir=contract / split, **common)


def build_dataloaders(
    run: RunConfig,
    organ_set: OrganSet,
) -> tuple[DataLoader, DataLoader]:
    """Build the train and validation loaders."""
    loaders = []
    for split in ("train", "val"):
        train = split == "train"
        dataset = _dataset(run, split, organ_set)
        generator = torch.Generator()
        generator.manual_seed(run.training.seed)
        loaders.append(
            DataLoader(
                dataset,
                batch_size=run.training.batch_size,
                shuffle=train,
                num_workers=run.training.num_workers,
                pin_memory=False,
                collate_fn=adaptive_batch,
                drop_last=train,
                worker_init_fn=partial(seed_worker, dataset=dataset),
                generator=generator,
            )
        )
    print(
        f"[CFG] tokens: predicted adapatch partition | batches padded to {32}^3",
        flush=True,
    )
    return loaders[0], loaders[1]
