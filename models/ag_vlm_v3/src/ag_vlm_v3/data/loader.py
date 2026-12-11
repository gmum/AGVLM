"""Dataloader construction for ag-vlm-v3."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from shared.data import OrganSet
from shared.data import cache_fingerprint as _contract_fingerprint
from shared.data.loader import seed_worker

from ..config.paths import resolve_path
from ..config.schema import RunConfigV3
from .collate import adaptive_batch
from .dataset import CachedV3Dataset

__all__ = ["build_dataloaders", "cache_fingerprint", "filter_train_manifest"]


def cache_fingerprint(run: RunConfigV3) -> str:
    return _contract_fingerprint(run.data.crop_fg)


def filter_train_manifest(
    path: Path, output: Path, *, enabled: bool = True
) -> Path:
    """Write the training manifest without studies that have no report."""
    if not enabled:
        return path
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records") or []
    kept = [row for row in records if str(row.get("report") or "").strip()]
    dropped = len(records) - len(kept)
    payload["records"] = kept
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    by_dataset: dict[str, int] = {}
    for row in records:
        if str(row.get("report") or "").strip():
            continue
        name = str(row.get("dataset", "unknown"))
        by_dataset[name] = by_dataset.get(name, 0) + 1
    detail = ", ".join(f"{name}={count}" for name, count in sorted(by_dataset.items()))
    print(
        f"[DATA] train report filter: kept {len(kept)} of {len(records)} "
        f"(dropped {dropped}{'; ' + detail if detail else ''})",
        flush=True,
    )
    return output


def _split_manifest(run: RunConfigV3, split: str) -> Path:
    if run.data.manifest_dir is None:
        raise ValueError(
            "data.manifest_dir is not set; pass it as an override, e.g. "
            "--options data.manifest_dir=<built manifest dir>"
        )
    path = run.data.manifest_dir / f"{split}.json"
    if split != "train":
        return path
    return filter_train_manifest(
        path,
        run.data.manifest_dir / "train-with-report.json",
        enabled=run.extras.drop_empty_report,
    )


def _dataset(run: RunConfigV3, split: str, organ_set: OrganSet) -> Any:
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
    if not run.data.cache_dir:
        raise ValueError(
            "ag-vlm-v3 reads the shared LMDB cache; set data.cache_dir to "
            "'{preprocessed}' (or the cache root)"
        )
    cache_root = resolve_path(str(run.data.cache_dir))
    contract = cache_root / cache_fingerprint(run)
    return CachedV3Dataset(cache_dir=contract / split, **common)


def build_dataloaders(
    run: RunConfigV3,
    organ_set: OrganSet,
) -> tuple[DataLoader, DataLoader]:
    """Build the train and validation loaders."""
    loaders = []
    for split in ("train", "val"):
        train = split == "train"
        dataset = _dataset(run, split, organ_set)
        generator = torch.Generator()
        generator.manual_seed(run.training.seed)
        workers = int(run.training.num_workers)
        loaders.append(
            DataLoader(
                dataset,
                batch_size=run.training.batch_size,
                shuffle=train,
                num_workers=workers,
                pin_memory=True,
                persistent_workers=workers > 0,
                prefetch_factor=2 if workers > 0 else None,
                collate_fn=adaptive_batch,
                drop_last=train,
                worker_init_fn=partial(seed_worker, dataset=dataset),
                generator=generator,
            )
        )
    print(
        "[CFG] tokens: adaptive partition | batches padded to 32^3 | "
        "disease labels attached",
        flush=True,
    )
    return loaders[0], loaders[1]
