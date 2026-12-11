"""The LMDB-cached CT dataset."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
from monai.data import LMDBDataset

from .crop import CropFgConfig
from .dataset import Throughput, TokenOrderBuilder, sample_row
from .manifest import read_manifest
from .organs import load_organ_set
from .transforms import (
    HU_MAX,
    HU_MIN,
    build_crop_transform,
    build_prefix_transform,
    to_dense_tensors,
)

__all__ = [
    "CACHE_FORMAT",
    "CACHE_MAP_SIZE",
    "CachedAbdominalDataset",
    "PrefixCache",
    "cache_fingerprint",
    "path_hash",
]

CACHE_FORMAT = "v3"

CACHE_MAP_SIZE = int(os.environ.get("SHARED_CACHE_MAP_SIZE", 16 * 1024**4))

DB_NAME = "monai_cache"


def _organ_set_digest(crop_fg: CropFgConfig) -> str | None:
    if not (crop_fg.enable and crop_fg.organ_set):
        return None
    return load_organ_set(crop_fg.organ_set).digest()


def cache_fingerprint(crop_fg: CropFgConfig) -> str:
    """Subdirectory name for a preprocessing contract."""
    contract = {
        "hu": [HU_MIN, HU_MAX],
        "crop_fg": [
            crop_fg.enable,
            crop_fg.margin,
            crop_fg.source_key,
            _organ_set_digest(crop_fg),
        ],
    }
    blob = json.dumps(contract, sort_keys=True).encode()
    return f"{CACHE_FORMAT}-{hashlib.sha256(blob).hexdigest()[:10]}"


def path_hash(item: dict[str, Any]) -> bytes:
    """Cache key for one sample: the image and mask paths, nothing else."""
    return pickle.dumps((item.get("image", ""), item.get("label", "")))


class CachedAbdominalDataset(LMDBDataset):
    """``AbdominalDataset`` with its deterministic prefix cached in LMDB."""

    def __init__(
        self,
        manifest_path: str | Path,
        organ_names: list[str],
        roi_size: tuple[int, int, int],
        cache_dir: str | Path,
        train: bool = True,
        ts_to_dense: dict[int, int] | None = None,
        crop_fg: Any = None,
        tokenizer: TokenOrderBuilder | None = None,
        pad_to_roi: bool = False,
        flip_prob: float = 0.0,
    ) -> None:
        records = read_manifest(manifest_path).records
        self.records = records
        self.organ_names = list(organ_names)
        self.ts_to_dense = ts_to_dense
        self.tokenizer = tokenizer

        entries = [
            {"image": str(r.image), "label": str(r.mask)} for r in records
        ]
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)

        super().__init__(
            data=entries,
            transform=build_prefix_transform(crop_fg),
            cache_dir=str(cache),
            hash_func=path_hash,
            lmdb_kwargs={"map_size": CACHE_MAP_SIZE},
            progress=True,
        )
        self._crop = build_crop_transform(
            roi_size, train=train, pad_to_roi=pad_to_roi, flip_prob=flip_prob
        )
        self.throughput = Throughput("lmdb")

    def __len__(self) -> int:
        return len(self.data)

    def set_random_state(self, seed: int) -> None:
        """Seed the crop's randomness, so a worker's draws are its own."""
        self._crop.set_random_state(seed)

    def __getitem__(self, index: int) -> dict[str, Any]:
        start = time.perf_counter()
        prefix = super().__getitem__(index)
        cropped = self._crop(prefix)
        middle = time.perf_counter()
        tensors = to_dense_tensors(cropped, self.ts_to_dense)
        end = time.perf_counter()
        self.throughput.observe(middle - start, end - middle)

        return sample_row(
            tensors["image"],
            tensors["seg"],
            self.records[index],
            self.organ_names,
            self.tokenizer,
        )


class PrefixCache:
    """Read-only view of a cache, keyed by the image and mask paths."""

    def __init__(self, cache_dirs: str | Path | Sequence[str | Path]) -> None:
        if isinstance(cache_dirs, str | Path):
            cache_dirs = [cache_dirs]
        self.paths = [Path(directory) / f"{DB_NAME}.lmdb" for directory in cache_dirs]
        self._envs: dict[Path, Any] = {}

    def exists(self) -> bool:
        return any(path.is_file() for path in self.paths)

    def _open(self, path: Path) -> Any:
        env = self._envs.get(path)
        if env is None:
            import lmdb

            env = lmdb.open(
                str(path),
                subdir=False,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
            )
            self._envs[path] = env
        return env

    def get(self, image: str | Path, label: str | Path) -> dict[str, Any] | None:
        """The cached prefix for one study, or ``None`` when it is not cached."""
        import lmdb

        key = path_hash({"image": str(image), "label": str(label)})
        for path in self.paths:
            if not path.is_file():
                continue
            try:
                with self._open(path).begin() as txn:
                    blob = txn.get(key)
            except lmdb.Error:
                break
            if blob is not None:
                return torch.load(BytesIO(blob), map_location="cpu", weights_only=True)
        return None

    def close(self) -> None:
        for env in self._envs.values():
            env.close()
        self._envs.clear()
