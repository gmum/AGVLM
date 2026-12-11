"""Fill the shared preprocessing cache."""

from __future__ import annotations

import argparse
import multiprocessing
import sys
import time
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import torch

from .cached import (
    CACHE_MAP_SIZE,
    DB_NAME,
    cache_fingerprint,
    path_hash,
)
from .crop import CropFgConfig
from .manifest import read_manifest
from .transforms import build_prefix_transform

__all__ = ["build_cache", "build_split_cache", "main"]

CHUNK = 8

REPORT_EVERY = 500

_TRANSFORM: Any = None


def _init_worker(crop_fg: CropFgConfig) -> None:
    global _TRANSFORM
    _TRANSFORM = build_prefix_transform(crop_fg)


def _prefix(entry: dict[str, str]) -> dict[str, Any]:
    """The cached prefix for one study."""
    from monai.transforms.utils import reset_ops_id

    value = _TRANSFORM(entry)
    reset_ops_id(value)
    return value


def _open_env(path: Path, *, readonly: bool) -> Any:
    import lmdb

    return lmdb.open(
        str(path),
        subdir=False,
        readonly=readonly,
        map_size=CACHE_MAP_SIZE,
        lock=True,
    )


def _missing(path: Path, entries: list[dict[str, str]]) -> list[dict[str, str]]:
    """The entries the cache does not hold yet."""
    if not path.is_file():
        return list(entries)
    env = _open_env(path, readonly=True)
    try:
        with env.begin() as txn:
            return [entry for entry in entries if txn.get(path_hash(entry)) is None]
    finally:
        env.close()


def _entries(manifest_path: Path) -> list[dict[str, str]]:
    records = read_manifest(manifest_path).records
    return [{"image": str(r.image), "label": str(r.mask)} for r in records]


def _prefixes(
    entries: list[dict[str, str]], crop_fg: CropFgConfig, workers: int
) -> Iterator[tuple[bytes, dict[str, Any]]]:
    """The prefix of each entry, with the key it is cached under."""
    if workers <= 1:
        _init_worker(crop_fg)
        for entry in entries:
            yield path_hash(entry), _prefix(entry)
        return

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_init_worker,
        initargs=(crop_fg,),
    ) as pool:
        iterator = iter(entries)
        pending: dict[Any, dict[str, str]] = {}
        for _ in range(max(workers * 2, CHUNK)):
            entry = next(iterator, None)
            if entry is None:
                break
            pending[pool.submit(_prefix, entry)] = entry

        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                entry = pending.pop(future)
                yield path_hash(entry), future.result()
                following = next(iterator, None)
                if following is not None:
                    pending[pool.submit(_prefix, following)] = following


def build_split_cache(
    manifest_path: Path,
    cache_dir: Path,
    crop_fg: CropFgConfig,
    workers: int,
) -> dict[str, Any]:
    """Fill the LMDB cache for one split."""
    entries = _entries(manifest_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{DB_NAME}.lmdb"

    missing = _missing(path, entries)
    print(
        f"[CACHE] {manifest_path.name}: {len(entries)} studies, "
        f"{len(entries) - len(missing)} cached, {len(missing)} to build",
        flush=True,
    )
    if not missing:
        return {
            "split": manifest_path.stem,
            "studies": len(entries),
            "written": 0,
            "bytes": 0,
            "avg_mb": 0.0,
            "seconds": 0.0,
            "cache": str(path),
        }

    started = time.perf_counter()
    written = 0
    written_bytes = 0
    env = _open_env(path, readonly=False)
    try:
        pending: list[tuple[bytes, dict[str, Any]]] = []
        for item in _prefixes(missing, crop_fg, workers):
            pending.append(item)
            if len(pending) >= CHUNK:
                count, size = _commit(env, pending)
                written += count
                written_bytes += size
                pending.clear()
                _report(written, len(missing), written_bytes, started)
        if pending:
            count, size = _commit(env, pending)
            written += count
            written_bytes += size
    finally:
        env.close()

    seconds = time.perf_counter() - started
    _report(written, len(missing), written_bytes, started)
    return {
        "split": manifest_path.stem,
        "studies": len(entries),
        "written": written,
        "bytes": written_bytes,
        "avg_mb": round(written_bytes / 1024**2 / max(written, 1), 1),
        "seconds": round(seconds, 1),
        "cache": str(path),
    }


def _commit(env: Any, pending: list[tuple[bytes, dict[str, Any]]]) -> tuple[int, int]:
    from io import BytesIO

    from monai.utils.type_conversion import convert_to_tensor

    written = 0
    with env.begin(write=True) as txn:
        for key, value in pending:
            buffer = BytesIO()
            torch.save(
                convert_to_tensor(value),
                buffer,
                pickle_protocol=torch.serialization.DEFAULT_PROTOCOL,
            )
            blob = buffer.getvalue()
            txn.put(key, blob)
            written += len(blob)
    return len(pending), written


def _report(written: int, total: int, written_bytes: int, started: float) -> None:
    if written % REPORT_EVERY and written != total:
        return
    elapsed = time.perf_counter() - started
    rate = written / elapsed if elapsed > 0 else 0.0
    print(
        f"[CACHE] {written}/{total} entries, "
        f"{written_bytes / 2**30:.2f} GiB, {elapsed:.0f}s, {rate:.1f}/s",
        flush=True,
    )


def build_cache(
    manifest_dir: Path,
    cache_root: Path,
    crop_fg: CropFgConfig,
    workers: int,
) -> list[dict[str, Any]]:
    """Fill the cache for every split of a manifest directory."""
    fingerprint = cache_fingerprint(crop_fg)
    summaries = []
    for split in ("train", "val"):
        manifest = manifest_dir / f"{split}.json"
        if not manifest.is_file():
            print(f"[CACHE] no manifest for {split} at {manifest}", file=sys.stderr)
            continue
        summaries.append(
            build_split_cache(
                manifest, cache_root / fingerprint / split, crop_fg, workers
            )
        )
    return summaries


def main(argv: list[str] | None = None) -> int:
    from ..config import contract

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    summaries = build_cache(
        args.manifest_dir, args.cache_root, contract.crop_fg(), args.workers
    )
    for summary in summaries:
        print(
            f"cache={summary['cache']} split={summary['split']} "
            f"studies={summary['studies']} written={summary['written']} "
            f"gib={summary['bytes'] / 2**30:.2f} avg_mb={summary['avg_mb']} "
            f"seconds={summary['seconds']}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
