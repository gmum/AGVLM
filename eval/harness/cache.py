"""Disk cache for vision embeddings."""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eval.contracts.dataset import StudySample
from eval.contracts.model import EncoderVLM
from eval.contracts.task import RunConfig
from eval.harness.encode import encode_studies

logger = logging.getLogger(__name__)

__all__ = ["cache_root", "encode_cached"]


def cache_root() -> Path:
    """Where embed caches live: ``$EVAL_CACHE_DIR`` or ``$SCRATCH_BASE/eval-cache``."""
    env = os.environ.get("EVAL_CACHE_DIR")
    if env:
        return Path(env)
    scratch = os.environ.get("SCRATCH_BASE")
    if scratch:
        return Path(scratch) / "eval-cache"
    return Path(__file__).resolve().parent / ".cache"


def encode_cached(
    model: EncoderVLM,
    studies: Sequence[StudySample],
    cfg: RunConfig,
    *,
    split: str,
) -> dict[str, Any]:
    """``encode_studies`` with an optional npz cache keyed by model+ckpt+cohort."""
    if not _cache_enabled(cfg):
        return encode_studies(
            model,
            studies,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            device=cfg.device,
            amp=cfg.amp,
        )

    key = _cache_key(model, studies, cfg, split=split)
    path = cache_root() / f"{key}.npz"
    if path.is_file():
        logger.info("embed cache hit: %s", path)
        return _load(path)

    encoded = encode_studies(
        model,
        studies,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        device=cfg.device,
        amp=cfg.amp,
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _save(path, encoded)
        logger.info("embed cache write: %s", path)
    except OSError as exc:
        logger.warning("embed cache skipped (%s): %s", path, exc)
    return encoded

def _cache_enabled(cfg: RunConfig) -> bool:
    if cfg.extra.get("no_cache"):
        return False
    flag = os.environ.get("EVAL_CACHE", "1")
    return flag not in ("0", "false", "FALSE", "no", "NO")


def _cache_key(
    model: EncoderVLM,
    studies: Sequence[StudySample],
    cfg: RunConfig,
    *,
    split: str,
) -> str:
    ckpt = str(getattr(model, "checkpoint", "") or "")
    ids = ",".join(study.study_id for study in studies)
    blob = "|".join(
        [
            model.name,
            ckpt,
            cfg.amp,
            split,
            str(cfg.limit),
            str(cfg.seed),
            str(len(studies)),
            ids,
        ]
    )
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:20]


def _save(path: Path, encoded: dict[str, Any]) -> None:
    payload: dict[str, Any] = {
        "study_ids": np.asarray(encoded["study_ids"]),
        "kind": encoded["kind"],
        "seconds": float(encoded.get("seconds") or 0.0),
        "ms_per_study": float(encoded.get("ms_per_study") or 0.0),
        "voxels": int(encoded.get("voxels") or 0),
        "voxels_per_study": float(encoded.get("voxels_per_study") or 0.0),
    }
    if "embeds" in encoded:
        payload["embeds"] = encoded["embeds"]
    if "present" in encoded:
        payload["present"] = encoded["present"]
    if "organ_names" in encoded:
        payload["organ_names"] = np.asarray(encoded["organ_names"])
    if "scan_embeds" in encoded and encoded["scan_embeds"] is not None:
        payload["scan_embeds"] = encoded["scan_embeds"]
    np.savez_compressed(path, **payload)


def _load(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        out: dict[str, Any] = {
            "study_ids": data["study_ids"].tolist(),
            "kind": str(data["kind"]),
            "seconds": float(data["seconds"]),
            "ms_per_study": float(data["ms_per_study"]),
        }
        if "voxels" in data.files:
            out["voxels"] = int(data["voxels"])
        if "voxels_per_study" in data.files:
            out["voxels_per_study"] = float(data["voxels_per_study"])
        if "embeds" in data.files:
            out["embeds"] = data["embeds"]
        if "present" in data.files:
            out["present"] = data["present"]
        if "organ_names" in data.files:
            out["organ_names"] = data["organ_names"].tolist()
        if "scan_embeds" in data.files:
            out["scan_embeds"] = data["scan_embeds"]
        return out
