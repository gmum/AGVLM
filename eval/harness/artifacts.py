"""Compact per-run artifacts for CPU-only metric recomputation."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from eval.harness.io import logs_root, scratch_base
from eval.harness.scores import job_id

logger = logging.getLogger(__name__)

__all__ = [
    "SCHEMA_VERSION",
    "artifacts_root",
    "classification_path",
    "iter_artifacts",
    "read_artifact",
    "segmentation_path",
    "write_artifact",
    "write_classification_artifact",
    "write_segmentation_artifact",
]

SCHEMA_VERSION = 1


def artifacts_root() -> Path:
    """The artifact warehouse root, with a local fallback for runs without the shared tree."""
    env = os.environ.get("EVAL_ARTIFACTS_DIR")
    if env:
        return Path(env)
    base = Path(scratch_base())
    if base.is_dir():
        return base / "eval-artifacts"
    return logs_root() / "artifacts"


def _safe(value: object) -> str:
    return str(value or "unknown").replace(os.sep, "_")


def classification_path(
    kind: str,
    identity: Mapping[str, object],
    *,
    job: str | None = None,
    root: Path | None = None,
) -> Path:
    base = Path(root) if root is not None else artifacts_root()
    return (
        base
        / "classification"
        / _safe(kind)
        / _safe(identity.get("model"))
        / _safe(identity.get("ckpt", "last"))
        / _safe(identity.get("dataset"))
        / _safe(identity.get("split"))
        / f"{_safe(job or job_id())}.npz"
    )


def segmentation_path(
    identity: Mapping[str, object],
    *,
    job: str | None = None,
    root: Path | None = None,
) -> Path:
    base = Path(root) if root is not None else artifacts_root()
    return (
        base
        / "segmentation"
        / _safe(identity.get("dataset"))
        / _safe(identity.get("split"))
        / _safe(identity.get("model"))
        / _safe(identity.get("ckpt", "last"))
        / f"{_safe(job or job_id())}.npz"
    )


def _encode(value: object) -> np.ndarray:
    if isinstance(value, (dict, list, tuple)):
        return np.asarray(json.dumps(value, sort_keys=True))
    if isinstance(value, Path):
        return np.asarray(str(value))
    if isinstance(value, bool):
        return np.asarray(int(value))
    if isinstance(value, (int, float, np.integer, np.floating)):
        return np.asarray(value)
    return np.asarray(str(value))


def write_artifact(
    path: Path,
    identity: Mapping[str, object],
    arrays: Mapping[str, object],
    *,
    kind: str,
) -> Path | None:
    """Atomically write one compressed artifact; failure never fails the job."""
    meta = {
        **identity,
        "kind": kind,
        "job_id": job_id(),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "schema": SCHEMA_VERSION,
    }
    payload: dict[str, np.ndarray] = {}
    for key, value in meta.items():
        payload[f"meta.{key}"] = _encode(value)
    for key, value in arrays.items():
        payload[key] = np.asarray(value)
    tmp = path.with_name(path.name + ".tmp.npz")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tmp, allow_pickle=False, **payload)
        os.replace(tmp, path)
    except (OSError, ValueError) as exc:
        logger.warning("artifact skipped (%s): %s", path, exc)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    logger.info("artifact: %s", path)
    return path


def write_classification_artifact(
    kind: str,
    identity: Mapping[str, object],
    arrays: Mapping[str, object],
    *,
    root: Path | None = None,
) -> Path | None:
    path = classification_path(kind, identity, root=root)
    return write_artifact(path, identity, arrays, kind=kind)


def write_segmentation_artifact(
    *,
    model: str,
    dataset: str,
    split: str,
    ckpt: str,
    seed: int,
    amp: str,
    smoke: bool,
    limit: int,
    organ_names,
    scores,
) -> Path | None:
    """Persist per-study/per-organ counts; no masks and no embeddings."""
    records = list(getattr(scores, "counts", []))
    study_ids = list(getattr(scores, "study_ids", []))
    if not records:
        return None
    if not study_ids:
        study_ids = [f"study_{index}" for index in range(len(scores.studies))]
    if len(study_ids) != len(scores.studies):
        logger.warning(
            "segmentation artifact skipped: %d study ids but %d study rows",
            len(study_ids),
            len(scores.studies),
        )
        return None
    study_index = {str(study_id): index for index, study_id in enumerate(study_ids)}
    organs = list(organ_names)
    shape = (len(study_ids), len(organs))
    tp = np.zeros(shape, dtype=np.int64)
    fp = np.zeros(shape, dtype=np.int64)
    fn = np.zeros(shape, dtype=np.int64)
    tn = np.zeros(shape, dtype=np.int64)
    present = np.zeros(shape, dtype=bool)
    detected = np.zeros(shape, dtype=bool)
    for record in records:
        row = study_index.get(str(record.get("study_id")))
        organ_id = int(record.get("organ_id", 0))
        if row is None or not 1 <= organ_id <= len(organs):
            continue
        col = organ_id - 1
        tp[row, col] = int(record["tp"])
        fp[row, col] = int(record["fp"])
        fn[row, col] = int(record["fn"])
        tn[row, col] = int(record["tn"])
        present[row, col] = bool(record["present"])
        detected[row, col] = bool(record["detected"])
    identity = {
        "model": model,
        "task": "segmentation",
        "dataset": dataset,
        "split": split,
        "ckpt": ckpt,
        "seed": seed,
        "amp": amp,
        "smoke": smoke,
        "limit": limit,
        "n_studies": len(study_ids),
    }
    arrays = {
        "study_ids": np.asarray(study_ids),
        "organ_names": np.asarray(json.dumps(organs)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "present": present,
        "detected": detected,
    }
    path = segmentation_path(identity)
    return write_artifact(path, identity, arrays, kind="segmentation")


def read_artifact(path: Path | str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        meta: dict[str, Any] = {}
        arrays: dict[str, np.ndarray] = {}
        for key in data.files:
            if key.startswith("meta."):
                meta[key[len("meta.") :]] = _scalar(data[key])
            else:
                arrays[key] = data[key]
    return meta, arrays


def iter_artifacts(root: Path | None = None, *, kind: str | None = None) -> list[Path]:
    base = Path(root) if root is not None else artifacts_root()
    if not base.is_dir():
        return []
    if kind:
        base = base / kind
        if not base.is_dir():
            return []
    return sorted(base.rglob("*.npz"))


def _scalar(value: np.ndarray) -> Any:
    item = value.item() if value.ndim == 0 else value.tolist()
    if isinstance(item, bytes):
        return item.decode("utf-8")
    if isinstance(item, np.generic):
        return item.item()
    return item
