"""Per-job score dumps: everything a CPU experiment needs from one GPU run."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from eval.harness.io import logs_root

logger = logging.getLogger(__name__)

__all__ = ["SCHEMA_VERSION", "dump_path", "job_id", "write_dump"]

SCHEMA_VERSION = 1


def job_id() -> str:
    """The id the ``.err`` stem carries for this process."""
    return os.environ.get("JOB_ID", "local")


def dump_path(
    *,
    model: str,
    task: str,
    dataset: str,
    job: str | None = None,
    root: Path | None = None,
) -> Path:
    """``logs/<model>/<task>-<dataset>_<jobid>.npz``, beside the job streams."""
    base = Path(root) if root is not None else logs_root()
    return base / model / f"{task}-{dataset}_{job or job_id()}.npz"


def write_dump(
    identity: Mapping[str, object],
    arrays: Mapping[str, object],
    *,
    root: Path | None = None,
    job: str | None = None,
) -> Path | None:
    """Persist one run's score payload; a filesystem failure never fails the job."""
    path = dump_path(
        model=str(identity["model"]),
        task=str(identity["task"]),
        dataset=str(identity["dataset"]),
        job=job,
        root=root,
    )
    payload: dict[str, np.ndarray] = {}
    meta = {
        **identity,
        "job_id": job or job_id(),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "schema": SCHEMA_VERSION,
    }
    for key, value in meta.items():
        payload[f"meta.{key}"] = _encode(value)
    for key, value in arrays.items():
        payload[key] = np.asarray(value)

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, allow_pickle=False, **payload)
    except OSError as exc:
        logger.warning("score dump skipped (%s): %s", path, exc)
        return None
    logger.info(
        "score dump: %s (%s studies, origin=%s)",
        path,
        identity.get("n_studies", "?"),
        identity.get("origin", "run"),
    )
    return path


def _encode(value: object) -> np.ndarray:
    """Scalars and JSON-able structures as arrays ``np.load`` returns safely."""
    if isinstance(value, (dict, list, tuple)):
        return np.asarray(json.dumps(value, sort_keys=True))
    if isinstance(value, Path):
        return np.asarray(str(value))
    if isinstance(value, bool):
        return np.asarray(int(value))
    if isinstance(value, (int, float, np.integer, np.floating)):
        return np.asarray(value)
    return np.asarray(str(value))
