"""Small filesystem helpers (no result artefacts, those go to the logs)."""

from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def logs_root() -> Path:
    """The ``eval/logs`` tree: job streams and score dumps side by side."""
    env = os.environ.get("EVAL_LOGS_DIR")
    if env:
        return Path(env)
    return HERE.parent / "logs"


def scratch_base() -> Path:
    if "SCRATCH_BASE" in os.environ:
        return Path(os.environ["SCRATCH_BASE"])
    scratch = Path(
        os.environ.get(
            "SCRATCH",
            "/data/medical/agvlm",
        )
    )
    if scratch.name == "agvlm":
        return scratch
    return scratch / "agvlm"


def limit_indices(n: int, limit: int, *, seed: int) -> list[int]:
    """Deterministic subsample of ``range(n)`` when ``limit > 0``."""
    import numpy as np

    if limit <= 0 or limit >= n:
        return list(range(n))
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(n, size=limit, replace=False))
