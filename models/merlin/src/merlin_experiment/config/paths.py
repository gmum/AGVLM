"""Every path and environment variable merlin reads, in one place."""

from __future__ import annotations

import os
from pathlib import Path

from shared.paths import PLACEHOLDERS

__all__ = [
    "ASSETS",
    "CONFIG_ROOT",
    "MODEL_ROOT",
    "OUTPUTS",
    "REPO_ROOT",
    "SCRATCH",
    "SCRATCH_BASE",
    "model_root",
    "resolve",
    "resolve_path",
]

MODEL_ROOT = Path(__file__).resolve().parents[4]
REPO_ROOT = MODEL_ROOT.parents[1]

SCRATCH = Path(
    os.environ.get("SCRATCH", "/data/medical/agvlm")
)
SCRATCH_BASE = Path(os.environ.get("SCRATCH_BASE", SCRATCH))


def model_root() -> Path:
    """This model directory, overridable with ``MODEL_ROOT``."""
    return Path(os.environ.get("MODEL_ROOT", MODEL_ROOT))


CONFIG_ROOT = Path(os.environ.get("MERLIN_CONFIG_ROOT", model_root() / "configs"))
OUTPUTS = Path(os.environ.get("MODEL_OUTPUTS", SCRATCH_BASE / "merlin"))
ASSETS = Path(os.environ.get("MODEL_ASSETS_DIR", SCRATCH_BASE / "merlin-assets"))

_PLACEHOLDERS = {
    **PLACEHOLDERS,
    "model_root": str(model_root()),
    "config_root": str(CONFIG_ROOT),
    "assets": str(ASSETS),
}


def resolve(value: str) -> str:
    """Expand ``{scratch}``-style placeholders and ``$VAR`` env references."""
    return os.path.expandvars(value).format_map(_PLACEHOLDERS)


def resolve_path(value: str) -> Path:
    """:func:`resolve` for a path-valued config entry."""
    return Path(resolve(value)).expanduser()
