"""Every filesystem path the package reads, in one place."""

from __future__ import annotations

import os
from pathlib import Path

from shared.paths import MERLIN_DATA_ROOT, PLACEHOLDERS

__all__ = [
    "ASSETS",
    "CONFIG_ROOT",
    "MERLIN_DATA_ROOT",
    "MODEL_ROOT",
    "OUTPUTS",
    "PLOT_DIR",
    "REPO_ROOT",
    "SCRATCH",
    "SCRATCH_BASE",
    "model_root",
    "resolve",
    "resolve_path",
]

MODEL_ROOT = Path(__file__).resolve().parents[3]
REPO_ROOT = MODEL_ROOT.parents[1]

SCRATCH = Path(
    os.environ.get("SCRATCH", "/data/medical/agvlm")
)
SCRATCH_BASE = Path(os.environ.get("SCRATCH_BASE", SCRATCH))


def model_root() -> Path:
    return Path(os.environ.get("MODEL_ROOT", MODEL_ROOT))


CONFIG_ROOT = Path(
    os.environ.get("ANATOMY_GUIDED_CONFIG_ROOT", model_root() / "configs")
)
OUTPUTS = Path(os.environ.get("MODEL_OUTPUTS", SCRATCH_BASE / "ag_vlm"))
ASSETS = Path(
    os.environ.get("MODEL_ASSETS_DIR", SCRATCH_BASE / "ag_vlm-assets")
)
PLOT_DIR = Path(os.environ.get("ANATOMY_GUIDED_PLOT_DIR", model_root() / "figures"))

_PLACEHOLDERS = {
    **PLACEHOLDERS,
    "model_root": str(model_root()),
    "config_root": str(CONFIG_ROOT),
}


def resolve(value: str) -> str:
    return os.path.expandvars(value).format_map(_PLACEHOLDERS)


def resolve_path(value: str) -> Path:
    return Path(resolve(value)).expanduser()
