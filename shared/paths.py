"""The environment variables the shared data package reads."""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "CANCERVERSE_DATA_ROOT",
    "CONFIG_DIR",
    "CONTRACT_DIR",
    "CONTRACT_FILE",
    "DISEASE_CSV",
    "MERLIN_DATA_ROOT",
    "ORGAN_MAP_DIRS",
    "PLACEHOLDERS",
    "PREPROCESSED_ROOT",
    "REPO_ROOT",
    "SCRATCH",
    "SCRATCH_BASE",
    "resolve",
    "resolve_path",
]

REPO_ROOT = Path(__file__).resolve().parents[1]

CONFIG_DIR = REPO_ROOT / "configs"
CONTRACT_FILE = CONFIG_DIR / "contract.yaml"
CONTRACT_DIR = CONFIG_DIR / "contracts"

SCRATCH = Path(
    os.environ.get(
        "SCRATCH",
        os.path.join(os.environ.get("DATA_ROOT", "/data/medical"), "agvlm"),
    )
)
SCRATCH_BASE = Path(os.environ.get("SCRATCH_BASE", SCRATCH))

MERLIN_DATA_ROOT = Path(
    os.environ.get(
        "MERLIN_DATA_ROOT",
        os.environ.get("DATA_ROOT", "/data/medical"),
    )
)
DISEASE_CSV = MERLIN_DATA_ROOT / "Merlin_dataset" / "zero_shot_findings_disease_cls.csv"

AMOS_ROOT = Path(
    os.environ.get(
        "AMOS_ROOT",
        str(MERLIN_DATA_ROOT / "AMOS" / "amos22" / "dataset_converted"),
    )
)

GEPAR_ROOT = Path(
    os.environ.get(
        "GEPAR_ROOT",
        str(
            MERLIN_DATA_ROOT
            / "GEPAR3D_dataset_official"
            / "dataset_converted"
        ),
    )
)

CANCERVERSE_DATA_ROOT = Path(
    os.environ.get(
        "CANCERVERSE_CONVERTED_ROOT",
        os.environ.get(
            "CANCERVERSE_DATA_ROOT",
            str(MERLIN_DATA_ROOT / "CancerVerse_1.5mm_iso"),
        ),
    )
)

ORGAN_MAP_DIRS: tuple[Path, ...] = (REPO_ROOT / "data" / "organ_maps",)

PREPROCESSED_ROOT = SCRATCH_BASE / "preprocessed" / "cohort"

PLACEHOLDERS = {
    "scratch": str(SCRATCH),
    "scratch_base": str(SCRATCH_BASE),
    "repo_root": str(REPO_ROOT),
    "merlin_data": str(MERLIN_DATA_ROOT),
    "cancerverse_data": str(CANCERVERSE_DATA_ROOT),
    "amos_data": str(AMOS_ROOT),
    "gepar_data": str(GEPAR_ROOT),
    "preprocessed": str(PREPROCESSED_ROOT),
}


def resolve(value: str) -> str:
    """Expand ``{scratch}``-style placeholders and ``$VAR`` env references."""
    return os.path.expandvars(value).format_map(PLACEHOLDERS)


def resolve_path(value: str) -> Path:
    """:func:`resolve` for a path-valued config entry."""
    return Path(resolve(value)).expanduser()
