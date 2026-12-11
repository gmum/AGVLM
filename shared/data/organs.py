"""Organ vocabularies shared by every model."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..paths import ORGAN_MAP_DIRS

__all__ = [
    "BUILTIN_MAPS",
    "NORMAL_TEMPLATE",
    "OrganSet",
    "dense_label",
    "find_map_file",
    "load_organ_set",
    "normal_caption",
]

NORMAL_TEMPLATE = "{organ} shows no significant abnormalities."

BUILTIN_MAPS = {
    "fullbody": "fullbody_map.json",
    "amos": "amos_map.json",
    "gepar": "gepar_map.json",
}


@dataclass(frozen=True)
class OrganSet:
    """A named organ vocabulary and its label mapping."""

    name: str
    names: tuple[str, ...]
    ts_to_dense: dict[int, int]

    @property
    def num_organs(self) -> int:
        return len(self.names)

    def digest(self) -> str:
        """Content hash of the names and the TotalSegmentator label map."""
        payload = json.dumps(
            {
                "names": list(self.names),
                "ts_to_dense": sorted(self.ts_to_dense.items()),
            },
            sort_keys=True,
        ).encode()
        return hashlib.sha256(payload).hexdigest()[:10]


def map_search_dirs() -> list[Path]:
    """Directories searched for a map file, in priority order."""
    override = os.environ.get("SHARED_ORGAN_MAPS")
    leading = [Path(p) for p in override.split(os.pathsep) if p] if override else []
    return leading + [d for d in ORGAN_MAP_DIRS if d not in leading]


def find_map_file(filename: str) -> Path:
    """Resolve a map filename against :func:`map_search_dirs`."""
    searched = []
    for directory in map_search_dirs():
        candidate = directory / filename
        if candidate.is_file():
            return candidate
        searched.append(str(candidate))
    raise FileNotFoundError(
        f"organ map {filename!r} not found; looked in:\n  "
        + "\n  ".join(searched)
        + "\nSet SHARED_ORGAN_MAPS to the directory holding it."
    )


def _read_map(path: Path) -> tuple[list[str], dict[int, int]]:
    """Parse a map file into ``(names_in_dense_order, ts_label -> dense_id)``."""
    entries = json.loads(path.read_text(encoding="utf-8"))

    name_of: dict[int, str] = {}
    for entry in entries:
        name_of.setdefault(int(entry["coarse_id"]), entry["coarse_name"])

    dense_ids = sorted(name_of)
    names = [name_of[cid] for cid in dense_ids]

    ts_to_dense: dict[int, int] = {}
    for position, coarse_id in enumerate(dense_ids, start=1):
        for entry in entries:
            if int(entry["coarse_id"]) == coarse_id:
                ts_to_dense[int(entry["ts_id"])] = position
    return names, ts_to_dense


def load_organ_set(spec: str | Path | None = None) -> OrganSet:
    """Resolve an organ-map spec into an :class:`OrganSet`."""
    if spec is None:
        spec = "fullbody"

    text = str(spec)
    path = (
        find_map_file(BUILTIN_MAPS[text]) if text in BUILTIN_MAPS else Path(text)
    )
    names, ts_to_dense = _read_map(path)
    return OrganSet(name=text, names=tuple(names), ts_to_dense=ts_to_dense)


def dense_label(value: Any, ts_to_dense: dict[int, int] | None = None) -> torch.Tensor:
    """Convert a loaded MONAI label into dense organ ids."""
    if ts_to_dense is None:
        ts_to_dense = load_organ_set("fullbody").ts_to_dense

    tensor = value.as_tensor() if hasattr(value, "as_tensor") else value
    raw = tensor[0].detach().cpu().numpy().astype(np.int16)

    if raw.max(initial=0) >= 256:
        raise ValueError(
            f"segmentation labels must be TotalSegmentator ids (< 256), got "
            f"max {int(raw.max())}"
        )
    lookup = np.zeros(256, dtype=np.int16)
    for ts_id, dense_id in ts_to_dense.items():
        lookup[ts_id] = dense_id
    return torch.as_tensor(lookup[raw][None])


def normal_caption(organ: str) -> str:
    """The sentence used for an organ labelled normal."""
    return NORMAL_TEMPLATE.format(organ=organ)
