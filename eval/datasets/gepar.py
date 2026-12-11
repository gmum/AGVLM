"""GEPAR3D CBCT tooth-segmentation cohort (decoder evaluation)."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path

from eval.contracts.dataset import EvalDataset, StudySample
from eval.harness.io import limit_indices
from shared.data.organs import load_organ_set
from shared.paths import GEPAR_ROOT

logger = logging.getLogger(__name__)

__all__ = [
    "GeparDataset",
    "available_splits",
    "gepar_pairs",
    "study_id_from_scan",
    "study_id_from_label",
]

_SCAN_RE = re.compile(r"^(\d+_\d+)_resampled\.nii\.gz$")
_LABEL_RE = re.compile(r"^(\d+_\d+)_snapnew\d+(?:_\d+)?_resampled\.nii\.gz$")


def study_id_from_scan(path: Path) -> str | None:
    """``PID_YYYYMMDD`` from a converted scan filename, or ``None``."""
    match = _SCAN_RE.match(path.name)
    return match.group(1) if match else None


def study_id_from_label(path: Path) -> str | None:
    """``PID_YYYYMMDD`` from a converted label filename, or ``None``."""
    match = _LABEL_RE.match(path.name)
    return match.group(1) if match else None


def _nii_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.name.endswith(".nii.gz")
        ),
        key=lambda path: path.name,
    )


def gepar_pairs(root: Path, split: str) -> list[tuple[str, Path, Path]]:
    """``(study_id, ct_path, mask_path)`` for one split, deterministic order."""
    scans_dir = root / split / "scans"
    labels_dir = root / split / "labels"
    scans = _nii_files(scans_dir)
    labels = _nii_files(labels_dir)
    if not scans or not labels:
        return []

    label_index: dict[str, Path] = {}
    skipped_labels: list[str] = []
    for path in labels:
        study_id = study_id_from_label(path)
        if study_id is None:
            skipped_labels.append(path.name)
            continue
        if study_id in label_index:
            logger.warning(
                "GEPAR %s: duplicate label for %s (%s vs %s)",
                split,
                study_id,
                label_index[study_id].name,
                path.name,
            )
            continue
        label_index[study_id] = path
    if skipped_labels:
        logger.warning(
            "GEPAR %s: %d labels with unexpected names, e.g. %s",
            split,
            len(skipped_labels),
            skipped_labels[:3],
        )

    pairs: list[tuple[str, Path, Path]] = []
    missing: list[str] = []
    bad_scans: list[str] = []
    for scan in scans:
        study_id = study_id_from_scan(scan)
        if study_id is None:
            bad_scans.append(scan.name)
            continue
        mask = label_index.get(study_id)
        if mask is None:
            missing.append(study_id)
            continue
        pairs.append((study_id, scan, mask))
    if bad_scans:
        logger.warning(
            "GEPAR %s: %d scans with unexpected names, e.g. %s",
            split,
            len(bad_scans),
            bad_scans[:3],
        )
    if missing:
        logger.warning(
            "GEPAR %s: %d scans have no label, e.g. %s",
            split,
            len(missing),
            missing[:5],
        )
    return pairs


def available_splits(root: Path) -> tuple[str, ...]:
    """Splits that have at least one scan/label pair."""
    return tuple(split for split in ("train", "val") if gepar_pairs(root, split))


class GeparDataset(EvalDataset):
    """GEPAR3D studies with a dense 32-class tooth mask (Universal Numbering)."""

    name = "gepar"

    def __init__(
        self,
        split: str = "val",
        *,
        root: str | Path | None = None,
        limit: int = 0,
        seed: int = 0,
    ) -> None:
        self.split = split
        self.root = Path(root or GEPAR_ROOT)
        self._limit = limit
        self._seed = seed
        organ_set = load_organ_set("gepar")
        self.organ_names: tuple[str, ...] = tuple(organ_set.names)
        self.label_space = "gepar"
        self.mask_map = organ_set.ts_to_dense
        self._studies = self._build()

    @property
    def num_classes(self) -> int:
        """Background plus every tooth class."""
        return len(self.organ_names) + 1

    def studies(self) -> Sequence[StudySample]:
        return self._studies

    def splits(self) -> tuple[str, ...]:
        return available_splits(self.root)

    def _build(self) -> list[StudySample]:
        pairs = gepar_pairs(self.root, self.split)
        if not pairs:
            available = ", ".join(self.splits()) or "(none)"
            raise FileNotFoundError(
                f"GEPAR split {self.split!r} has no scan/label pairs under "
                f"{self.root}; available: {available}"
            )
        samples = [
            StudySample(
                study_id=study_id,
                ct_path=ct_path,
                mask_path=mask_path,
                label_space=self.label_space,
            )
            for study_id, ct_path, mask_path in pairs
        ]
        if self._limit > 0:
            chosen = limit_indices(len(samples), self._limit, seed=self._seed)
            samples = [samples[index] for index in chosen]
        logger.info(
            "GEPAR %s: %d studies (root=%s limit=%d)",
            self.split,
            len(samples),
            self.root,
            self._limit,
        )
        return samples
