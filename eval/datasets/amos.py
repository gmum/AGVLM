"""AMOS22 cohort for segmentation-representation evaluation."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from pathlib import Path

from eval.contracts.dataset import EvalDataset, StudySample
from eval.harness.io import limit_indices
from shared.data.organs import load_organ_set
from shared.paths import AMOS_ROOT

logger = logging.getLogger(__name__)

__all__ = [
    "AmosDataset",
    "amos_pairs",
    "available_splits",
    "canonical_study_id",
]

_MASK_SUFFIXES = ("_gt", "_seg", "_mask", "_label", "_labels")
_CHANNEL_SUFFIXES = ("_0000",)
_VOLUME_SUFFIXES = (".nii.gz", ".nii")

_SPLIT_ALIASES = {
    "train": ("train", "Train", "imagesTr", "training"),
    "val": ("val", "Val", "validation", "imagesVa", "valid"),
    "test": ("test", "Test", "testing", "imagesTs"),
}


def _strip_volume_suffix(name: str) -> str:
    for suffix in _VOLUME_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def canonical_study_id(path: Path) -> str:
    """The study id a converted image/mask filename encodes."""
    stem = _strip_volume_suffix(path.name)
    changed = True
    while changed:
        changed = False
        for suffix in (*_MASK_SUFFIXES, *_CHANNEL_SUFFIXES):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                changed = True
    return stem


def _volumes(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    found = [
        path
        for path in directory.iterdir()
        if path.is_file() and path.name.endswith(_VOLUME_SUFFIXES)
    ]
    return sorted(found, key=lambda path: path.name)


def _is_mask_name(path: Path) -> bool:
    stem = _strip_volume_suffix(path.name)
    return any(stem.endswith(suffix) for suffix in _MASK_SUFFIXES)


def _image_dir_candidates(root: Path, split: str) -> list[Path]:
    candidates: list[Path] = []
    for alias in _SPLIT_ALIASES.get(split, (split,)):
        candidates.extend(
            [
                root / alias / "images",
                root / alias / "image",
                root / alias,
            ]
        )
    if split == "train":
        candidates.append(root / "imagesTr")
    elif split == "val":
        candidates.append(root / "imagesVa")
    elif split == "test":
        candidates.append(root / "imagesTs")
    return candidates


def _mask_dir_candidates(root: Path, split: str) -> list[Path]:
    candidates: list[Path] = []
    for alias in _SPLIT_ALIASES.get(split, (split,)):
        candidates.extend(
            [
                root / alias / "masks",
                root / alias / "mask",
                root / alias / "labels",
                root / alias / "labelsTr",
                root / alias,
            ]
        )
    if split == "train":
        candidates.extend([root / "labelsTr", root / "masksTr"])
    elif split == "val":
        candidates.extend([root / "labelsVa", root / "masksVa"])
    elif split == "test":
        candidates.extend([root / "labelsTs", root / "masksTs"])
    return candidates


_MASK_DIR_NAMES = {
    "mask",
    "masks",
    "label",
    "labels",
    "labelstr",
    "labelsva",
    "labelsts",
    "maskstr",
    "masksva",
    "masksts",
}


def _is_mask_directory(directory: Path) -> bool:
    name = directory.name.lower()
    return name in _MASK_DIR_NAMES or "label" in name or "mask" in name


def _index_masks(directories: Sequence[Path]) -> dict[str, Path]:
    """Every mask under the candidate directories, keyed by canonical study id."""
    index: dict[str, Path] = {}
    for directory in directories:
        if not directory.is_dir():
            continue
        files = _volumes(directory)
        if not _is_mask_directory(directory):
            files = [path for path in files if _is_mask_name(path)]
        if not files:
            continue
        for path in files:
            index.setdefault(canonical_study_id(path), path)
    return index


def available_splits(root: Path) -> tuple[str, ...]:
    """The splits a converted tree has image/mask pairs for."""
    return tuple(
        split for split in ("train", "val", "test") if amos_pairs(root, split)
    )


def amos_pairs(root: Path, split: str) -> list[tuple[str, Path, Path]]:
    """``(study_id, ct_path, mask_path)`` for one split, in deterministic order."""
    images: list[Path] = []
    for directory in _image_dir_candidates(root, split):
        candidate = [path for path in _volumes(directory) if not _is_mask_name(path)]
        if candidate:
            images = candidate
            break
    if not images:
        return []

    masks = _index_masks(_mask_dir_candidates(root, split))
    pairs: list[tuple[str, Path, Path]] = []
    missing: list[str] = []
    for image in images:
        study_id = canonical_study_id(image)
        mask = masks.get(study_id)
        if mask is None:
            missing.append(study_id)
            continue
        pairs.append((study_id, image, mask))
    if missing:
        logger.warning(
            "AMOS %s: %d images have no mask, e.g. %s",
            split,
            len(missing),
            missing[:5],
        )
    return pairs


class AmosDataset(EvalDataset):
    """AMOS22 studies with a dense 15-class mask and no report labels."""

    name = "amos"

    def __init__(
        self,
        split: str = "test",
        *,
        root: str | Path | None = None,
        limit: int = 0,
        seed: int = 0,
    ) -> None:
        self.split = split
        self.root = Path(root or AMOS_ROOT)
        self._limit = limit
        self._seed = seed
        organ_set = load_organ_set("amos")
        self.organ_names: tuple[str, ...] = tuple(organ_set.names)
        self.label_space = "amos"
        self.mask_map = organ_set.ts_to_dense
        self._studies = self._build()

    @property
    def num_classes(self) -> int:
        """Background plus every AMOS organ."""
        return len(self.organ_names) + 1

    def studies(self) -> Sequence[StudySample]:
        return self._studies

    def splits(self) -> tuple[str, ...]:
        """The splits this converted tree has."""
        return available_splits(self.root)

    def _build(self) -> list[StudySample]:
        pairs = amos_pairs(self.root, self.split)
        if not pairs:
            available = ", ".join(self.splits()) or "(none)"
            raise FileNotFoundError(
                f"AMOS split {self.split!r} has no image/mask pairs under "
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
            "AMOS %s: %d studies (root=%s limit=%d)",
            self.split,
            len(samples),
            self.root,
            self._limit,
        )
        return samples


def iter_amos(root: str | Path | None = None) -> Iterator[tuple[str, StudySample]]:
    """Every split's samples, for a discovery/inspection pass."""
    root_path = Path(root or AMOS_ROOT)
    for split in available_splits(root_path):
        for sample in AmosDataset(split=split, root=root_path).studies():
            yield split, sample
