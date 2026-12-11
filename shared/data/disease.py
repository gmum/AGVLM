"""Study-level disease labels, and the organ each disease localises to."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from ..paths import DISEASE_CSV

__all__ = [
    "DISEASE_ORGAN_MAP",
    "LABEL_ABSENT",
    "LABEL_NOT_MENTIONED",
    "LABEL_PRESENT",
    "DiseaseLabels",
    "disease_vocabulary",
    "organ_diseases",
    "read_disease_labels",
]

LABEL_PRESENT = 1
LABEL_ABSENT = 0
LABEL_NOT_MENTIONED = -1

DISEASE_ORGAN_MAP: dict[str, tuple[str, ...]] = {
    "splenomegaly": ("Spleen",),
    "hepatomegaly": ("Liver",),
    "hepatic_steatosis": ("Liver",),
    "renal_cyst": ("Kidney",),
    "renal_hypodensities": ("Kidney",),
    "hydronephrosis": ("Kidney",),
    "pancreatic_atrophy": ("Pancreas",),
    "prostatomegaly": ("Prostate",),
    "gallstones": ("Gall bladder",),
    "surgically_absent_gallbladder": ("Gall bladder",),
    "biliary_ductal_dilation": ("Gall bladder",),
    "bowel_obstruction": ("Small bowel", "Colon"),
    "free_air": ("Colon", "Small bowel"),
}


@dataclass(frozen=True)
class DiseaseLabels:
    """The table: the disease vocabulary, and one cell map per study."""

    diseases: tuple[str, ...]
    rows: dict[str, dict[str, int]]

    def __len__(self) -> int:
        return len(self.rows)

    def row(self, study_id: str) -> dict[str, int]:
        return dict(self.rows.get(study_id, {}))

    def organ_diseases(self, study_id: str, organ: str) -> tuple[str, ...]:
        """The diseases this study is labelled with that localise to ``organ``."""
        return organ_diseases(self.row(study_id), organ)

    def coverage(self, study_ids: list[str]) -> dict[str, int]:
        """How many of ``study_ids`` have a row, and how many cells are ``1``."""
        with_row = [s for s in study_ids if s in self.rows]
        present = sum(
            1
            for study_id in with_row
            for value in self.rows[study_id].values()
            if value == LABEL_PRESENT
        )
        return {"studies": len(study_ids), "with_row": len(with_row), "present": present}


def organ_diseases(row: dict[str, int], organ: str) -> tuple[str, ...]:
    """The ``1`` cells of ``row`` that localise to ``organ``."""
    return tuple(
        disease
        for disease, organs in DISEASE_ORGAN_MAP.items()
        if organ in organs and row.get(disease) == LABEL_PRESENT
    )


def disease_vocabulary(organ_names: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """The diseases that localise somewhere in ``organ_names``."""
    known = set(organ_names)
    return tuple(
        disease
        for disease, organs in DISEASE_ORGAN_MAP.items()
        if known.intersection(organs)
    )


def read_disease_labels(path: str | Path | None = None) -> DiseaseLabels:
    """Read the disease CSV; ``path`` defaults to the one in ``shared.paths``."""
    csv_path = Path(path or DISEASE_CSV)
    if not csv_path.is_file():
        raise FileNotFoundError(f"disease labels CSV not found at {csv_path}")

    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if not header or not header[0].strip():
            raise ValueError(f"{csv_path} has no header row")
        diseases = tuple(name.strip() for name in header[1:])

        rows: dict[str, dict[str, int]] = {}
        for record in reader:
            if not record or not record[0].strip():
                continue
            cells: dict[str, int] = {}
            for name, raw in zip(diseases, record[1:], strict=False):
                try:
                    value = int(float(raw.strip()))
                except (AttributeError, ValueError):
                    continue
                if value in (LABEL_ABSENT, LABEL_PRESENT, LABEL_NOT_MENTIONED):
                    cells[name] = value
            rows[record[0].strip()] = cells

    return DiseaseLabels(diseases=diseases, rows=rows)
