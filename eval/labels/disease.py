"""Disease labels and organ localisation map for Merlin findings."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path

from shared.data.disease import (
    DISEASE_ORGAN_MAP,
    LABEL_ABSENT,
    LABEL_NOT_MENTIONED,
    LABEL_PRESENT,
)
from shared.paths import DISEASE_CSV, MERLIN_DATA_ROOT

logger = logging.getLogger(__name__)

STUDY_ID_COL = "study id"

__all__ = [
    "DISEASE_CSV",
    "DISEASE_ORGAN_MAP",
    "LABEL_ABSENT",
    "LABEL_NOT_MENTIONED",
    "LABEL_PRESENT",
    "MERLIN_DATA_ROOT",
    "STUDY_ID_COL",
    "DiseaseTable",
    "load_disease_table",
]


@dataclass(frozen=True)
class DiseaseTable:
    diseases: tuple[str, ...]
    labels: dict[str, dict[str, int]]

    def __len__(self) -> int:
        return len(self.labels)

    def has(self, study_id: str) -> bool:
        return study_id in self.labels

    def value(self, study_id: str, disease: str) -> int:
        return self.labels.get(study_id, {}).get(disease, LABEL_NOT_MENTIONED)

    def row(self, study_id: str) -> dict[str, int]:
        return dict(self.labels.get(study_id, {}))


def load_disease_table(path: str | Path | None = None) -> DiseaseTable:
    csv_path = Path(path or DISEASE_CSV)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Disease labels CSV not found at {csv_path}")

    with open(csv_path, newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if not header or header[0].strip() != STUDY_ID_COL:
            raise ValueError(
                f"Expected '{STUDY_ID_COL}' as first column of {csv_path}; "
                f"got {header[:3]}"
            )
        diseases = tuple(h.strip() for h in header[1:])
        labels: dict[str, dict[str, int]] = {}
        malformed = 0
        for row in reader:
            if not row or not row[0].strip():
                continue
            study_id = row[0].strip()
            values: dict[str, int] = {}
            for name, raw in zip(diseases, row[1:]):
                try:
                    value = int(float(raw.strip()))
                except (ValueError, AttributeError):
                    malformed += 1
                    continue
                if value in (LABEL_ABSENT, LABEL_PRESENT, LABEL_NOT_MENTIONED):
                    values[name] = value
            labels[study_id] = values

    logger.info(
        "Loaded disease labels for %d studies (%d diseases) from %s%s",
        len(labels),
        len(diseases),
        csv_path.name,
        f" ({malformed} malformed cells skipped)" if malformed else "",
    )
    return DiseaseTable(diseases=diseases, labels=labels)
