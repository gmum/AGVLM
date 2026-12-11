"""Per-run collection of out-of-fold probe scores."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from eval.harness.artifacts import write_classification_artifact

__all__ = ["ProbeCollector"]


@dataclass
class ProbeCollector:
    study_ids: list[str] = field(default_factory=list)
    unit_table: list[dict[str, str]] = field(default_factory=list)
    _study_index: dict[str, int] = field(default_factory=dict)
    _unit_index: dict[tuple[str, str, str], int] = field(default_factory=dict)
    unit_index: list[int] = field(default_factory=list)
    study_index: list[int] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    score: list[float] = field(default_factory=list)
    fold: list[int] = field(default_factory=list)

    def _study(self, study_id: str) -> int:
        index = self._study_index.get(study_id)
        if index is None:
            index = len(self.study_ids)
            self._study_index[study_id] = index
            self.study_ids.append(str(study_id))
        return index

    def _unit(self, evaluation: str, channel: str, unit: str) -> int:
        key = (evaluation, channel, unit)
        index = self._unit_index.get(key)
        if index is None:
            index = len(self.unit_table)
            self._unit_index[key] = index
            self.unit_table.append(
                {"evaluation": evaluation, "channel": channel, "unit": unit}
            )
        return index

    def add(
        self,
        *,
        evaluation: str,
        channel: str,
        unit: str,
        study_ids: np.ndarray | list[str],
        y: np.ndarray,
        score: np.ndarray,
        fold: np.ndarray | None = None,
    ) -> None:
        unit_id = self._unit(evaluation, channel, unit)
        y = np.asarray(y, dtype=float)
        score = np.asarray(score, dtype=float)
        fold = (
            np.full(len(y), -1, dtype=np.int64)
            if fold is None
            else np.asarray(fold, dtype=np.int64)
        )
        for study_id, label, value, fold_id in zip(
            study_ids, y, score, fold, strict=True
        ):
            self.unit_index.append(unit_id)
            self.study_index.append(self._study(study_id))
            self.y.append(float(label))
            self.score.append(float(value))
            self.fold.append(int(fold_id))

    def arrays(self) -> dict[str, Any]:
        return {
            "study_ids": np.asarray(self.study_ids),
            "units_json": np.asarray(json.dumps(self.unit_table, sort_keys=True)),
            "unit_index": np.asarray(self.unit_index, dtype=np.int64),
            "study_index": np.asarray(self.study_index, dtype=np.int64),
            "y": np.asarray(self.y, dtype=float),
            "score": np.asarray(self.score, dtype=float),
            "fold": np.asarray(self.fold, dtype=np.int16),
        }

    def write(
        self,
        identity: Mapping[str, object],
        *,
        root=None,
    ):
        if not self.unit_index:
            return None
        return write_classification_artifact(
            "supervised", identity, self.arrays(), root=root
        )
