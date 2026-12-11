"""Merlin val/train/test cohort for the evaluation harness."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from eval.contracts.dataset import EvalDataset, StudySample
from eval.harness.io import limit_indices
from eval.labels.abnormality import (
    load_abnormality_labels,
    resolve_ct_path,
    resolve_mask_path,
)
from eval.labels.disease import DiseaseTable, load_disease_table

logger = logging.getLogger(__name__)


class MerlinDataset(EvalDataset):
    """Merlin studies with abnormality + disease labels and CT/mask paths."""

    name = "merlin"

    def __init__(
        self,
        split: str = "val",
        *,
        require_mask: bool = True,
        limit: int = 0,
        seed: int = 0,
        disease_table: DiseaseTable | None = None,
    ) -> None:
        self.split = split
        self.require_mask = require_mask
        self._limit = limit
        self._seed = seed
        self._disease = disease_table or load_disease_table()
        self._studies = self._build()

    def studies(self) -> Sequence[StudySample]:
        return self._studies

    def _build(self) -> list[StudySample]:
        abnormality = load_abnormality_labels(self.split)
        samples: list[StudySample] = []
        dropped_ct = 0
        dropped_mask = 0
        for study_id in sorted(abnormality):
            ct_path = resolve_ct_path(study_id, self.split)
            if ct_path is None:
                dropped_ct += 1
                continue
            mask_path = resolve_mask_path(study_id, self.split)
            if self.require_mask and mask_path is None:
                dropped_mask += 1
                continue
            samples.append(
                StudySample(
                    study_id=study_id,
                    ct_path=ct_path,
                    mask_path=mask_path,
                    abnormality=dict(abnormality[study_id]),
                    disease=self._disease.row(study_id),
                )
            )

        if self._limit > 0:
            idx = limit_indices(len(samples), self._limit, seed=self._seed)
            samples = [samples[i] for i in idx]

        logger.info(
            "Merlin %s: %d studies (dropped_ct=%d dropped_mask=%d limit=%d)",
            self.split,
            len(samples),
            dropped_ct,
            dropped_mask,
            self._limit,
        )
        return samples
