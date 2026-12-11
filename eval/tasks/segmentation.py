"""Decoder fine-tune on a segmentation cohort."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from eval.contracts.dataset import EvalDataset
from eval.contracts.model import CAP_TOKENS, EncoderVLM
from eval.contracts.task import RunConfig, Task, TaskResult
from eval.metrics.fields import (
    SEGMENTATION_METRICS,
    SEGMENTATION_STUDY_FIELDS,
)
from eval.metrics.segmentation import (
    binary_counts,
    metrics_from_counts,
    micro_metrics,
    volume_weighted_dice,
)
TRAIN_HOLDOUT_FRACTION = 0.2

METRIC_KEYS = SEGMENTATION_METRICS

STUDY_METRIC_KEYS = SEGMENTATION_STUDY_FIELDS

DICE_DISTRIBUTION_KEYS = ("dice_min", "dice_p05")

@dataclass
class SegScores:
    """Per-organ metric dictionaries plus one row of study-level aggregates."""

    organs: dict[int, list[dict[str, float]]]
    studies: list[dict[str, float]]
    counts: list[dict[str, Any]] = field(default_factory=list)
    study_ids: list[str] = field(default_factory=list)

    @classmethod
    def empty(cls, num_classes: int) -> SegScores:
        return cls({index: [] for index in range(1, num_classes)}, [])

@dataclass(frozen=True)
class SplitPlan:
    """The cohorts a probe trains and reports on."""

    train: EvalDataset
    validation: EvalDataset | None
    evaluation: EvalDataset
    evaluation_name: str

class SegmentationTask(Task):
    name = "segmentation"

    def run(self, model, dataset, cfg):
        if not model.has(CAP_TOKENS):
            return TaskResult(
                task=self.name,
                model=model.name,
                skipped=True,
                reason="model lacks dense token features",
            )
        organ_names = getattr(dataset, "organ_names", None) or getattr(
            model, "organ_names", None
        )
        if not organ_names:
            return TaskResult(
                task=self.name,
                model=model.name,
                skipped=True,
                reason="no organ names",
            )
        label_space = getattr(dataset, "label_space", None)
        if not label_space:
            return TaskResult(
                task=self.name,
                model=model.name,
                skipped=True,
                reason="dataset has no label space",
            )
        from eval.tasks.decoder_fit import run_decoder

        return run_decoder(
            model,
            dataset,
            cfg,
            organ_names=tuple(organ_names),
            num_classes=len(organ_names) + 1,
            label_space=label_space,
        )

def _splits(dataset: EvalDataset, cfg: RunConfig) -> SplitPlan:
    """The cohorts to fit and report on."""
    from eval.harness.registry import DATASETS

    def build(split: str) -> EvalDataset | None:
        if split == dataset.split:
            return dataset
        factory = DATASETS.get(dataset.name)
        if factory is None:
            raise KeyError(
                f"dataset {dataset.name!r} is not registered, so its {split!r} "
                "split cannot be built"
            )
        try:
            return factory(split=split, limit=cfg.limit, seed=cfg.seed)
        except FileNotFoundError:
            return None

    train = build("train")
    validation = build("val")
    test = build("test")
    if train is None or not train.studies():
        raise FileNotFoundError(
            f"{dataset.name} has no non-empty train split"
        )
    if test is not None and test.studies():
        return SplitPlan(
            train=train,
            validation=validation if validation and validation.studies() else None,
            evaluation=test,
            evaluation_name=str(test.split),
        )
    if validation is not None and validation.studies():
        return SplitPlan(
            train=train,
            validation=None,
            evaluation=validation,
            evaluation_name=str(validation.split),
        )
    raise FileNotFoundError(
        f"{dataset.name} has neither a non-empty test nor val split"
    )

def _accumulate(
    scores: SegScores,
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    *,
    study_id: str | None = None,
) -> None:
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    tp_total = fp_total = fn_total = tn_total = 0
    fp_absent = 0
    n_absent = 0
    dice_by_organ: dict[int, float] = {}
    volume_by_organ: dict[int, float] = {}
    for organ_id in range(1, num_classes):
        pred_mask = pred_np == organ_id
        target_mask = target_np == organ_id
        tp, fp, fn, tn = binary_counts(pred_mask, target_mask)
        tp_total += tp
        fp_total += fp
        fn_total += fn
        tn_total += tn
        present = bool(np.any(target_mask))
        detected = bool(np.any(pred_mask))
        values = metrics_from_counts(
            tp,
            fp,
            fn,
            volume=tp + fn,
            tn=tn,
            pred_volume=tp + fp,
            detected=detected if present else (not detected),
        )
        scores.counts.append(
            {
                "study_id": study_id,
                "organ_id": organ_id,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "present": present,
                "detected": bool(values["detection_rate"]),
            }
        )
        if not present:
            fp_absent += fp
            n_absent += 1
            continue
        scores.organs[organ_id].append(values)
        dice_by_organ[organ_id] = values["dice"]
        volume_by_organ[organ_id] = values["volume"]
    study = micro_metrics(tp_total, fp_total, fn_total, tn=tn_total)
    study["dice_volume_weighted"] = volume_weighted_dice(
        dice_by_organ, volume_by_organ
    )
    study["fp_volume_absent"] = float(fp_absent)
    study["n_absent_organs"] = float(n_absent)
    scores.studies.append(study)
    if study_id is not None:
        scores.study_ids.append(str(study_id))

def _mean_scores(scores: SegScores) -> float:
    means = [
        float(np.mean([item["dice"] for item in values]))
        for values in scores.organs.values()
        if values
    ]
    return float(np.mean(means)) if means else float("nan")

def _organ_names(num_classes: int) -> tuple[str, ...]:
    return tuple(f"organ_{i}" for i in range(1, num_classes))

def _rows(
    model: EncoderVLM,
    cfg: RunConfig,
    organ_names: Sequence[str],
    scores: SegScores,
    n_studies: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for organ_id, name in enumerate(organ_names, start=1):
        values = scores.organs.get(organ_id, [])
        row: dict[str, Any] = {
            "task": "segmentation",
            "model": model.name,
            "checkpoint": str(model.checkpoint) if model.checkpoint else None,
            "seed": cfg.seed,
            "organ": name,
            "organ_id": organ_id,
            "n": len(values),
            "n_studies": n_studies,
        }
        for key in METRIC_KEYS:
            series = [item[key] for item in values if key in item]
            row[key] = float(np.mean(series)) if series else float("nan")
            row[f"{key}_std"] = float(np.std(series)) if series else float("nan")
        rows.append(row)
    mean_row: dict[str, Any] = {
        "task": "segmentation",
        "model": model.name,
        "checkpoint": str(model.checkpoint) if model.checkpoint else None,
        "seed": cfg.seed,
        "organ": "__mean__",
        "organ_id": -1,
        "n": n_studies,
        "n_studies": n_studies,
    }
    for key in METRIC_KEYS:
        values = [row[key] for row in rows if np.isfinite(row[key])]
        mean_row[key] = float(np.mean(values)) if values else float("nan")
        mean_row[f"{key}_std"] = (
            float(np.std(values)) if values else float("nan")
        )
    for key in STUDY_METRIC_KEYS:
        values = [
            study[key]
            for study in scores.studies
            if key in study and np.isfinite(study[key])
        ]
        mean_row[key] = float(np.mean(values)) if values else float("nan")
        mean_row[f"{key}_std"] = (
            float(np.std(values)) if values else float("nan")
        )
    organ_dice = [
        row["dice"] for row in rows if np.isfinite(row.get("dice", float("nan")))
    ]
    mean_row["dice_min"] = float(np.min(organ_dice)) if organ_dice else float("nan")
    mean_row["dice_p05"] = (
        float(np.percentile(organ_dice, 5)) if organ_dice else float("nan")
    )
    rows.append(mean_row)
    return rows

def _metric_summary(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Macro/std summaries for every metric in the ``__mean__`` row."""
    mean_row = next(row for row in rows if row.get("organ") == "__mean__")
    summary: dict[str, float] = {}
    for key in (*METRIC_KEYS, *STUDY_METRIC_KEYS, *DICE_DISTRIBUTION_KEYS):
        summary[f"mean_{key}"] = float(mean_row.get(key, float("nan")))
        summary[f"std_{key}"] = float(
            mean_row.get(f"{key}_std", float("nan"))
        )
    return summary
