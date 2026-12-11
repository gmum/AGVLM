"""Supervised probes on frozen VLM embeddings."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from eval.harness.cache import encode_cached
from eval.contracts.dataset import EvalDataset, StudySample
from eval.contracts.model import CAP_ORGAN, CAP_SCAN, EncoderVLM, OrganFeatures, ScanFeatures
from eval.contracts.task import RunConfig, Task, TaskResult
from eval.harness.encode import features_from_numpy
from eval.harness.probe_dump import ProbeCollector
from eval.labels.abnormality import SCORED_ORGANS, scored_units
from eval.labels.disease import DISEASE_ORGAN_MAP, LABEL_ABSENT, LABEL_PRESENT
from eval.metrics.classification import compute_auc, unit_metrics
from eval.metrics.paper import panel_summary
from eval.probe import build_probe

logger = logging.getLogger(__name__)


class SupervisedTask(Task):
    name = "supervised"

    def run(
        self,
        model: EncoderVLM,
        dataset: EvalDataset,
        cfg: RunConfig,
    ) -> TaskResult:
        if not (model.has(CAP_ORGAN) or model.has(CAP_SCAN)):
            return TaskResult(
                task=self.name,
                model=model.name,
                skipped=True,
                reason="model lacks organ or scan embeddings",
            )

        studies = list(dataset.studies())
        encoded = encode_cached(model, studies, cfg, split=cfg.split)
        features = features_from_numpy(encoded, torch.device("cpu"))

        collector = ProbeCollector()
        rows: list[dict[str, Any]] = []
        rows.extend(_eval_abnormality(model, studies, features, cfg, collector))
        rows.extend(
            _eval_disease_scan(model, studies, features, cfg, collector)
        )
        if isinstance(features, OrganFeatures):
            rows.extend(
                _eval_disease_organ(model, studies, features, cfg, collector)
            )
        collector.write(
            {
                "model": model.name,
                "task": self.name,
                "dataset": dataset.name,
                "split": cfg.split,
                "ckpt": cfg.ckpt,
                "seed": cfg.seed,
                "amp": cfg.amp,
                "smoke": cfg.smoke,
                "limit": cfg.limit,
                "n_studies": len(studies),
            }
        )

        summary = {
            **panel_summary(rows),
            "encode_seconds": encoded.get("seconds"),
            "folds": cfg.folds,
        }
        return TaskResult(
            task=self.name,
            model=model.name,
            rows=rows,
            summary=summary,
        )


def _eval_abnormality(
    model: EncoderVLM,
    studies: list[StudySample],
    features: OrganFeatures | ScanFeatures,
    cfg: RunConfig,
    collector: ProbeCollector,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    study_ids = np.asarray([s.study_id for s in studies])
    labeled = {o for s in studies for o in s.abnormality}
    if isinstance(features, OrganFeatures):
        organs = scored_units(labeled, features.organ_names)
        for organ in organs:
            oid = features.organ_names.index(organ)
            x_all = features.embeds[:, oid].numpy()
            present = features.present[:, oid].numpy().astype(bool)
            y_all = np.array(
                [
                    float(s.abnormality[organ]) if organ in s.abnormality else np.nan
                    for s in studies
                ],
                dtype=np.float64,
            )
            keep = present & np.isfinite(y_all)
            rows.append(
                _probe_unit(
                    model,
                    cfg,
                    evaluation="abnormality",
                    unit=organ,
                    channel="organ",
                    x=x_all[keep],
                    y=y_all[keep].astype(int),
                    study_ids=study_ids[keep],
                    collector=collector,
                )
            )
        return rows

    organs = scored_units(labeled, SCORED_ORGANS)
    x_all = features.embeds.numpy()
    for organ in organs:
        y_all = np.array(
            [
                float(s.abnormality[organ]) if organ in s.abnormality else np.nan
                for s in studies
            ],
            dtype=np.float64,
        )
        keep = np.isfinite(y_all)
        rows.append(
            _probe_unit(
                model,
                cfg,
                evaluation="abnormality",
                unit=organ,
                channel="scan",
                x=x_all[keep],
                y=y_all[keep].astype(int),
                study_ids=study_ids[keep],
                collector=collector,
            )
        )
    return rows


def _eval_disease_scan(
    model: EncoderVLM,
    studies: list[StudySample],
    features: OrganFeatures | ScanFeatures,
    cfg: RunConfig,
    collector: ProbeCollector,
) -> list[dict[str, Any]]:
    if isinstance(features, OrganFeatures):
        x_all = model.pool_scan(features).numpy()
    else:
        x_all = features.embeds.numpy()
    study_ids = np.asarray([s.study_id for s in studies])
    diseases = sorted(
        {
            d
            for s in studies
            for d, v in s.disease.items()
            if v in (LABEL_ABSENT, LABEL_PRESENT)
        }
    )
    organ_names = (
        set(features.organ_names) if isinstance(features, OrganFeatures) else set()
    )
    rows = []
    for disease in diseases:
        targets = DISEASE_ORGAN_MAP.get(disease, ())
        if targets and all(organ in organ_names for organ in targets):
            continue
        y_all = np.array(
            [
                float(s.disease[disease])
                if s.disease.get(disease) in (LABEL_ABSENT, LABEL_PRESENT)
                else np.nan
                for s in studies
            ],
            dtype=np.float64,
        )
        keep = np.isfinite(y_all)
        rows.append(
            _probe_unit(
                model,
                cfg,
                evaluation="disease",
                unit=disease,
                channel="scan",
                x=x_all[keep],
                y=y_all[keep].astype(int),
                study_ids=study_ids[keep],
                collector=collector,
            )
        )
    return rows


def _eval_disease_organ(
    model: EncoderVLM,
    studies: list[StudySample],
    features: OrganFeatures,
    cfg: RunConfig,
    collector: ProbeCollector,
) -> list[dict[str, Any]]:
    rows = []
    study_ids = np.asarray([s.study_id for s in studies])
    for disease, targets in DISEASE_ORGAN_MAP.items():
        try:
            pooled, valid = model.pool_organs(features, targets)
        except KeyError:
            continue
        x_all = pooled.numpy()
        valid_np = valid.numpy().astype(bool)
        y_all = np.array(
            [
                float(s.disease[disease])
                if s.disease.get(disease) in (LABEL_ABSENT, LABEL_PRESENT)
                else np.nan
                for s in studies
            ],
            dtype=np.float64,
        )
        keep = valid_np & np.isfinite(y_all)
        rows.append(
            _probe_unit(
                model,
                cfg,
                evaluation="disease",
                unit=disease,
                channel="organ",
                x=x_all[keep],
                y=y_all[keep].astype(int),
                study_ids=study_ids[keep],
                collector=collector,
            )
        )
    return rows


def _probe_unit(
    model: EncoderVLM,
    cfg: RunConfig,
    *,
    evaluation: str,
    unit: str,
    channel: str,
    x: np.ndarray,
    y: np.ndarray,
    study_ids: np.ndarray,
    collector: ProbeCollector,
) -> dict[str, Any]:
    base = {
        "task": "supervised",
        "model": model.name,
        "checkpoint": str(model.checkpoint) if model.checkpoint else None,
        "ckpt": cfg.ckpt,
        "seed": cfg.seed,
        "folds": cfg.folds,
        "evaluation": evaluation,
        "unit": unit,
        "channel": channel,
    }
    if x.ndim == 1:
        x = x[:, None]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos < max(cfg.min_positives, 1) or n_neg < 1 or len(y) < cfg.folds:
        metrics = unit_metrics(
            y.astype(float),
            np.full(len(y), np.nan),
            n_boot=cfg.bootstrap,
            seed=cfg.seed,
            min_positives=cfg.min_positives,
        )
        collector.add(
            evaluation=evaluation,
            channel=channel,
            unit=unit,
            study_ids=study_ids,
            y=y,
            score=np.full(len(y), np.nan),
        )
        return {
            **base,
            **metrics,
            "auc_fold_mean": float("nan"),
            "auc_fold_std": float("nan"),
        }

    oof, fold_aucs, fold_ids = _oof_scores(x, y, folds=cfg.folds, seed=cfg.seed)
    metrics = unit_metrics(
        y.astype(float),
        oof,
        n_boot=cfg.bootstrap,
        seed=cfg.seed,
        min_positives=cfg.min_positives,
    )
    collector.add(
        evaluation=evaluation,
        channel=channel,
        unit=unit,
        study_ids=study_ids,
        y=y,
        score=oof,
        fold=fold_ids,
    )
    return {
        **base,
        **metrics,
        "auc_fold_mean": float(np.mean(fold_aucs)) if fold_aucs else float("nan"),
        "auc_fold_std": float(np.std(fold_aucs)) if fold_aucs else float("nan"),
    }


def _oof_scores(
    x: np.ndarray,
    y: np.ndarray,
    *,
    folds: int,
    seed: int,
) -> tuple[np.ndarray, list[float], np.ndarray]:
    """Out-of-fold positive scores, per-fold AUCs and fold ids."""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan, dtype=np.float64)
    fold_ids = np.full(len(y), -1, dtype=np.int64)
    fold_aucs: list[float] = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(x, y)):
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[test_idx])) < 2:
            continue
        clf = build_probe(seed)
        clf.fit(x[train_idx], y[train_idx])
        scores = _positive_scores(clf, x[test_idx])
        oof[test_idx] = scores
        fold_ids[test_idx] = fold
        fold_aucs.append(compute_auc(y[test_idx], scores))
    return oof, fold_aucs, fold_ids


def _oof_probe(
    x: np.ndarray,
    y: np.ndarray,
    *,
    folds: int,
    seed: int,
) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold positive scores and per-fold AUCs."""
    oof, fold_aucs, _ = _oof_scores(x, y, folds=folds, seed=seed)
    return oof, fold_aucs


def _oof_logreg(
    x: np.ndarray, y: np.ndarray, *, folds: int, seed: int
) -> tuple[np.ndarray, list[float]]:
    """Default balanced logistic-regression probe."""
    return _oof_probe(x, y, folds=folds, seed=seed)

def _positive_scores(clf: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(x)[:, 1]
    return expit(clf.decision_function(x))
