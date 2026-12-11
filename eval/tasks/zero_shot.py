"""Zero-shot: abnormality + disease from frozen image/text embeddings."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from eval.contracts.dataset import EvalDataset, StudySample
from eval.contracts.model import (
    CAP_ORGAN,
    CAP_SCAN,
    CAP_TEXT,
    EncoderVLM,
    OrganFeatures,
    ScanFeatures,
)
from eval.contracts.task import RunConfig, Task, TaskResult
from eval.harness.amp import amp_context
from eval.harness.cache import encode_cached
from eval.harness.encode import features_from_numpy
from eval.harness.scores import write_dump
from eval.labels.abnormality import SCORED_ORGANS, scored_units
from eval.labels.disease import DISEASE_ORGAN_MAP, LABEL_ABSENT, LABEL_PRESENT
from eval.metrics.classification import unit_metrics
from eval.metrics.paper import panel_summary
from eval.prompts import abnormality as abnormality_prompts
from eval.prompts import disease as disease_prompts
from eval.scoring import abnormality_scores, disease_scores

logger = logging.getLogger(__name__)


@dataclass
class AbnormalityCosines:
    """Per-prompt abnormality cosines, one block per channel the arm provides."""

    units: list[str]
    labels: np.ndarray
    cos_neg: dict[str, np.ndarray]
    cos_pos: dict[str, np.ndarray]
    pos_mask: dict[str, np.ndarray]
    present: np.ndarray | None
    prompts: dict[str, tuple[str, list[str]]]

    @property
    def channels(self) -> tuple[str, ...]:
        return tuple(self.cos_neg)


@dataclass
class DiseaseCosines:
    """Per-prompt disease cosines, presence and absence, per channel."""

    diseases: list[str]
    labels: np.ndarray
    cos_presence: dict[str, np.ndarray]
    presence_mask: dict[str, np.ndarray]
    cos_absence: dict[str, np.ndarray]
    absence_mask: dict[str, np.ndarray]
    valid: dict[str, np.ndarray]
    prompts: dict[str, tuple[list[str], list[str]]]

    @property
    def channels(self) -> tuple[str, ...]:
        return tuple(self.cos_presence)


class ZeroShotTask(Task):
    name = "zero_shot"

    def run(
        self,
        model: EncoderVLM,
        dataset: EvalDataset,
        cfg: RunConfig,
    ) -> TaskResult:
        if not model.has(CAP_TEXT):
            return TaskResult(
                task=self.name,
                model=model.name,
                skipped=True,
                reason="model lacks text encoding",
            )
        if not (model.has(CAP_ORGAN) or model.has(CAP_SCAN)):
            return TaskResult(
                task=self.name,
                model=model.name,
                skipped=True,
                reason="model lacks organ or scan embeddings",
            )

        studies = list(dataset.studies())
        encoded = encode_cached(model, studies, cfg, split=cfg.split)
        features = features_from_numpy(encoded, torch.device(cfg.device))
        if not isinstance(features, (OrganFeatures, ScanFeatures)):
            raise TypeError(
                f"zero-shot needs organ or scan features, got {type(features).__name__}"
            )

        with amp_context(cfg.device, cfg.amp):
            abnormality = self._collect_abnormality(model, features, studies)
            disease = self._collect_disease(model, features, studies)

        rows: list[dict[str, Any]] = []
        rows.extend(self._abnormality_rows(model, cfg, abnormality))
        rows.extend(self._disease_rows(model, cfg, disease))

        summary = {
            **panel_summary(rows),
            "encode_seconds": encoded.get("seconds"),
        }

        self._persist(model, dataset, cfg, studies, abnormality, disease)
        return TaskResult(
            task=self.name,
            model=model.name,
            rows=rows,
            summary=summary,
        )

    @torch.inference_mode()
    def _collect_abnormality(
        self,
        model: EncoderVLM,
        features: OrganFeatures | ScanFeatures,
        studies: Sequence[StudySample],
    ) -> AbnormalityCosines:
        organs = _abnormality_units(studies, features)
        labels = _label_matrix(
            studies,
            organs,
            lambda s, u: s.abnormality.get(u),
        )
        n = features.embeds.shape[0]
        channels = _feature_channels(features)
        scan_vec = model.pool_scan(features)
        width = max(
            (len(abnormality_prompts.prompts_for(organ)[1]) for organ in organs),
            default=0,
        )
        cos_neg = {ch: np.full((n, len(organs)), np.nan) for ch in channels}
        cos_pos = {ch: np.zeros((n, len(organs), width)) for ch in channels}
        pos_mask = {
            ch: np.zeros((n, len(organs), width), dtype=bool) for ch in channels
        }
        prompts: dict[str, tuple[str, list[str]]] = {}

        organ_index = (
            {name: i for i, name in enumerate(features.organ_names)}
            if isinstance(features, OrganFeatures)
            else {}
        )
        for col, organ in enumerate(organs):
            negative, positives = abnormality_prompts.prompts_for(organ)
            prompts[organ] = (negative, list(positives))
            neg_t = model.encode_text([model.render_prompt(organ, negative)])
            pos_t = model.encode_text(
                [model.render_prompt(organ, p) for p in positives]
            )
            for channel in channels:
                if channel == "organ":
                    embeds = features.embeds[:, organ_index[organ]]
                else:
                    embeds = scan_vec
                cos_neg[channel][:, col] = (
                    (embeds * neg_t).sum(-1).double().cpu().numpy()
                )
                cos_pos[channel][:, col, : len(positives)] = (
                    (embeds @ pos_t.t()).double().cpu().numpy()
                )
                pos_mask[channel][:, col, : len(positives)] = True

        present = None
        if isinstance(features, OrganFeatures):
            columns = [organ_index[organ] for organ in organs]
            present = features.present[:, columns].cpu().numpy()
        return AbnormalityCosines(
            units=organs,
            labels=labels,
            cos_neg=cos_neg,
            cos_pos=cos_pos,
            pos_mask=pos_mask,
            present=present,
            prompts=prompts,
        )

    @torch.inference_mode()
    def _collect_disease(
        self,
        model: EncoderVLM,
        features: OrganFeatures | ScanFeatures,
        studies: Sequence[StudySample],
    ) -> DiseaseCosines:
        diseases = _disease_units(studies)
        labels = _label_matrix(
            studies,
            diseases,
            lambda s, u: _disease_label(s, u),
        )
        n = features.embeds.shape[0]
        channels = _feature_channels(features)
        scan_vec = model.pool_scan(features)
        prompts = {
            disease: _split_prompts(disease_prompts.prompts_for(disease))
            for disease in diseases
        }
        max_presence = max((len(p) for p, _ in prompts.values()), default=0)
        max_absence = max((len(a) for _, a in prompts.values()), default=0)
        cos_presence = {
            ch: np.zeros((n, len(diseases), max_presence)) for ch in channels
        }
        presence_mask = {
            ch: np.zeros((n, len(diseases), max_presence), dtype=bool)
            for ch in channels
        }
        cos_absence = {
            ch: np.zeros((n, len(diseases), max_absence)) for ch in channels
        }
        absence_mask = {
            ch: np.zeros((n, len(diseases), max_absence), dtype=bool)
            for ch in channels
        }
        valid: dict[str, np.ndarray] = {"organ": np.zeros((n, len(diseases)), bool)}

        for col, disease in enumerate(diseases):
            presence, absence = prompts[disease]
            pres_t = model.encode_text(
                [model.render_disease_prompt(p) for p in presence]
            )
            abs_t = model.encode_text(
                [model.render_disease_prompt(p) for p in absence]
            )
            for channel in channels:
                if channel == "scan":
                    embeds = scan_vec
                else:
                    assert isinstance(features, OrganFeatures)
                    targets = DISEASE_ORGAN_MAP.get(disease)
                    if not targets:
                        continue
                    try:
                        embeds, valid_mask = model.pool_organs(features, targets)
                    except KeyError:
                        continue
                    valid["organ"][:, col] = valid_mask.cpu().numpy()
                cos_presence[channel][:, col, : len(presence)] = (
                    (embeds @ pres_t.t()).double().cpu().numpy()
                )
                presence_mask[channel][:, col, : len(presence)] = True
                cos_absence[channel][:, col, : len(absence)] = (
                    (embeds @ abs_t.t()).double().cpu().numpy()
                )
                absence_mask[channel][:, col, : len(absence)] = True

        if "organ" not in channels:
            valid.pop("organ")
        return DiseaseCosines(
            diseases=diseases,
            labels=labels,
            cos_presence=cos_presence,
            presence_mask=presence_mask,
            cos_absence=cos_absence,
            absence_mask=absence_mask,
            valid=valid,
            prompts=prompts,
        )

    def _abnormality_rows(
        self,
        model: EncoderVLM,
        cfg: RunConfig,
        cosines: AbnormalityCosines,
    ) -> list[dict[str, Any]]:
        if not cosines.units:
            return []
        channel = "organ" if "organ" in cosines.channels else "scan"
        scores = abnormality_scores(
            cosines.cos_neg[channel],
            cosines.cos_pos[channel],
            cosines.pos_mask[channel],
            model.logit_scale,
        )
        rows: list[dict[str, Any]] = []
        for col, organ in enumerate(cosines.units):
            y = cosines.labels[:, col]
            s = scores[:, col]
            if channel == "organ" and cosines.present is not None:
                keep = cosines.present[:, col]
                y = np.where(keep, y, np.nan)
                s = np.where(keep, s, np.nan)
            metrics = unit_metrics(
                y,
                s,
                n_boot=cfg.bootstrap,
                seed=cfg.seed + col,
                min_positives=cfg.min_positives,
            )
            rows.append(
                _row(
                    model,
                    cfg,
                    evaluation="abnormality",
                    unit=organ,
                    channel=channel,
                    metrics=metrics,
                )
            )
        return rows

    def _disease_rows(
        self,
        model: EncoderVLM,
        cfg: RunConfig,
        cosines: DiseaseCosines,
    ) -> list[dict[str, Any]]:
        if not cosines.diseases:
            return []
        scores = {
            channel: disease_scores(
                cosines.cos_presence[channel],
                cosines.presence_mask[channel],
                cosines.cos_absence[channel],
                cosines.absence_mask[channel],
                model.logit_scale,
            )
            for channel in cosines.channels
        }
        rows: list[dict[str, Any]] = []
        for col, disease in enumerate(cosines.diseases):
            channel = _disease_channel(disease, cosines, col)
            y = cosines.labels[:, col]
            s = scores[channel][:, col]
            if channel in cosines.valid:
                keep = cosines.valid[channel][:, col]
                s = np.where(keep, s, np.nan)
            metrics = unit_metrics(
                y,
                s,
                n_boot=cfg.bootstrap,
                seed=cfg.seed + 10_000 + col,
                min_positives=cfg.min_positives,
            )
            rows.append(
                _row(
                    model,
                    cfg,
                    evaluation="disease",
                    unit=disease,
                    channel=channel,
                    metrics=metrics,
                )
            )
        return rows

    def _persist(
        self,
        model: EncoderVLM,
        dataset: EvalDataset,
        cfg: RunConfig,
        studies: Sequence[StudySample],
        abnormality: AbnormalityCosines,
        disease: DiseaseCosines,
    ) -> None:
        arrays: dict[str, Any] = {
            "study_ids": np.asarray([s.study_id for s in studies]),
            "abn_units": np.asarray(abnormality.units),
            "abn_labels": abnormality.labels,
            "abn_channels": np.asarray(abnormality.channels),
            "dis_diseases": np.asarray(disease.diseases),
            "dis_labels": disease.labels,
            "dis_channels": np.asarray(disease.channels),
        }
        for channel in abnormality.channels:
            arrays[f"abn.{channel}.cos_neg"] = abnormality.cos_neg[channel]
            arrays[f"abn.{channel}.cos_pos"] = abnormality.cos_pos[channel]
            arrays[f"abn.{channel}.pos_mask"] = abnormality.pos_mask[channel]
        if abnormality.present is not None:
            arrays["abn.organ.present"] = abnormality.present
        for channel in disease.channels:
            arrays[f"dis.{channel}.cos_presence"] = disease.cos_presence[channel]
            arrays[f"dis.{channel}.presence_mask"] = disease.presence_mask[channel]
            arrays[f"dis.{channel}.cos_absence"] = disease.cos_absence[channel]
            arrays[f"dis.{channel}.absence_mask"] = disease.absence_mask[channel]
        if "organ" in disease.valid:
            arrays["dis.organ.valid"] = disease.valid["organ"]

        identity = {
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
            "logit_scale": float(model.logit_scale),
            "origin": "run",
            "prompts": {
                "abnormality": {
                    unit: [negative, positives]
                    for unit, (negative, positives) in abnormality.prompts.items()
                },
                "disease": {
                    unit: [presence, absence]
                    for unit, (presence, absence) in disease.prompts.items()
                },
            },
            "inputs": [],
        }
        write_dump(identity, arrays)


def _feature_channels(features: OrganFeatures | ScanFeatures) -> tuple[str, ...]:
    if isinstance(features, OrganFeatures):
        return ("organ", "scan")
    return ("scan",)


def _disease_channel(
    disease: str, cosines: DiseaseCosines, col: int
) -> str:
    """The organ channel for organ-localised disease, else the scan channel."""
    valid = cosines.valid.get("organ")
    if (
        "organ" in cosines.channels
        and disease in DISEASE_ORGAN_MAP
        and valid is not None
        and bool(valid[:, col].any())
    ):
        return "organ"
    return "scan"


def _split_prompts(
    pair: tuple[list[str], list[str]],
) -> tuple[list[str], list[str]]:
    presence, absence = pair
    return list(presence), list(absence)


def _abnormality_units(
    studies: Sequence[StudySample],
    features: OrganFeatures | ScanFeatures,
) -> list[str]:
    labeled = {organ for study in studies for organ in study.abnormality}
    vocabulary = (
        features.organ_names if isinstance(features, OrganFeatures) else SCORED_ORGANS
    )
    return scored_units(labeled, vocabulary)


def _disease_units(studies: Sequence[StudySample]) -> list[str]:
    names: set[str] = set()
    for study in studies:
        for disease, value in study.disease.items():
            if value in (LABEL_ABSENT, LABEL_PRESENT):
                names.add(disease)
    return sorted(names)


def _disease_label(study: StudySample, disease: str) -> float | None:
    value = study.disease.get(disease, -1)
    if value in (LABEL_ABSENT, LABEL_PRESENT):
        return float(value)
    return None


def _label_matrix(
    studies: Sequence[StudySample],
    units: list[str],
    getter,
) -> np.ndarray:
    y = np.full((len(studies), len(units)), np.nan, dtype=np.float64)
    for row, study in enumerate(studies):
        for col, unit in enumerate(units):
            value = getter(study, unit)
            if value is None:
                continue
            y[row, col] = float(value)
    return y


def _row(
    model: EncoderVLM,
    cfg: RunConfig,
    *,
    evaluation: str,
    unit: str,
    channel: str,
    metrics: dict[str, float],
) -> dict[str, Any]:
    return {
        "task": "zero_shot",
        "model": model.name,
        "checkpoint": str(model.checkpoint) if model.checkpoint else None,
        "ckpt": cfg.ckpt,
        "seed": cfg.seed,
        "evaluation": evaluation,
        "unit": unit,
        "channel": channel,
        **metrics,
    }
