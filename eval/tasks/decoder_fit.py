"""Segmentation: fine-tune vision + single-layer head on AMOS and GEPAR."""

from __future__ import annotations

import logging
import os
from copy import deepcopy
from dataclasses import replace
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eval.contracts.dataset import EvalDataset, StudySample
from eval.contracts.model import EncoderVLM
from eval.contracts.task import RunConfig, TaskResult
from eval.harness.artifacts import write_segmentation_artifact
from eval.harness.decoder_checkpoints import (
    decoder_run_dir,
    load_decoder_bundle,
    save_decoder_bundle,
)
from eval.harness.features import pad_to_shape, scatter_token_features_grad
from eval.models.decoder.head import SegHead
from eval.tasks.segmentation import (
    SegScores,
    _accumulate,
    _mean_scores,
    _metric_summary,
    _rows,
    _splits,
)

logger = logging.getLogger(__name__)

__all__ = ["run_decoder"]

GRID_EDGE = 16


def run_decoder(
    model: EncoderVLM,
    dataset: EvalDataset,
    cfg: RunConfig,
    *,
    organ_names: Sequence[str],
    num_classes: int,
    label_space: str,
) -> TaskResult:
    """Fine-tune the encoder and decoder, then report Dice."""
    if not hasattr(model, "encode_decoder_features"):
        return TaskResult(
            task="segmentation",
            model=model.name,
            skipped=True,
            reason=(
                f"{model.name} has no encode_decoder_features"
            ),
        )
    if not hasattr(model, "prepare_for_decoder_finetune"):
        return TaskResult(
            task="segmentation",
            model=model.name,
            skipped=True,
            reason=f"{model.name} cannot prepare_for_decoder_finetune",
        )

    try:
        plan = _splits(dataset, cfg)
    except FileNotFoundError as exc:
        return TaskResult(
            task="segmentation",
            model=model.name,
            skipped=True,
            reason=str(exc),
        )

    train_studies = list(plan.train.studies())
    if plan.validation is not None:
        fit_studies = train_studies
        select_studies = list(plan.validation.studies())
        select_split = str(plan.validation.split)
    else:
        fit_studies, select_studies = _holdout_studies(train_studies, cfg)
        select_split = "train-holdout"
    eval_studies = list(plan.evaluation.studies())
    if cfg.limit and cfg.limit > 0:
        fit_studies = fit_studies[: cfg.limit]
        select_studies = select_studies[: max(1, min(len(select_studies), cfg.limit))]
        eval_studies = eval_studies[: cfg.limit]

    if not fit_studies or not eval_studies:
        return TaskResult(
            task="segmentation",
            model=model.name,
            skipped=True,
            reason="no studies for decoder fine-tune",
        )

    model.prepare_for_decoder_finetune()
    device = torch.device(cfg.device)

    probe_batch = _study_batch(model, fit_studies[0], label_space, device)
    with torch.no_grad():
        probe_feats = model.encode_decoder_features(probe_batch)
    stem_channels = int(probe_feats.stem.shape[1])
    bottleneck_channels = int(probe_feats.tokens.tokens.shape[-1])
    del probe_feats, probe_batch
    if device.type == "cuda":
        torch.cuda.empty_cache()

    torch.manual_seed(cfg.seed)
    decoder = SegHead(
        bottleneck_channels=bottleneck_channels,
        stem_channels=stem_channels,
        num_classes=num_classes,
    ).to(device)

    vision_params = [
        p for m in model.vision_modules() for p in m.parameters() if p.requires_grad
    ]
    decoder_params = list(decoder.parameters())
    vision_lr = _vision_lr(model, cfg)
    if vision_lr is not None:
        optim = torch.optim.AdamW(
            [
                {"params": vision_params, "lr": vision_lr},
                {"params": decoder_params, "lr": cfg.seg_lr},
            ],
            weight_decay=cfg.seg_weight_decay,
        )
        logger.info(
            "decoder optim: vision_lr=%g decoder_lr=%g",
            vision_lr,
            cfg.seg_lr,
        )
    else:
        optim = torch.optim.AdamW(
            list(vision_params) + decoder_params,
            lr=cfg.seg_lr,
            weight_decay=cfg.seg_weight_decay,
        )
    scheduler = _scheduler(optim, cfg)
    accum = max(
        int(cfg.extra.get("seg_accum", os.environ.get("SEG_ACCUM", 4))),
        1,
    )
    use_amp = cfg.amp in ("bf16", "fp16") and device.type == "cuda"
    amp_dtype = torch.bfloat16 if cfg.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp == "fp16" and use_amp))

    best_vision = deepcopy(model.vision_state_dict())
    best_decoder = deepcopy(decoder.state_dict())
    best_epoch = 0
    best_val = float("nan")
    patience = max(int(cfg.seg_patience), 1)
    stale = 0
    rng = np.random.default_rng(cfg.seed)
    select_for_epoch = (
        select_studies[: cfg.seg_val_limit]
        if cfg.seg_val_limit and cfg.seg_val_limit > 0
        else select_studies
    )

    run_dir = decoder_run_dir(model.name, cfg.ckpt, dataset=dataset.name)
    logger.info(
        "decoder finetune: dataset=%s fit=%d select=%d eval=%d accum=%d amp=%s out=%s",
        dataset.name,
        len(fit_studies),
        len(select_for_epoch),
        len(eval_studies),
        accum,
        cfg.amp,
        run_dir,
    )

    eval_only = os.environ.get("DECODER_EVAL_ONLY", "0") == "1"
    if eval_only:
        bundle_path = run_dir / "best.ckpt"
        if not bundle_path.is_file():
            raise FileNotFoundError(
                f"DECODER_EVAL_ONLY=1 but no saved decoder bundle at {bundle_path}"
            )
        bundle = load_decoder_bundle(bundle_path)
        best_vision = bundle["vision"]
        best_decoder = bundle["decoder"]
        meta = bundle.get("meta", {})
        best_epoch = int(meta.get("epoch", 0))
        best_val = float(meta.get("val_dice", float("nan")))
        model.load_vision_state_dict(best_vision)
        decoder.load_state_dict(best_decoder)
        logger.info(
            "decoder eval-only: %s epoch=%d val_dice=%.4f",
            bundle_path,
            best_epoch,
            best_val,
        )
        epochs_to_run = 0
    else:
        epochs_to_run = max(int(cfg.seg_epochs), 1)

    for epoch in range(epochs_to_run):
        model.model.train()
        decoder.train()
        order = rng.permutation(len(fit_studies))
        optim.zero_grad(set_to_none=True)
        steps = 0
        running = 0.0
        for step_i, index in enumerate(order):
            study = fit_studies[int(index)]
            batch = _study_batch(model, study, label_space, device)
            seg = batch["seg"][0]
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                feats = model.encode_decoder_features(batch)
                logits = _forward_decoder(feats, decoder, GRID_EDGE, seg.shape)
                loss = _seg_loss(logits, seg, num_classes)
                loss = loss / accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += float(loss.detach()) * accum
            steps += 1
            if (step_i + 1) % accum == 0 or (step_i + 1) == len(order):
                if scaler.is_enabled():
                    scaler.step(optim)
                    scaler.update()
                else:
                    optim.step()
                optim.zero_grad(set_to_none=True)
            if cfg.seg_steps and steps >= cfg.seg_steps:
                break

        if scheduler is not None:
            scheduler.step()

        scores = _eval_decoder(
            model,
            decoder,
            select_for_epoch,
            cfg,
            num_classes,
            label_space,
        )
        mean = _mean_scores(scores)
        logger.info(
            "segmentation decoder epoch=%d val_dice=%.4f train_loss=%.4f steps=%d",
            epoch + 1,
            mean,
            running / max(steps, 1),
            steps,
        )
        if np.isfinite(mean) and (not np.isfinite(best_val) or mean > best_val):
            best_val = mean
            best_epoch = epoch + 1
            best_vision = deepcopy(model.vision_state_dict())
            best_decoder = deepcopy(decoder.state_dict())
            stale = 0
            save_decoder_bundle(
                run_dir / "best.ckpt",
                vision_state=best_vision,
                decoder_state=best_decoder,
                meta={
                    "epoch": best_epoch,
                    "val_dice": best_val,
                    "model": model.name,
                    "dataset": dataset.name,
                },
            )
        else:
            stale += 1
            if np.isfinite(best_val) and best_val > 0.0 and stale >= patience:
                logger.info("segmentation decoder early stop at epoch %d", epoch + 1)
                break

    model.load_vision_state_dict(best_vision)
    decoder.load_state_dict(best_decoder)
    save_decoder_bundle(
        run_dir / "last.ckpt",
        vision_state=best_vision,
        decoder_state=best_decoder,
        meta={
            "epoch": best_epoch,
            "val_dice": best_val,
            "model": model.name,
            "dataset": dataset.name,
        },
    )

    scores = _eval_decoder(
        model,
        decoder,
        eval_studies,
        cfg,
        num_classes,
        label_space,
    )
    rows = _rows(model, cfg, organ_names, scores, len(eval_studies))
    write_segmentation_artifact(
        model=model.name,
        dataset=dataset.name,
        split=plan.evaluation_name,
        ckpt=cfg.ckpt,
        seed=cfg.seed,
        amp=cfg.amp,
        smoke=cfg.smoke,
        limit=cfg.limit,
        organ_names=organ_names,
        scores=scores,
    )
    return TaskResult(
        task="segmentation",
        model=model.name,
        rows=rows,
        summary={
            **_metric_summary(rows),
            "n_studies": len(eval_studies),
            "n_train": len(fit_studies),
            "n_val": len(select_for_epoch),
            "eval_split": plan.evaluation_name,
            "select_split": select_split,
            "epochs": 0 if eval_only else cfg.seg_epochs,
            "best_epoch": best_epoch,
            "best_val_dice": best_val,
            "decoder_eval_only": int(eval_only),
            "decoder_dir": str(run_dir),
        },
    )


def _holdout_studies(
    studies: Sequence[StudySample], cfg: RunConfig
) -> tuple[list[StudySample], list[StudySample]]:
    from eval.tasks.segmentation import TRAIN_HOLDOUT_FRACTION

    if len(studies) < 2:
        return list(studies), list(studies)
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(studies))
    n_select = int(round(TRAIN_HOLDOUT_FRACTION * len(studies)))
    n_select = max(1, min(n_select, len(studies) - 1))
    chosen = set(int(i) for i in order[:n_select])
    fit = [s for i, s in enumerate(studies) if i not in chosen]
    select = [s for i, s in enumerate(studies) if i in chosen]
    return fit, select


def _vision_lr(model: EncoderVLM, cfg: RunConfig) -> float | None:
    """Optional lower LR for unfrozen vision (Merlin default / ``SEG_VISION_LR``)."""
    raw = cfg.extra.get("seg_vision_lr", os.environ.get("SEG_VISION_LR"))
    if raw is not None and str(raw) != "":
        return float(raw)
    attr = getattr(model, "decoder_vision_lr", None)
    if attr is None:
        return None
    return float(attr)


def _scheduler(
    optim: torch.optim.Optimizer, cfg: RunConfig
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Optional cosine schedule when ``SEG_SCHEDULER=cosine``."""
    name = (
        str(cfg.extra.get("seg_scheduler", os.environ.get("SEG_SCHEDULER", "")))
        .strip()
        .lower()
    )
    if not name or name in ("none", "constant"):
        return None
    if name == "cosine":
        epochs = max(int(cfg.seg_epochs), 1)
        logger.info("decoder scheduler: cosine T_max=%d", epochs)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)
    raise ValueError(f"unknown SEG_SCHEDULER={name!r} (use cosine|none)")


def _study_batch(
    model: EncoderVLM,
    study: StudySample,
    label_space: str,
    device: torch.device,
) -> dict[str, Any]:
    sample = study if study.label_space else replace(study, label_space=label_space)
    item = model.preprocess(sample)
    if item.seg is None:
        raise ValueError(f"{model.name} produced no seg for {sample.study_id}")
    return {
        "study_id": [item.study_id],
        "image": item.image.unsqueeze(0).to(device),
        "seg": item.seg.unsqueeze(0).to(device),
    }


def _forward_decoder(
    feats: Any,
    decoder: SegHead,
    grid_edge: int,
    volume_shape: Sequence[int],
) -> torch.Tensor:
    tokens = feats.tokens
    token = tokens.tokens[0]
    centers = tokens.centers[0]
    extents = tokens.extents[0]
    valid = None if tokens.valid is None else tokens.valid[0]
    shape = tokens.volume_shape or tuple(int(v) for v in volume_shape)
    bottleneck = scatter_token_features_grad(
        token,
        centers,
        extents,
        volume_shape=shape,
        edge=grid_edge,
        valid=valid,
    ).unsqueeze(0)
    logits = decoder(bottleneck, feats.stem)
    if tuple(logits.shape[2:]) != tuple(int(v) for v in volume_shape):
        logits = F.interpolate(
            logits,
            size=tuple(int(v) for v in volume_shape),
            mode="trilinear",
            align_corners=False,
        )
    return logits


def _seg_loss(
    logits: torch.Tensor,
    seg: torch.Tensor,
    num_classes: int,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """CE + soft Dice over foreground classes."""
    target = seg.long()
    if target.ndim == 4:
        target = target[0]
    ce = F.cross_entropy(logits, target.unsqueeze(0), weight=weight)
    probs = F.softmax(logits, dim=1)[0]
    dice_terms: list[torch.Tensor] = []
    for organ_id in range(1, num_classes):
        p = probs[organ_id]
        t = (target == organ_id).to(p.dtype)
        inter = (p * t).sum()
        denom = p.sum() + t.sum()
        dice_terms.append(1.0 - (2.0 * inter + 1.0) / (denom + 1.0))
    dice = (
        torch.stack(dice_terms).mean()
        if dice_terms
        else torch.zeros((), device=logits.device)
    )
    return ce + dice


@torch.inference_mode()
def _eval_decoder(
    model: EncoderVLM,
    decoder: nn.Module,
    studies: Sequence[StudySample],
    cfg: RunConfig,
    num_classes: int,
    label_space: str,
) -> SegScores:
    device = torch.device(cfg.device)
    model.model.eval()
    decoder.eval()
    scores = SegScores.empty(num_classes)
    use_amp = cfg.amp in ("bf16", "fp16") and device.type == "cuda"
    amp_dtype = torch.bfloat16 if cfg.amp == "bf16" else torch.float16
    for study in studies:
        batch = _study_batch(model, study, label_space, device)
        seg = batch["seg"][0]
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            feats = model.encode_decoder_features(batch)
            logits = _forward_decoder(feats, decoder, GRID_EDGE, seg.shape)
        pred = logits.argmax(dim=1)[0].cpu()
        target = seg.detach().cpu().long()
        if tuple(pred.shape) != tuple(target.shape):
            target = pad_to_shape(target, pred.shape, value=0)
        _accumulate(scores, pred, target, num_classes, study_id=study.study_id)
    return scores
