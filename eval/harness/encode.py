"""Shared vision encode loop over a study list."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from eval.harness.amp import amp_context
from eval.contracts.dataset import StudySample
from eval.contracts.model import (
    EncoderVLM,
    OrganFeatures,
    PreprocessedBatch,
    ScanFeatures,
    VisionFeatures,
)

logger = logging.getLogger(__name__)

PROGRESS_SECONDS = 60.0


class _PreprocessDataset(Dataset):
    def __init__(self, studies: Sequence[StudySample], model: EncoderVLM):
        self.studies = list(studies)
        self.model = model

    def __len__(self) -> int:
        return len(self.studies)

    def __getitem__(self, index: int) -> PreprocessedBatch:
        return self.model.preprocess(self.studies[index])


def build_loader(
    model: EncoderVLM,
    studies: Sequence[StudySample],
    *,
    batch_size: int = 8,
    num_workers: int = 0,
    device: str | torch.device | None = None,
) -> DataLoader:
    """A loader of preprocessed batches, shared by scoring and profiling."""
    target = torch.device(device or model.device)
    return DataLoader(
        _PreprocessDataset(studies, model),
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=_collate,
        pin_memory=target.type == "cuda",
    )


def move_batch(
    batch: dict[str, Any], device: str | torch.device
) -> dict[str, Any]:
    """Move the model-owned tensors of one collated batch to ``device``."""
    target = torch.device(device)
    moved: dict[str, Any] = {
        "image": batch["image"].to(target, non_blocking=True),
        "token_order": (
            None
            if batch["token_order"] is None
            else batch["token_order"].to(target, non_blocking=True)
        ),
    }
    if "seg" in batch:
        moved["seg"] = batch["seg"].to(target, non_blocking=True)
    return moved


def _collate(items: list[PreprocessedBatch]) -> dict[str, Any]:
    study_ids = [item.study_id for item in items]
    images = [item.image for item in items]
    max_shape = tuple(max(t.shape[d] for t in images) for d in range(1, 4))
    padded = []
    for image in images:
        pad = [0, 0, 0, 0, 0, 0]
        for dim, (cur, target) in enumerate(zip(image.shape[1:], max_shape)):
            after = int(target - cur)
            axis = 2 - dim
            pad[2 * axis + 1] = after
        if any(pad):
            image = torch.nn.functional.pad(image, pad)
        padded.append(image)
    batch: dict[str, Any] = {
        "study_ids": study_ids,
        "image": torch.stack(padded, dim=0),
    }
    if items[0].seg is not None:
        segs = []
        for item in items:
            assert item.seg is not None
            seg = item.seg
            pad = [0, 0, 0, 0, 0, 0]
            for dim, (cur, target) in enumerate(zip(seg.shape, max_shape)):
                after = int(target - cur)
                axis = 2 - dim
                pad[2 * axis + 1] = after
            if any(pad):
                seg = torch.nn.functional.pad(seg, pad)
            segs.append(seg)
        batch["seg"] = torch.stack(segs, dim=0)
    if items[0].token_order is not None:
        batch["token_order"] = torch.stack(
            [item.token_order for item in items if item.token_order is not None],
            dim=0,
        )
    else:
        batch["token_order"] = None
    return batch


@torch.inference_mode()
def encode_studies(
    model: EncoderVLM,
    studies: Sequence[StudySample],
    *,
    batch_size: int = 8,
    num_workers: int = 0,
    device: str | torch.device | None = None,
    amp: str = "none",
) -> dict[str, Any]:
    """Encode studies into numpy organ/scan embeddings held in memory."""
    if not studies:
        return {
            "study_ids": [],
            "features": None,
            "seconds": 0.0,
            "voxels": 0,
            "voxels_per_study": 0,
        }

    device = torch.device(device or model.device)
    loader = build_loader(
        model,
        studies,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
    )

    study_ids: list[str] = []
    organ_embeds: list[np.ndarray] = []
    organ_present: list[np.ndarray] = []
    scan_embeds: list[np.ndarray | None] = []
    organ_names: tuple[str, ...] | None = None
    kind: str | None = None
    voxels = 0

    t0 = time.perf_counter()
    logged = t0
    for batch_index, batch in enumerate(loader, start=1):
        study_ids.extend(batch["study_ids"])
        voxels += int(batch["image"].numel())
        moved = move_batch(batch, device)
        with amp_context(device, amp):
            features = model.encode_vision(moved)
        kind, organ_names = _accumulate(
            features, organ_embeds, organ_present, scan_embeds, organ_names
        )
        now = time.perf_counter()
        if now - logged >= PROGRESS_SECONDS:
            logged = now
            _log_progress(batch_index, len(loader), len(study_ids), now - t0)
    seconds = time.perf_counter() - t0

    out: dict[str, Any] = {
        "study_ids": study_ids,
        "kind": kind,
        "seconds": seconds,
        "ms_per_study": 1000.0 * seconds / max(len(study_ids), 1),
        "voxels": voxels,
        "voxels_per_study": voxels / max(len(study_ids), 1),
    }
    if kind == "organ":
        out["embeds"] = np.concatenate(organ_embeds, axis=0)
        out["present"] = np.concatenate(organ_present, axis=0)
        out["organ_names"] = list(organ_names or ())
        if scan_embeds and all(entry is not None for entry in scan_embeds):
            out["scan_embeds"] = np.concatenate(
                [entry for entry in scan_embeds if entry is not None], axis=0
            )
    elif kind == "scan":
        out["embeds"] = np.concatenate(
            [entry for entry in scan_embeds if entry is not None], axis=0
        )
    return out


def _log_progress(done: int, batches: int, studies: int, elapsed: float) -> None:
    logger.info(
        "encode %d/%d batches, %d studies, %.0fs elapsed, eta %.0fs",
        done,
        batches,
        studies,
        elapsed,
        elapsed / done * (batches - done),
    )


def _accumulate(
    features: VisionFeatures,
    organ_embeds: list[np.ndarray],
    organ_present: list[np.ndarray],
    scan_embeds: list[np.ndarray | None],
    organ_names: tuple[str, ...] | None,
) -> tuple[str, tuple[str, ...] | None]:
    if isinstance(features, OrganFeatures):
        organ_embeds.append(features.embeds.float().cpu().numpy())
        organ_present.append(features.present.cpu().numpy())
        scan_embeds.append(
            None
            if features.scan_embeds is None
            else features.scan_embeds.float().cpu().numpy()
        )
        return "organ", features.organ_names
    if isinstance(features, ScanFeatures):
        scan_embeds.append(features.embeds.float().cpu().numpy())
        return "scan", organ_names
    raise TypeError(
        f"encode_studies expects organ or scan features, got {type(features).__name__}"
    )


def features_from_numpy(encoded: dict[str, Any], device: torch.device) -> VisionFeatures:
    """Rebuild a VisionFeatures tensor bundle from encode_studies output."""
    kind = encoded["kind"]
    if kind == "organ":
        scan = encoded.get("scan_embeds")
        return OrganFeatures(
            embeds=torch.from_numpy(encoded["embeds"]).to(device),
            present=torch.from_numpy(encoded["present"]).to(device),
            organ_names=tuple(encoded["organ_names"]),
            scan_embeds=None if scan is None else torch.from_numpy(scan).to(device),
        )
    if kind == "scan":
        return ScanFeatures(embeds=torch.from_numpy(encoded["embeds"]).to(device))
    raise ValueError(f"unknown encoded kind: {kind!r}")
