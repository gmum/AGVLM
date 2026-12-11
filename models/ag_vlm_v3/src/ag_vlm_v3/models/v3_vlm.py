"""The ag-vlm-v3 Lightning module."""

from __future__ import annotations

import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from anatomy_guided.encoder.anatomic_order import compact_adaptive_organ_scan_order
from anatomy_guided.models.anatomy_guided import AnatomyGuidedVLM, MaskPrediction
from anatomy_guided.models.anatomy_guided_drop import masked_mean
from anatomy_guided.models.token_masks import (
    downsample_labels_to_layout,
    gather_token_order,
)
from anatomy_guided.runtime.finite import check_finite

from ..config.schema import TrainConfigV3, V3ModelExtras

__all__ = ["AnatomyGuidedV3VLM"]


class AnatomyGuidedV3VLM(AnatomyGuidedVLM):
    """The anatomy-guided core and the routing schedule."""

    def __init__(
        self,
        *args: Any,
        extras: V3ModelExtras,
        train_cfg: TrainConfigV3,
        organ_order: tuple[int, ...] | None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if extras.drop_background and self.scan_order != "anatomical":
            raise ValueError(
                "drop_background requires model.scan_order='anatomical'; a "
                "raster ablation must set drop_background=false"
            )
        self.extras = extras
        self.train_cfg = train_cfg
        self.organ_order = organ_order
        self.predicted_after_epoch = extras.predicted_after_epoch
        self._token_valid: torch.Tensor | None = None
        self._reported_drop = False
        self._predicted_cap_hits = 0

        print(
            f"[V3] drop={extras.drop_background} scan_order={self.scan_order} "
            f"schedule_gt_until={extras.predicted_after_epoch} "
            f"organ_order={'derived' if organ_order else 'dense'}",
            flush=True,
        )

    def _build_layout(
        self,
        image: torch.Tensor,
        prediction: MaskPrediction,
        seg: torch.Tensor | None,
    ) -> dict[str, Any]:
        """Teacher partition through the schedule point, predicted afterwards."""
        teacher = self.teacher_partitioner
        use_teacher = (
            teacher is not None
            and seg is not None
            and (
                self.predicted_after_epoch is None
                or self.current_epoch < self.predicted_after_epoch
            )
        )
        if use_teacher:
            assert teacher is not None
            layout = teacher(image, seg)
            if not self.training:
                self._record_predicted_partition(
                    self.partitioner(image, prediction.probability)
                )
            return layout

        predicted = self.partitioner(image, prediction.probability)
        cap = self.extras.max_predicted_tokens_per_study
        tokens = int(predicted["tier"].shape[1])
        if (
            cap is not None
            and tokens > cap
            and teacher is not None
            and seg is not None
        ):
            self._predicted_cap_hits += 1
            if self._predicted_cap_hits == 1 or self._predicted_cap_hits % 100 == 0:
                print(
                    f"[PARTITION] predicted tokens/study={tokens} exceeds cap={cap}; "
                    f"using the ground-truth partition for this step "
                    f"(hits={self._predicted_cap_hits})",
                    flush=True,
                )
                print(
                    f"PARTITION\tcap_hit=1\ttokens={tokens}\tcap={cap}\t"
                    f"hits={self._predicted_cap_hits}",
                    file=sys.stderr,
                    flush=True,
                )
            return teacher(image, seg)
        return predicted

    def _encode(
        self,
        image: torch.Tensor,
        seg: torch.Tensor | None,
        study_ids: list[str] | None = None,
        features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stem_features: torch.Tensor = self.stem(image) if features is None else features
        prediction = self._predict(stem_features, image, seg, study_ids)
        layout = self._build_layout(image, prediction, seg)
        if self.extras.drop_background:
            index, valid = compact_adaptive_organ_scan_order(
                layout, self.num_organs, order=self.organ_order
            )
            self._record_partition(layout, scanned=valid)
            if not self._reported_drop:
                self._reported_drop = True
                kept = valid.sum(dim=1)
                print(
                    f"[DROP] tokens {layout['tier'].shape[1]} -> "
                    f"kept mean={kept.float().mean():.1f} min={int(kept.min())} "
                    f"max={int(kept.max())} over {kept.numel()} studies",
                    flush=True,
                )
            token_valid: torch.Tensor | None = valid
        else:
            index = self._token_order(layout)
            self._record_partition(layout)
            valid = torch.ones(
                index.shape, dtype=torch.bool, device=index.device
            )
            token_valid = None
        _, tokens = self.encoder(
            image,
            token_order=index,
            token_layout=layout,
            token_valid=token_valid,
            return_tokens=True,
            features=stem_features,
        )
        self._prediction = prediction
        self._layout = layout
        self._perm = index
        self._token_valid = valid
        return tokens, index

    def _readout_weights(
        self,
        tokens: torch.Tensor,
        prediction: MaskPrediction,
        layout: dict[str, Any],
        perm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        weights, affinity = super()._readout_weights(
            tokens, prediction, layout, perm
        )
        if self.extras.drop_background and self._token_valid is not None:
            weights = weights.masked_fill(~self._token_valid.unsqueeze(1), 0.0)
        return weights, affinity

    def _affinity_loss(
        self,
        affinity: torch.Tensor | None,
        segs: torch.Tensor,
        layout: dict[str, Any],
        perm: torch.Tensor,
    ) -> torch.Tensor | None:
        if not self.extras.drop_background or self._token_valid is None:
            return super()._affinity_loss(affinity, segs, layout, perm)
        if affinity is None or self.token_weight <= 0.0:
            return None
        targets = downsample_labels_to_layout(segs, layout, self.num_organs)
        targets = gather_token_order(targets, perm, dim=2)
        check_finite("token readout", affinity.float(), targets)
        self._report_affinity(affinity, targets)
        with torch.autocast(device_type=affinity.device.type, enabled=False):
            losses = F.binary_cross_entropy(
                affinity.float().clamp(1e-6, 1.0 - 1e-6),
                targets.to(torch.float32),
                reduction="none",
            )
        return masked_mean(losses, self._token_valid)

    def configure_optimizers(self) -> dict[str, Any]:
        text_projection = [
            parameter
            for name, parameter in self.text_tower.named_parameters()
            if parameter.requires_grad and name.startswith("proj")
        ]
        text_adaptation = [
            parameter
            for name, parameter in self.text_tower.named_parameters()
            if parameter.requires_grad and not name.startswith("proj")
        ]
        text_ids = {id(parameter) for parameter in text_projection + text_adaptation}

        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad or id(parameter) in text_ids:
                continue
            lower = name.lower()
            if (
                parameter.ndim <= 1
                or lower.endswith(".bias")
                or "norm" in lower
                or "query" in lower
                or "logit_scale" in lower
            ):
                no_decay.append(parameter)
            else:
                decay.append(parameter)

        groups: list[dict[str, Any]] = []
        if decay:
            groups.append(
                {
                    "params": decay,
                    "lr": self.train_cfg.learning_rate,
                    "weight_decay": self.train_cfg.weight_decay,
                }
            )
        if no_decay:
            groups.append(
                {
                    "params": no_decay,
                    "lr": self.train_cfg.learning_rate,
                    "weight_decay": 0.0,
                }
            )
        if text_projection:
            groups.append(
                {
                    "params": text_projection,
                    "lr": self.train_cfg.learning_rate,
                    "weight_decay": 0.0,
                }
            )
        if text_adaptation:
            groups.append(
                {
                    "params": text_adaptation,
                    "lr": self.extras.text_tower_lr,
                    "weight_decay": 0.0,
                }
            )

        optimizer = AdamW(groups, betas=self.train_cfg.betas)
        warmup_steps = max(int(self.train_cfg.warmup_steps), 1)
        scheduler = SequentialLR(
            optimizer,
            schedulers=[
                LinearLR(
                    optimizer,
                    start_factor=max(
                        1e-6 / self.train_cfg.learning_rate, 1e-8
                    ),
                    total_iters=warmup_steps,
                ),
                CosineAnnealingLR(
                    optimizer,
                    T_max=max(self._total_steps() - warmup_steps, 1),
                    eta_min=self.train_cfg.min_lr,
                ),
            ],
            milestones=[warmup_steps],
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
