"""The anatomy-guided model with the terminal background run dropped."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ..config.schema import ModelConfig, SegDecoderConfig, TrainConfig
from ..encoder.anatomic_order import compact_adaptive_organ_scan_order
from ..encoder.block import MixerFactory
from ..runtime.finite import check_finite
from .anatomy_guided import AnatomyGuidedVLM, MaskPrediction, _build_anatomy_guided
from .text import FrozenTextTower
from .token_masks import downsample_labels_to_layout, gather_token_order

__all__ = ["AnatomyGuidedDropVLM", "build_anatomy_guided_drop_vlm", "masked_mean"]


def masked_mean(losses: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean of ``(B, K, L)`` losses over the ``(B, L)`` valid rows."""
    weights = valid.unsqueeze(1).expand_as(losses).to(losses.dtype)
    return (losses * weights).sum() / weights.sum().clamp_min(1.0)


class AnatomyGuidedDropVLM(AnatomyGuidedVLM):
    """``AnatomyGuidedVLM`` with the terminal background run removed."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.scan_order != "anatomical":
            raise ValueError(
                "anatomy-guided-drop requires model.scan_order='anatomical'; a "
                "raster drop run needs its compact prefix built from raster order"
            )
        self._token_valid: torch.Tensor | None = None
        self._reported_drop = False

    def _encode(
        self,
        image: torch.Tensor,
        seg: torch.Tensor | None,
        study_ids: list[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.stem(image)
        prediction = self._predict(features, image, seg, study_ids)
        layout = self._build_layout(image, prediction, seg)
        index, valid = compact_adaptive_organ_scan_order(layout, self.num_organs)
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
        _, tokens = self.encoder(
            image,
            token_order=index,
            token_layout=layout,
            token_valid=valid,
            return_tokens=True,
            features=features,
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
        if self._token_valid is not None:
            weights = weights.masked_fill(
                ~self._token_valid.unsqueeze(1), 0.0
            )
        return weights, affinity

    def _affinity_loss(
        self,
        affinity: torch.Tensor | None,
        segs: torch.Tensor,
        layout: dict[str, Any],
        perm: torch.Tensor,
    ) -> torch.Tensor | None:
        if affinity is None or self.token_weight <= 0.0:
            return None
        valid = self._token_valid
        if valid is None:
            return super()._affinity_loss(affinity, segs, layout, perm)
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
        return masked_mean(losses, valid)


def build_anatomy_guided_drop_vlm(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    organ_names: list[str],
    seg_cfg: SegDecoderConfig,
    mixer_factory: MixerFactory | None = None,
    text_tower: FrozenTextTower | None = None,
) -> AnatomyGuidedDropVLM:
    """Assemble an :class:`AnatomyGuidedDropVLM` from the config sections."""
    return _build_anatomy_guided(
        AnatomyGuidedDropVLM,
        model_cfg,
        train_cfg,
        organ_names,
        seg_cfg,
        mixer_factory,
        text_tower,
    )
