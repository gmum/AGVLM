"""The anatomy-guided maskless contrastive model."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from ..config.schema import (
    ModelConfig,
    PartitionConfig,
    SegDecoderConfig,
    StemConfig,
    TrainConfig,
)
from ..encoder import AdaptivePatchEncoder, as_size3, resolve_mixer
from ..encoder.anatomic_order import adaptive_organ_scan_order
from ..encoder.block import MixerFactory
from ..encoder.patch_embed import ADAPTIVE_EDGES
from ..runtime.finite import check_finite, report_stats, stats_enabled, watch
from ..runtime.plots import capture_chunk, save_epoch_plots
from .mask_head import StemMaskHead
from .partition import GroundTruthPartitioner, PredictedPartitioner
from .partition_tally import PartitionTally
from .readout import OrganItem
from .seg_losses import (
    DiceAccumulator,
    HardDiceAccumulator,
    LocalizationStats,
    SoftDiceLoss,
)
from .stem import ConvStem
from .text import FrozenTextTower
from .token_affinity import TokenOrganHead, pooling_weights
from .token_masks import (
    downsample_labels_to_layout,
    gather_token_order,
    pool_lattice_to_layout,
)
from .vlm import MambaVLM

__all__ = ["AnatomyGuidedVLM", "MaskPrediction", "build_anatomy_guided_vlm"]


@dataclass
class MaskPrediction:
    """The stem's organ masks and their training statistics."""

    probability: torch.Tensor
    seg_loss: torch.Tensor
    seg_dice: torch.Tensor
    seg_dice_soft: torch.Tensor
    pos_prob_mean: torch.Tensor
    neg_prob_mean: torch.Tensor


class AnatomyGuidedVLM(MambaVLM):
    """Mamba-2 VLM over a predicted adaptive partition, scanned organ by organ."""

    def __init__(
        self,
        base: MambaVLM,
        stem: ConvStem,
        mask_head: StemMaskHead,
        token_head: TokenOrganHead,
        partitioner: PredictedPartitioner,
        seg_cfg: SegDecoderConfig,
        stem_cfg: StemConfig,
        teacher_partitioner: GroundTruthPartitioner | None = None,
        scan_order: str = "anatomical",
    ) -> None:
        super().__init__(
            organ_names=base.organ_names,
            encoder=base.encoder,
            text_tower=base.text_tower,
            learning_rate=base.learning_rate,
            min_lr=base.min_lr,
            warmup_steps=base.warmup_steps,
            weight_decay=base.weight_decay,
            learnable_logit_scale=base.learnable_logit_scale,
        )
        self.stem = stem
        self.mask_head = mask_head
        self.token_head = token_head
        self.partitioner = partitioner
        self.teacher_partitioner = teacher_partitioner
        self.seg_cfg = seg_cfg
        self.stem_cfg = stem_cfg
        self.scan_order = scan_order
        self.dice_loss_fn = SoftDiceLoss(
            smooth=seg_cfg.dice_smooth,
            ignore_empty=seg_cfg.ignore_empty,
            chunk_size=seg_cfg.dice_chunk_size,
        )
        self.use_token_head = bool(stem_cfg.use_token_head)
        self.token_weight = float(stem_cfg.token_weight)
        self.plot_samples = int(seg_cfg.plot_samples)
        self._plot_capture = False
        self._plot_buffer: list[dict[str, Any]] = []
        self._prediction: MaskPrediction | None = None
        self._layout: dict[str, Any] | None = None
        self._perm: torch.Tensor | None = None
        self._init_seg_state()
        self._init_partition_accounting()

        print(
            f"[STEM] channels={stem_cfg.channels} blocks={stem_cfg.blocks} "
            f"patch={list(self.patch_size)} affinity={self.use_token_head} "
            f"token_weight={self.token_weight} | mask_head hidden="
            f"{self.mask_head.token_in_proj.out_features} "
            f"chunk={seg_cfg.dice_chunk_size} | partition "
            f"{partitioner.cfg.source} threshold="
            f"{partitioner.cfg.mask_threshold} air_hu={partitioner.cfg.air_hu} "
            f"uniform_edge={partitioner.cfg.uniform_edge} | "
            f"scan={self.scan_order}",
            flush=True,
        )

    def _init_seg_state(self) -> None:
        zero = torch.zeros(())
        nan = torch.tensor(float("nan"))
        self.seg_loss = zero
        self.seg_dice = nan
        self.seg_dice_soft = nan
        self.pos_prob_mean = nan
        self.neg_prob_mean = nan
        self.token_affinity_loss: torch.Tensor | None = None


    def _init_partition_accounting(self) -> None:
        self._train_tally = PartitionTally()
        self._val_tally = PartitionTally()
        self._predicted_tally = PartitionTally()

    def _record_partition(
        self, layout: dict[str, Any], scanned: torch.Tensor | None = None
    ) -> None:
        """Fold one batch's partition into the tally of the split it belongs to."""
        tally = self._train_tally if self.training else self._val_tally
        tally.record(layout, scanned)

    def _record_predicted_partition(self, layout: dict[str, Any]) -> None:
        """Fold the mask head's own partition into its own totals."""
        self._predicted_tally.record(layout)

    def _partition_report(self, split_tag: str) -> str:
        """Print and reset one split's tally."""
        tallies = {"train": self._train_tally, "val": self._val_tally}
        tally = tallies.get(split_tag)
        if tally is None:
            raise ValueError(
                f"unknown split tag {split_tag!r}; expected one of {list(tallies)}"
            )
        line = tally.human_line(split_tag)
        if line:
            print(line, flush=True)
            print(tally.machine_line(split_tag), file=sys.stderr, flush=True)
        tally.reset()
        return line

    def _predicted_partition_report(self, split_tag: str) -> str:
        """Print and reset the mask head's own partition tally."""
        line = self._predicted_tally.human_line(split_tag)
        if line:
            print(line, flush=True)
            print(
                self._predicted_tally.machine_line(split_tag),
                file=sys.stderr,
                flush=True,
            )
        self._predicted_tally.reset()
        return line


    def _predict(
        self,
        features: torch.Tensor,
        image: torch.Tensor,
        seg: torch.Tensor | None,
        study_ids: list[str] | None = None,
    ) -> MaskPrediction:
        check_finite("stem features", features)
        report_stats("stem features", features)
        watch("stem features", features)
        size = as_size3(tuple(image.shape[2:]))
        chunk_size = self.dice_loss_fn.chunk_size
        dice = DiceAccumulator(self.dice_loss_fn)
        hard = HardDiceAccumulator()
        localization = LocalizationStats()
        lattice: list[torch.Tensor] = []

        for index, probs in enumerate(
            self.mask_head.iter_prob_chunks(features, size, chunk_size)
        ):
            offset = index * chunk_size
            lattice.append(
                F.avg_pool3d(
                    probs.detach(),
                    kernel_size=ADAPTIVE_EDGES[0],
                    stride=ADAPTIVE_EDGES[0],
                )
            )
            if seg is None:
                continue
            dice.add_chunk(probs, seg, offset)
            if not self.training:
                hard.add_chunk(probs, seg, offset)
            localization.add_chunk(probs, seg, offset)
            if self._plot_capture:
                capture_chunk(
                    self._plot_buffer,
                    study_ids=study_ids or [],
                    images=image,
                    prob_chunk=probs,
                    segs=seg,
                    organ_names=self.organ_names,
                    offset=offset,
                    max_samples=self.plot_samples,
                )

        probability = torch.cat(lattice, dim=1).detach()
        check_finite("mask probabilities", probability)
        report_stats("mask probabilities", probability)
        if seg is None:
            zero = probability.sum() * 0.0
            nan = probability.new_tensor(float("nan"))
            return MaskPrediction(
                probability=probability,
                seg_loss=zero,
                seg_dice=nan,
                seg_dice_soft=nan,
                pos_prob_mean=nan,
                neg_prob_mean=nan,
            )

        inside, outside = localization.means()
        return MaskPrediction(
            probability=probability,
            seg_loss=dice.loss(features),
            seg_dice=hard.score().to(probability.device),
            seg_dice_soft=dice.mean_dice().to(probability.device),
            pos_prob_mean=inside.to(probability.device),
            neg_prob_mean=outside.to(probability.device),
        )


    def _build_layout(
        self,
        image: torch.Tensor,
        prediction: MaskPrediction,
        seg: torch.Tensor | None,
    ) -> dict[str, Any]:
        """The partition of this step: from seg when present, else predicted."""
        if self.teacher_partitioner is not None and seg is not None:
            layout = self.teacher_partitioner(image, seg)
            if not self.training:
                self._record_predicted_partition(
                    self.partitioner(image, prediction.probability)
                )
            return layout
        return self.partitioner(image, prediction.probability)

    def _token_order(self, layout: dict[str, Any]) -> torch.Tensor:
        """Sequence-position -> layout token id; raster is the identity."""
        if self.scan_order == "raster":
            rows, length = layout["tier"].shape
            base = torch.arange(length, device=layout["tier"].device)
            return base.unsqueeze(0).expand(rows, -1)
        return adaptive_organ_scan_order(layout, self.num_organs)

    def _encode(
        self,
        image: torch.Tensor,
        seg: torch.Tensor | None,
        study_ids: list[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.stem(image)
        prediction = self._predict(features, image, seg, study_ids)
        layout = self._build_layout(image, prediction, seg)
        self._record_partition(layout)
        perm = self._token_order(layout)
        _, tokens = self.encoder(
            image,
            token_order=perm,
            token_layout=layout,
            return_tokens=True,
            features=features,
        )
        self._prediction = prediction
        self._layout = layout
        self._perm = perm
        return tokens, perm

    def encode_vision(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        tokens, perm = self._encode(
            batch["image"], batch.get("seg"), batch.get("study_id")
        )
        return tokens, perm

    def _readout_weights(
        self,
        tokens: torch.Tensor,
        prediction: MaskPrediction,
        layout: dict[str, Any],
        perm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        masks = pool_lattice_to_layout(
            prediction.probability, layout, self.num_organs
        ).detach()
        masks = gather_token_order(masks, perm, dim=2)
        affinity = self.token_head(tokens) if self.use_token_head else None
        weights = masks if affinity is None else pooling_weights(masks, affinity)
        return weights, affinity

    def encode_vision_with_masks(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """No offline segmentation: the stem supplies the masks and the partition."""
        tokens, perm = self._encode(batch["image"], None)
        if self._prediction is None or self._layout is None:
            raise RuntimeError("encode produced no prediction")
        weights, _ = self._readout_weights(tokens, self._prediction, self._layout, perm)
        return tokens, weights.detach()


    def losses(
        self,
        batch: dict[str, Any],
        tokens: torch.Tensor,
        token_order: torch.Tensor | None,
    ) -> dict[str, Any]:
        prediction = self._prediction
        layout = self._layout
        perm = self._perm
        if prediction is None or layout is None or perm is None:
            raise RuntimeError("losses requires encode_vision to run first")

        weights, affinity = self._readout_weights(tokens, prediction, layout, perm)
        readout = self.readout

        def read(
            organ_tokens: torch.Tensor,
            studies: torch.Tensor,
            organ_id: int,
        ) -> torch.Tensor:
            return readout.weight(organ_tokens, weights, studies, organ_id)

        items: list[OrganItem] = self.collect_items(
            batch, organ_tokens=tokens, read=read
        )
        outputs = self.siglip(items, batch["organ_abnormal_flags"])

        self.token_affinity_loss = self._affinity_loss(
            affinity, batch["seg"], layout, perm
        )
        outputs["loss"] = self._total_loss(outputs["loss"])
        outputs.update(self.monitors())
        return outputs

    def _affinity_loss(
        self,
        affinity: torch.Tensor | None,
        segs: torch.Tensor,
        layout: dict[str, Any],
        perm: torch.Tensor,
    ) -> torch.Tensor | None:
        if affinity is None or self.token_weight <= 0.0:
            return None
        targets = downsample_labels_to_layout(segs, layout, self.num_organs)
        targets = gather_token_order(targets, perm, dim=2)
        check_finite("token readout", affinity.float(), targets)
        self._report_affinity(affinity, targets)
        with torch.autocast(device_type=affinity.device.type, enabled=False):
            return F.binary_cross_entropy(
                affinity.float().clamp(1e-6, 1.0 - 1e-6),
                targets.to(torch.float32),
            )

    def _report_affinity(
        self, affinity: torch.Tensor, targets: torch.Tensor
    ) -> None:
        """Print how saturated the affinity is against its binary targets."""
        if not stats_enabled():
            return
        values = affinity.detach().float()
        low = float((values <= 1e-5).float().mean())
        high = float((values >= 1.0 - 1e-5).float().mean())
        print(
            f"AFFINITY\tfrac_low={low:.6f}\tfrac_high={high:.6f}"
            f"\tmean={float(values.mean()):.6f}"
            f"\ttarget_mean={float(targets.float().mean()):.6f}",
            file=sys.stderr,
            flush=True,
        )

    def _total_loss(self, siglip: torch.Tensor) -> torch.Tensor:
        if self._prediction is None:
            raise RuntimeError("no mask prediction")
        total = siglip + self.seg_cfg.dice_weight * self._prediction.seg_loss
        if self.token_affinity_loss is not None:
            total = total + self.token_weight * self.token_affinity_loss
        check_finite("total loss", total)
        report_stats("total loss", total)
        watch("total loss", total)
        return total

    def monitors(self) -> dict[str, Any]:
        if self._prediction is None:
            raise RuntimeError("no mask prediction")
        device = self._prediction.seg_loss.device
        zero = torch.zeros((), device=device)
        prediction = self._prediction
        return {
            "seg_loss": prediction.seg_loss.detach(),
            "seg_dice": prediction.seg_dice.to(device),
            "seg_dice_soft": prediction.seg_dice_soft.to(device),
            "pos_prob_mean": prediction.pos_prob_mean.to(device),
            "neg_prob_mean": prediction.neg_prob_mean.to(device),
            "token_affinity_loss": (
                self.token_affinity_loss.detach()
                if self.token_affinity_loss is not None
                else zero
            ),
        }


    def on_validation_epoch_start(self) -> None:
        self._plot_buffer.clear()
        self._plot_capture = self.plot_samples > 0

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> dict[str, Any]:
        if batch_idx > 0:
            self._plot_capture = False
        outputs = super().validation_step(batch, batch_idx)
        self._plot_capture = False
        return outputs

    def on_train_epoch_end(self) -> None:
        if getattr(self, "global_rank", 0) == 0:
            self._partition_report("train")
        super().on_train_epoch_end()

    def on_validation_epoch_end(self) -> None:
        if getattr(self, "global_rank", 0) == 0:
            self._partition_report("val")
            self._predicted_partition_report("val-predicted")
        try:
            if getattr(self, "global_rank", 0) == 0 and self._plot_buffer:
                epoch = int(getattr(self.trainer, "current_epoch", 0))
                paths = save_epoch_plots(self._plot_buffer, epoch, tag="val")
                if paths:
                    print(
                        f"[PLOT] wrote {len(paths)} mask sanity plot(s), "
                        f"e.g. {paths[0]}",
                        flush=True,
                    )
        except Exception as exc:
            print(f"[PLOT] mask sanity plotting failed: {exc}", flush=True)
        finally:
            self._plot_buffer.clear()
            self._plot_capture = False


def _build_encoder(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    mixer_factory: MixerFactory | None = None,
) -> AdaptivePatchEncoder:
    factory = mixer_factory or resolve_mixer(
        model_cfg.mixer, headdim=model_cfg.mamba2_headdim
    )
    stem = model_cfg.stem or StemConfig()
    return AdaptivePatchEncoder(
        in_channels=1,
        img_size=model_cfg.img_size,
        patch_size=model_cfg.patch_size,
        embed_dim=model_cfg.encoder_embed_dim,
        depth=model_cfg.encoder_depth,
        d_state=model_cfg.encoder_d_state,
        d_conv=model_cfg.encoder_d_conv,
        expand=model_cfg.encoder_expand,
        proj_dim=model_cfg.embed_dim,
        dropout=model_cfg.encoder_dropout,
        gradient_checkpointing=train_cfg.gradient_checkpointing,
        feature_taps=(),
        order=model_cfg.raster_order,
        mixer_factory=factory,
        feature_channels=stem.channels,
    )


def _build_anatomy_guided(
    cls: type[AnatomyGuidedVLM],
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    organ_names: list[str],
    seg_cfg: SegDecoderConfig,
    mixer_factory: MixerFactory | None = None,
    text_tower: FrozenTextTower | None = None,
) -> AnatomyGuidedVLM:
    """Assemble any ``AnatomyGuidedVLM`` subclass from the config sections."""
    stem_cfg = model_cfg.stem or StemConfig()
    partition_cfg = model_cfg.partition or PartitionConfig()
    encoder = _build_encoder(model_cfg, train_cfg, mixer_factory)
    tower = text_tower or FrozenTextTower(
        name=model_cfg.text_encoder_name,
        proj_dim=model_cfg.embed_dim,
        max_length=model_cfg.max_txt_len,
        train_projection=model_cfg.train_text_projection,
    )
    base = MambaVLM(
        organ_names=organ_names,
        encoder=encoder,
        text_tower=tower,
        learning_rate=train_cfg.learning_rate,
        min_lr=train_cfg.min_lr,
        warmup_steps=train_cfg.warmup_steps,
        weight_decay=train_cfg.weight_decay,
        learnable_logit_scale=model_cfg.learnable_logit_scale,
    )
    stem = ConvStem(
        in_channels=1,
        out_channels=stem_cfg.channels,
        patch_size=model_cfg.patch_size,
        blocks=stem_cfg.blocks,
    )
    mask_head = StemMaskHead(
        channels=stem_cfg.channels,
        num_organs=len(organ_names),
        patch_size=model_cfg.patch_size,
        hidden=seg_cfg.decoder_channels[0],
        use_checkpoint=seg_cfg.gradient_checkpointing,
        order=model_cfg.raster_order,
    )
    token_head = TokenOrganHead(
        encoder.embed_dim, len(organ_names), hidden=stem_cfg.head_hidden
    )
    partitioner = PredictedPartitioner(organ_names, partition_cfg)
    teacher = (
        GroundTruthPartitioner(organ_names, partition_cfg)
        if partition_cfg.source == "ground_truth"
        else None
    )
    return cls(
        base,
        stem,
        mask_head,
        token_head,
        partitioner,
        seg_cfg,
        stem_cfg,
        teacher,
        scan_order=model_cfg.scan_order,
    )


def build_anatomy_guided_vlm(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    organ_names: list[str],
    seg_cfg: SegDecoderConfig,
    mixer_factory: MixerFactory | None = None,
    text_tower: FrozenTextTower | None = None,
) -> AnatomyGuidedVLM:
    """Assemble the model from the config sections."""
    return _build_anatomy_guided(
        AnatomyGuidedVLM,
        model_cfg,
        train_cfg,
        organ_names,
        seg_cfg,
        mixer_factory,
        text_tower,
    )
