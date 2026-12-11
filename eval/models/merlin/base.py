"""Shared adapter for a trained merlin checkpoint."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from eval.harness.checkpoint import load_weights, resolve_adapter_checkpoint
from eval.contracts.dataset import StudySample
from eval.contracts.model import (
    CAP_SCAN,
    CAP_TEXT,
    CAP_TOKENS,
    EncoderVLM,
    PreprocessedBatch,
    ScanFeatures,
    TokenFeatures,
)
from eval.harness.preprocess import (
    build_preprocessor,
    plain_image,
    raw_label_seg,
)
from eval.models.decoder.finetune import DecoderFinetuneMixin
from eval.models.label_space import LabelSpaceMixin
from eval.prompts import abnormality as abn_prompts

logger = logging.getLogger(__name__)

CHECKPOINT_ENV = "MERLIN_CHECKPOINT"

Size3 = tuple[int, int, int]


class MerlinCheckpointAdapter(DecoderFinetuneMixin, LabelSpaceMixin, EncoderVLM):
    """Black-box adapter around one trained ``merlin_experiment.MerlinVLM`` module."""

    name: str = "merlin"
    config: Path | str = ""
    run: str = ""
    capabilities = frozenset({CAP_SCAN, CAP_TEXT, CAP_TOKENS})
    decoder_vision_lr: float = 1e-5

    def __init__(
        self,
        *,
        config: str | Path | None = None,
        run: str | None = None,
        checkpoint: Path | str | None = None,
        checkpoint_dir: Path | str | None = None,
        ckpt: str | None = None,
        device: str = "cuda",
    ) -> None:
        from merlin_experiment.config import load_run_config
        from merlin_experiment.vlm import build_vlm

        self.device = torch.device(device)
        self.checkpoint, self.ckpt_tag = self._resolve_checkpoint(
            run if run is not None else self.run,
            checkpoint,
            ckpt=ckpt,
            checkpoint_dir=checkpoint_dir,
        )

        run_cfg = load_run_config(str(config or self.config), [])
        run_cfg = replace(
            run_cfg,
            training=replace(run_cfg.training, gradient_checkpointing=False),
        )
        self.run_config = run_cfg

        self.model = build_vlm(run_cfg.model, run_cfg.training)
        self.arch = self.model.model
        self._load_weights(self.checkpoint)
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        self.img_size = _size3(run_cfg.model.img_size)
        self.merlin_size = _size3(run_cfg.model.merlin_size)
        self.logit_scale = float(self.arch.logit_scale.exp())
        self._transform = build_preprocessor(run_cfg)
        self._text_cache: dict[tuple[str, ...], torch.Tensor] = {}

        logger.info(
            "%s: ckpt=%s img=%s merlin_roi=%s logit_scale=%.3f",
            self.name,
            self.checkpoint,
            self.img_size,
            tuple(run_cfg.model.merlin_size),
            self.logit_scale,
        )

    @staticmethod
    def _resolve_checkpoint(
        run: str | None,
        override: Path | str | None,
        *,
        ckpt: str | None = None,
        checkpoint_dir: Path | str | None = None,
    ) -> tuple[Path, str]:
        from merlin_experiment.config.paths import OUTPUTS

        return resolve_adapter_checkpoint(
            run,
            outputs=OUTPUTS,
            env_name=CHECKPOINT_ENV,
            override=override,
            ckpt=ckpt,
            checkpoint_dir=checkpoint_dir,
        )

    def _load_weights(self, checkpoint: Path) -> None:
        load_weights(self.model, checkpoint, name=self.name)

    def preprocess(self, sample: StudySample) -> PreprocessedBatch:
        if sample.mask_path is None:
            raise ValueError(
                f"{self.name} needs a mask: the crop is taken from its foreground"
            )
        data = self._preprocessor_for(sample)(sample.ct_path, sample.mask_path)
        image = plain_image(data)
        if image.ndim != 4:
            raise ValueError(f"expected image (1,D,H,W), got {tuple(image.shape)}")
        seg = raw_label_seg(data) if sample.label_space else None
        from merlin_experiment.prepare import prepare_volume

        image = self.model.prepare_image({"image": image.unsqueeze(0)})[0]
        if seg is not None:
            seg = prepare_volume(seg.unsqueeze(0), self.merlin_size)[0]
        return PreprocessedBatch(
            study_id=sample.study_id, image=image.float(), seg=seg
        )

    @torch.inference_mode()
    def encode_vision(self, batch: dict[str, Any]) -> ScanFeatures:
        image_features, _ = self.arch.encode_image(self.model.prepare_image(batch))
        return ScanFeatures(embeds=F.normalize(image_features, dim=-1))

    @torch.inference_mode()
    def encode_tokens(self, batch: dict[str, Any]) -> TokenFeatures:
        """Dense features from the I3D-ResNet's last residual stage."""
        from eval.harness.features import regular_token_features

        prepared = self.model.prepare_image(batch)
        i3 = self.arch.encode_image.i3_resnet
        x = prepared.permute(0, 1, 4, 2, 3)
        x = torch.cat((x, x, x), dim=1)
        x = i3.relu(i3.bn1(i3.conv1(x)))
        x = i3.maxpool(x)
        x = i3.layer1(x)
        x = i3.layer2(x)
        x = i3.layer3(x)
        x = i3.layer4(x)

        f_si, f_lr, f_ap = (int(v) for v in x.shape[2:5])
        lr, ap, si = (int(v) for v in prepared.shape[2:5])
        stride_si = si // f_si
        stride_lr = lr // f_lr
        stride_ap = ap // f_ap
        if (stride_si * f_si, stride_lr * f_lr, stride_ap * f_ap) != (si, lr, ap):
            raise ValueError(
                "Merlin feature map does not divide the prepared volume: "
                f"prepared={(lr, ap, si)} feature={(f_si, f_lr, f_ap)}"
            )
        tokens = x.permute(0, 3, 4, 2, 1).reshape(
            x.shape[0], f_lr * f_ap * f_si, x.shape[1]
        )
        return regular_token_features(
            tokens,
            (f_lr, f_ap, f_si),
            (stride_lr, stride_ap, stride_si),
            order="channel_major",
            volume_shape=(lr, ap, si),
        )

    def encode_decoder_features(self, batch: dict[str, Any]):
        """Layer4 stem + tokens with gradients for decoder evaluation."""
        from eval.models.merlin.decoder_features import merlin_decoder_features

        return merlin_decoder_features(self, batch)

    def prepare_for_decoder_finetune(self) -> None:
        """Unfreeze I3D; use contract FOV instead of Merlin's tight ROI."""
        self.model.merlin_size = self.img_size
        self.merlin_size = self.img_size
        super().prepare_for_decoder_finetune()
        logger.info(
            "%s: decoder FOV=contract %s (Merlin ROI disabled); vision_lr=%g",
            self.name,
            self.img_size,
            float(self.decoder_vision_lr),
        )

    def render_prompt(self, organ: str, prompt: str) -> str:
        """The prompt as the report section the tower was trained on."""
        section = abn_prompts.organ_sentence(
            organ, abn_prompts.finding_of(organ, prompt)
        )
        return f"{organ}: {section}"

    @torch.inference_mode()
    def encode_text(self, prompts: Sequence[str]) -> torch.Tensor:
        key = tuple(prompts)
        cached = self._text_cache.get(key)
        if cached is not None:
            return cached
        feat = F.normalize(self.arch.encode_text(list(prompts)), dim=-1)
        self._text_cache[key] = feat
        return feat


    def vision_modules(self) -> tuple[torch.nn.Module, ...]:
        """I3D-ResNet only; Clinical-Longformer is the text tower."""
        return (self.arch.encode_image,)


def _size3(values: Sequence[int]) -> Size3:
    d, h, w = (int(v) for v in values)
    return (d, h, w)
