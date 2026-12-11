"""Shared adapter for a trained hlip checkpoint."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import torch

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

CHECKPOINT_ENV = "HLIP_CHECKPOINT"

SENTENCE_VIEW = 0

Size3 = tuple[int, int, int]


class HlipCheckpointAdapter(DecoderFinetuneMixin, LabelSpaceMixin, EncoderVLM):
    """Black-box adapter around one trained ``hlip_experiment.HlipVLM`` module."""

    name: str = "hlip"
    config: Path | str = ""
    run: str = ""
    capabilities = frozenset({CAP_SCAN, CAP_TEXT, CAP_TOKENS})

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
        from hlip_experiment.config import load_run_config
        from hlip_experiment.vlm import build_vlm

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

        self.model = build_vlm(run_cfg.model, run_cfg.training, pretrained=False)
        self._load_weights(self.checkpoint)
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        self.img_size = _size3(run_cfg.model.img_size)
        self.logit_scale = float(self.model.clip.logit_scale.exp())
        self._transform = build_preprocessor(run_cfg)
        self._text_cache: dict[tuple[str, ...], torch.Tensor] = {}

        logger.info(
            "%s: ckpt=%s img=%s variant=%s logit_scale=%.3f",
            self.name,
            self.checkpoint,
            self.img_size,
            run_cfg.model.variant,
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
        from hlip_experiment.config.paths import OUTPUTS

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
        return PreprocessedBatch(
            study_id=sample.study_id, image=image.float(), seg=seg
        )

    @torch.inference_mode()
    def encode_vision(self, batch: dict[str, Any]) -> ScanFeatures:
        views = self.model.clip.encode_image(
            self.model.prepare_image(batch), normalize=True
        )
        return ScanFeatures(embeds=views[:, SENTENCE_VIEW])

    @torch.inference_mode()
    def encode_tokens(self, batch: dict[str, Any]) -> TokenFeatures:
        """Spatial ViT tokens, reordered from upstream's (SI, AP, LR) to ours."""
        from eval.harness.features import regular_token_features

        prepared = self.model.prepare_image(batch)
        features = self.model.clip.visual.trunk.forward_features(prepared)
        prefix = int(self.model.clip.visual.trunk.num_prefix_tokens)
        spatial = features[:, prefix:]
        si, ap, lr = (int(v) for v in prepared.shape[3:6])
        patch = tuple(int(v) for v in self.run_config.model.patch_size)
        if patch[0] != patch[1] or patch[1] != patch[2]:
            raise ValueError(
                f"hlip token geometry assumes an isotropic patch, got {patch}"
            )
        grid_si, grid_ap, grid_lr = si // patch[0], ap // patch[1], lr // patch[2]
        tokens = spatial.reshape(
            spatial.shape[0], grid_si, grid_ap, grid_lr, spatial.shape[-1]
        )
        tokens = tokens.permute(0, 3, 2, 1, 4).reshape(
            spatial.shape[0], grid_lr * grid_ap * grid_si, spatial.shape[-1]
        )
        return regular_token_features(
            tokens,
            (grid_lr, grid_ap, grid_si),
            (patch[0], patch[1], patch[2]),
            order="channel_major",
            volume_shape=(lr, ap, si),
        )

    def encode_decoder_features(self, batch: dict[str, Any]):
        """Patch-embed stem + ViT tokens with gradients for decoder evaluation."""
        from eval.models.hlip.decoder_features import hlip_decoder_features

        return hlip_decoder_features(self, batch)

    def render_prompt(self, organ: str, prompt: str) -> str:
        """The prompt as the sentence the tower was trained on."""
        from hlip_experiment.texts import SENTENCE_PREFIX

        sentence = abn_prompts.organ_sentence(
            organ, abn_prompts.finding_of(organ, prompt)
        )
        return SENTENCE_PREFIX + sentence

    def render_disease_prompt(self, prompt: str) -> str:
        from hlip_experiment.texts import SENTENCE_PREFIX

        return SENTENCE_PREFIX + prompt

    @torch.inference_mode()
    def encode_text(self, prompts: Sequence[str]) -> torch.Tensor:
        key = tuple(prompts)
        cached = self._text_cache.get(key)
        if cached is not None:
            return cached
        tokens = self.model.tokenizer(list(prompts)).to(self.device)
        feat = self.model.clip.encode_text(tokens, normalize=True)
        self._text_cache[key] = feat
        return feat


    def vision_modules(self) -> tuple[torch.nn.Module, ...]:
        """The open_clip image tower; not its text tower."""
        return (self.model.clip.visual,)


def _size3(values: Sequence[int]) -> Size3:
    d, h, w = (int(v) for v in values)
    return (d, h, w)
