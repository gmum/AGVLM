"""Shared adapter for a trained spectre checkpoint."""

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

CHECKPOINT_ENV = "SPECTRE_CHECKPOINT"

Size3 = tuple[int, int, int]


class SpectreCheckpointAdapter(DecoderFinetuneMixin, LabelSpaceMixin, EncoderVLM):
    """Black-box adapter around one trained ``spectre_experiment.SpectreVLM``."""

    name: str = "spectre"
    config: Path | str = ""
    run: str = ""
    checkpoint_file: str = "last.ckpt"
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
        from spectre_experiment.config import load_run_config
        from spectre_experiment.vlm import build_vlm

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
        self.crop_size = _size3(run_cfg.model.crop_size)
        self.logit_scale = float(self.model.criterion.t.exp())
        self._transform = build_preprocessor(run_cfg)
        self._text_cache: dict[tuple[str, ...], torch.Tensor] = {}

        logger.info(
            "%s: ckpt=%s img=%s crop=%s architecture=%s logit_scale=%.3f",
            self.name,
            self.checkpoint,
            self.img_size,
            self.crop_size,
            run_cfg.model.architecture,
            self.logit_scale,
        )

    @classmethod
    def _resolve_checkpoint(
        cls,
        run: str | None,
        override: Path | str | None,
        *,
        ckpt: str | None = None,
        checkpoint_dir: Path | str | None = None,
    ) -> tuple[Path, str]:
        from spectre_experiment.config.paths import OUTPUTS

        return resolve_adapter_checkpoint(
            run,
            outputs=OUTPUTS,
            env_name=CHECKPOINT_ENV,
            override=override,
            ckpt=ckpt,
            default_file=cls.checkpoint_file,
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
        if seg is not None:
            from spectre_experiment.prepare import canvas_size, pad_to_canvas

            canvas = canvas_size(
                self.model.image_grid_size, self.crop_size
            )
            image = pad_to_canvas(image, canvas)
            seg = pad_to_canvas(
                seg.unsqueeze(0).float(), canvas, value=0.0
            ).to(torch.int16)[0]
        return PreprocessedBatch(
            study_id=sample.study_id, image=image.float(), seg=seg
        )

    @torch.inference_mode()
    def encode_vision(self, batch: dict[str, Any]) -> ScanFeatures:
        return ScanFeatures(embeds=self.model.encode_image(batch))

    @torch.inference_mode()
    def encode_tokens(self, batch: dict[str, Any]) -> TokenFeatures:
        """One token per SPECTRE crop window on the canvas."""
        from eval.models.spectre.decoder_features import spectre_decoder_features

        return spectre_decoder_features(self, batch).tokens

    def encode_decoder_features(self, batch: dict[str, Any]):
        """Crop patch-grid stem + crop CLS tokens for decoder evaluation."""
        from eval.models.spectre.decoder_features import spectre_decoder_features

        return spectre_decoder_features(self, batch)

    def render_prompt(self, organ: str, prompt: str) -> str:
        """The prompt as the report the tower was trained on."""
        from spectre_experiment.texts import FINDINGS_PREFIX

        sentence = abn_prompts.organ_sentence(
            organ, abn_prompts.finding_of(organ, prompt)
        )
        return FINDINGS_PREFIX + sentence

    def render_disease_prompt(self, prompt: str) -> str:
        from spectre_experiment.texts import FINDINGS_PREFIX

        return FINDINGS_PREFIX + prompt

    @torch.inference_mode()
    def encode_text(self, prompts: Sequence[str]) -> torch.Tensor:
        key = tuple(prompts)
        cached = self._text_cache.get(key)
        if cached is not None:
            return cached
        feat = self.model.encode_text(list(prompts))
        self._text_cache[key] = feat
        return feat

    def vision_modules(self) -> tuple[torch.nn.Module, ...]:
        """The SigLIP image backbone, combiner and image projection head."""
        modules = (
            self.model.siglip.backbone_image,
            self.model.siglip.feature_comb_image,
            self.model.siglip.projection_image,
        )
        return tuple(
            module for module in modules if isinstance(module, torch.nn.Module)
        )


def _size3(values: Sequence[int]) -> Size3:
    d, h, w = (int(v) for v in values)
    return (d, h, w)
