"""Shared adapter for a trained fvlm checkpoint."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import torch

from eval.harness.checkpoint import load_weights, resolve_adapter_checkpoint
from eval.contracts.dataset import StudySample
from eval.contracts.model import (
    CAP_ORGAN,
    CAP_TEXT,
    CAP_TOKENS,
    EncoderVLM,
    OrganFeatures,
    PreprocessedBatch,
    TokenFeatures,
    organ_presence,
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

CHECKPOINT_ENV = "FVLM_CHECKPOINT"

Size3 = tuple[int, int, int]


class FvlmCheckpointAdapter(DecoderFinetuneMixin, LabelSpaceMixin, EncoderVLM):
    """Black-box adapter around one trained ``fvlm.models.FvlmVLM`` module."""

    name: str = "fvlm"
    config: Path | str = ""
    run: str = ""
    checkpoint_file: str = "last.ckpt"
    organ_names: tuple[str, ...]
    capabilities = frozenset({CAP_ORGAN, CAP_TEXT, CAP_TOKENS})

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
        from fvlm.config import load_run_config
        from fvlm.models import build_vlm
        from shared.data import load_organ_set
        from shared.data.transforms import to_dense_tensors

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
            model=replace(run_cfg.model, mae_checkpoint="none"),
            training=replace(run_cfg.training, gradient_checkpointing=False),
        )
        self.run_config = run_cfg

        self.organ_set = load_organ_set(run_cfg.model.organ_map)
        self.organ_names = tuple(self.organ_set.names)

        self.model = build_vlm(run_cfg.model, run_cfg.training, list(self.organ_names))
        self._load_weights(self.checkpoint)
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        self.patch_size = _size3(self.model.patch_size)
        self.img_size = _size3(run_cfg.model.img_size)
        self.raster_order = "channel_major"
        self.logit_scale = float(self.model.loss_fn.logit_scale)
        self._transform = build_preprocessor(run_cfg)
        self._ts_to_dense = self.organ_set.ts_to_dense
        self._to_dense = to_dense_tensors
        self._text_cache: dict[tuple[str, ...], torch.Tensor] = {}

        logger.info(
            "%s: ckpt=%s img=%s patch=%s organs=%d logit_scale=%.3f",
            self.name,
            self.checkpoint,
            self.img_size,
            self.patch_size,
            len(self.organ_names),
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
        from fvlm.config import OUTPUTS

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
            raise ValueError(f"{self.name} requires a segmentation mask")
        data = self._preprocessor_for(sample)(sample.ct_path, sample.mask_path)
        if sample.label_space:
            image, seg = plain_image(data), raw_label_seg(data)
        else:
            tensors = self._to_dense(data, self._ts_to_dense)
            image, seg = tensors["image"], tensors["seg"]
        if image.ndim != 4:
            raise ValueError(f"expected image (1,D,H,W), got {tuple(image.shape)}")
        return PreprocessedBatch(
            study_id=sample.study_id,
            image=image.float(),
            seg=seg.to(torch.int16),
            token_order=None,
        )

    @torch.inference_mode()
    def encode_vision(self, batch: dict[str, Any]) -> OrganFeatures:
        levels = self.model.encode_vision(batch)
        flags = self.model.organ_flags(batch["seg"])
        present = organ_presence(batch["seg"], self.model.num_organs)
        batch_size = batch["seg"].shape[0]
        dim = int(self.model.readout.proj_dim)
        embeds = torch.zeros(
            batch_size,
            self.model.num_organs,
            dim,
            device=present.device,
            dtype=self.model.readout.projections[0].weight.dtype,
        )
        for organ_id in range(self.model.num_organs):
            studies = torch.where(present[:, organ_id])[0]
            feat, _ = self.model.readout.select(
                levels, flags, studies, organ_id, batch_size
            )
            embeds[:, organ_id] = feat
        return OrganFeatures(
            embeds=embeds, present=present, organ_names=self.organ_names
        )

    @torch.no_grad()
    def encode_tokens(self, batch: dict[str, Any]) -> TokenFeatures:
        from eval.harness.features import regular_token_features

        tokens, _ = self.model.encoder(batch["image"])
        spatial = tuple(int(v) for v in batch["image"].shape[2:])
        grid = tuple(
            int(s // p) for s, p in zip(spatial, self.patch_size, strict=True)
        )
        assert len(spatial) == 3 and len(grid) == 3
        return regular_token_features(
            tokens,
            grid,
            self.patch_size,
            order=self.raster_order,
            volume_shape=spatial,
        )

    def encode_decoder_features(self, batch: dict[str, Any]):
        """Patch-embed stem + ViT tokens with gradients for decoder evaluation."""
        from eval.models.fvlm.decoder_features import fvlm_decoder_features

        return fvlm_decoder_features(self, batch)

    def render_prompt(self, organ: str, prompt: str) -> str:
        """The prompt as the caption the tower was trained on."""
        return abn_prompts.organ_sentence(
            organ, abn_prompts.finding_of(organ, prompt)
        )

    @torch.inference_mode()
    def encode_text(self, prompts: Sequence[str]) -> torch.Tensor:
        key = tuple(prompts)
        cached = self._text_cache.get(key)
        if cached is not None:
            return cached
        feat = self.model.text_tower.encode(list(prompts), self.device)
        self._text_cache[key] = feat
        return feat


    def vision_modules(self) -> tuple[torch.nn.Module, ...]:
        """The ViT trunk and the per-organ readout; not the text tower."""
        return (self.model.encoder, self.model.readout)


def _size3(values: Sequence[int]) -> Size3:
    d, h, w = (int(v) for v in values)
    return (d, h, w)
