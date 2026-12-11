"""Evaluation adapter for an ag-vlm-v3 checkpoint."""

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

logger = logging.getLogger(__name__)

CHECKPOINT_ENV = "AG_VLM_V3_CHECKPOINT"

Size3 = tuple[int, int, int]


class AgVlmV3CheckpointAdapter(DecoderFinetuneMixin, LabelSpaceMixin, EncoderVLM):
    """Black-box adapter around one trained ``ag_vlm_v3`` module."""

    name: str = "ag_vlm_v3"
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
        from anatomy_guided.encoder.patch_embed import ADAPTIVE_EDGES
        from shared.data import load_organ_set
        from shared.data.transforms import to_dense_tensors

        self.device = torch.device(device)
        self.checkpoint, self.ckpt_tag = self._resolve_checkpoint(
            run if run is not None else self.run,
            checkpoint,
            ckpt=ckpt,
            checkpoint_dir=checkpoint_dir,
        )

        run_cfg = self._load_run_config(str(config or self.config))
        run_cfg = replace(
            run_cfg, training=replace(run_cfg.training, gradient_checkpointing=False)
        )
        self.run_config = run_cfg

        self.organ_set = load_organ_set(run_cfg.model.organ_map)
        self.organ_names = tuple(self.organ_set.names)

        self.model = self._build_module(run_cfg, list(self.organ_names))
        self._load_weights(self.checkpoint)
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        self.patch_size = _size3(self.model.patch_size)
        self.img_size = _size3(run_cfg.model.img_size)
        self.align_to = int(ADAPTIVE_EDGES[-1])
        self.logit_scale = float(
            self.model.loss_fn.logit_scale.exp().clamp(1.0, 100.0).item()
        )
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
    def _load_run_config(cls, path: str) -> Any:
        from ag_vlm_v3.config import load_run_config

        return load_run_config(path, [])

    @classmethod
    def _build_module(cls, run_cfg: Any, organ_names: list[str]) -> Any:
        from ag_vlm_v3.models import build_module

        return build_module(run_cfg, organ_names)

    @classmethod
    def _outputs(cls) -> Path:
        from ag_vlm_v3.config.paths import OUTPUTS

        return OUTPUTS

    @classmethod
    def _resolve_checkpoint(
        cls,
        run: str | None,
        override: Path | str | None,
        *,
        ckpt: str | None = None,
        checkpoint_dir: Path | str | None = None,
    ) -> tuple[Path, str]:
        return resolve_adapter_checkpoint(
            run,
            outputs=cls._outputs(),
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
        batch = {**batch, **self._align(batch)}
        tokens, weights = self.model.encode_vision_with_masks(batch)
        present = organ_presence(batch["seg"], self.model.num_organs)
        dim = int(self.model.readout.projections[0].out_features)
        embeds = torch.zeros(
            present.shape[0], self.model.num_organs, dim, device=present.device
        )
        for organ_id in range(self.model.num_organs):
            studies = torch.where(present[:, organ_id])[0]
            if studies.numel() == 0:
                continue
            embeds[studies, organ_id] = self.model.readout.weight(
                tokens, weights, studies, organ_id
            )
        return OrganFeatures(
            embeds=embeds,
            present=present,
            organ_names=self.organ_names,
        )

    @torch.inference_mode()
    def encode_tokens(self, batch: dict[str, Any]) -> TokenFeatures:
        """The adaptive partition's tokens, with each token's voxel box."""
        from eval.models.ag_vlm_v3.dense import ag_token_features

        padded = {**batch, **self._align(batch)}
        return ag_token_features(self.model, padded)

    def encode_decoder_features(self, batch: dict[str, Any]):
        """Stem grid + trunk tokens with gradients for decoder evaluation."""
        from eval.models.ag_vlm_v3.decoder_features import ag_decoder_features

        padded = {**batch, **self._align(batch)}
        return ag_decoder_features(self.model, padded)

    def align_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Image and seg padded to the v3 partitionable extent."""
        return self._align(batch)

    @torch.inference_mode()
    def encode_text(self, prompts: Sequence[str]) -> torch.Tensor:
        key = tuple(prompts)
        cached = self._text_cache.get(key)
        if cached is not None:
            return cached
        feat = self.model.text_tower.encode(
            list(prompts), self.device, requires_grad=False
        )
        self._text_cache[key] = feat
        return feat

    def vision_modules(self) -> tuple[torch.nn.Module, ...]:
        """Stem, mask head, token head, trunk and organ readout."""
        modules: list[torch.nn.Module] = [
            self.model.stem,
            self.model.mask_head,
            self.model.encoder,
            self.model.readout,
        ]
        if self.model.use_token_head:
            modules.append(self.model.token_head)
        return tuple(modules)

    def _align(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Image and seg padded to a partitionable extent."""
        from shared.data import padded_batch

        samples = [
            {"image": image, "seg": seg}
            for image, seg in zip(batch["image"], batch["seg"], strict=True)
        ]
        return {
            "image": padded_batch(samples, "image", value=0.0, align=self.align_to),
            "seg": padded_batch(samples, "seg", value=0, align=self.align_to),
        }


def _size3(values: Sequence[int]) -> Size3:
    d, h, w = (int(v) for v in values)
    return (d, h, w)
