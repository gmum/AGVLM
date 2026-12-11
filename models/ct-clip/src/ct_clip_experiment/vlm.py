"""``CtClipVLM``: upstream CTCLIP on the project's cohort."""

from __future__ import annotations

import contextlib
import io
from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .build import build_clip
from .checkpointing import enable_block_checkpointing
from .config.schema import ModelConfig, TrainConfig
from .optim import build_optimizer
from .prepare import prepare_volumes
from .texts import study_reports

__all__ = ["CtClipVLM", "build_vlm"]

WARMUP_START_FACTOR = 1e-8


class CtClipVLM(pl.LightningModule):
    """Upstream CTCLIP trained under the shared contract."""

    def __init__(
        self,
        clip,
        tokenizer,
        *,
        img_size: tuple[int, int, int],
        patch_size: tuple[int, int, int],
        max_txt_len: int,
        learning_rate: float = 1.25e-6,
        min_lr: float = 0.0,
        warmup_steps: int = 0,
        weight_decay: float = 0.0,
        betas: tuple[float, float] = (0.9, 0.99),
        clip_grad_norm: float = 0.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(
            {
                "img_size": list(img_size),
                "patch_size": list(patch_size),
                "max_txt_len": max_txt_len,
                "learning_rate": learning_rate,
                "min_lr": min_lr,
                "warmup_steps": warmup_steps,
                "weight_decay": weight_decay,
                "betas": list(betas),
                "clip_grad_norm": clip_grad_norm,
            }
        )
        self.clip = clip
        self.tokenizer = tokenizer
        self.img_size = img_size
        self.patch_size = patch_size
        self.max_txt_len = max_txt_len
        self.learning_rate = learning_rate
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.weight_decay = weight_decay
        self.betas = betas
        self.clip_grad_norm = clip_grad_norm
        self._logged_batch = False

    def prepare_image(self, batch: dict[str, Any]) -> torch.Tensor:
        """Stem ``(B, 1, LR, AP, SI)`` -> CT-ViT ``(B, 1, SI, LR, AP)``."""
        videos = prepare_volumes(batch["image"], self.img_size)
        trainer = getattr(self, "_trainer", None)
        rank = getattr(trainer, "global_rank", 0) or 0
        if not self._logged_batch and rank == 0:
            self._logged_batch = True
            print(
                f"[BATCH] volume={tuple(batch['image'].shape[2:])} "
                f"fov={self.img_size} patch={self.patch_size} "
                f"video={tuple(videos.shape)} studies={videos.shape[0]}",
                flush=True,
            )
        return videos

    def tokenize(self, batch: dict[str, Any]):
        """Report strings -> CXR-BERT ids and attention mask on the module device."""
        reports = study_reports(batch)
        encoded = self.tokenizer(
            reports,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
        )
        return encoded.to(next(self.parameters()).device)

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        videos = self.prepare_image(batch)
        text = self.tokenize(batch)
        with contextlib.redirect_stdout(io.StringIO()):
            loss = self.clip(text, videos, videos.device, return_loss=True)
        return {
            "loss": loss,
            "logit_scale": self.clip.temperature.detach().exp(),
        }

    @torch.inference_mode()
    def encode_image(self, batch: dict[str, Any]) -> torch.Tensor:
        """The image half of upstream's forward, returned L2-normalised."""
        videos = self.prepare_image(batch)
        tokens = self.clip.visual_transformer(videos, return_encoded_tokens=True)
        pooled = tokens.mean(dim=1)
        flat = pooled.view(pooled.shape[0], -1)
        return F.normalize(self.clip.to_visual_latent(flat), dim=-1)

    @torch.inference_mode()
    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        """The text half of upstream's forward, returned L2-normalised."""
        encoded = self.tokenizer(
            list(prompts),
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
        ).to(next(self.parameters()).device)
        hidden = self.clip.text_transformer(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
        )[0]
        return F.normalize(self.clip.to_text_latent(hidden[:, 0, :]), dim=-1)

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        outputs = self._forward_guarded(batch)
        self.log_outputs(outputs, prefix="train", on_step=True)
        return outputs["loss"]

    def validation_step(
        self, batch: dict[str, Any], batch_idx: int
    ) -> dict[str, Any]:
        outputs = self._forward_guarded(batch)
        self.log_outputs(outputs, prefix="val", on_step=False)
        return outputs

    def _forward_guarded(self, batch: dict[str, Any]) -> dict[str, Any]:
        try:
            return self.forward(batch)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(
                f"[MEM] CUDA-OOM in forward; peak allocated "
                f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                flush=True,
            )
            raise

    def log_outputs(
        self, outputs: dict[str, Any], prefix: str, on_step: bool
    ) -> None:
        self.log(
            f"{prefix}_loss",
            outputs["loss"],
            prog_bar=True,
            sync_dist=True,
            on_step=on_step,
            on_epoch=True,
        )
        self.log(
            f"{prefix}_logit_scale",
            outputs["logit_scale"],
            sync_dist=True,
            on_step=False,
            on_epoch=True,
        )
        if prefix == "train" and torch.cuda.is_available():
            self.log(
                "peak_alloc_gb",
                torch.cuda.max_memory_allocated() / 2**30,
                prog_bar=True,
                sync_dist=True,
                reduce_fx="max",
                on_step=True,
                on_epoch=True,
            )

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = build_optimizer(
            self.parameters(),
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=self.betas,
        )
        total = self._total_steps()
        warmup_steps = max(int(self.warmup_steps), 0)
        if warmup_steps <= 0:
            scheduler = CosineAnnealingLR(
                optimizer, T_max=max(total, 1), eta_min=self.min_lr
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
            }

        scheduler = SequentialLR(
            optimizer,
            schedulers=[
                LinearLR(
                    optimizer,
                    start_factor=WARMUP_START_FACTOR,
                    total_iters=warmup_steps,
                ),
                CosineAnnealingLR(
                    optimizer,
                    T_max=max(total - warmup_steps, 1),
                    eta_min=self.min_lr,
                ),
            ],
            milestones=[warmup_steps],
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def _total_steps(self) -> int:
        steps = getattr(self.trainer, "estimated_stepping_batches", None)
        if steps is None or int(steps) <= 0:
            return max(self.warmup_steps * 20, 1000)
        return int(steps)


def build_vlm(model_cfg: ModelConfig, train_cfg: TrainConfig) -> CtClipVLM:
    """Assemble the Lightning module from the ``model`` and ``training`` sections."""
    clip = build_clip(model_cfg)
    if train_cfg.gradient_checkpointing:
        enable_block_checkpointing(clip.visual_transformer)
    return CtClipVLM(
        clip,
        clip.tokenizer,
        img_size=model_cfg.img_size,
        patch_size=model_cfg.patch_size,
        max_txt_len=model_cfg.max_txt_len,
        learning_rate=train_cfg.learning_rate,
        min_lr=train_cfg.min_lr,
        warmup_steps=train_cfg.warmup_steps,
        weight_decay=train_cfg.weight_decay,
        betas=train_cfg.betas,
        clip_grad_norm=train_cfg.clip_grad_norm,
    )
