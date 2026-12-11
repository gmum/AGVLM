"""``HlipVLM``: the upstream model, trained on the project's cohort."""

from __future__ import annotations

import math
from typing import Any

import pytorch_lightning as pl
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .config.schema import ModelConfig, TrainConfig
from .loss import DualClipLoss
from .openclip import build_open_clip, imagenet_affine
from .optim import build_adamw
from .texts import study_texts

__all__ = ["HlipVLM", "build_vlm"]

NUM_PREFIX_VIEWS = 2

WARMUP_START_FACTOR = 1e-8


class HlipVLM(pl.LightningModule):
    """Upstream's encoder and objective, on this project's cohort."""

    def __init__(
        self,
        clip: torch.nn.Module,
        tokenizer: Any,
        learning_rate: float = 1e-5,
        min_lr: float = 0.0,
        warmup_steps: int = 1000,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(
            {
                "learning_rate": learning_rate,
                "min_lr": min_lr,
                "warmup_steps": warmup_steps,
                "weight_decay": weight_decay,
                "betas": list(betas),
                "eps": eps,
            }
        )

        self.clip = clip
        self.tokenizer = tokenizer
        self.loss_fn = DualClipLoss()
        self._logged_batch = False

        mean, std = imagenet_affine()
        self.register_buffer("image_mean", mean)
        self.register_buffer("image_std", std)

        self.learning_rate = learning_rate
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.weight_decay = weight_decay
        self.betas = betas
        self.eps = eps


    def prepare_image(self, batch: dict[str, Any]) -> torch.Tensor:
        """``(B, 1, D, H, W)`` in [0, 1] -> ``(B, 1, 1, S, P, L)`` for the encoder."""
        image = (batch["image"] - self.image_mean) / self.image_std
        image = image.permute(0, 1, 4, 3, 2)
        image = image.unsqueeze(1)
        if not self._logged_batch:
            self._logged_batch = True
            embed = self.clip.visual.trunk.patch_embed
            print(
                f"[BATCH] volume={tuple(batch['image'].shape[2:])} "
                f"patch={tuple(embed.proj.kernel_size)} "
                f"declared_grid={tuple(embed.grid_size)} "
                f"studies={batch['image'].shape[0]}",
                flush=True,
            )
        return image

    def tokenize(self, batch: dict[str, Any]) -> torch.Tensor:
        """``(2B, context_length)``: the batch's sentences, then its reports."""
        texts = study_texts(batch, shuffle=self.training)
        tokens = self.tokenizer(texts.sentences + texts.reports)
        return tokens.to(next(self.parameters()).device)


    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        out = self.clip(image=self.prepare_image(batch), text=self.tokenize(batch))
        image_features = out["image_features"]
        if image_features.shape[1] != NUM_PREFIX_VIEWS:
            raise RuntimeError(
                f"expected {NUM_PREFIX_VIEWS} prefix views from the encoder, got "
                f"{image_features.shape[1]}; model.variant names a config whose "
                "scan view is not the dual one this objective contrasts"
            )
        return self.loss_fn(
            image_features,
            out["text_features"],
            out["logit_scale"],
            out["logit_bias"],
        )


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
        """Forward, reporting memory if CUDA runs out."""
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
        """Log the loss per step as well as per epoch, and monitors per epoch."""
        self.log(
            f"{prefix}_loss",
            outputs["loss"],
            prog_bar=True,
            sync_dist=True,
            on_step=on_step,
            on_epoch=True,
        )
        for key, value in outputs.items():
            if key == "loss" or not isinstance(value, int | float | torch.Tensor):
                continue
            self.log(
                f"{prefix}_{key}",
                value,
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
            )


    def on_train_batch_end(
        self, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        """Bound the two temperatures, as upstream does after every step."""
        with torch.no_grad():
            for name in ("logit_scale", "logit_bias"):
                value = getattr(self.clip, name, None)
                if value is not None:
                    value.clamp_(0.0, math.log(100.0))

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = build_adamw(
            self,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=self.betas,
            eps=self.eps,
        )
        warmup_steps = max(int(self.warmup_steps), 1)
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
                    T_max=max(self._total_steps() - warmup_steps, 1),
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
        """Total optimizer steps; only known once a trainer is attached."""
        steps = getattr(self.trainer, "estimated_stepping_batches", None)
        if steps is None or int(steps) <= 0:
            return max(self.warmup_steps * 20, 1000)
        return int(steps)


def build_vlm(
    model_cfg: ModelConfig, train_cfg: TrainConfig, *, pretrained: bool = True
) -> HlipVLM:
    """Assemble the model from the ``model`` and ``training`` sections."""
    clip, tokenizer = build_open_clip(model_cfg, train_cfg, pretrained=pretrained)
    return HlipVLM(
        clip=clip,
        tokenizer=tokenizer,
        learning_rate=train_cfg.learning_rate,
        min_lr=train_cfg.min_lr,
        warmup_steps=train_cfg.warmup_steps,
        weight_decay=train_cfg.weight_decay,
        betas=train_cfg.betas,
        eps=train_cfg.eps,
    )
