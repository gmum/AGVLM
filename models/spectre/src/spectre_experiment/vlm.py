"""``SpectreVLM``: upstream SigLIP on the project's cohort."""

from __future__ import annotations

from typing import Any

import pytorch_lightning as pl
import torch
from spectre.utils import get_param_groups_with_decay, last_token_pool
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .build import SpectreBundle, build_siglip
from .config.schema import ModelConfig, TrainConfig
from .prepare import prepare_volumes
from .texts import study_reports

__all__ = ["SpectreVLM", "build_vlm"]


def _pool_image_embeddings(
    siglip: Any,
    images: torch.Tensor,
    image_grid_size: tuple[int, int, int],
) -> torch.Tensor:
    """The image half of upstream ``SigLIP.forward``, returned pre-projection-norm."""
    batch, crops, channels, height, width, depth = images.shape
    flat = images.view(batch * crops, channels, height, width, depth)
    tokens = siglip.backbone_image(flat)
    tokens = tokens.view(batch, crops, tokens.shape[1], -1)
    pooled = torch.cat(
        [tokens[:, :, 0, :], tokens[:, :, 1:, :].mean(dim=2)],
        dim=2,
    )
    if siglip.feature_comb_image is not None:
        pooled = siglip.feature_comb_image(pooled, grid_size=image_grid_size)
        pooled = torch.cat(
            [pooled[:, 0, :], pooled[:, 1:, :].mean(dim=1)],
            dim=1,
        )
    else:
        pooled = pooled.max(dim=1).values
    return siglip.projection_image(pooled)


def _pool_text_embeddings(
    siglip: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """The text half of upstream ``SigLIP.forward``."""
    hidden = siglip.backbone_text(
        input_ids=input_ids, attention_mask=attention_mask
    )
    return siglip.projection_text(
        last_token_pool(hidden.last_hidden_state, attention_mask)
    )


class SpectreVLM(pl.LightningModule):
    """Upstream SigLIP with the paper's SigLIP normalisation on the shared cohort."""

    def __init__(
        self,
        bundle: SpectreBundle,
        *,
        crop_size: tuple[int, int, int],
        image_grid_size: tuple[int, int, int],
        max_txt_len: int,
        drop_prob: float,
        learning_rate: float = 1e-4,
        min_lr: float = 1e-6,
        warmup_steps: int = 1000,
        weight_decay: float = 0.05,
        betas: tuple[float, float] = (0.9, 0.999),
        llrd_factor: float = 1.0,
        freeze_backbone_epochs: int = 0,
        clip_grad_norm: float = 1.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(
            {
                "crop_size": list(crop_size),
                "image_grid_size": list(image_grid_size),
                "max_txt_len": max_txt_len,
                "drop_prob": drop_prob,
                "learning_rate": learning_rate,
                "min_lr": min_lr,
                "warmup_steps": warmup_steps,
                "weight_decay": weight_decay,
                "betas": list(betas),
                "llrd_factor": llrd_factor,
                "freeze_backbone_epochs": freeze_backbone_epochs,
                "clip_grad_norm": clip_grad_norm,
            }
        )
        self.siglip = bundle.model
        self.criterion = bundle.criterion
        self.tokenizer = bundle.tokenizer
        self.crop_size = crop_size
        self.image_grid_size = image_grid_size
        self.max_txt_len = max_txt_len
        self.drop_prob = drop_prob
        self.learning_rate = learning_rate
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.weight_decay = weight_decay
        self.betas = betas
        self.llrd_factor = llrd_factor
        self.freeze_backbone_epochs = freeze_backbone_epochs
        self.clip_grad_norm = clip_grad_norm
        self._logged_batch = False
        self.automatic_optimization = True

    def prepare_image(self, batch: dict[str, Any]) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Stem ``(B, 1, D, H, W)`` -> SPECTRE crops ``(B, N, 1, cH, cW, cD)``."""
        images, grid = prepare_volumes(
            batch["image"],
            crop_size=self.crop_size,
            grid_size=self.image_grid_size,
        )
        trainer = getattr(self, "_trainer", None)
        rank = getattr(trainer, "global_rank", 0) or 0
        if not self._logged_batch and rank == 0:
            self._logged_batch = True
            print(
                f"[BATCH] volume={tuple(batch['image'].shape[2:])} "
                f"crop={self.crop_size} grid={grid} "
                f"crops={images.shape[1]} studies={batch['image'].shape[0]}",
                flush=True,
            )
        return images, grid

    def tokenize(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """Report strings -> ``input_ids`` / ``attention_mask`` on the module device."""
        drop_prob = self.drop_prob if self.training else 0.0
        reports = study_reports(batch, drop_prob=drop_prob)
        encoded = self.tokenizer(
            reports,
            add_special_tokens=True,
            padding=True,
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        )
        device = next(self.parameters()).device
        return (
            encoded["input_ids"].to(device),
            encoded["attention_mask"].to(device),
        )

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        images, grid = self.prepare_image(batch)
        input_ids, attention_mask = self.tokenize(batch)
        image_embeddings, text_embeddings = self.siglip(
            images=images,
            text_tokens=input_ids,
            image_grid_size=grid,
            attention_mask=attention_mask,
        )
        loss, details = self.criterion(
            image_embeddings,
            text_embeddings,
            return_details=True,
        )
        return {
            "loss": loss,
            "pos_loss": details["pos_loss"],
            "neg_loss": details["neg_loss"],
            "temperature": self.criterion.t.detach(),
            "bias": self.criterion.b.detach(),
            "image_embeddings": image_embeddings,
            "text_embeddings": text_embeddings,
        }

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
        for key in ("pos_loss", "neg_loss", "temperature", "bias"):
            value = outputs.get(key)
            if value is None:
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
                reduce_fx="max",
                on_step=True,
                on_epoch=True,
            )

    def on_after_backward(self) -> None:
        epoch = int(self.current_epoch)
        if 0 < self.freeze_backbone_epochs > epoch:
            for name, param in self.siglip.named_parameters():
                if "backbone_image" in name and param.grad is not None:
                    param.grad = None
        self.siglip.projection_image.cancel_last_layer_gradients(epoch)
        self.siglip.projection_text.cancel_last_layer_gradients(epoch)

    def configure_optimizers(self) -> dict[str, Any]:
        raw_groups = get_param_groups_with_decay(
            self.siglip,
            llrd_factor=self.llrd_factor,
            patch_embed_lr_mult=0.2,
            lora_lr_factor=1.0,
        )
        raw_groups += get_param_groups_with_decay(self.criterion)
        param_groups = []
        for group in raw_groups:
            params = group["params"]
            if isinstance(params, torch.Tensor):
                params = [params]
            param_groups.append(
                {
                    "params": params,
                    "lr": self.learning_rate * float(group.get("lr_mult", 1.0)),
                    "weight_decay": self.weight_decay
                    * float(group.get("wd_mult", 1.0)),
                }
            )
        optimizer = AdamW(
            param_groups,
            lr=self.learning_rate,
            betas=self.betas,
            weight_decay=self.weight_decay,
        )
        warmup_steps = max(int(self.warmup_steps), 1)
        scheduler = SequentialLR(
            optimizer,
            schedulers=[
                LinearLR(
                    optimizer,
                    start_factor=max(1e-6 / self.learning_rate, 1e-8),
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
        steps = getattr(self.trainer, "estimated_stepping_batches", None)
        if steps is None or int(steps) <= 0:
            return max(self.warmup_steps * 20, 1000)
        return int(steps)

    @torch.inference_mode()
    def encode_image(self, batch: dict[str, Any]) -> torch.Tensor:
        """L2-normalised study embeddings for the eval harness."""
        images, grid = self.prepare_image(batch)
        embeds = _pool_image_embeddings(self.siglip, images, grid)
        return torch.nn.functional.normalize(embeds, p=2, dim=-1)

    @torch.inference_mode()
    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        """L2-normalised text embeddings for the eval harness."""
        device = next(self.parameters()).device
        encoded = self.tokenizer(
            list(prompts),
            add_special_tokens=True,
            padding=True,
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        )
        embeds = _pool_text_embeddings(
            self.siglip,
            encoded["input_ids"].to(device),
            encoded["attention_mask"].to(device),
        )
        return torch.nn.functional.normalize(embeds, p=2, dim=-1)


def build_vlm(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    *,
    pretrained: bool = True,
) -> SpectreVLM:
    """Assemble the Lightning module from the ``model`` and ``training`` sections."""
    bundle = build_siglip(model_cfg, train_cfg, pretrained=pretrained)
    return SpectreVLM(
        bundle,
        crop_size=tuple(int(v) for v in model_cfg.crop_size),
        image_grid_size=tuple(int(v) for v in model_cfg.image_grid_size),
        max_txt_len=model_cfg.max_txt_len,
        drop_prob=model_cfg.drop_prob,
        learning_rate=train_cfg.learning_rate,
        min_lr=train_cfg.min_lr,
        warmup_steps=train_cfg.warmup_steps,
        weight_decay=train_cfg.weight_decay,
        betas=tuple(train_cfg.betas),
        llrd_factor=train_cfg.llrd_factor,
        freeze_backbone_epochs=train_cfg.freeze_backbone_epochs,
        clip_grad_norm=train_cfg.clip_grad_norm,
    )
