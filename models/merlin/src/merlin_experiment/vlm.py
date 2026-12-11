"""``MerlinVLM``: upstream MerlinArchitecture on the project's cohort."""

from __future__ import annotations

from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .build import build_architecture
from .config.schema import ModelConfig, TrainConfig
from .loss import InfoNCELoss
from .prepare import prepare_volumes
from .sections import section_for
from .texts import study_reports

__all__ = ["MerlinVLM", "build_vlm"]


class MerlinVLM(pl.LightningModule):
    """Upstream MerlinArchitecture and InfoNCE on this project's cohort."""

    def __init__(
        self,
        architecture: torch.nn.Module,
        *,
        merlin_size: tuple[int, int, int],
        split_reports: bool,
        split_every_other_batch: bool,
        ehr_loss_weight: float,
        learning_rate: float = 1e-5,
        min_lr: float = 0.0,
        warmup_steps: int = 0,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.999),
        clip_grad_norm: float = 0.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(
            {
                "merlin_size": list(merlin_size),
                "split_reports": split_reports,
                "split_every_other_batch": split_every_other_batch,
                "ehr_loss_weight": ehr_loss_weight,
                "learning_rate": learning_rate,
                "min_lr": min_lr,
                "warmup_steps": warmup_steps,
                "weight_decay": weight_decay,
                "betas": list(betas),
                "clip_grad_norm": clip_grad_norm,
            }
        )
        self.model = architecture
        self.criterion = InfoNCELoss()
        self.merlin_size = merlin_size
        self.split_reports = split_reports
        self.split_every_other_batch = split_every_other_batch
        self.ehr_loss_weight = ehr_loss_weight
        self.learning_rate = learning_rate
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.weight_decay = weight_decay
        self.betas = betas
        self.clip_grad_norm = clip_grad_norm
        self._logged_batch = False
        self._logged_section_epoch = -1

    def prepare_image(self, batch: dict[str, Any]) -> torch.Tensor:
        """Stem ``(B, 1, LR, AP, SI)`` -> Merlin's ROI in the same axes."""
        images = prepare_volumes(batch["image"], merlin_size=self.merlin_size)
        if not self._logged_batch:
            self._logged_batch = True
            print(
                f"[BATCH] stem={tuple(batch['image'].shape[2:])} "
                f"merlin={self.merlin_size} "
                f"prepared={tuple(images.shape)} "
                f"studies={batch['image'].shape[0]}",
                flush=True,
            )
        return images

    def _use_split(self, batch_idx: int) -> bool:
        if not self.split_reports:
            return False
        if not self.training:
            return False
        if not self.split_every_other_batch:
            return True
        return batch_idx % 2 == 0

    def forward(self, batch: dict[str, Any], batch_idx: int = 0) -> dict[str, Any]:
        images = self.prepare_image(batch)
        reports = study_reports(
            batch, split=self._use_split(batch_idx), batch_idx=batch_idx
        )

        image_features, ehr_logits = self.model.encode_image(images)
        text_features = self.model.encode_text(reports)

        if image_features.ndim == 1:
            image_features = image_features.unsqueeze(0)
        if text_features.ndim == 1:
            text_features = text_features.unsqueeze(0)

        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)

        clip_loss = self.criterion(
            image_features, text_features, self.model.logit_scale
        )

        ehr_loss = image_features.new_zeros(())
        if self.ehr_loss_weight > 0:
            phenotypes = batch.get("phenotypes")
            if phenotypes is None:
                raise ValueError(
                    "model.ehr_loss_weight > 0 but batch has no 'phenotypes' "
                    "multi-hot labels"
                )
            targets = phenotypes.to(device=ehr_logits.device, dtype=ehr_logits.dtype)
            ehr_loss = F.binary_cross_entropy_with_logits(ehr_logits, targets)

        loss = clip_loss + self.ehr_loss_weight * ehr_loss
        return {
            "loss": loss,
            "clip_loss": clip_loss.detach(),
            "ehr_loss": ehr_loss.detach(),
            "logit_scale": self.model.logit_scale.detach().exp(),
            "image_features": image_features,
            "text_features": text_features,
        }

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        if self._use_split(batch_idx) and self.current_epoch != self._logged_section_epoch:
            self._logged_section_epoch = self.current_epoch
            print(
                f"[TEXT] epoch={self.current_epoch} "
                f"section={section_for(batch_idx)}",
                flush=True,
            )
        outputs = self._forward_guarded(batch, batch_idx)
        self.log_outputs(outputs, prefix="train", on_step=True)
        return outputs["loss"]

    def validation_step(
        self, batch: dict[str, Any], batch_idx: int
    ) -> dict[str, Any]:
        outputs = self._forward_guarded(batch, batch_idx)
        self.log_outputs(outputs, prefix="val", on_step=False)
        return outputs

    def _forward_guarded(
        self, batch: dict[str, Any], batch_idx: int
    ) -> dict[str, Any]:
        try:
            return self.forward(batch, batch_idx)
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
        for key in ("clip_loss", "ehr_loss", "logit_scale"):
            self.log(
                f"{prefix}_{key}",
                outputs[key],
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

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = AdamW(
            self.parameters(),
            lr=self.learning_rate,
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
                    start_factor=max(1e-6 / self.learning_rate, 1e-8),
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


def build_vlm(model_cfg: ModelConfig, train_cfg: TrainConfig) -> MerlinVLM:
    """Assemble the Lightning module from the ``model`` and ``training`` sections."""
    architecture = build_architecture(model_cfg)
    return MerlinVLM(
        architecture,
        merlin_size=model_cfg.merlin_size,
        split_reports=model_cfg.split_reports,
        split_every_other_batch=model_cfg.split_every_other_batch,
        ehr_loss_weight=model_cfg.ehr_loss_weight,
        learning_rate=train_cfg.learning_rate,
        min_lr=train_cfg.min_lr,
        warmup_steps=train_cfg.warmup_steps,
        weight_decay=train_cfg.weight_decay,
        betas=train_cfg.betas,
        clip_grad_norm=train_cfg.clip_grad_norm,
    )
