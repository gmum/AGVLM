"""``FvlmVLM``: the upstream model, trained on the project's cohort."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytorch_lightning as pl
import torch
import torch.distributed as dist
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from ..config.schema import ModelConfig, TrainConfig
from ..encoder import FvlmEncoder
from .flags import intact_organ_mask, token_flags
from .loss import ContrastiveLoss
from .readout import OrganReadout
from .text import TextTower, caption_hashes, prepare_caption

__all__ = ["FvlmVLM", "OrganItem", "build_vlm"]

Size3 = tuple[int, int, int]


@dataclass
class OrganItem:
    """One organ's work in one batch: which studies, what they said, what to contrast."""

    organ_id: int
    name: str
    studies: torch.Tensor
    texts: list[str]
    normal: torch.Tensor
    valid: torch.Tensor
    image_feat: torch.Tensor
    text_feat: torch.Tensor | None = field(default=None)
    caption_hash: torch.Tensor | None = field(default=None)


class FvlmVLM(pl.LightningModule):
    """The ViT trunk and the CXR-BERT tower, aligned per organ with InfoNCE."""

    def __init__(
        self,
        organ_names: list[str],
        encoder: FvlmEncoder,
        text_tower: TextTower,
        learning_rate: float = 1e-4,
        min_lr: float = 1e-6,
        warmup_steps: int = 1000,
        weight_decay: float = 0.05,
        learnable_temperature: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(
            {
                "learning_rate": learning_rate,
                "min_lr": min_lr,
                "warmup_steps": warmup_steps,
                "weight_decay": weight_decay,
                "learnable_temperature": learnable_temperature,
                "num_organs": len(organ_names),
            }
        )

        self.organ_names = list(organ_names)
        self.num_organs = len(self.organ_names)
        self.encoder = encoder
        self.text_tower = text_tower
        self.patch_size: Size3 = encoder.patch_size

        self.learning_rate = learning_rate
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.weight_decay = weight_decay

        self.readout = OrganReadout(
            num_organs=self.num_organs,
            hidden_dim=encoder.embed_dim,
            proj_dim=text_tower.proj.out_features,
        )
        self.loss_fn = ContrastiveLoss(learnable=learnable_temperature)
        self._logged_batch = False


    def encode_vision(self, batch: dict[str, Any]) -> list[torch.Tensor]:
        """``(B, 1, D, H, W)`` -> the tapped feature levels, deepest last."""
        _, levels = self.encoder(batch["image"])
        if not self._logged_batch:
            self._logged_batch = True
            volume = batch["image"].shape[2:]
            grid = tuple(
                extent // patch
                for extent, patch in zip(volume, self.patch_size, strict=True)
            )
            print(
                f"[BATCH] grid={grid} tokens={levels[-1].shape[1]} "
                f"studies={batch['image'].shape[0]}",
                flush=True,
            )
        return levels

    def organ_flags(self, segs: torch.Tensor) -> torch.Tensor:
        """``(B, O, L)`` hard ground-truth token membership, in token order."""
        return token_flags(segs, self.patch_size, self.num_organs)


    def losses(
        self, batch: dict[str, Any], levels: list[torch.Tensor]
    ) -> dict[str, Any]:
        """Per-organ InfoNCE and their sum, plus the monitor scalars."""
        items = self.collect_items(batch, levels)
        self.encode_texts(items, next(self.parameters()).device)

        per_organ: dict[str, torch.Tensor] = {}
        skipped: list[str] = []
        for item in items:
            loss = self.loss_fn(
                item.image_feat,
                item.text_feat,
                item.normal,
                item.valid,
                item.caption_hash,
            )
            if loss is None:
                skipped.append(item.name)
                continue
            per_organ[item.name] = loss

        total = self._sum(per_organ)
        return {
            "loss": total,
            "organ_wise_losses": per_organ,
            "organ_loss": self._mean(per_organ, total.device),
            "organ_count": float(len(per_organ)),
            "skipped_count": float(len(skipped)),
            "temp": float(self.loss_fn.temp.detach()),
            "rows": float(sum(len(item.studies) for item in items)),
        }

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        self.loss_fn.clamp_temperature()
        levels = self.encode_vision(batch)
        outputs = self.losses(batch, levels)
        outputs["loss"] = outputs["loss"] + self.graph_anchor()
        return outputs


    def collect_items(
        self, batch: dict[str, Any], levels: list[torch.Tensor]
    ) -> list[OrganItem]:
        """One :class:`OrganItem` per organ that participates in this batch."""
        abnormal = batch["organ_abnormal_flags"]
        intact = intact_organ_mask(batch["seg"], self.num_organs)
        flags = self.organ_flags(batch["seg"])
        batch_size = batch["seg"].shape[0]

        counts = (abnormal & intact).sum(dim=0)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)

        items: list[OrganItem] = []
        for organ_id in torch.where(counts > 0)[0].tolist():
            valid = intact[:, organ_id]
            studies = torch.where(valid)[0]
            name = self.organ_names[organ_id]
            image_feat, _ = self.readout.select(
                levels, flags, studies, organ_id, batch_size
            )
            normal = torch.zeros(batch_size, dtype=torch.bool, device=valid.device)
            normal[studies] = ~abnormal[studies, organ_id]
            captions = [
                prepare_caption(name, batch["text_input"][study][name])
                for study in studies.tolist()
            ]
            items.append(
                OrganItem(
                    organ_id=organ_id,
                    name=name,
                    studies=studies,
                    texts=captions,
                    normal=normal,
                    valid=valid,
                    image_feat=image_feat,
                    caption_hash=caption_hashes(captions, studies, batch_size, valid.device),
                )
            )
        return items

    def encode_texts(
        self, items: list[OrganItem], device: torch.device
    ) -> None:
        """Fill ``item.text_feat`` for every item with one batched text forward."""
        sentences = [text for item in items for text in item.texts]
        features = self.text_tower.encode(sentences, device)
        offset = 0
        for item in items:
            count = len(item.texts)
            text_feat = torch.zeros(
                item.valid.shape[0],
                self.text_tower.proj.out_features,
                device=device,
                dtype=self.text_tower.proj.weight.dtype,
            )
            if count:
                text_feat[item.studies] = features[offset : offset + count].to(
                    text_feat.dtype
                )
            item.text_feat = text_feat
            offset += count

    def _sum(self, per_organ: dict[str, torch.Tensor]) -> torch.Tensor:
        """The organs' losses, added."""
        total = self.readout.query_tokens.sum() * 0.0
        for loss in per_organ.values():
            total = total + loss
        return total

    @staticmethod
    def _mean(
        per_organ: dict[str, torch.Tensor], device: torch.device
    ) -> torch.Tensor:
        if not per_organ:
            return torch.zeros((), device=device)
        return torch.stack(list(per_organ.values())).mean()

    def graph_anchor(self) -> torch.Tensor:
        """A zero-valued term carrying a gradient path through every parameter."""
        total: torch.Tensor | None = None
        for parameter in self.parameters():
            if parameter.requires_grad:
                summed = parameter.sum()
                total = summed if total is None else total + summed
        if total is None:  # pragma: no cover - a model with nothing trainable
            raise RuntimeError("no trainable parameters to anchor")
        return total * 0.0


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
            if key in ("loss", "organ_wise_losses") or not isinstance(
                value, (int, float, torch.Tensor)
            ):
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


    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = AdamW(
            self.parameters(),
            lr=self.learning_rate,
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
        """Total optimizer steps; only known once a trainer is attached."""
        steps = getattr(self.trainer, "estimated_stepping_batches", None)
        if steps is None or int(steps) <= 0:
            return max(self.warmup_steps * 20, 1000)
        return int(steps)


def build_vlm(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    organ_names: list[str],
) -> FvlmVLM:
    """Assemble the model from the ``model`` and ``training`` sections."""
    return FvlmVLM(
        organ_names=organ_names,
        encoder=FvlmEncoder(model_cfg, train_cfg),
        text_tower=TextTower(
            name=model_cfg.text_encoder_name,
            proj_dim=model_cfg.embed_dim,
            max_length=model_cfg.max_txt_len,
            gradient_checkpointing=train_cfg.gradient_checkpointing,
        ),
        learning_rate=train_cfg.learning_rate,
        min_lr=train_cfg.min_lr,
        warmup_steps=train_cfg.warmup_steps,
        weight_decay=train_cfg.weight_decay,
        learnable_temperature=model_cfg.learnable_temperature,
    )
