"""``MambaVLM``: the contrastive CT-report pretraining model."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import pytorch_lightning as pl
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from ..config.schema import ModelConfig, TrainConfig
from ..encoder import Mamba3DEncoder
from ..runtime.perf import BACKWARD, FORWARD, TEXT, VISION, StepTracer
from .loss import SigLIPLoss
from .readout import OrganItem, OrganReadout, intact_organ_mask, token_flags
from .text import FrozenTextTower

__all__ = ["MambaVLM", "gradient_group"]

Size3 = tuple[int, int, int]


def gradient_group(name: str) -> str:
    """The module group a parameter name belongs to, for a gradient report."""
    parts = name.split(".")
    if len(parts) > 2 and parts[0] == "encoder" and parts[1] == "blocks":
        return "encoder.blocks"
    return ".".join(parts[:2]) if len(parts) > 1 else parts[0]

Reader = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]


class MambaVLM(pl.LightningModule):
    """Vision Mamba encoder + frozen text tower, aligned per organ with SigLIP."""

    encoder_class: type[Mamba3DEncoder] = Mamba3DEncoder

    def __init__(
        self,
        organ_names: list[str],
        encoder: Mamba3DEncoder,
        text_tower: FrozenTextTower,
        learning_rate: float = 1e-4,
        min_lr: float = 1e-6,
        warmup_steps: int = 1000,
        weight_decay: float = 0.05,
        learnable_logit_scale: bool = True,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(
            {
                "learning_rate": learning_rate,
                "min_lr": min_lr,
                "warmup_steps": warmup_steps,
                "weight_decay": weight_decay,
                "num_organs": len(organ_names),
                "learnable_logit_scale": learnable_logit_scale,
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
        self.learnable_logit_scale = learnable_logit_scale

        self.readout = OrganReadout(
            num_organs=self.num_organs,
            hidden_dim=encoder.embed_dim,
            proj_dim=text_tower.proj.out_features,
        )
        self.loss_fn = SigLIPLoss(learnable=learnable_logit_scale)
        self.tracer = StepTracer()
        self._epoch_index = 0


    def encode_vision(
        self, batch: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode the volumes; returns ``(tokens, applied_token_order)``."""
        token_order = batch.get("token_order")
        _, tokens = self.encoder(
            batch["image"],
            token_order=token_order,
            token_layout=batch.get("token_layout"),
            return_tokens=True,
        )
        return tokens, token_order

    def organ_flags(
        self,
        segs: torch.Tensor,
        num_tokens: int | None = None,
        token_order: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``(B, O, L)`` hard ground-truth token membership, in token order."""
        return token_flags(segs, self.patch_size, self.num_organs, self.encoder.order)

    def batch_organ_flags(
        self, batch: dict[str, Any], num_tokens: int, token_order: torch.Tensor | None
    ) -> torch.Tensor:
        """``(B, O, L)`` hard ground-truth token membership for this batch."""
        flags = self.organ_flags(batch["seg"], num_tokens)
        if token_order is None:
            return flags
        index = token_order.to(device=flags.device, dtype=torch.long)
        index = index.unsqueeze(1).expand(-1, self.num_organs, -1)
        return torch.gather(flags, 2, index)


    def losses(
        self,
        batch: dict[str, Any],
        tokens: torch.Tensor,
        token_order: torch.Tensor | None,
    ) -> dict[str, Any]:
        """Contrastive loss over the organs active in this batch."""
        flags = self.batch_organ_flags(batch, tokens.shape[1], token_order)
        readout = self.readout

        def read(
            organ_tokens: torch.Tensor,
            studies: torch.Tensor,
            organ_id: int,
        ) -> torch.Tensor:
            return readout.select(organ_tokens, flags, studies, organ_id)

        items = self.collect_items(batch, organ_tokens=tokens, read=read)
        return self.siglip(items, batch["organ_abnormal_flags"])

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        tokens, token_order = self.encode_vision(batch)
        self.tracer.mark(VISION)

        outputs = self.losses(batch, tokens, token_order)
        outputs["loss"] = outputs["loss"] + self.graph_anchor()
        self.tracer.mark(FORWARD)
        return outputs


    def collect_items(
        self,
        batch: dict[str, Any],
        organ_tokens: torch.Tensor,
        read: Reader,
    ) -> list[OrganItem]:
        """One :class:`OrganItem` per organ that participates in this batch."""
        abnormal = batch["organ_abnormal_flags"]
        intact = intact_organ_mask(batch["seg"], self.num_organs)
        active = torch.where((abnormal & intact).sum(dim=0) > 0)[0]

        items: list[OrganItem] = []
        for organ_id in active.tolist():
            studies = torch.where(intact[:, organ_id])[0]
            if studies.numel() == 0:
                continue
            name = self.organ_names[organ_id]
            items.append(
                OrganItem(
                    organ_id=organ_id,
                    name=name,
                    studies=studies,
                    texts=[
                        batch["text_input"][int(study)][name]
                        for study in studies.tolist()
                    ],
                    abnormal=abnormal[studies, organ_id],
                    image_feat=read(organ_tokens, studies, organ_id),
                )
            )
        return items

    def encode_texts(self, items: list[OrganItem], device: torch.device) -> None:
        """Fill ``item.text_feat`` for every item with one batched text forward."""
        sentences = [text for item in items for text in item.texts]
        if not sentences:
            return
        features = self.text_tower.encode(sentences, device)
        self.tracer.mark(TEXT)
        offset = 0
        for item in items:
            count = len(item.texts)
            item.text_feat = features[offset : offset + count]
            offset += count

    def siglip(
        self, items: list[OrganItem], abnormal_flags: torch.Tensor
    ) -> dict[str, Any]:
        """Per-organ SigLIP losses and their sum, plus the monitor scalars."""
        self.encode_texts(items, next(self.parameters()).device)

        per_organ: dict[str, torch.Tensor] = {}
        total: torch.Tensor | None = None
        for item in items:
            loss = self.item_loss(item)
            per_organ[item.name] = loss
            total = loss if total is None else total + loss

        if total is None:
            total = self.readout.query_tokens.sum() * 0.0

        return {
            "loss": total,
            "organ_wise_losses": per_organ,
            "organ_loss": self._mean_or_zero(per_organ, total.device),
            "organ_count": float(len(per_organ)),
            "logit_scale": self.loss_fn.logit_scale.detach().exp(),
        }

    @staticmethod
    def _mean_or_zero(
        per_organ: dict[str, torch.Tensor], device: torch.device
    ) -> torch.Tensor:
        if not per_organ:
            return torch.zeros((), device=device)
        return torch.stack(list(per_organ.values())).mean()

    def item_loss(self, item: OrganItem) -> torch.Tensor:
        """The contrastive term for one organ's rows."""
        return self.loss_fn(
            item.image_feat,
            item.text_feat,
            abnormal_flags=item.abnormal,
        )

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
        self.tracer.begin(batch_idx)
        outputs = self._forward_guarded(batch)
        self.log_outputs(outputs, prefix="train", on_step=True)
        return outputs["loss"]

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> dict[str, Any]:
        self.tracer.begin(batch_idx)
        outputs = self._forward_guarded(batch)
        self.log_outputs(outputs, prefix="val", on_step=False)
        return outputs

    def _forward_guarded(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Forward, reporting memory if CUDA runs out."""
        try:
            return self.forward(batch)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(self.tracer.memory("CUDA-OOM in forward"), flush=True)
            raise

    def log_outputs(self, outputs: dict[str, Any], prefix: str, on_step: bool) -> None:
        """Log the total loss plus every scalar monitor the forward produced."""
        self.log(
            f"{prefix}_loss",
            outputs["loss"],
            prog_bar=True,
            sync_dist=True,
            on_step=on_step,
            on_epoch=True,
        )
        if on_step:
            self._print_step_losses(outputs)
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

    def _print_step_losses(self, outputs: dict[str, Any]) -> None:
        """The per-step machine line: the loss and its lobes, in step order."""
        fields = [f"loss={self._scalar(outputs['loss'])}"]
        fields += [
            f"{key}={self._scalar(outputs[key])}"
            for key in ("organ_loss", "seg_loss", "token_affinity_loss")
            if key in outputs
        ]
        print(
            f"STEP\tglobal_step={self.trainer.global_step}"
            "\t" + "\t".join(fields),
            file=sys.stderr,
            flush=True,
        )

    @staticmethod
    def _scalar(value: Any) -> float:
        return float(value.item()) if isinstance(value, torch.Tensor) else float(value)

    def on_after_backward(self) -> None:
        self.tracer.mark(BACKWARD)
        self.tracer.end("train", accumulate=True)
        self._report_grad_norms()
        self._check_gradients()

    def _report_grad_norms(self) -> None:
        """One line per run: the gradient norm of each module group."""
        if getattr(self, "_grad_norms_reported", False):
            return
        trainer = getattr(self, "trainer", None)
        if trainer is None or int(getattr(trainer, "global_step", 0)) != 0:
            self._grad_norms_reported = True
            return
        self._grad_norms_reported = True
        groups: dict[str, float] = {}
        for name, parameter in self.named_parameters():
            grad = parameter.grad
            if grad is None:
                continue
            group = gradient_group(name)
            groups[group] = groups.get(group, 0.0) + float(
                grad.detach().float().pow(2).sum()
            )
        parts = " ".join(
            f"{name}={value**0.5:.4g}" for name, value in sorted(groups.items())
        )
        print(f"GRADS\tstep=0\t{parts}", file=sys.stderr, flush=True)

    def _check_gradients(self) -> None:
        """Fail naming the parameter whose backward produced a non-finite grad."""
        offenders = [
            (name, grad)
            for name, parameter in self.named_parameters()
            if (grad := parameter.grad) is not None
            and not bool(torch.isfinite(grad).all())
        ]
        for name, grad in offenders[:10]:
            self._print_grad(name, grad)
        if offenders:
            name, grad = offenders[0]
            counts = f"{int(torch.isnan(grad).sum())} nan, {int(torch.isinf(grad).sum())} inf"
            raise RuntimeError(f"[NAN] gradient of {name} carries {counts}")

    @staticmethod
    def _print_grad(name: str, grad: torch.Tensor) -> None:
        nan = int(torch.isnan(grad).sum())
        inf = int(torch.isinf(grad).sum())
        absmax = float(grad.detach().abs().max())
        print(
            f"NAN\tstage=grad\tname={name}\tnan={nan}\tinf={inf}"
            f"\tabsmax={absmax:.4f}",
            file=sys.stderr,
            flush=True,
        )

    def on_train_epoch_end(self) -> None:
        if getattr(self, "global_rank", 0) == 0:
            self.tracer.flush_epoch(self._epoch_index)
        self._epoch_index += 1

    def on_fit_end(self) -> None:
        if getattr(self, "global_rank", 0) == 0:
            self.tracer.flush_overall()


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
    cls: type[MambaVLM] = MambaVLM,
) -> MambaVLM:
    """Assemble ``cls`` from the ``model`` and ``training`` sections."""
    encoder = cls.encoder_class.from_config(model_cfg, train_cfg)
    text_tower = FrozenTextTower(
        name=model_cfg.text_encoder_name,
        proj_dim=model_cfg.embed_dim,
        max_length=model_cfg.max_txt_len,
        train_projection=model_cfg.train_text_projection,
    )
    return cls(
        organ_names=organ_names,
        encoder=encoder,
        text_tower=text_tower,
        learning_rate=train_cfg.learning_rate,
        min_lr=train_cfg.min_lr,
        warmup_steps=train_cfg.warmup_steps,
        weight_decay=train_cfg.weight_decay,
        learnable_logit_scale=model_cfg.learnable_logit_scale,
    )
