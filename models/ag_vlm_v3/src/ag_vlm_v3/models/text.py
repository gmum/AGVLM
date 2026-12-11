"""CXR-BERT text tower with a frozen backbone and trainable adaptation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

__all__ = ["CxrBertTextTower"]


class CxrBertTextTower(nn.Module):
    """A pretrained text encoder, a trainable projection, and a frozen backbone."""

    def __init__(
        self,
        name: str,
        proj_dim: int,
        max_length: int = 512,
        train_projection: bool = True,
        trainable_layers: int = 0,
        train_layer_norms: bool = True,
        checkpoint_encoder: bool = True,
    ) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.name = name
        self.max_length = max_length
        self.checkpoint_encoder = checkpoint_encoder
        self.tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        model = AutoModel.from_pretrained(name, trust_remote_code=True)
        self.encoder = getattr(model, "bert", model)

        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

        if train_layer_norms:
            for param_name, parameter in self.encoder.named_parameters():
                if "LayerNorm" in param_name or "layer_norm" in param_name:
                    parameter.requires_grad_(True)

        if trainable_layers > 0:
            layers = getattr(getattr(self.encoder, "encoder", None), "layer", None)
            if layers is None:
                raise ValueError(
                    f"{name}: cannot unfreeze the top {trainable_layers} layers; "
                    "the encoder exposes no .encoder.layer stack"
                )
            for layer in list(layers)[-trainable_layers:]:
                for parameter in layer.parameters():
                    parameter.requires_grad_(True)

        config = self.encoder.config
        if hasattr(config, "hidden_size"):
            self.hidden_size = int(config.hidden_size)
        elif hasattr(config, "d_model"):
            self.hidden_size = int(config.d_model)
        else:
            raise AttributeError(
                f"{name}: encoder config has neither hidden_size nor d_model"
            )
        self._encoder_trainable = any(
            parameter.requires_grad for parameter in self.encoder.parameters()
        )
        self._checkpointing = checkpoint_encoder and self._encoder_trainable
        if self._checkpointing:
            print(
                "[TEXT] encoder activation checkpointing enabled; "
                f"trainable backbone parameters={sum(p.numel() for p in self.encoder.parameters() if p.requires_grad) / 1e6:.1f}M",
                flush=True,
            )
        self.proj = nn.Linear(self.hidden_size, proj_dim)
        self.train_projection = train_projection
        if not train_projection:
            for parameter in self.proj.parameters():
                parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> CxrBertTextTower:
        """Keep the backbone in eval mode; the projection is the trainable part."""
        super().train(False)
        self.proj.train(mode)
        return self

    def encode(
        self,
        sentences: list[str],
        device: torch.device,
        requires_grad: bool = True,
    ) -> torch.Tensor:
        """``[str] -> (N, proj_dim)`` L2-normalised embeddings."""
        if not sentences:
            return self.proj.weight.new_zeros(0, self.proj.out_features)

        tokens = self.tokenizer(
            sentences,
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)
        inputs: dict[str, Any] = {
            "input_ids": tokens["input_ids"],
            "attention_mask": tokens["attention_mask"],
        }
        if not requires_grad:
            with torch.no_grad():
                hidden = self.encoder(**inputs).last_hidden_state[:, 0, :]
            return F.normalize(self.proj(hidden), dim=-1)

        if self._checkpointing:
            encoded = checkpoint(
                self.encoder,
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_reentrant=False,
            )
        elif not self._encoder_trainable:
            with torch.no_grad():
                encoded = self.encoder(**inputs)
        else:
            encoded = self.encoder(**inputs)
        hidden = encoded.last_hidden_state[:, 0, :]
        return F.normalize(self.proj(hidden), dim=-1)
