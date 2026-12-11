"""The frozen text tower and its projection into the shared embedding space."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["FrozenTextTower"]


class FrozenTextTower(nn.Module):
    """A pretrained text encoder, frozen, projected and L2-normalised."""

    def __init__(
        self,
        name: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
        proj_dim: int = 256,
        max_length: int = 384,
        train_projection: bool = False,
    ) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.name = name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.encoder = AutoModel.from_pretrained(name)
        self.encoder.eval()
        self.encoder.requires_grad_(False)
        self.proj = nn.Linear(self.hidden_size, proj_dim)
        self.train_projection = train_projection

    @property
    def hidden_size(self) -> int:
        return int(self.encoder.config.hidden_size)

    def train(self, mode: bool = True) -> FrozenTextTower:
        """Stay in eval mode; ``mode`` is accepted and ignored."""
        super().train(False)
        return self

    def encode(self, sentences: list[str], device: torch.device) -> torch.Tensor:
        """``[str] -> (N, proj_dim)`` L2-normalised embeddings."""
        if not sentences:
            return self.proj.weight.new_zeros(0, self.proj.out_features)

        tokens = self.tokenizer(
            sentences,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            hidden = self.encoder(**tokens).last_hidden_state[:, 0, :]
        if self.train_projection:
            return F.normalize(self.proj(hidden), dim=-1)
        with torch.no_grad():
            return F.normalize(self.proj(hidden), dim=-1)
