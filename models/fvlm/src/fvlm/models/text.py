"""The text side: BiomedVLP-CXR-BERT, trained, with a learned projection."""

from __future__ import annotations

import hashlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from lavis.models.med import XBertEncoder
from torch.utils.checkpoint import checkpoint
from transformers import BertConfig, BertTokenizer

from shared.data import NORMAL_TEMPLATE

__all__ = ["TextTower", "caption_hashes", "prepare_caption"]

Size3 = tuple[int, int, int]


def prepare_caption(organ: str, caption: str) -> str:
    """The caption as it is tokenized: template stripped only when it continues."""
    template = NORMAL_TEMPLATE.format(organ=organ)
    if caption.startswith(template) and caption != template:
        return caption.replace(template, "")
    return caption


def caption_hashes(
    captions: list[str],
    studies: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """One 64-bit hash per row of the batch: the same hash, the same caption."""
    hashes = torch.zeros(batch_size, dtype=torch.int64, device=device)
    for study, caption in zip(studies.tolist(), captions, strict=True):
        digest = hashlib.blake2b(caption.encode("utf-8"), digest_size=8).digest()
        hashes[study] = int.from_bytes(digest, "big", signed=True)
    return hashes


class TextTower(nn.Module):
    """CXR-BERT plus a linear map into the contrastive space."""

    def __init__(
        self,
        name: str,
        proj_dim: int,
        max_length: int,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.tokenizer = BertTokenizer.from_pretrained(name)
        config = BertConfig.from_pretrained(name)
        config.add_type_embeddings = getattr(config, "add_type_embeddings", True)
        config.add_cross_attention = getattr(config, "add_cross_attention", False)
        config.tie_word_embeddings = False
        self.encoder = XBertEncoder.from_pretrained(
            name,
            config=config,
            add_pooling_layer=False,
        )
        for param_name, param in self.encoder.named_parameters():
            if "cls.predictions" in param_name:
                param.requires_grad = False

        self.proj = nn.Linear(self.encoder.config.hidden_size, proj_dim)
        self.max_length = max_length
        self.gradient_checkpointing = gradient_checkpointing

    def _last_hidden_state(self, tokens) -> torch.Tensor:
        """The vendored text path, with the layer stack check-pointed."""
        model = self.encoder
        input_ids = tokens["input_ids"]
        input_shape = input_ids.size()
        attention_mask = tokens.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones(input_shape, device=input_ids.device)

        hidden = model.embeddings(
            input_ids=input_ids,
            position_ids=None,
            token_type_ids=None,
            inputs_embeds=None,
            past_key_values_length=0,
        )
        extended = model.get_extended_attention_mask(
            attention_mask, input_shape, input_ids.device, False
        )
        head_mask = model.get_head_mask(None, model.config.num_hidden_layers)

        def layers(state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return model.encoder(
                state, attention_mask=mask, head_mask=head_mask, mode="text"
            )[0]

        if self.gradient_checkpointing and self.training:
            return checkpoint(layers, hidden, extended, use_reentrant=False)
        return layers(hidden, extended)

    def encode(
        self, sentences: list[str], device: torch.device
    ) -> torch.Tensor:
        """``(N, proj_dim)`` L2-normalised sentence embeddings."""
        if not sentences:
            return torch.zeros(0, self.proj.out_features, device=device)

        tokens = self.tokenizer(
            sentences,
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(device)
        hidden = self._last_hidden_state(tokens)
        return F.normalize(self.proj(hidden[:, 0, :]), dim=-1)
