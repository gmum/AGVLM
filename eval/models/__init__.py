"""Model adapters for the evaluation harness."""

from __future__ import annotations

from eval.models.ag_vlm_v3 import AG_VLM_V3_MODELS
from eval.models.ct_clip import CT_CLIP_MODELS
from eval.models.fvlm import FVLM_MODELS
from eval.models.hlip import HLIP_MODELS
from eval.models.merlin import MERLIN_MODELS
from eval.models.spectre import SPECTRE_MODELS

__all__ = [
    "AG_VLM_V3_MODELS",
    "CT_CLIP_MODELS",
    "FVLM_MODELS",
    "HLIP_MODELS",
    "MERLIN_MODELS",
    "SPECTRE_MODELS",
]
