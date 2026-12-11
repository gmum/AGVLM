"""Fetching the weights a run starts from."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config.paths import ASSETS
from .config.schema import ModelConfig

__all__ = [
    "IMAGE_BACKBONE_FILE",
    "QWEN_REPO",
    "SPECTRE_REPO",
    "download_assets",
    "fetch_image_backbone",
    "main",
    "resolve_image_weights",
    "resolve_text_weights",
]

QWEN_REPO = "Qwen/Qwen3-Embedding-0.6B"
SPECTRE_REPO = "cclaess/SPECTRE"
IMAGE_BACKBONE_FILE = "spectre_backbone_vit_large_patch16_128_no_vla.pt"


def resolve_text_weights(destination: Path | None = None) -> Path:
    """Path to ``model.safetensors`` under the local Qwen snapshot."""
    root = Path(destination or ASSETS) / "Qwen3-Embedding-0.6B"
    return root / "model.safetensors"


def fetch_text_encoder(destination: Path | None = None) -> Path:
    """Download the Qwen3 embedding snapshot into ``destination`` if missing."""
    from huggingface_hub import snapshot_download

    out = Path(destination or ASSETS) / "Qwen3-Embedding-0.6B"
    weights = out / "model.safetensors"
    if weights.is_file():
        print(f"[assets] {weights} already present")
        return weights

    out.mkdir(parents=True, exist_ok=True)
    print(f"[assets] fetching {QWEN_REPO} -> {out}")
    snapshot_download(
        repo_id=QWEN_REPO,
        local_dir=str(out),
        local_dir_use_symlinks=False,
    )
    if not weights.is_file():
        matches = sorted(out.rglob("model.safetensors"))
        if not matches:
            raise FileNotFoundError(
                f"{QWEN_REPO} downloaded under {out} but model.safetensors "
                "was not found"
            )
        weights = matches[0]
    print(f"[assets] {QWEN_REPO} -> {weights}")
    return weights


def resolve_image_weights(destination: Path | None = None) -> Path:
    """Path to the published SSL backbone under the local assets tree."""
    root = Path(destination or ASSETS) / "SPECTRE"
    return root / IMAGE_BACKBONE_FILE


def fetch_image_backbone(destination: Path | None = None) -> Path:
    """Download the published SSL-only SPECTRE backbone if missing."""
    from huggingface_hub import hf_hub_download

    root = Path(destination or ASSETS) / "SPECTRE"
    weights = root / IMAGE_BACKBONE_FILE
    if weights.is_file():
        print(f"[assets] {weights} already present")
        return weights

    root.mkdir(parents=True, exist_ok=True)
    print(f"[assets] fetching {SPECTRE_REPO}/{IMAGE_BACKBONE_FILE} -> {root}")
    downloaded = Path(
        hf_hub_download(
            repo_id=SPECTRE_REPO,
            filename=IMAGE_BACKBONE_FILE,
            local_dir=str(root),
        )
    )
    if not weights.is_file() and downloaded.is_file():
        weights = downloaded
    if not weights.is_file():
        raise FileNotFoundError(
            f"{SPECTRE_REPO}/{IMAGE_BACKBONE_FILE} downloaded but not found "
            f"under {root}"
        )
    print(f"[assets] {SPECTRE_REPO} -> {weights}")
    return weights


def download_assets(destination: Path | None = None) -> None:
    """Fetch everything a run needs before it starts."""
    fetch_text_encoder(destination)
    fetch_image_backbone(destination)
    from transformers import AutoTokenizer

    name = ModelConfig().text_tokenizer
    AutoTokenizer.from_pretrained(name)
    print(f"[assets] tokenizer {name} cached")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m spectre_experiment.assets",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=None,
        help="assets root (default: $MODEL_ASSETS_DIR)",
    )
    args = parser.parse_args()
    download_assets(args.destination)


if __name__ == "__main__":
    main()
