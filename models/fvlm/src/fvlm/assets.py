"""Fetching the two pretrained weights the model starts from."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

from .config.paths import ASSETS
from .encoder.mae import MAE_BASE_URL

__all__ = ["download_assets", "main"]

MAE_FILENAME = "mae_pretrain_vit_base.pth"


def fetch_mae(destination: Path) -> Path:
    """The MAE ViT-base checkpoint at ``destination``, skipping an existing copy."""
    target = destination / MAE_FILENAME
    if target.is_file():
        print(f"[assets] {target} already present")
        return target

    destination.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".pth.part")
    print(f"[assets] fetching {MAE_BASE_URL}")
    with urllib.request.urlopen(MAE_BASE_URL) as response, partial.open("wb") as fh:
        shutil.copyfileobj(response, fh)
    partial.rename(target)
    print(f"[assets] wrote {target} ({target.stat().st_size / 2**20:.0f} MiB)")
    return target


def fetch_text_encoder(name: str) -> Path:
    """The text encoder's snapshot under ``$HF_HOME``, from the hub."""
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(name))
    print(f"[assets] {name} -> {path}")
    return path


def download_assets(destination: Path | None = None) -> None:
    """Fetch everything a training run needs to start from pretrained weights."""
    out = Path(destination or ASSETS)
    fetch_mae(out)
    from .config.schema import ModelConfig

    fetch_text_encoder(ModelConfig().text_encoder_name)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m fvlm.assets",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "command", choices=["download"], help="what to do with the assets"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"destination directory (default: $MODEL_ASSETS_DIR, {ASSETS})",
    )
    args = parser.parse_args()
    if args.command == "download":
        download_assets(args.out)


if __name__ == "__main__":
    main()
