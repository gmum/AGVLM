"""The dataloaders: the shared dataset, wired to a run config."""

from __future__ import annotations

from torch.utils.data import DataLoader

from shared.data import DataSpec, OrganSet
from shared.data.loader import build_dataloaders as build_loaders

from ..config.paths import resolve_path
from ..config.schema import RunConfig

__all__ = ["build_dataloaders"]


def _manifest_dir(run: RunConfig):
    if run.data.manifest_dir is None:
        raise ValueError(
            "data.manifest_dir is not set; pass it as an override, e.g. "
            "--options data.manifest_dir=<built manifest dir>"
        )
    return resolve_path(str(run.data.manifest_dir))


def build_dataloaders(
    run: RunConfig,
    organ_set: OrganSet,
) -> tuple[DataLoader, DataLoader]:
    """The train and validation loaders for a run."""
    spec = DataSpec(
        manifest_dir=_manifest_dir(run),
        organ_names=tuple(organ_set.names),
        roi_size=run.model.img_size,
        crop_fg=run.data.crop_fg,
        ts_to_dense=organ_set.ts_to_dense,
        cache_dir=resolve_path(run.data.cache_dir) if run.data.cache_dir else None,
        pad_to_roi=run.data.pad_to_roi,
        augment=run.data.augment,
        flip_prob=run.data.flip_prob,
        batch_size=run.training.batch_size,
        num_workers=run.training.num_workers,
        seed=run.data.seed,
    )
    return build_loaders(spec)
