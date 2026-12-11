"""The plain (uncached) CT dataset."""

from __future__ import annotations

import time
from typing import Any, Protocol

import torch
from torch.utils.data import Dataset

from .manifest import ManifestRecord, read_manifest
from .transforms import build_transform, to_dense_tensors

__all__ = [
    "AbdominalDataset",
    "TokenOrderBuilder",
    "padded_batch",
    "sample_row",
    "study_batch",
]

REPORT_EVERY = 50


class TokenOrderBuilder(Protocol):
    """What a token-order tokenizer must provide to be used by a dataset."""

    def __call__(
        self,
        image: Any,
        label: Any,
        study_id: str | None = ...,
    ) -> Any:
        """Returns an object with a ``perm`` attribute of raster token ids."""
        ...


class Throughput:
    """Running per-sample cost of the preprocessing, printed periodically."""

    def __init__(self, label: str, report_every: int = REPORT_EVERY) -> None:
        self.label = label
        self.report_every = report_every
        self.load_seconds = 0.0
        self.remap_seconds = 0.0
        self.count = 0

    def observe(self, load_seconds: float, remap_seconds: float) -> None:
        """Record one sample's two phases and print if a report is due."""
        self.load_seconds += load_seconds
        self.remap_seconds += remap_seconds
        self.count += 1
        if self.count % self.report_every:
            return
        load = self.load_seconds / self.count
        remap = self.remap_seconds / self.count
        print(
            f"[DATA:{self.label}] samples={self.count} "
            f"avg_load={load:.3f}s avg_dense_remap={remap:.3f}s "
            f"total_per_sample={load + remap:.3f}s",
            flush=True,
        )


def sample_row(
    image: torch.Tensor,
    seg: torch.Tensor,
    record: ManifestRecord,
    organ_names: list[str],
    tokenizer: TokenOrderBuilder | None = None,
) -> dict[str, Any]:
    """Assemble the model-facing dict for one preprocessed study."""
    token_order = None
    if tokenizer is not None:
        result = tokenizer(
            image[0].numpy(), seg.numpy(), study_id=record.study_id
        )
        token_order = torch.as_tensor(result.perm, dtype=torch.long)

    return {
        "image": image,
        "seg": seg,
        "token_order": token_order,
        "organ_abnormal_flags": torch.tensor(
            [bool(record.organ_labels.get(name, 0)) for name in organ_names],
            dtype=torch.bool,
        ),
        "text_input": dict(record.organ_texts),
        "report": getattr(record, "report", ""),
        "study_id": record.study_id,
        "dataset": record.dataset,
    }


class AbdominalDataset(Dataset):
    """CT volumes with per-organ texts and labels, straight off the network."""

    def __init__(
        self,
        manifest_path: str,
        organ_names: list[str],
        roi_size: tuple[int, int, int],
        train: bool = True,
        ts_to_dense: dict[int, int] | None = None,
        crop_fg: Any = None,
        tokenizer: TokenOrderBuilder | None = None,
        pad_to_roi: bool = False,
        flip_prob: float = 0.0,
    ) -> None:
        self.records = read_manifest(manifest_path).records
        self.organ_names = list(organ_names)
        self.ts_to_dense = ts_to_dense
        self.tokenizer = tokenizer
        self.transform = build_transform(
            roi_size,
            train=train,
            crop_fg=crop_fg,
            pad_to_roi=pad_to_roi,
            flip_prob=flip_prob,
        )
        self.throughput = Throughput("plain")

    def __len__(self) -> int:
        return len(self.records)

    def set_random_state(self, seed: int) -> None:
        """Seed the crop's randomness, so a worker's draws are its own."""
        self.transform.set_random_state(seed)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]

        start = time.perf_counter()
        loaded = self.transform(
            {"image": str(record.image), "label": str(record.mask)}
        )
        middle = time.perf_counter()
        tensors = to_dense_tensors(loaded, self.ts_to_dense)
        end = time.perf_counter()
        self.throughput.observe(middle - start, end - middle)

        return sample_row(
            tensors["image"],
            tensors["seg"],
            record,
            self.organ_names,
            self.tokenizer,
        )


def study_batch(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate a list of samples into a batch."""
    orders = [sample.get("token_order") for sample in samples]
    token_order = None
    if orders and orders[0] is not None:
        if any(order is None for order in orders):
            raise ValueError(
                "token_order is present for some samples in a batch and missing "
                "for others; the tokenizer must be configured for the whole split"
            )
        token_order = torch.stack(orders)

    return {
        "image": padded_batch(samples, "image", value=0.0),
        "seg": padded_batch(samples, "seg", value=0),
        "token_order": token_order,
        "organ_abnormal_flags": _stack(samples, "organ_abnormal_flags"),
        "text_input": [s["text_input"] for s in samples],
        "report": [s.get("report", "") for s in samples],
        "study_id": [s["study_id"] for s in samples],
        "dataset": [s["dataset"] for s in samples],
    }


def _stack(samples: list[dict[str, Any]], key: str) -> torch.Tensor:
    return torch.stack([torch.as_tensor(sample[key]) for sample in samples])


def padded_batch(
    samples: list[dict[str, Any]], key: str, value: float, align: int = 1
) -> torch.Tensor:
    """Stack samples whose spatial extents may differ, padding each to the max."""
    tensors: list[torch.Tensor] = [
        torch.as_tensor(sample[key]) for sample in samples
    ]
    target = [
        -(-max(tensor.shape[axis - 3] for tensor in tensors) // align) * align
        for axis in range(3)
    ]
    aligned = all(
        tensor.shape[-3:] == tuple(target) for tensor in tensors
    )
    if aligned and all(tensor.shape == tensors[0].shape for tensor in tensors):
        return torch.stack(tensors)

    padded = []
    for tensor in tensors:
        pad = [0, 0, 0, 0, 0, 0]
        for axis in range(3):
            pad[5 - 2 * axis] = int(target[axis] - tensor.shape[axis - 3])
        padded.append(torch.nn.functional.pad(tensor, pad, value=value))
    return torch.stack(padded)
