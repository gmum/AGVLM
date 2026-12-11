"""Manifests: the study list that the datasets consume."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..paths import resolve_path
from .organs import OrganSet, load_organ_set, normal_caption

__all__ = [
    "ManifestRecord",
    "RecordSet",
    "build_manifest",
    "iter_records",
    "read_manifest",
    "validate_manifests",
]

_ABNORMAL = {"1", "true", "yes", "abnormal", "positive"}
_NOT_MENTIONED = "not mentioned"
MAX_SPACING_MM = 10.0


@dataclass(frozen=True)
class ManifestRecord:
    """One study, with its paths already resolved against the manifest roots."""

    dataset: str
    study_id: str
    image: Path
    mask: Path
    organ_texts: dict[str, str]
    organ_labels: dict[str, int]
    report: str = ""

    def paths(self) -> tuple[Path, Path]:
        return self.image, self.mask


@dataclass(frozen=True)
class RecordSet:
    """A manifest's roots and its records."""

    roots: dict[str, Path]
    records: tuple[ManifestRecord, ...]
    organ_map: str | None = None

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterator[ManifestRecord]:
        return iter(self.records)


def read_manifest(path: str | Path) -> RecordSet:
    """Load a manifest and resolve every record's image and mask path."""
    manifest = Path(path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    roots = {
        name: Path(value)
        for name, value in (payload.get("roots") or {}).items()
    }
    records = tuple(
        _to_record(row, roots) for row in payload.get("records") or []
    )
    return RecordSet(
        roots=roots,
        records=records,
        organ_map=(payload.get("roots") or {}).get("organ_map"),
    )


def iter_records(path: str | Path) -> Iterator[ManifestRecord]:
    """Stream a manifest's records with paths resolved."""
    yield from read_manifest(path)


def _to_record(row: dict[str, Any], roots: dict[str, Path]) -> ManifestRecord:
    dataset = row["dataset"]
    root = roots.get(dataset)
    image = Path(row["image"])
    mask = Path(row["mask"])
    if not image.is_absolute() and root is not None:
        image, mask = root / image, root / mask
    return ManifestRecord(
        dataset=dataset,
        study_id=row["study_id"],
        image=image,
        mask=mask,
        organ_texts=dict(row["organ_texts"]),
        organ_labels={k: int(v) for k, v in row["organ_labels"].items()},
        report=str(row.get("report") or "").strip(),
    )




def load_data_config(path: str | Path) -> dict[str, Any]:
    """Read a data preset (``configs/data/*.yaml``)."""
    resolved = Path(path)
    payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"data config must be a mapping: {resolved}")
    return payload


def build_manifest(
    config_path: str | Path,
    output_dir: str | Path,
    limit_total: int | None = None,
    seed: int | None = None,
    organ_set: OrganSet | None = None,
) -> dict[str, Path]:
    """Write ``<split>.json`` and ``summary.json`` from a data preset."""
    config = load_data_config(config_path)
    output = Path(output_dir)
    if organ_set is None or seed is None:
        from ..config import contract

        if organ_set is None:
            organ_set = load_organ_set(contract.ORGAN_SET)
        if seed is None:
            seed = contract.SEED
    organ_names = list(organ_set.names)

    roots = {
        name: resolve_path(str(value))
        for name, value in config["roots"].items()
    }
    splits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    exclusions: list[dict[str, Any]] = []

    for source in config["sources"]:
        root = roots[source["dataset"]]
        rows, missing = _rows_from_reports(source, root, organ_names)
        splits[source["split"]].extend(rows)
        exclusions.extend(missing)

    _reject_duplicates(splits)
    full = {split: list(rows) for split, rows in splits.items()}
    if limit_total is not None:
        _apply_limit(splits, full, limit_total, seed)

    output.mkdir(parents=True, exist_ok=True)
    paths = _write(output, splits, roots, organ_set)
    summary = _summarize(splits, organ_names)
    summary["organ_map"] = {
        "name": organ_set.name,
        "organs": {str(i + 1): name for i, name in enumerate(organ_names)},
    }
    summary["config"] = str(Path(config_path).resolve())
    summary["excluded_missing_files"] = {
        "count": len(exclusions),
        "examples": exclusions[:20],
    }
    paths["summary"] = output / "summary.json"
    paths["summary"].write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    return paths


def _resolve_image(
    image_root: Path, study_id: str, pattern: str
) -> Path | None:
    """The one volume a study directory holds, or ``None`` when it is ambiguous."""
    directory = image_root / study_id
    if not directory.is_dir():
        return None
    hits = sorted(
        path for path in directory.glob(pattern.format(sid=study_id))
        if path.is_file()
    )
    if len(hits) == 1:
        return hits[0]
    for preferred in (
        directory / f"{study_id}_ct_resampled.nii.gz",
        directory / "ct_resampled.nii.gz",
    ):
        if preferred in hits:
            return preferred
    return None


def _resolve_mask(
    mask_root: Path,
    study_id: str,
    pattern: str,
    tree: str,
) -> Path | None:
    """The one mask a study holds, in a per-study directory or a flat tree."""
    name = pattern.format(sid=study_id)
    candidate = mask_root / name if tree == "flat" else mask_root / study_id / name
    return candidate if candidate.is_file() else None


def _rows_from_reports(
    source: dict[str, Any],
    root: Path,
    organ_names: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Manifest rows from one source's per-study report JSONs."""
    dataset = source["dataset"]
    split = source["split"]
    report_dir = root / source["report_dir"]
    image_root = root / source["image_root"]
    mask_root = root / source["mask_root"]
    image_name = source.get("image_name", "{sid}_resampled.nii.gz")
    mask_name = source.get("mask_name", "{sid}_seg_resampled.nii.gz")
    mask_tree = source.get("mask_tree", "per_study")
    on_missing = source.get("on_missing", "error")

    rows: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for report_path in sorted(report_dir.glob("*.json")):
        record = json.loads(report_path.read_text(encoding="utf-8"))
        study_id = str(record.get("study_id") or "").strip()
        if not study_id:
            continue

        image = _resolve_image(image_root, study_id, image_name)
        mask = _resolve_mask(mask_root, study_id, mask_name, mask_tree)
        missing: list[str] = []
        if image is None:
            missing.append(
                str(image_root / study_id / image_name.format(sid=study_id))
            )
        if mask is None:
            name = mask_name.format(sid=study_id)
            missing.append(
                str(mask_root / name if mask_tree == "flat"
                    else mask_root / study_id / name)
            )
        if image is None or mask is None:
            if on_missing != "exclude":
                raise FileNotFoundError(
                    f"missing files for {dataset}/{study_id}: {missing}"
                )
            excluded.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "study_id": study_id,
                    "missing": missing,
                }
            )
            continue

        findings = _fold(record.get("findings"))
        labels = _fold(record.get("labels"))
        texts: dict[str, str] = {}
        organ_labels: dict[str, int] = {}
        for name in organ_names:
            label = _label(labels.get(name))
            text = str(findings.get(name) or "").strip()
            if label == 0 or not text or text.lower() == _NOT_MENTIONED:
                text = normal_caption(name)
            texts[name] = text
            organ_labels[name] = label

        rows.append(
            {
                "dataset": dataset,
                "split": split,
                "study_id": study_id,
                "image": str(image),
                "mask": str(mask),
                "report": str(record.get("cleaned_report") or "").strip(),
                "organ_texts": texts,
                "organ_labels": organ_labels,
            }
        )
    return rows, excluded


def _fold(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {str(k).strip(): v for k, v in value.items()}


def _label(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    return int(str(value).strip().casefold() in _ABNORMAL)


def _reject_duplicates(splits: dict[str, list[dict[str, Any]]]) -> None:
    """A study appearing twice, or in two splits, would leak across them."""
    seen: set[tuple[str, str]] = set()
    for rows in splits.values():
        for row in rows:
            key = (row["dataset"], row["study_id"])
            if key in seen:
                raise ValueError(f"duplicate or cross-split study: {key}")
            seen.add(key)


def _apply_limit(
    splits: dict[str, list[dict[str, Any]]],
    full: dict[str, list[dict[str, Any]]],
    limit_total: int,
    seed: int | None,
) -> None:
    """Subsample to ``limit_total``, giving each split its proportional share."""
    available = sum(len(rows) for rows in splits.values())
    if available == 0:
        return

    budget = limit_total
    for split in splits:
        share = min(len(splits[split]), limit_total * len(splits[split]) // available)
        splits[split] = _limited(full[split], share, seed)
        budget -= len(splits[split])

    by_size = sorted(splits, key=lambda s: len(splits[s]), reverse=True)
    while budget > 0:
        grew = False
        for split in by_size:
            if budget <= 0:
                break
            if len(splits[split]) < len(full[split]):
                splits[split] = _limited(
                    full[split], len(splits[split]) + 1, seed
                )
                budget -= 1
                grew = True
        if not grew:
            break


def _limited(
    rows: list[dict[str, Any]], limit: int, seed: int | None
) -> list[dict[str, Any]]:
    """Up to ``limit`` rows, shuffled per dataset then interleaved round-robin."""
    if limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["dataset"]].append(row)
    if seed is not None:
        rng = random.Random(seed)
        for group in groups.values():
            rng.shuffle(group)

    selected: list[dict[str, Any]] = []
    offsets = dict.fromkeys(groups, 0)
    while len(selected) < limit:
        grew = False
        for dataset, group in groups.items():
            offset = offsets[dataset]
            if offset < len(group) and len(selected) < limit:
                selected.append(group[offset])
                offsets[dataset] += 1
                grew = True
        if not grew:
            break
    return selected


def _write(
    output: Path,
    splits: dict[str, list[dict[str, Any]]],
    roots: dict[str, Path],
    organ_set: OrganSet,
) -> dict[str, Path]:
    header = {name: str(path) for name, path in roots.items()}
    header["organ_map"] = organ_set.name
    paths: dict[str, Path] = {}
    for split, rows in splits.items():
        path = output / f"{split}.json"
        path.write_text(
            json.dumps({"roots": header, "records": rows}, indent=2),
            encoding="utf-8",
        )
        paths[split] = path
    return paths


def _summarize(
    splits: dict[str, list[dict[str, Any]]], organ_names: list[str]
) -> dict[str, Any]:
    abnormal: dict[str, dict[str, int]] = {}
    for split, rows in splits.items():
        counts: Counter[str] = Counter()
        for row in rows:
            counts.update(
                name
                for name, value in row["organ_labels"].items()
                if value
            )
        abnormal[split] = {name: counts[name] for name in organ_names}
    return {
        "rows": {split: len(rows) for split, rows in splits.items()},
        "datasets": {
            split: dict(Counter(row["dataset"] for row in rows))
            for split, rows in splits.items()
        },
        "abnormal": abnormal,
    }




def _check_volume(task: tuple[Path, Path, str]) -> dict[str, Any] | None:
    """Check one image/mask pair; returns an error dict, or ``None`` if fine."""
    import nibabel as nib

    image_path, mask_path, study_id = task
    try:
        image = nib.load(image_path)
        mask = nib.load(mask_path)
    except Exception as exc:
        return {"study_id": study_id, "error": "load_error", "message": str(exc)}

    if image.shape != mask.shape:
        return {
            "study_id": study_id,
            "error": "shape_mismatch",
            "image_shape": list(image.shape),
            "mask_shape": list(mask.shape),
        }
    spacing = image.header.get_zooms()[:3]
    if any(s <= 0 or s > MAX_SPACING_MM for s in spacing):
        return {
            "study_id": study_id,
            "error": "bad_spacing",
            "spacing": list(spacing),
        }
    return None


def validate_manifests(
    manifest_paths: list[str | Path],
    max_per_dataset: int | None = None,
    workers: int = 4,
) -> None:
    """Check every image/mask pair in the given manifests, in parallel."""
    tasks: list[tuple[Path, Path, str]] = []
    counts: dict[str, int] = {}
    for manifest_path in manifest_paths:
        for record in iter_records(manifest_path):
            seen = counts.get(record.dataset, 0)
            if max_per_dataset is not None and seen >= max_per_dataset:
                continue
            image, mask = record.paths()
            tasks.append((image, mask, record.study_id))
            counts[record.dataset] = seen + 1

    print(f"Checking {len(tasks)} volumes with {workers} workers...")
    errors: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for future in as_completed(executor.submit(_check_volume, t) for t in tasks):
            result = future.result()
            if result is not None:
                errors.append(result)
                print(f"  ERROR: {result['study_id']}: {result['error']}")

    if errors:
        print(f"\nValidation failed with {len(errors)} errors:")
        for error in errors[:10]:
            print(f"  {error['study_id']}: {error['error']}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")
        raise SystemExit(1)
    print(f"Validation passed: {len(tasks)} volumes checked, no errors found.")




def main() -> None:
    parser = argparse.ArgumentParser(
        prog="shared-manifest",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build-manifest", help="Build train/val manifests")
    build.add_argument(
        "--config", type=Path, required=True, help="Data preset YAML"
    )
    build.add_argument(
        "--output-dir", type=Path, required=True, help="Manifest output dir"
    )
    build.add_argument(
        "--limit-total", type=int, help="Total records across splits"
    )
    build.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for the subsample (default: the active contract)",
    )
    build.add_argument(
        "--organ-map",
        default=None,
        help="Organ map spec: builtin name or path to a map JSON "
        "(default: the active contract)",
    )

    validate = commands.add_parser(
        "validate", help="Check manifests and image/mask pairs"
    )
    validate.add_argument("manifests", type=Path, nargs="+")
    validate.add_argument(
        "--max-per-dataset", type=int, help="Max volumes checked per dataset"
    )
    validate.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()

    if args.command == "build-manifest":
        built = build_manifest(
            args.config,
            args.output_dir,
            limit_total=args.limit_total,
            seed=args.seed,
            organ_set=(
                load_organ_set(args.organ_map) if args.organ_map else None
            ),
        )
        for name, path in built.items():
            print(f"{name}={path}")
    else:
        validate_manifests(
            args.manifests, args.max_per_dataset, args.workers
        )


if __name__ == "__main__":
    main()
