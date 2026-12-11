# Anatomy-Guided Tokenization for 3D Medical Vision-Language Learning

Paper code. Anonymized for double-blind review. Data roots default to
`/data/medical`; override with `DATA_ROOT`, `SCRATCH`, `MERLIN_DATA_ROOT`,
`AMOS_ROOT` or `GEPAR_ROOT`.

## Quickstart

```bash
git submodule update --init --recursive
uv sync
```

Each model has its own package and entry point:

```bash
cd models/ag_vlm_v3
uv sync
python -m ag_vlm_v3.train --config configs/train/anatomy-guided-v3.yaml
```

Cohort: `configs/data/cohort.yaml`. Shared contract:
`models/HARMONIZATION.md`.

## Evaluation

```bash
python -m eval.run --model agvlm_v3 --task zero_shot --dataset merlin --split test
python -m eval.run --model agvlm_v3 --task supervised --dataset merlin --split test
python -m eval.run --model agvlm_v3 --task segmentation --dataset amos --split val
```

Models, datasets and tasks: `eval/README.md`.
