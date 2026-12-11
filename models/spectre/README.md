# spectre

SPECTRE (`cclaess/SPECTRE`) on the shared cohort. Upstream:
`submodules/SPECTRE/`. Model code: `src/spectre_experiment/`.

Upstream: trunk, feature combiner, SigLIP heads, Qwen3+LoRA text tower, window
grid. Local: shared data and schedule. Contract: `models/HARMONIZATION.md`.

## Environment

```bash
cd models/spectre
uv sync
```

Upstream package `spectre-fm` is installed editable with `--no-deps`.

## Run

```bash
python -m spectre_experiment.train --config configs/train/train.yaml
```

## Data

Cohort: `configs/data/cohort.yaml`, rooted at `/data/medical`.
