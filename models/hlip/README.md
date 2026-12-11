# hlip

HLIP (`zch0414/hlip`) on the shared cohort. Upstream: `submodules/hlip/`. Model
code: `src/hlip_experiment/`.

Upstream: trunk, text tower, temperatures, dual CLIP objective. Local: shared
data and schedule. Contract: `models/HARMONIZATION.md`.

## Environment

```bash
cd models/hlip
uv sync
```

HLIP has no packaging. It is imported from `$MODEL_UPSTREAM` on `PYTHONPATH`.
Dependencies: `pyproject.toml`.

## Run

```bash
python -m hlip_experiment.train --config configs/train/train.yaml
```

## Data

Cohort: `configs/data/cohort.yaml`, rooted at `/data/medical`.
