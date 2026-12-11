# merlin

Merlin (`StanfordMIMI`) on the shared cohort. Upstream:
`submodules/Merlin/`. Model code: `src/merlin_experiment/`.

Upstream: I3D-ResNet152, Clinical-Longformer, 512-d contrastive head, learned
temperature. Local: cohort ROI, report split, shared budget. Contract:
`models/HARMONIZATION.md`.

## Environment

```bash
cd models/merlin
uv sync
```

Checkpoint: `$MODEL_ASSETS_DIR`.

| Variable | Path |
| --- | --- |
| `MODEL_UPSTREAM` | `models/merlin/submodules/Merlin` |
| `MODEL_OUTPUTS` | `$SCRATCH_BASE/merlin` |
| `MODEL_ASSETS_DIR` | `$SCRATCH_BASE/merlin-assets` |

## Run

```bash
python -m merlin_experiment.train --config configs/train/train.yaml
```

## Data

Cohort: `configs/data/cohort.yaml`, rooted at `/data/medical`.
