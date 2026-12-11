# ag_vlm_v3

Proposed model. Anatomy-guided tokenization and ordering, bidirectional Mamba-2
trunk, organ readout and a study embedding. No external segmenter at inference.

Code: `src/ag_vlm_v3/`. Shared core: `src/anatomy_guided/`.

## Environment

```bash
cd models/ag_vlm_v3
uv sync
```

## Run

```bash
python -m ag_vlm_v3.train --config configs/train/anatomy-guided-v3.yaml
```

Ablations: `models/ag_vlm_v3_ablations/`.

## Data

Cohort: `configs/data/cohort.yaml`, rooted at `/data/medical`.
