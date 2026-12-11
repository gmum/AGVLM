# fvlm

fVLM (`alibaba-damo-academy/fvlm`) on the shared cohort. Upstream:
`submodules/fvlm/`. Model code: `src/fvlm/`.

Upstream: ViT trunk, CXR-BERT text tower, per-organ InfoNCE. Local: shared data
and schedule. Contract: `models/HARMONIZATION.md`.

## Environment

```bash
cd models/fvlm
uv sync
python -m fvlm.assets download
```

Assets: `$MODEL_ASSETS_DIR` (MAE checkpoint, text encoder).

## Run

```bash
python -m fvlm.train --config configs/train/train.yaml
```

## Data

Cohort: `configs/data/cohort.yaml`, rooted at `/data/medical`.
