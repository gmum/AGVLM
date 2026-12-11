# ct-clip

CT-CLIP (`ibrahimethemhamamci/CT-CLIP`) on the shared cohort. Upstream:
`submodules/CT-CLIP/`. Model code: `src/ct_clip_experiment/`.

Upstream: CT-ViT and CXR-BERT. Local: shared data and schedule. Contract:
`models/HARMONIZATION.md`.

## Environment

```bash
cd models/ct-clip
uv sync
```

## Run

```bash
python -m ct_clip_experiment.train --config configs/train/train.yaml
```

## Data

Cohort: `configs/data/cohort.yaml`, rooted at `/data/medical`.
