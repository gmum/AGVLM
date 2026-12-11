# Harmonising the competitors

Competitors: `fvlm`, `hlip`, `merlin`, `spectre`, `ct-clip`. The proposed model
is `models/ag_vlm_v3`.

## Shared contract

Settings in `configs/contracts/fullbody.yaml`:

- Merlin + CancerVerse training; Merlin validation and test; AMOS and GEPAR for
  segmentation.
- 1.5 mm isotropic spacing; HU `[-1000, 1000]` scaled to `[0, 1]`.
- 20-voxel foreground crop; cap 320×256×320.
- One fullbody organ vocabulary.
- Global batch 40; 40 epochs; per-GPU batch `40 / 4 = 10`.
- One cache per preprocessing fingerprint.

Global batch is the negative count. Every model sees 40 studies per step.

## Per-model differences

Architecture, tokenization, augmentation, text view and optimizer are per model.
Optimizer: AdamW for fvlm, hlip, merlin, spectre; Adam for ct-clip at zero weight
decay. Learning rates and betas follow each paper.

| | fvlm | hlip | merlin | spectre | ct-clip |
| --- | --- | --- | --- | --- | --- |
| token | 16³ | 16³ | none (conv) | 16³ | 16³ |
| FOV | 320×256×320 | 320×256×320 | 224×224×320 | 320×256×320 | 320×256×320 |
| augmentation | flips, p=0.5 | none | none | flips, p=0.5 | none |
| text | organ sentence | sentence + report | report + 13 sections | report or abnormal finding | report |

Overrides: `models/<name>/configs/train/`. Cohort: `configs/data/cohort.yaml`.
