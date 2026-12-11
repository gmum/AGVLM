# ag-vlm-v3 ablations

Config overlays for `models/ag_vlm_v3`. Each arm: one config in
`configs/train/`, one run directory in `$SCRATCH_BASE/ag_vlm_v3_ablations/runs/`.

| Config | Change | GPUs × batch |
| --- | --- | --- |
| `anatomy-guided-v3-nodrop.yaml` | keep terminal background run | 4 × 5, accum 2 |
| `anatomy-guided-v3-uniform16.yaml` | fixed 16³ partition | 4 × 10 |
| `anatomy-guided-v3-raster.yaml` | raster order, background kept | 4 × 5, accum 2 |
| `anatomy-guided-v3-noaffinity.yaml` | no token-affinity head | 4 × 10 |
| `anatomy-guided-v3-nosmall.yaml` | no 4³ small-organ tier | 4 × 10 |

All arms use effective batch 40. Partition source switches from ground truth to
prediction at epoch 25 of 40; shorter budgets scale that epoch.
