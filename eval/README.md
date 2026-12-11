# Evaluation

Frozen-encoder evaluation. A result is identified by
`(model, ckpt, task, split)`.

## Run

```bash
python -m eval.run --model agvlm_v3 --task zero_shot --dataset merlin --split test
python -m eval.run --model agvlm_v3 --task supervised --dataset merlin --split test
python -m eval.run --model agvlm_v3 --task segmentation --dataset amos --split val
```

Models: `agvlm_v3`, its five ablations, `ct_clip_full`, `fvlm_full`,
`hlip_full`, `merlin_full`, `spectre_full`.

Tasks: `zero_shot`, `supervised`, `segmentation`.

Datasets: `merlin`, `amos`, `gepar`.


Evaluation is fixed: default zero-shot prompts/scoring, balanced logistic
regression, decoder fine-tune.

## Metrics

Classification: macro mean per-unit AUROC on the paper panel (19 organs,
30 findings). Organ-localised disease uses the organ channel; other units use
the scan channel. Segmentation: macro Dice from the decoder
fine-tune on AMOS and GEPAR.

## Outputs

- stdout: human summary.
- stderr: `key=value` report between `EVAL_REPORT_BEGIN` and `EVAL_REPORT_END`.
- zero-shot: score dump `<task>-<dataset>_<jobid>.npz` under `$EVAL_LOGS_DIR`
  (default `eval/logs`).

Flags: `--limit N`, `--ckpt last|best|<file>`, `--checkpoint-dir`, `--amp`,
`--no-cache`, `--seed`.

## Add a model

1. Implement `eval/contracts/model.EncoderVLM`.
2. Add `eval/models/<stack>/base.py` and one class per run in `arms.py`.
3. Export the run from `eval/models/<stack>/__init__.py`.
4. Declare capabilities: dense tokens, text encoding, scan embedding.
