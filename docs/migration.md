# Migration notes

This repository was assembled from the original research working copies
(`lauraTSE_code_refact` and `lauraTSE_code_backup`). Both were left untouched.
The table below records what moved, what was dropped and why.

## 1. Structure

| before | after |
| --- | --- |
| `src/model_var/*.py` (models + trainer + dataload mixed) | `src/models/`, `src/train/`, `src/data/` |
| `src/model_var/train.sh` (11 KB, many commented lines) | `scripts/train.sh` (one dispatch table) |
| `recipes/inference.sh` + duplicated infer scripts | `scripts/infer.sh` + `src/infer/` |
| `data_dpo/list_recepts/` | `dataprep/` (+ `sys.path` bootstrap) |
| `src/sws_*.py` probes | `src/probes/` (attention / drift / prob / tf) |
| `evaluation.sh` (400+ edited `output_dir=` lines) | `evaluation/run_eval.py` + `scripts/evaluate.sh` |
| hard-coded `/mnt/users/.../lauraTSE_code_refact/...` | `TSE_OMNI_ROOT` / `DATA_ROOT` / `ASSET_ROOT` env vars |

## 2. Behaviour changes

* `--model_name` is now the only way to select an architecture
  (`src/model_registry.py`); the commented-out `from model_var... import`
  blocks in `_funcodec.py` are gone.
* `--limit_infer_length` is parsed as a real boolean (`type=_str2bool`); before,
  `bool("False")` was `True`.
* `evaluate.sh` metrics are dispatched from one runner and aggregate into
  `summary.json`; no per-run path editing.
* `train.sh` writes to `runs/<exp_name>/`, inference to
  `outputs/<mode>-<timestamp>/`, never into the code tree.
* Damaged/noisy metric outputs (`wer_direct.py`, old `cal_wer.py`,
  `get_transcript*.py`) were removed; they were one-off scripts for an
  unrelated dataset.
* The solver now filters keyword arguments by the selected model's `forward`
  signature instead of always passing `switch_times=True` (which broke every
  non-switch model).
* Visual token lists are optional: datasets without AV-HuBERT tokens train with
  zero visual targets instead of raising `KeyError`/`FileNotFoundError`.
* Training requires `PYTHONPATH=src` (set by `scripts/_env.sh`) and writes
  checkpoints under `runs/<exp_name>/`.

## 3. Not included

The following are intentionally out of scope for this cleaned repository:

* dataset corpora (VoxCeleb2, LRS3, YGD) and the mixture simulation scripts —
  they stay in the data-preparation repositories and are documented in
  `docs/data.md`;
* the full checkpoint zoo (`checkpoints/` is linked under `assets/`, not
  committed);
* exploratory one-off scripts (`patch_*.py`, `fix*.py`, `infer_repeat.py`,
  `infer_sample.py`, `plot_*.py`) that did not contribute to the paper runs.

## 4. Paths to reuse the original data

`data/` and `data_dpo/` in this repository are copies of the original lists
(and token files), so the scp files still point at the corpora paths recorded
on the original machine. If your machine mounts the corpora elsewhere, either
regenerate the lists with `dataprep/` or remap the prefixes, e.g.:

```bash
sed -i 's#/mnt/Corpus-Upload#/data/corpora#g' data/dump/wavs/*/*.scp
```
