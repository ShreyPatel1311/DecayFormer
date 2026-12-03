# Benchmarks beyond the 22 folds

| Folder | What it does | Status |
|---|---|---|
| `zeroshot/` | Converts WZU and Klick to BatteryLife format and evaluates the fold models on them; `run_crosschem.py` evaluates Li-ion models on Na-ion folds. No target data is used for training or selection. | run |
| `fewshot/` | Fine-tunes the Li-ion model on k Na-ion cells | run; uses `SPLIT_OVERRIDE` of `scripts/pipeline/train_fold.sh` |
| `uncertainty/` | Three-seed ensembles | run; its end-of-life metrics are not valid (see `results/README.md`) |
| `efficiency/` | Parameters, FLOPs, latency | **not run to completion** |

These scripts expect a machine prepared by `scripts/pipeline/`, and the external raw data in a store named
by `HF_DATA_REPO`; the raw files are not redistributed here.
