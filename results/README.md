# Results

`TABLES.md` is generated from the CSV files by `make_tables.py`
(`python results/make_tables.py > results/TABLES.md`); nothing in it is typed by hand.

| File | Contents |
|---|---|
| `per_run.csv` | One row per training run: experiment, model, domain, fold, training seed, test MAPE, RMSE, MAE |
| `cross_dataset.csv` | Source-trained models on external or other-chemistry data, no target data used |
| `fewshot.csv` | Li-ion to Na-ion fine-tuning against training from scratch, k = 1, 2, 4, 8 cells |
| `uncertainty.csv` | Three-seed ensembles, per fold |

`experiment` in `per_run.csv`:

| Value | Runs |
|---|---|
| `seeds3` | Training seeds 1 to 3 on each fold's split (rented GPUs) |
| `seeds3_cluster` | Earlier Na-ion runs with the same seeds on a university cluster, DecayFormer and BatteryMFormer |
| `single_run` | One run per fold at the fold's own seed, all models and the input ablations |
| `head_ablation` | Free-form head, one run per fold |
| `released_retrain_p30` | The retrain whose weights are released, early stopping patience 30 |
| `released_retrain_p50` | Na-ion cond401 and cond402 retrained at patience 50; these are the released weights for those folds |

## What to know when reading these numbers

- **Two released models were selected with knowledge of test error.** Na-ion cond401 and
  cond402 were retrained at patience 50 because their patience-30 test MAPE (1.861 and 1.529)
  was well above that of an earlier run. They were not chosen on validation data alone. The
  patience-30 values are in `released_retrain_p30`. Neither set enters the three-seed table.
- **Recipes differ by model.** DecayFormer and BatteryMFormer use at most 300 epochs and
  patience 30. IC2ML and CPMLP use their released recipes, at most 250 epochs and patience 50.
- **BatteryMFormer on Na-ion** has three seeds only in `seeds3_cluster`, on other hardware
  than the runs it is compared with.
- **The free-form head also drops the starting-SOH anchor**, so that ablation removes the master
  curve head as a whole. It was not run on CALB.
- **Seed-ensemble intervals are not calibrated**: nominal 90% intervals cover far less.
- **End-of-life metrics** produced by `benchmarks/uncertainty` are left out of `uncertainty.csv`: the
  crossing rule used is not valid for curves that approach the threshold without crossing it.
- **Cross-chemistry and few-shot transfer** (Li-ion to Na-ion) gave no benefit and are included
  as negative results.
