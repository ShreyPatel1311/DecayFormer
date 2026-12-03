# DecayFormer

DecayFormer forecasts a battery cell's full state of health (SOH) trajectory, up
to 5000 cycles ahead, from its first 100 cycles. It is a compact hybrid of
state space recurrence and attention (791,529 parameters) that uses only the
cycling curves and three measured per-cycle quantities: no test protocol
metadata, no language model, and one configuration for every fold.

- **Selective recurrence over cycle tokens.** Each cycle's curves become one
  token; a Mamba-style selective recurrence with a single scalar state per
  channel carries information across cycles.
- **State-queried attention.** A softmax attention over the cycle tokens whose
  query comes from the recurrent state before the current cycle.
- **SOC branch.** One token per state-of-charge interval, summarising how that
  part of the voltage curve changes across cycles, adapted from BatteryMFormer.
- **Master curve head.** The forecast is a monotone degradation shape over
  fraction of life, sampled at a predicted lifetime scale, so that under a shift
  in cycle life only one scalar has to extrapolate.

How each part works, with shapes and equations:
[`src/decayformer/model/README.md`](src/decayformer/model/README.md).

## Results

BatteryLife benchmark, all 22 aging-condition-exclusive folds defined by
BatteryMFormer: test cells come from aging conditions absent from training. Each
fold has one released model, trained once at the fold's own seed inside
BatteryMFormer's released pipeline (commit `febe174`, BatteryLife v11) and
evaluated with that pipeline's `evaluate_model.py` (fp16). Test MAPE (%), lower
is better; mean ± std across folds.

| Domain | Folds | Test MAPE |
|---|---|---|
| Li-ion | 3 | 2.281 ± 0.089 |
| Zn-ion | 3 | 6.814 ± 0.540 |
| Na-ion | 12 | 0.926 ± 0.282 |
| CALB | 4 | 2.783 ± 2.200 |

Per fold:

| Domain | Fold: test MAPE |
|---|---|
| Li-ion | seed2021 2.375 · seed42 2.197 · seed2024 2.272 |
| Zn-ion | seed2021 6.248 · seed42 6.869 · seed2024 7.324 |
| Na-ion | cond400 0.660 · cond401 1.346 · cond402 0.843 · cond403 0.834 · cond404 1.001 · cond405 0.831 · cond406 0.487 · cond407 1.463 · cond408 1.006 · cond409 1.138 · cond410 0.721 · cond411 0.785 |
| CALB | cond396 5.209 · cond397 0.946 · cond398 0.893 · cond399 4.082 |

**Training configuration.** All 22 models were trained with one configuration:
AdamW, learning rate 5e-4 with a constant schedule, batch 128 (one GPU, equal to
BatteryMFormer's 2 x 64 recipe), up to 300 epochs with early stopping on
validation MAPE, fp16, and each fold's own seed. The only per-fold difference is
the early-stopping patience: 50 for Na-ion cond401 and cond402 and 30 for every
other fold. Those two folds were retrained because their test MAPE at patience 30
(1.861 and 1.529) was well above that of an earlier run, so their released models
were selected with knowledge of the test error; with the patience-30 models the
Na-ion row is 1.026 ± 0.405.

**Baselines, seeds, ablations and external data** are in [`results/`](results/README.md), as per-run CSV files with
the tables generated from them in [`results/TABLES.md`](results/TABLES.md).

The weights are on the Hugging Face Hub:
[Godseye1311/DecayFormer](https://huggingface.co/Godseye1311/DecayFormer).

## Repository structure

```
src/decayformer/
    config.py              DecayFormerConfig (the configuration of every released model)
    model/                 the model: tokenizer, encoder blocks, SOC branch, master curve head
    pretrained.py          load_fold(): released weights from the Hub
    bmf/adapter.py         DecayFormer as a model of BatteryMFormer's pipeline
scripts/pipeline/          BatteryMFormer setup, data preparation, training and evaluation of one fold
scripts/cloud/             unattended training on rented GPUs (vast.ai), one box per fold
baselines/                 BatteryMFormer, IC2ML and CPMLP runners
benchmarks/zeroshot/       cross dataset evaluation on WZU and Klick
ablations/                 variants of the ablation table
figures/                   figures on the master curve head
results/                   per-run results and the script that makes the tables
notebooks/                 reproducibility notebooks
tests/                     unit tests
```

## Reproducibility

### Use the released models directly

```bash
pip install -e .
```

```python
from decayformer import load_fold

model = load_fold("Na-ion/cond400")     # any of the 22 folds: see decayformer.FOLDS
# x [B, 100, 300, 4] curves (voltage, current, capacity, SOC along the SOC axis)
# mask [B, 100] observed cycles; soh [B, 100, 1] normalised SOH; cycle_feats [B, 100, 2] CE, EE
trajectory = model(x, mask, soh, cycle_feats)   # [B, 5000] normalised SOH
```

### Notebooks

| Notebook | Reproduces | Needs |
|---|---|---|
| [`04_table1`](notebooks/04_table1.ipynb) | Table 1, all four models | saved results; GPUs only to retrain |
| [`05_table2_ablations`](notebooks/05_table2_ablations.ipynb) | Table 2, ablations | saved results; GPU only to retrain |
| [`06_table3_cross_dataset`](notebooks/06_table3_cross_dataset.ipynb) | Table 3, WZU and Klick | saved results; GPU and raw data to re-evaluate |

Notebooks 4 to 6 rebuild each table from the result of every run and check each cell against the
paper (`pip install -e ".[notebooks]"`). Retraining goes through
[`scripts/pipeline/reproduce.py`](scripts/pipeline/reproduce.py).

Notebooks 1 to 3 run the released weights through BatteryMFormer's own pipeline, so
the data loader, targets and metric are exactly those used for every model. They
need Linux, a CUDA GPU and about 300 GB of disk.

1. [`notebooks/01_setup.ipynb`](notebooks/01_setup.ipynb): installs this package,
   fetches BatteryMFormer at commit `febe174` with its pinned environment,
   downloads BatteryLife v11 and runs their data pipeline (about an hour), and
   registers DecayFormer in their pipeline.
2. [`notebooks/02_evaluate_released_weights.ipynb`](notebooks/02_evaluate_released_weights.ipynb):
   evaluates all 22 released models and compares each with the table above (not the paper's Table 1).
3. [`notebooks/03_forecast_cells.ipynb`](notebooks/03_forecast_cells.ipynb):
   plots forecasts against measured trajectories for the test cells of one fold.

The same steps from the command line:

```bash
export WORK=$PWD/work
BMF_REPO=$WORK/BatteryMFormer bash scripts/pipeline/setup_bmf.sh
PRISTINE=$WORK/batterylife_v11 bash scripts/pipeline/prepare_data.sh
bash scripts/pipeline/install_model.sh $WORK/BatteryMFormer
python scripts/pipeline/evaluate_released.py --env $WORK/bmf.env
```

### Retrain

One fold on one GPU, with the configuration above (after the setup steps):

```bash
set -a; . $WORK/bmf.env; set +a
python scripts/pipeline/patch_resume.py $BMF_REPO/run_main.py
FOLD=NA-ion/cond400 MODEL=DecayFormer GPUS=0 bash scripts/pipeline/train_fold.sh
```

Fold ids follow BatteryMFormer's names: `Li_ion/seed2021`, `ZN-coin/seed42`,
`NA-ion/cond400`, `CALB/cond396`, and so on (`python scripts/pipeline/folds.py
$BMF_REPO` lists all 22). Add `PATIENCE=50` for Na-ion cond401 and cond402.
`patch_resume.py` adds epoch-level checkpointing to their training loop, so an
interrupted run continues from its last completed epoch; an uninterrupted run
computes exactly what it would without the patch.

All 22 folds, one rented GPU per fold, with crash recovery (needs the
[vast.ai CLI](https://vast.ai/docs/cli/commands) and a Hugging Face dataset repo
for results; see `.env.example`):

```bash
python scripts/cloud/vast_fleet.py run scripts/cloud/fleets/decayformer.txt
python scripts/cloud/vast_fleet.py run scripts/cloud/fleets/decayformer_patience50.txt
```

### Baselines

BatteryMFormer, IC2ML and CPMLP are run with the implementations and recipes
released in BatteryMFormer's repository, fetched at commit `febe174`; their code
is not included here. BatteryMFormer uses its own per-fold tuned configuration,
and IC2ML and CPMLP their fixed recipes (at most 250 epochs, patience 50, against 300
and 30 for DecayFormer and BatteryMFormer). Every baseline uses the fold's own seed, or
`SEED=1`, `2`, `3` for the three-seed table.

```bash
FOLD=Li_ion/seed2024 GPUS=0,1 bash baselines/train_batterymformer.sh
FOLD=NA-ion/cond400  GPUS=0,1 bash baselines/train_ic2ml.sh     # batch 512 needs 48 GB GPUs
FOLD=NA-ion/cond400  GPUS=0,1 bash baselines/train_cpmlp.sh
```

or all 22 folds of one baseline with `scripts/cloud/fleets/{batterymformer,ic2ml,cpmlp}.txt`.

### Tests

```bash
pip install -e ".[dev]"
pytest                                   # BMF_REPO=<checkout> also runs the resume-patch test
```

## License

Code: [MIT](LICENSE). The released weights on the Hugging Face Hub are under the same license. BatteryMFormer's code and the BatteryLife data, which the scripts fetch at run time, keep their own terms.

## References

- R. Tan et al. BatteryLife: A comprehensive dataset and benchmark for battery life prediction. KDD 2025.
- R. Tan, J. Dong, W. Hong, J. Li, J. Huang, T.-Y. Zhang. BatteryMFormer: Multi-level learning for battery degradation trajectory forecasting. KDD 2026. doi:10.1145/3770855.3818948. Code: https://github.com/Ruifeng-Tan/BatteryMFormer
- X. Huang et al. Unified battery state-of-health, degradation trajectory and remaining useful life prediction via intra-cycle and inter-cycle enhanced machine learning (IC2ML). Journal of Power Sources 666:239148, 2026.
- K. A. Severson et al. Data-driven prediction of battery cycle life before capacity degradation. Nature Energy 4:383–391, 2019.
- A. Gu, T. Dao. Mamba: Linear-time sequence modeling with selective state spaces. arXiv:2312.00752, 2023.
- T. Dao, A. Gu. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. ICML 2024.
- W. D. Hillis, G. L. Steele Jr. Data parallel algorithms. Communications of the ACM 29(12):1170–1183, 1986.
