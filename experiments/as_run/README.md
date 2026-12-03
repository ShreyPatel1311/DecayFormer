# Training code as run

The `seeds3`, `single_run`, `head_ablation` and `released_retrain_*` DecayFormer runs in `results/` were
produced by this code, where DecayFormer is named `HXM` (the
`single_run` and `released_retrain_*` sets by earlier revisions of it). `src/decayformer/` is the cleaned-up version of
the same model; the released weights were trained here and are loaded there.

| Name here | Model |
|---|---|
| `HXM` | DecayFormer |
| `HX` | without the measured side inputs |
| `HXF` | with the protocol text embedding |
| `HXMFree` | with a free-form head instead of the master curve head |

- `src/mambaformer/models/`: model source. DecayFormer uses `traj.py`, `fused.py`, `scan.py`, `socview.py`,
  `embeds.py`, `ffn.py`, and helpers in `baselines.py`; the other files belong to earlier experiments.
- `bmf_official/hx_adapter/`, `install_hx.sh`: registration in BatteryMFormer's pipeline.
- `bmf_official/train_*.sh`: one-fold training for BatteryMFormer, DecayFormer and the baselines.
- `bmf_official/fleets/`: the exact run lists and settings.
- `bmf_official/vast_*`, `fleet_watchdog.py`, `job_*.sh`, `hf_sync.py`, `supervise.sh`: the rented-GPU harness.
  Paths and labels are those of the original project, so these are for reading rather than
  running unmodified. `hf_sync.py` is the current file; most runs used the version before the
  hourly snapshot limit.

`prepare.sh` can fetch pre-built inputs from a private store; without it, it falls back to the public
BatteryLife download.
