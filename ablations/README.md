# Ablation variants

The model code the variants were trained with; DecayFormer is named `HXM` in it.

| Name | Variant |
|---|---|
| `HXM` | DecayFormer |
| `HX` | without the measured side inputs |
| `HXF` | with the protocol text embedding |
| `HXMFree` | free-form head instead of the master curve head (also without the starting-SOH anchor) |

```bash
bash ablations/install_hx.sh $BMF_REPO ablations/src      # after scripts/pipeline setup
FOLD=NA-ion/cond400 MODEL=HX LR=0.0005 BATCH=64 GPUS=0 bash scripts/pipeline/train_fold.sh
```

Pass `LR` and `BATCH` as shown: `train_fold.sh` sets them by itself only for `MODEL=DecayFormer`.
