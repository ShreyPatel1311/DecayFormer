# Figures

1. `extract_on_box.py` runs inside a prepared BatteryMFormer checkout with the `ablations/` models installed and
   writes one file per fold model. It reads fold directories (`args.json`, `label_scaler`, `model.safetensors`)
   from the Hugging Face repo named by `HF_DATA_REPO`.
2. `python figures/make_figures.py --raw <that folder> --out <folder>` draws the lifetime correction figure and
   the master curve figure and writes the numbers behind them.

The figures use the released fold models, not the runs in the results tables.
