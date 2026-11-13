"""Per-fold launch arguments, parsed from BatteryMFormer's own table.

Reads assets/per_fold_hyperparameters.md from their repository at run time
rather than a transcription, so the 22 configurations cannot drift from what
they published. stride = kernel_size, as the table states.

    python folds.py /path/to/BatteryMFormer              # list fold ids
    python folds.py /path/to/BatteryMFormer Li_ion/seed2024   # args for one fold
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

DATASET = {"Li_ion": "Li_ion", "ZN-coin": "ZN-coin", "Zn-ion": "ZN-coin", "ZN_coin": "ZN-coin",
           "CALB": "CALB", "NA-ion": "NA-ion", "Na-ion": "NA-ion", "NA_ion": "NA-ion"}
SPLIT = {"Li_ion": "pure_ood/Liion_split_{f}.json", "ZN-coin": "pure_ood/ZNcoin_split_{f}.json",
         "CALB": "loao/CALB_loao_{f}_seed2021.json", "NA-ion": "loao/NA-ion_loao_{f}_seed2021.json"}
# columns of their table that map straight onto run_main.py flags
FLAGS = ["learning_rate", "batch_size", "dropout", "d_model", "d_ff", "d_ffs", "k_dim",
         "mem_dim", "e_layers", "d_layers", "num_query", "num_slots", "kernel_size", "eol_threshold"]


def parse(repo: Path) -> dict[str, dict]:
    text = (repo / "assets" / "per_fold_hyperparameters.md").read_text()
    folds, ds, header = {}, None, None
    for line in text.splitlines():
        m = re.match(r"(#+)\s+(\S+)", line)
        if m:  # any heading ends the previous table; only ### names a dataset
            ds = DATASET.get(m.group(2)) if m.group(1) == "###" else None
            header = None
            continue
        if ds is None or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] in ("Fold", "Hyperparameter"):
            header = cells if cells[0] == "Fold" else None
            continue
        if header is None or set(cells[0]) <= set("-: "):
            continue
        row = dict(zip(header, cells))
        f = row["Fold"]
        folds[f"{ds}/{f}"] = {"dataset": ds, "fold": f, "seed": int(row["seed"]),
                              "split": SPLIT[ds].format(f=f), **{k: row[k] for k in FLAGS}}
    return folds


def main() -> int:
    repo = Path(sys.argv[1])
    folds = parse(repo)
    if len(sys.argv) == 2:
        print("\n".join(folds))
        return 0
    r = folds[sys.argv[2]]
    print(" ".join(f"{k}={v}" for k, v in r.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
