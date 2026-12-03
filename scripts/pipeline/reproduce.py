#!/usr/bin/env python3
"""Retrain the runs behind Tables 1 and 2 and collect them in the format of results/per_run.csv.

    python scripts/pipeline/reproduce.py --table 1 --env work/bmf.env --dry-run
    python scripts/pipeline/reproduce.py --table 2 --env work/bmf.env --domains NA-ion --gpus 0

Each run goes through scripts/pipeline/train_fold.sh or baselines/, which carry the recipes of the paper's runs.
Command generation and result collection are tested; the full set has not been retrained through this script.
Finished runs are skipped, so the command can be repeated. Full Table 1 is 264 runs; IC2ML needs two
48 GB GPUs, BatteryMFormer and CPMLP two GPUs, DecayFormer one.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FOLDS = {"Li_ion": ["seed2021", "seed42", "seed2024"], "CALB": [f"cond{c}" for c in range(396, 400)],
         "NA-ion": [f"cond{c}" for c in range(400, 412)], "ZN-coin": ["seed2021", "seed42", "seed2024"]}
SCRIPT = {"IC2ML": "baselines/train_ic2ml.sh", "CPMLP": "baselines/train_cpmlp.sh",
          "BatteryMFormer": "baselines/train_batterymformer.sh"}
VARIANT = {"DecayFormer_no_side_inputs": "HX", "DecayFormer_llm_embedding": "HXF", "DecayFormer_free_head": "HXMFree"}
FIELDS = "experiment model domain fold train_seed mape rmse mae num_samples".split()


def jobs(table: str, domains=None, models=None):
    """(experiment, model, domain, fold, seed); seed "fold" is the fold's own."""
    if table == "1":
        spec = [("seeds3", m, s) for m in ("DecayFormer", "BatteryMFormer", "IC2ML", "CPMLP") for s in "123"]
    elif table == "1-single":
        spec = [("single_run", m, "fold") for m in ("DecayFormer", "BatteryMFormer", "IC2ML", "CPMLP")]
    else:
        spec = [("single_run", m, "fold") for m in ("DecayFormer", "DecayFormer_no_side_inputs", "DecayFormer_llm_embedding")]
        spec.append(("head_ablation", "DecayFormer_free_head", "fold"))
    return [(e, m, d, f, s) for e, m, s in spec for d, fs in FOLDS.items() for f in fs
            if (not domains or d in domains) and (not models or m in models)
            and not (m == "DecayFormer_free_head" and d == "CALB")]


def command(job, env: dict, out: Path, gpus: str):
    e, m, d, f, s = job
    if m in ("IC2ML", "CPMLP") and len(gpus.split(",")) != 2:
        raise SystemExit(f"{m}: pass two GPUs (--gpus 0,1); on one GPU its recipe would run at half the paper's batch")
    v = {**env, "FOLD": f"{d}/{f}", "OUT_ROOT": str(out / e / m / f"{d}_{f}_s{s}"), "GPUS": gpus}
    v["CKPT_RECORD"] = str(out / e / m / f"{d}_{f}_s{s}.path")
    if s != "fold":
        v["SEED"] = s
    if m not in SCRIPT:
        v["MODEL"] = VARIANT.get(m, m)
        v.update(LR="0.0005", BATCH="64")
    return ["bash", str(REPO / SCRIPT.get(m, "scripts/pipeline/train_fold.sh"))], v


def result(job, out: Path):
    e, m, d, f, s = job
    rec = out / e / m / f"{d}_{f}_s{s}.path"
    p = Path(rec.read_text().strip()) / "seen_unseen_results.json" if rec.exists() else None
    if p is None or not p.exists():
        return None
    o = json.loads(p.read_text())["overall"]
    return [e, m, d, f, s, o["mape"], o["rmse"], o["mae"], o["num_samples"]]


def run(table, env, out, gpus="0", domains=None, models=None, dry=False):
    out = Path(out)
    for job in jobs(table, domains, models):
        if result(job, out):
            continue
        cmd, v = command(job, env, out, gpus)
        print(" ".join(f"{k}={x}" for k, x in v.items() if k in ("FOLD", "MODEL", "SEED", "LR", "BATCH", "GPUS")), *cmd, flush=True)
        if dry:
            continue
        Path(v["OUT_ROOT"]).mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, env={**os.environ, **v}, check=True)
    rows = [r for j in jobs(table, domains, models) if (r := result(j, out))]
    if rows:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / f"table{table}.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(FIELDS); w.writerows(rows)
    print(f"table {table}: {len(rows)} of {len(jobs(table, domains, models))} runs finished")
    return out / f"table{table}.csv"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True, choices=["1", "1-single", "2"])
    ap.add_argument("--env", required=True, help="bmf.env written by prepare_data.sh")
    ap.add_argument("--out", default=str(REPO / "work" / "retrained"))
    ap.add_argument("--gpus", default="0", help="e.g. 0 or 0,1")
    ap.add_argument("--domains", nargs="+", choices=list(FOLDS))
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    env = dict(l.split("=", 1) for l in Path(a.env).read_text().splitlines() if "=" in l)
    run(a.table, env, a.out, a.gpus, a.domains, a.models, a.dry_run)


if __name__ == "__main__":
    main()
