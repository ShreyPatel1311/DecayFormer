#!/usr/bin/env python3
"""Evaluate the released DecayFormer weights with BatteryMFormer's own evaluation.

For each fold: download model.safetensors, args.json and label_scaler from the
Hub, point args.json at the local data, and run their evaluate_model.py under
the same accelerate fp16 setting their pipeline uses. Their test loader, targets
and MAPE are used unchanged.

    python scripts/pipeline/evaluate_released.py --env /path/to/work/bmf.env
    python scripts/pipeline/evaluate_released.py --env bmf.env --folds Na-ion/cond400 CALB/cond396

bmf.env is written by scripts/pipeline/prepare_data.sh (BMF_REPO, ROOT, SOH, CACHE).
Writes <workdir>/results.csv and prints per-fold and per-domain test MAPE.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from decayformer.pretrained import FOLDS, HF_REPO, download_fold  # noqa: E402

DOMAINS = ("Li-ion", "Zn-ion", "Na-ion", "CALB")


def read_env(path: str | Path) -> dict[str, str]:
    env = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def prepare_eval_dir(fold: str, env: dict, workdir: Path, repo_id: str = HF_REPO) -> Path:
    """Released files for one fold, with data paths pointing at this machine."""
    src = download_fold(fold, repo_id)
    dst = workdir / fold.replace("/", "__")
    dst.mkdir(parents=True, exist_ok=True)
    args = json.loads((src / "args.json").read_text())
    args.update(model="DecayFormer", root_path=env["ROOT"], processed_SOH_path=env["SOH"],
                cache_root=env["CACHE"], checkpoints=str(dst))
    (dst / "args.json").write_text(json.dumps(args))
    for name in ("model.safetensors", "label_scaler"):
        shutil.copyfile(src / name, dst / name)
    return dst


def evaluate_fold(fold: str, env: dict, workdir: Path, precision: str = "fp16", gpu: str = "0",
                  port: int = 29511, repo_id: str = HF_REPO) -> dict:
    """Run their evaluate_model.py on one fold; returns the overall test metrics."""
    dataset, _ = FOLDS[fold]
    run_dir = prepare_eval_dir(fold, env, workdir, repo_id)
    cmd = ["accelerate", "launch", "--mixed_precision", precision, "--num_processes", "1",
           "--main_process_port", str(port), "evaluate_model.py",
           "--args_path", str(run_dir), "--target_dataset", dataset]
    log = run_dir / "eval.log"
    with open(log, "w") as fh:
        subprocess.run(cmd, cwd=env["BMF_REPO"], check=True, stdout=fh, stderr=subprocess.STDOUT,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "WANDB_MODE": "offline"})
    res = json.loads((run_dir / "seen_unseen_results.json").read_text())["overall"]
    return dict(fold=fold, domain=fold.split("/")[0], mape=res["mape"], rmse=res["rmse"],
                mae=res["mae"], n_samples=res["num_samples"])


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    for d in DOMAINS:
        v = [r["mape"] for r in rows if r["domain"] == d]
        if v:
            out.append(dict(domain=d, n_folds=len(v), mean=statistics.mean(v),
                            std=statistics.stdev(v) if len(v) > 1 else 0.0))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, help="bmf.env written by prepare_data.sh")
    ap.add_argument("--folds", nargs="*", default=list(FOLDS), help="fold ids (default: all 22)")
    ap.add_argument("--workdir", default="released_eval")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "no"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--repo-id", default=HF_REPO)
    a = ap.parse_args()
    env, workdir = read_env(a.env), Path(a.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in a.folds:
        r = evaluate_fold(fold, env, workdir, a.precision, a.gpu, repo_id=a.repo_id)
        rows.append(r)
        print(f"{fold:<16} MAPE {r['mape']:.3f}", flush=True)
    with open(workdir / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for s in summarise(rows):
        print(f"{s['domain']:<7} {s['mean']:.3f} ± {s['std']:.3f}  ({s['n_folds']} folds)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
