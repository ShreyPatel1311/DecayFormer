"""Few-shot Li-ion -> Na-ion transfer for DecayFormer (cloud box).

For each Na-ion leave-one-condition-out fold and each budget k, k training cells are drawn from the
fold's own training cells (one seeded permutation per fold, nested: the k=2 cells contain the k=1
cell, and so on). Two runs see exactly those k cells and nothing else labelled from Na-ion:

  ft       warm start from the Li-ion DecayFormer checkpoint (their --resume_existing loads the
           weights; optimiser and early stopping start fresh)
  scratch  random initialisation

Both use DecayFormer's fixed recipe through their unmodified train_fold.sh; the validation split is
the same k cells (no extra labelled Na-ion data), so early stopping watches the training cells.
Each run is scored on the fold's full test set with their evaluate_model.py, i.e. on exactly the
cells Table 1 scores the in-domain models on.

    python run_fewshot.py --bmf $BMF_REPO --root $ROOT --soh $SOH --cache $CACHE --work /workspace/fewshot \
        --pipeline /workspace/dfrepo/scripts/pipeline --folds cond400 cond401 ...
"""
import argparse, json, os, random, shutil, subprocess
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

PUB = "Godseye1311/DecayFormer"
PRIV = os.environ["HF_DATA_REPO"]
LI_CKPT = "Li-ion/{seed}"


def main():
    ap = argparse.ArgumentParser()
    for k in ("bmf", "root", "soh", "cache", "work", "pipeline"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--folds", nargs="+", default=[f"cond{c}" for c in range(400, 412)])
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--li_seed", default="seed2021")
    ap.add_argument("--draw_seed", type=int, default=0)
    ap.add_argument("--tag", default="fs")
    a = ap.parse_args()
    bmf, work = Path(a.bmf), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    pre = LI_CKPT.format(seed=a.li_seed)
    li = Path(snapshot_download(PUB, allow_patterns=[f"{pre}/*"], local_dir=work / "ckpt")) / pre
    sdir = bmf / "data_provider" / "split_json" / "fewshot_li2na"
    sdir.mkdir(parents=True, exist_ok=True)
    summary_path = work / f"summary_{a.tag}_{'_'.join(a.folds)}.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    for fold in a.folds:
        base = json.loads((bmf / f"data_provider/split_json/loao/NA-ion_loao_{fold}_seed2021.json").read_text())
        perm = list(base["train"])
        random.Random(f"{a.draw_seed}-{fold}").shuffle(perm)
        for k in a.ks:
            cells = perm[:k]
            split = dict(base, train=cells, val=cells)
            name = f"NA-ion_fs_k{k}_d{a.draw_seed}_{fold}"
            (sdir / f"{name}.json").write_text(json.dumps(split, indent=1))
            for mode in ("ft", "scratch"):
                tag = f"{mode}__k{k}__{fold}"
                if tag in summary:
                    continue
                out_root = work / "runs" / mode
                ckpt = out_root / f"DecayFormer_NA-ion_{name}_seed2021"
                if mode == "ft" and not (ckpt / "training_history.pkl").exists():
                    ckpt.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(li / "model.safetensors", ckpt / "model.safetensors")
                env = dict(os.environ, FOLD=f"NA-ion/{fold}", MODEL="DecayFormer", GPUS="0", BMF_REPO=str(bmf),
                           ROOT=a.root, SOH=a.soh, CACHE=a.cache, OUT_ROOT=str(out_root),
                           SPLIT_OVERRIDE=f"fewshot_li2na/{name}.json", PORT="29461")
                log = work / "logs" / f"{tag}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                with open(log, "w") as f:
                    rc = subprocess.run(["bash", str(Path(a.pipeline) / "train_fold.sh")], env=env,
                                        stdout=f, stderr=subprocess.STDOUT).returncode
                res = ckpt / "seen_unseen_results.json"
                if rc != 0 or not res.exists():
                    print(f"{tag}: FAILED rc={rc}; see {log}", flush=True)
                    continue
                if mode == "ft" and "[resume_existing] Loaded existing weights" not in log.read_text():
                    print(f"{tag}: WARNING warm start not confirmed in the log", flush=True)
                summary[tag] = {**json.loads(res.read_text())["overall"], "cells": cells}
                summary_path.write_text(json.dumps(summary, indent=1))
                print(f"{tag}: MAPE {summary[tag]['mape']:.3f}", flush=True)

    HfApi().upload_folder(repo_id=PRIV, repo_type="dataset", folder_path=str(work), path_in_repo="results/fewshot_li2na",
                          allow_patterns=["summary_*.json", "logs/*.log", "runs/*/*/seen_unseen_results.json",
                                          "runs/*/*/args.json", "runs/*/*/*_useable_cycle_numbers.json"],
                          commit_message=f"Few-shot Li-ion -> Na-ion ({', '.join(a.folds)})")


if __name__ == "__main__":
    main()
