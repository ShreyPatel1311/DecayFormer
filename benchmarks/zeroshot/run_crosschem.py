"""Cross-chemistry zero-shot: Li-ion fold models evaluated on BatteryLife's Na-ion cells (cloud box).

No Na-ion cell, condition or curve was seen in training: every model here was trained on one of
BatteryMFormer's three Li-ion pure-OOD splits. Each Li-ion model is scored on each of the 12 Na-ion
leave-one-condition-out test sets, exactly the cells and samples the in-domain Na-ion models of
Table 1 are scored on, so the two can be compared fold by fold.

Runs inside a box set up by the MambaFormer harness with SETUP_ONLY=1 and a Na-ion fold (Na-ion
bundle: cleaned/NA-ion, SOH, processed_SOH; HX models registered):

    python run_crosschem.py --bmf /workspace/BatteryMFormer --root /workspace/cleaned \
        --soh /workspace/processed_SOH --work /workspace/crosschem

Per (model, Li-ion split, Na-ion fold) it downloads the checkpoint from the public repo, repoints
args.json at the Na-ion data and the fold's split, and runs their own evaluate_model.py
(--target_dataset NA-ion).
Results go to the private repo under results/crosschem_li2na/.
"""
import argparse, json, os, shutil, subprocess
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

PUB = "Godseye1311/DecayFormer"
PRIV = os.environ["HF_DATA_REPO"]
CKPT = {   # public-repo prefix of each Li-ion model; files: args.json, label_scaler, model.safetensors
    "DecayFormer": ("Li-ion/{seed}", ["seed2021", "seed42", "seed2024"]),
    "IC2ML": ("baselines/ic2ml_liion/IC2ML__Li_ion__{seed}", ["seed2021", "seed42", "seed2024"]),
    "CPMLP": ("baselines/cpmlp_liion/CPMLP__Li_ion__{seed}", ["seed2021", "seed42", "seed2024"]),
    "BatteryMFormer": ("baselines/batterymformer_liion/BatteryMFormer__Li_ion__{seed}", None),  # whichever exist
}
NA_FOLDS = [f"cond{c}" for c in range(400, 412)]


def sh(cmd, cwd=None, log=None, env=None):
    with open(log, "w") as out:
        return subprocess.run(list(map(str, cmd)), cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                              env={**os.environ, **(env or {})}).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bmf", required=True); ap.add_argument("--root", required=True)
    ap.add_argument("--soh", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--models", nargs="+", default=list(CKPT))
    ap.add_argument("--folds", nargs="+", default=NA_FOLDS)
    ap.add_argument("--port", type=int, default=29541)
    a = ap.parse_args()
    bmf, work = Path(a.bmf), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    pub_files = set(api.list_repo_files(PUB))
    results = json.loads((work / "summary.json").read_text()) if (work / "summary.json").exists() else {}

    for model in a.models:
        pre_t, seeds = CKPT[model]
        if seeds is None:
            seeds = [s for s in ["seed2021", "seed42", "seed2024"] if f"{pre_t.format(seed=s)}/model.safetensors" in pub_files]
        for seed in seeds:
            pre = pre_t.format(seed=seed)
            src = Path(snapshot_download(PUB, allow_patterns=[f"{pre}/args.json", f"{pre}/label_scaler",
                                                               f"{pre}/model.safetensors"], local_dir=work / "ckpt")) / pre
            for fold in a.folds:
                tag = f"{model}__Li_{seed}__Na_{fold}"
                d = work / "eval" / tag
                if (d / "seen_unseen_results.json").exists():
                    results[tag] = json.loads((d / "seen_unseen_results.json").read_text())["overall"]
                    continue
                d.mkdir(parents=True, exist_ok=True)
                args = json.loads((src / "args.json").read_text())
                args.update(root_path=a.root, processed_SOH_path=a.soh, cache_root=str(work / "cache"),
                            checkpoints=str(d), split_json_path=f"./data_provider/split_json/loao/NA-ion_loao_{fold}_seed2021.json")
                args.pop("split_tag", None)
                (d / "args.json").write_text(json.dumps(args))
                for f in ("model.safetensors", "label_scaler"):
                    shutil.copyfile(src / f, d / f)
                rc = sh(["accelerate", "launch", "--mixed_precision", "fp16", "--num_processes", "1",
                         "--main_process_port", a.port, "evaluate_model.py", "--args_path", d, "--target_dataset", "NA-ion"],
                        cwd=bmf, log=d / "eval.log", env={"WANDB_MODE": "offline"})
                if rc != 0 or not (d / "seen_unseen_results.json").exists():
                    print(f"{tag}: FAILED (rc={rc}); see {d / 'eval.log'}", flush=True)
                    continue
                results[tag] = json.loads((d / "seen_unseen_results.json").read_text())["overall"]
                print(f"{tag}: MAPE {results[tag]['mape']:.3f} on {results[tag]['num_samples']} samples", flush=True)
                (work / "summary.json").write_text(json.dumps(results, indent=1))

    (work / "summary.json").write_text(json.dumps(results, indent=1))
    api.upload_folder(repo_id=PRIV, repo_type="dataset", folder_path=str(work), path_in_repo="results/crosschem_li2na",
                      allow_patterns=["summary.json", "eval/*/seen_unseen_results.json",
                                      "eval/*/*_useable_cycle_numbers.json", "eval/*/eval.log", "eval/*/args.json"],
                      commit_message="Cross-chemistry zero-shot: Li-ion models on BatteryLife Na-ion folds")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
