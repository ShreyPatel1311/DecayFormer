"""Zero-shot evaluation of BatteryLife Li-ion fold models on the WZU cells (runs on a cloud box).

Steps (each skipped if its output exists):
  1. download WZU (curves + author's processed capacities) from the private HF results repo
  2. convert to BatteryLife cleaned-data format (convert_wzu.py)
  3. BatteryMFormer's own SOH pipeline on the full-life files: generate_soh.py, then preprocess.py's
     process_dataset('WZU'); time_normalization.py on the early-cycle files
  4. WZU test split + prompt-embedding file (zero vectors for WZU cells: only BatteryMFormer reads them,
     and it is evaluated separately once its protocol text is decided)
  5. for every requested checkpoint: download it, repoint args.json at the WZU data, run their
     evaluate_model.py (accelerate, fp16), keep seen_unseen_results.json + per-input-length MAPE
  6. upload the small result files to the private repo under results/zeroshot_wzu/

usage: python run_wzu_zeroshot.py --bmf /workspace/BatteryMFormer --work /workspace/wzu \
           --models DecayFormer IC2ML CPMLP --seeds seed2021 seed42 seed2024 [--limit 10]
"""
import argparse, json, os, pickle, shutil, subprocess, sys
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, snapshot_download

HERE = Path(__file__).resolve().parent
PUB = "Godseye1311/DecayFormer"
CKPT = {   # (repo path prefix in the public repo) -> files: args.json, label_scaler, model.safetensors
    "DecayFormer": "Li-ion/{seed}",
    "IC2ML": "baselines/ic2ml_liion/IC2ML__Li_ion__{seed}",
    "CPMLP": "baselines/cpmlp_liion/CPMLP__Li_ion__{seed}",
    "BatteryMFormer": "baselines/batterymformer_liion/BatteryMFormer__Li_ion__{seed}",
}
PRIV = os.environ["HF_DATA_REPO"]


def sh(cmd, cwd=None, log=None, env=None):
    print("+", " ".join(map(str, cmd)), flush=True)
    out = open(log, "w") if log else None
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True, stdout=out, stderr=subprocess.STDOUT if out else None,
                   env={**os.environ, **(env or {})})


def patch_loader(bmf: Path):
    """Their loader rejects unknown dataset prefixes; add WZU (evaluation-only, no logic change)."""
    p = bmf / "data_provider" / "data_loader_soh_optimized.py"
    t = p.read_text()
    if "startswith('WZU')" in t:
        return
    anchor = "        elif prefix.startswith('NA-ion'):"
    assert anchor in t
    t = t.replace(anchor, "        elif prefix.startswith('WZU'):\n"
                          "            data = pickle.load(open(f'{self.root_path}/WZU/{file_name}', 'rb'))\n" + anchor, 1)
    p.write_text(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bmf", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--models", nargs="+", default=["DecayFormer", "IC2ML", "CPMLP"])
    ap.add_argument("--seeds", nargs="+", default=["seed2021", "seed42", "seed2024"])
    ap.add_argument("--limit", type=int, default=0, help="convert only the first K cells (pilot)")
    a = ap.parse_args()
    bmf, work = Path(a.bmf), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    raw, conv = work / "raw", work / ("conv" if not a.limit else f"conv_pilot{a.limit}")

    # 1. data
    if not (raw / "done").exists():
        snapshot_download(PRIV, repo_type="dataset", local_dir=raw, max_workers=16,
                          allow_patterns=["raw/WZU_randomized/Processed_Data*/1_Early_Current_Voltage_data/*",
                                          "raw/WZU_randomized/Processed_Data*/2_Processed_data/*"])
        (raw / "done").write_text("ok")
    wzu_root = raw / "raw" / "WZU_randomized"

    # 2. convert
    if not (conv / "conversion_report.csv").exists():
        cmd = [sys.executable, HERE / "convert_wzu.py", wzu_root, conv]
        if a.limit:
            cmd += ["--limit", a.limit]
        sh(cmd)

    # 3. their SOH pipeline + time normalisation
    soh, psoh = conv / "SOH", conv / "processed_SOH"
    if not (psoh / "WZU").exists():
        sh([sys.executable, "process_scripts/generate_soh.py", "--cleaned_data_root", conv / "full",
            "--output_root", soh, "--datasets", "WZU", "--num_workers", "8"], cwd=bmf, log=conv / "generate_soh.log")
        sh([sys.executable, "-c",
            "import sys; sys.path.insert(0,'process_scripts'); import preprocess as P; from pathlib import Path; "
            f"P.BASE_INPUT_DIR=Path(r'{soh}'); P.BASE_OUTPUT_DIR=Path(r'{psoh}'); P.process_dataset('WZU')"],
           cwd=bmf, log=conv / "preprocess.log")
        sh([sys.executable, "process_scripts/time_normalization.py", "--input", conv / "early", "--quiet"],
           cwd=bmf, log=conv / "time_normalization.log")

    # 4. split + prompt embeddings
    kept = sorted(p.name for p in (psoh / "WZU").glob("*.pkl") if (conv / "early" / "WZU" / p.name).exists())
    # exclude cells whose two capacity sources disagree at cycle 1 (curves vs author's processed series):
    # their target trajectory may not be aligned with the input cycles
    import csv
    rep = {r["cell"]: r for r in csv.DictReader(open(conv / "conversion_report.csv"))}
    def mismatch(n):
        r = rep.get(n)
        try:
            e, p = float(r["qd1_early"]), float(r["qd1_processed"])
            return not (abs(e - p) <= 0.02 * p)
        except Exception:
            return True
    excluded = [n for n in kept if mismatch(n)]
    kept = [n for n in kept if n not in excluded]
    (conv / "excluded_cells.json").write_text(json.dumps(
        {n: {"qd1_early": rep.get(n, {}).get("qd1_early"), "qd1_processed": rep.get(n, {}).get("qd1_processed")}
         for n in excluded}, indent=1))
    print(f"excluded for capacity mismatch at cycle 1: {len(excluded)}", flush=True)
    split = conv / "wzu_split.json"
    split.write_text(json.dumps({"train": [], "val": [], "test": kept}))
    base = pickle.load(open(bmf / "data_provider/prompt_embeddings/Qwen3_total.pkl", "rb"))
    dim = np.asarray(next(iter(base.values()))).shape
    prompts = dict(base, **{n: np.zeros(dim, dtype=np.float32) for n in kept})
    pickle.dump(prompts, open(conv / "wzu_prompts.pkl", "wb"))
    print(f"WZU test cells after their SOH filters: {len(kept)}", flush=True)

    # 5. evaluate
    patch_loader(bmf)
    api = HfApi()
    results = {}
    for model in a.models:
        for seed in a.seeds:
            tag = f"{model}__{seed}"
            d = conv / "eval" / tag
            if (d / "seen_unseen_results.json").exists():
                results[tag] = json.loads((d / "seen_unseen_results.json").read_text())["overall"]; continue
            pre = CKPT[model].format(seed=seed)
            src = Path(snapshot_download(PUB, allow_patterns=[f"{pre}/args.json", f"{pre}/label_scaler",
                                                               f"{pre}/model.safetensors"], local_dir=work / "ckpt")) / pre
            d.mkdir(parents=True, exist_ok=True)
            args = json.loads((src / "args.json").read_text())
            args.update(root_path=str(conv / "early"), processed_SOH_path=str(psoh), cache_root=str(conv / "cache" / tag),
                        checkpoints=str(d), split_json_path=str(split), prompt_embeddings_path=str(conv / "wzu_prompts.pkl"))
            (d / "args.json").write_text(json.dumps(args))
            for f in ("model.safetensors", "label_scaler"):
                shutil.copyfile(src / f, d / f)
            sh(["accelerate", "launch", "--mixed_precision", "fp16", "--num_processes", "1", "--main_process_port", "29533",
                "evaluate_model.py", "--args_path", d, "--target_dataset", "Li_ion"],
               cwd=bmf, log=d / "eval.log", env={"WANDB_MODE": "offline"})
            results[tag] = json.loads((d / "seen_unseen_results.json").read_text())["overall"]
            print(f"{tag}: zero-shot WZU MAPE {results[tag]['mape']:.3f} on {results[tag]['num_samples']} samples", flush=True)

    # 6. upload small results
    out = conv / "summary.json"
    out.write_text(json.dumps(results, indent=1))
    api.upload_folder(repo_id=PRIV, repo_type="dataset", folder_path=str(conv),
                      path_in_repo=f"results/zeroshot_wzu/{conv.name}",
                      allow_patterns=["summary.json", "conversion_report.csv", "wzu_split.json", "excluded_cells.json", "*.log",
                                      "eval/*/seen_unseen_results.json", "eval/*/*_useable_cycle_numbers.json", "eval/*/eval.log"],
                      commit_message=f"WZU zero-shot ({conv.name})")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
