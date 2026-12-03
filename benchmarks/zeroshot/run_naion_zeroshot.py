"""Zero-shot evaluation of BatteryLife Na-ion fold models on the external Na-ion cells of Klick et al. (cloud box).

Steps (each skipped if its output exists):
  1. download the cycling files (check-ups and calendar cells excluded) from the private HF repo
  2. convert to BatteryLife cleaned-data format (convert_naion_klick.py), dataset prefix NAK
  3. BatteryMFormer's own SOH pipeline on the full-life files: generate_soh.py, then preprocess.py's
     process_dataset('NAK'); time_normalization.py on the early-cycle files
  4. test split + prompt-embedding file (zero vectors for these cells: only BatteryMFormer reads them,
     and it is evaluated separately once its protocol text is decided)
  5. for every requested checkpoint: download it, repoint args.json at the converted data, run their
     evaluate_model.py (accelerate, fp16), keep seen_unseen_results.json + per-input-length MAPE
  6. upload the small result files to the private repo under results/zeroshot_naion/

usage: python run_naion_zeroshot.py --bmf /workspace/BatteryMFormer --work /workspace/naion \
           --models DecayFormer IC2ML CPMLP --seeds cond400 ... cond411 [--limit 10]
(--seeds holds the leave-one-condition-out fold names; none of these models saw any of these cells)
"""
import argparse, json, os, pickle, shutil, subprocess, sys
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, snapshot_download

HERE = Path(__file__).resolve().parent
PUB = "Godseye1311/DecayFormer"
CKPT = {   # (repo path prefix in the public repo) -> files: args.json, label_scaler, model.safetensors
    "DecayFormer": "Na-ion/{seed}",
    "IC2ML": "baselines/ic2ml_naion/IC2ML__NA-ion__{seed}",
    "CPMLP": "baselines/cpmlp_naion/CPMLP__NA-ion__{seed}",
}
PRIV = os.environ["HF_DATA_REPO"]


def sh(cmd, cwd=None, log=None, env=None):
    print("+", " ".join(map(str, cmd)), flush=True)
    out = open(log, "w") if log else None
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True, stdout=out, stderr=subprocess.STDOUT if out else None,
                   env={**os.environ, **(env or {})})


def patch_loader(bmf: Path):
    """Their loader rejects unknown dataset prefixes; add NAK (evaluation-only, no logic change)."""
    p = bmf / "data_provider" / "data_loader_soh_optimized.py"
    t = p.read_text()
    if "startswith('NAK')" in t:
        return
    anchor = "        elif prefix.startswith('NA-ion'):"
    assert anchor in t
    t = t.replace(anchor, "        elif prefix.startswith('NAK'):\n"
                          "            data = pickle.load(open(f'{self.root_path}/NAK/{file_name}', 'rb'))\n" + anchor, 1)
    p.write_text(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bmf", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--models", nargs="+", default=["DecayFormer", "IC2ML", "CPMLP"])
    ap.add_argument("--seeds", nargs="+", default=[f"cond{c}" for c in range(400, 412)])
    ap.add_argument("--limit", type=int, default=0, help="convert only the first K cells (pilot)")
    a = ap.parse_args()
    bmf, work = Path(a.bmf), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    raw, conv = work / "raw", work / ("conv" if not a.limit else f"conv_pilot{a.limit}")

    # 1. data
    if not (raw / "done").exists():
        snapshot_download(PRIV, repo_type="dataset", local_dir=raw, max_workers=16,
                          allow_patterns=["raw/NaIon_Klick_gassing/DOD*/Cycling_Periods/*.ird",
                                          "raw/NaIon_Klick_gassing/DOD*_RT/*.ird"])
        (raw / "done").write_text("ok")
    src_root = raw / "raw" / "NaIon_Klick_gassing"

    # 2. convert
    if not (conv / "conversion_report.csv").exists():
        cmd = [sys.executable, HERE / "convert_naion_klick.py", src_root, conv]
        if a.limit:
            cmd += ["--limit", a.limit]
        sh(cmd)

    # 3. their SOH pipeline + time normalisation
    soh, psoh = conv / "SOH", conv / "processed_SOH"
    if not (psoh / "NAK").exists():
        sh([sys.executable, "process_scripts/generate_soh.py", "--cleaned_data_root", conv / "full",
            "--output_root", soh, "--datasets", "NAK", "--num_workers", "8"], cwd=bmf, log=conv / "generate_soh.log")
        sh([sys.executable, "-c",
            "import sys; sys.path.insert(0,'process_scripts'); import preprocess as P; from pathlib import Path; "
            f"P.BASE_INPUT_DIR=Path(r'{soh}'); P.BASE_OUTPUT_DIR=Path(r'{psoh}'); P.process_dataset('NAK')"],
           cwd=bmf, log=conv / "preprocess.log")
        sh([sys.executable, "process_scripts/time_normalization.py", "--input", conv / "early", "--quiet"],
           cwd=bmf, log=conv / "time_normalization.log")

    # 4. split + prompt embeddings
    kept = sorted(p.name for p in (psoh / "NAK").glob("*.pkl") if (conv / "early" / "NAK" / p.name).exists())
    (conv / "excluded_cells.json").write_text("{}")
    split = conv / "naion_split.json"
    split.write_text(json.dumps({"train": [], "val": [], "test": kept}))
    base = pickle.load(open(bmf / "data_provider/prompt_embeddings/Qwen3_total.pkl", "rb"))
    dim = np.asarray(next(iter(base.values()))).shape
    prompts = dict(base, **{n: np.zeros(dim, dtype=np.float32) for n in kept})
    pickle.dump(prompts, open(conv / "naion_prompts.pkl", "wb"))
    print(f"test cells after their SOH filters: {len(kept)}", flush=True)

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
                        checkpoints=str(d), split_json_path=str(split), prompt_embeddings_path=str(conv / "naion_prompts.pkl"))
            (d / "args.json").write_text(json.dumps(args))
            for f in ("model.safetensors", "label_scaler"):
                shutil.copyfile(src / f, d / f)
            sh(["accelerate", "launch", "--mixed_precision", "fp16", "--num_processes", "1", "--main_process_port", "29533",
                "evaluate_model.py", "--args_path", d, "--target_dataset", "NA-ion"],
               cwd=bmf, log=d / "eval.log", env={"WANDB_MODE": "offline"})
            results[tag] = json.loads((d / "seen_unseen_results.json").read_text())["overall"]
            print(f"{tag}: zero-shot Na-ion (Klick) MAPE {results[tag]['mape']:.3f} on {results[tag]['num_samples']} samples", flush=True)

    # 6. upload small results
    out = conv / "summary.json"
    out.write_text(json.dumps(results, indent=1))
    api.upload_folder(repo_id=PRIV, repo_type="dataset", folder_path=str(conv),
                      path_in_repo=f"results/zeroshot_naion/{conv.name}",
                      allow_patterns=["summary.json", "conversion_report.csv", "naion_split.json", "excluded_cells.json", "*.log",
                                      "eval/*/seen_unseen_results.json", "eval/*/*_useable_cycle_numbers.json", "eval/*/eval.log"],
                      commit_message=f"Na-ion (Klick) zero-shot ({conv.name})")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
