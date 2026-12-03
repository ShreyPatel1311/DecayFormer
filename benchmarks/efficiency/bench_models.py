"""Size, compute and inference latency of every model in Table 1, on identical real inputs.

For each checkpoint directory (args.json, label_scaler, model.safetensors) this builds the model
exactly as BatteryMFormer's evaluate_model.py does, takes real test batches from their own loader
(Na-ion fold cond400; every model receives the same cells), and reports:
  params      trainable parameters
  GFLOPs      forward FLOPs for one cell-sample, counted by torch.utils.flop_counter (matmul/conv/
              attention ops; elementwise work such as a scan's gating is not counted, so recurrent
              models are if anything flattered less than attention ones)
  latency     median wall time of one forward pass, batch 1 and batch 64, on CPU (fixed threads)
              and on GPU when present (CUDA-synchronised)

    python bench_models.py --bmf <BatteryMFormer checkout with DecayFormer registered> \
        --root <cleaned> --soh <processed_SOH> --out bench.json <ckpt_dir> [<ckpt_dir> ...]
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

import numpy as np
import torch


def forward(model, batch, mode):
    (cyc, cmask, soh_in, soh_traj, tmask, cond, soc, cfeat, life, names) = batch
    if mode == "current_voltage":
        return model(cycle_curve_data=cyc, curve_attn_mask=cmask, aging_condition_embedding=cond,
                     soh_trajectory=soh_traj, trajectory_mask=tmask, soc_input=soc, soh_input=soh_in,
                     cycle_level_features=cfeat)
    if mode == "capacity_increment":
        return model(capacity_increment=cyc, capacity_mask=cmask)
    return model(soh_input=soh_in)


def to(batch, dev):
    return tuple(x.to(dev) if torch.is_tensor(x) else x for x in batch)


def take(batch, n):
    return tuple(x[:n] if torch.is_tensor(x) or isinstance(x, (list, tuple)) else x for x in batch)


def timed(fn, dev, reps):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(reps):
        if dev.type == "cuda": torch.cuda.synchronize()
        t = time.perf_counter(); fn()
        if dev.type == "cuda": torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1000


def main():
    ap = argparse.ArgumentParser()
    for k in ("bmf", "root", "soh", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    ckpts = [str(Path(c).resolve()) for c in a.ckpts]
    out_path = Path(a.out).resolve()
    sys.path.insert(0, a.bmf); os.chdir(a.bmf)
    torch.set_num_threads(a.threads)
    import joblib
    from accelerate.utils import load_checkpoint_in_model
    from torch.utils.flop_counter import FlopCounterMode
    from data_provider.data_factory import data_provider_soh
    import evaluate_model as E

    res = {}
    for c in ckpts:
        args = json.loads(Path(c, "args.json").read_text())
        args.update(root_path=a.root, processed_SOH_path=a.soh, cache_root=str(Path(a.out).parent / "bench_cache"),
                    split_json_path="./data_provider/split_json/loao/NA-ion_loao_cond400_seed2021.json", dataset="NA-ion",
                    batch_size=64)
        args.pop("split_tag", None)
        ns = argparse.Namespace(**args)
        _, loader = data_provider_soh(ns, "test", ns.input_mode, joblib.load(Path(c, "label_scaler")))
        batch = next(iter(loader))
        model = E.get_model(ns)
        load_checkpoint_in_model(model, str(Path(c, "model.safetensors")))
        model.eval()
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        r = {"model": ns.model, "trained_on": json.loads(Path(c, "args.json").read_text()).get("dataset"),
             "params": params, "batch64_actual": int(batch[0].shape[0])}
        with torch.no_grad():
            b1 = take(batch, 1)
            fc = FlopCounterMode(display=False)
            with fc:
                forward(model, b1, ns.input_mode)
            r["gflops_per_sample"] = fc.get_total_flops() / 1e9
            for dev in [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else []):
                m = model.to(dev)
                for n, bb in (("b1", b1), ("b64", batch)):
                    x = to(bb, dev)
                    r[f"{dev.type}_ms_{n}"] = timed(lambda: forward(m, x, ns.input_mode), dev, 20 if dev.type == "cpu" else 50)
            model.to("cpu")
        res[c] = r
        print(json.dumps(r), flush=True)
    meta = {"torch": torch.__version__, "cpu_threads": a.threads,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    out_path.write_text(json.dumps({"meta": meta, "results": res}, indent=1))


if __name__ == "__main__":
    main()
