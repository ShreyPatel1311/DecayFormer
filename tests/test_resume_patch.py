#!/usr/bin/env python3
"""CPU check that patch_resume.py makes a crashed run continue exactly.

    python tests/test_resume_patch.py <BatteryMFormer checkout at febe174>          single process
    python tests/test_resume_patch.py <BatteryMFormer checkout at febe174> --ddp    2 processes (gloo)
    BMF_REPO=<checkout> pytest tests/test_resume_patch.py                           (skipped without BMF_REPO)

Extracts their real train(), vali_model(), metrics and EarlyStopping (not
copies: the source is read from their files), drives them with a tiny model on
CPU through accelerate, and checks three things:

  1. patched, uninterrupted == unpatched   (the patch changes no computation)
  2. crash mid-epoch, resume == uninterrupted   (losses, best epoch, weights)
  3. crash after early stopping fired, resume == uninterrupted

Needs torch, accelerate, numpy, scikit-learn, safetensors.
"""
import ast
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parents[1] / "scripts" / "pipeline"
WANT_FUNCS = {"masked_mse_loss", "get_eol_threshold_for_dataset", "calculate_masked_metrics",
              "vali_model", "train", "_df_resume_dir", "_df_resume_save", "_df_resume_load"}


def extract(src: str, names: set[str]) -> str:
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            keep.append(ast.get_source_segment(src, node))
        elif isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "_DF_ES_FIELDS" for t in node.targets):
            keep.append(ast.get_source_segment(src, node))
    return "\n\n".join(keep)


def namespace(run_main_src: str, tools_src: str) -> dict:
    wandb = types.SimpleNamespace(log=lambda *a, **k: None,
                                  run=types.SimpleNamespace(summary={}))
    ns = {"torch": torch, "np": np, "os": os, "pickle": pickle, "wandb": wandb,
          "_df_shutil": shutil, "nn": nn}
    exec(extract(tools_src, {"EarlyStopping"}), ns)
    exec(extract(run_main_src, WANT_FUNCS), ns)
    return ns


class Toy(Dataset):
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 8, generator=g)
        self.y = torch.sigmoid(self.x @ torch.randn(8, 6, generator=g)) + 0.2

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        m = torch.ones(6)
        z = torch.zeros(1)
        return self.x[i], m, z, self.y[i], m, z, z, z, z, f"cell{i}"


class Net(nn.Module):
    crash_after = None          # raise after this many training forwards
    calls = 0

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 6))

    def forward(self, cycle_curve_data, **_):
        out = self.f(cycle_curve_data)
        if not self.training:
            return out
        Net.calls += 1
        if Net.crash_after is not None and Net.calls > Net.crash_after:
            raise RuntimeError("simulated host reclaim")
        z = out.sum() * 0
        return out, z, z, z, z


def run(ns, ckpt, epochs, patience, crash_after=None):
    """One process lifetime, built the way their main() builds it."""
    torch.manual_seed(2021); np.random.seed(2021)
    acc = Accelerator(cpu=True)
    args = types.SimpleNamespace(checkpoints=str(ckpt), patience=patience, train_epochs=epochs,
                                 input_mode="current_voltage", model="DecayFormer", dataset="NA-ion")
    os.makedirs(ckpt, exist_ok=True)
    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    tr = DataLoader(Toy(96, 1), batch_size=16, shuffle=True)
    va = DataLoader(Toy(32, 2), batch_size=16)
    te = DataLoader(Toy(32, 3), batch_size=16)
    model, opt, tr, va, te = acc.prepare(model, opt, tr, va, te)
    Net.calls, Net.crash_after = 0, crash_after
    try:
        out = ns["train"](model, tr, va, te, opt, ns["masked_mse_loss"], acc, args)
    except RuntimeError as e:
        assert "simulated" in str(e)
        return None
    finally:
        Net.crash_after = None
    w = {k: v.detach().clone() for k, v in acc.unwrap_model(model).state_dict().items()}
    return out, w


def same(a, b, what):
    (oa, wa), (ob, wb) = a, b
    names = ["train_losses", "val_losses", "test_losses", "test_metrics_history", "epoch",
             "best_epoch_info", "final_train_metrics"]
    for n, x, y in zip(names, oa, ob):
        assert x == y, f"{what}: {n} differs\n  {x}\n  {y}"
    for k in wa:
        assert torch.equal(wa[k], wb[k]), f"{what}: final weight {k} differs"
    print(f"ok  {what}  (epochs run: {oa[4] + 1}, best epoch {oa[5]['epoch']})")


def ddp_worker(repo, patched, ckpt, epochs, patience, crash_after, out):
    """One process lifetime under `accelerate launch --num_processes 2`."""
    tools_src = (Path(repo) / "utils" / "tools.py").read_text()
    ns = namespace(Path(patched).read_text(), tools_src)
    r = run(ns, Path(ckpt), int(epochs), int(patience), None if crash_after == "none" else int(crash_after))
    if r is None:
        sys.exit(17)                                   # the simulated crash
    (o, w), acc = r, Accelerator(cpu=True)
    if acc.is_main_process:
        # repr keeps every float exactly, numpy scalars included
        Path(out).write_text(json.dumps({"out": repr(o), "epoch": o[4], "best": o[5]["epoch"],
                                         "w": {k: v.flatten().tolist() for k, v in w.items()}}))


def ddp_main(repo):
    """Same checks with 2 processes (gloo on CPU), as the boxes train with 2 GPUs:
    per-rank RNG and early-stopping state, barriers around the snapshot swap."""
    work = Path(tempfile.mkdtemp(prefix="resume_ddp_"))
    patched = work / "run_main.py"
    shutil.copy(Path(repo) / "run_main.py", patched)
    subprocess.run([sys.executable, str(HERE / "patch_resume.py"), str(patched)], check=True)

    def launch(name, epochs, patience, crash):
        cmd = [sys.executable, "-m", "accelerate.commands.launch", "--cpu", "--num_processes", "2",
               "--num_machines", "1", "--mixed_precision", "no", "--dynamo_backend", "no",
               str(Path(__file__).resolve()), "--ddp-worker", str(repo), str(patched),
               str(work / name), str(epochs), str(patience), str(crash), str(work / f"{name}.json")]
        return subprocess.run(cmd, capture_output=True, text=True)

    per_epoch = 3                                      # 96 samples / (16 x 2 ranks)
    for label, epochs, patience, crash in (("no early stop", 12, 50, 5 * per_epoch + 1),
                                           ("early stop", 40, 2, 3 * per_epoch + 1)):
        key = label.replace(" ", "_")
        r = launch(f"{key}_ref", epochs, patience, "none")
        assert r.returncode == 0, r.stderr[-2000:]
        r = launch(f"{key}_run", epochs, patience, crash)
        assert r.returncode != 0, "the simulated crash did not happen"
        r = launch(f"{key}_run", epochs, patience, "none")
        assert r.returncode == 0, r.stderr[-2000:]
        assert "[resume] resumed after epoch" in r.stdout + r.stderr, "second launch did not resume"
        a = json.loads((work / f"{key}_ref.json").read_text())
        b = json.loads((work / f"{key}_run.json").read_text())
        assert a == b, f"DDP {label}: resumed run differs from uninterrupted run"
        print(f"ok  DDP x2, {label}: crash -> resume == uninterrupted "
              f"(epochs run: {a['epoch'] + 1}, best epoch {a['best']})")
    shutil.rmtree(work)
    print("all DDP resume checks passed")
    return 0


def main() -> int:
    if sys.argv[1] == "--ddp-worker":
        ddp_worker(*sys.argv[2:])
        return 0
    if len(sys.argv) > 2 and sys.argv[2] == "--ddp":
        return ddp_main(sys.argv[1])
    repo = Path(sys.argv[1])
    plain_src = (repo / "run_main.py").read_text()
    tools_src = (repo / "utils" / "tools.py").read_text()
    work = Path(tempfile.mkdtemp(prefix="resume_test_"))
    patched = work / "run_main.py"
    shutil.copy(repo / "run_main.py", patched)
    subprocess.run([sys.executable, str(HERE / "patch_resume.py"), str(patched)], check=True)
    subprocess.run([sys.executable, str(HERE / "patch_resume.py"), str(patched)], check=True)  # idempotent
    plain, patched_ns = namespace(plain_src, tools_src), namespace(patched.read_text(), tools_src)

    per_epoch = 6               # 96 samples / batch 16

    # 1 + 2: 12 epochs, patience large enough not to stop; crash in epoch 6.
    ref_plain = run(plain, work / "a_plain", 12, 50)
    ref = run(patched_ns, work / "a_ref", 12, 50)
    same(ref, ref_plain, "patched uninterrupted == unpatched")
    ck = work / "a_crash"
    assert run(patched_ns, ck, 12, 50, crash_after=5 * per_epoch + 3) is None
    assert (Path(str(ck) + ".resume") / "resume_epoch.txt").read_text() == "5"
    res = run(patched_ns, ck, 12, 50)
    same(res, ref, "crash in epoch 6 -> resume == uninterrupted")
    assert "resumed after epoch 5" in (ck / "resumed.txt").read_text()

    # 3: patience 2 so early stopping fires; crash on the first forward after the
    # snapshot that recorded the stop can only happen if the loop wrongly continues,
    # so instead delete nothing and just rerun: the loop must be skipped entirely.
    ref3 = run(patched_ns, work / "b_ref", 40, 2)
    assert ref3[0][4] + 1 < 40, "early stopping did not fire; adjust the test"
    ck3 = work / "b_crash"
    shutil.copytree(work / "b_ref", ck3)
    shutil.copytree(str(work / "b_ref") + ".resume", str(ck3) + ".resume")
    res3 = run(patched_ns, ck3, 40, 2, crash_after=0)   # any training forward would raise
    assert res3 is not None, "loop ran again after early stopping had fired"
    same(res3, ref3, "rerun after early stop -> summary only, == uninterrupted")

    # 4: crash mid-way through an early-stopping run, resume to its end.
    ck4 = work / "c_crash"
    stop_epoch = ref3[0][4] + 1
    assert run(patched_ns, ck4, 40, 2, crash_after=(stop_epoch - 2) * per_epoch + 1) is None
    res4 = run(patched_ns, ck4, 40, 2)
    same(res4, ref3, "crash before early stop -> resume == uninterrupted")

    shutil.rmtree(work)
    print("all resume checks passed")
    return 0


def test_resume_patch_is_exact():
    import pytest
    repo = os.environ.get("BMF_REPO")
    if not repo:
        pytest.skip("set BMF_REPO to a BatteryMFormer checkout at febe174")
    sys.argv = ["test_resume_patch.py", repo]
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
