#!/usr/bin/env python3
"""Epoch-level checkpoint/restore for BatteryMFormer's run_main.py.

    python patch_resume.py <their repo>/run_main.py

Their train() keeps everything that decides the rest of a run in local
variables (epoch, early-stopping counter and best score, loss histories, the
best-epoch record) and saves only the best model's weights. Their
--resume_existing reloads those weights into a fresh run: epoch 0, a new
optimizer, early stopping reset. That is a warm start, not a resume.

This patch adds, at the end of every epoch, a full snapshot in
<checkpoints>.resume/: accelerator.save_state (model, optimizer, fp16 grad
scaler, every process's RNG) plus each process's loop variables. At the start
of train() the snapshot, if present, is loaded and the loop continues from the
next epoch with all of that restored. If the run had already stopped early,
the loop is skipped and train() goes straight to its summary.

An uninterrupted run computes exactly what it computed before: the snapshot
only writes files and does not draw from any RNG. A run that did resume
appends a line to <checkpoints>/hx_resumed.txt, so it can be flagged.

The snapshot is written to .resume.tmp and renamed into place only when every
process has finished writing, so a crash mid-save leaves the previous epoch's
snapshot intact.

Idempotent: a file that already carries the marker is left alone.
"""
import io
import sys

MARK = "# hx_resume"

HELPERS = '''
# --- hx_resume: epoch-level checkpoint/restore (scripts/bmf_official/patch_resume.py) ---
import shutil as _hx_shutil


def _hx_resume_dir(args):
    return str(args.checkpoints).rstrip("/") + ".resume"


def _hx_resume_save(accelerator, args, epoch, loop_state):
    final = _hx_resume_dir(args)
    tmp, old = final + ".tmp", final + ".old"
    if accelerator.is_main_process:
        _hx_shutil.rmtree(tmp, ignore_errors=True)
    accelerator.wait_for_everyone()
    accelerator.save_state(tmp)
    os.makedirs(tmp, exist_ok=True)
    with open(os.path.join(tmp, f"hx_loop_state_{accelerator.process_index}.pkl"), "wb") as f:
        pickle.dump(loop_state, f)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        # Written last: a snapshot without it is incomplete and never loaded.
        with open(os.path.join(tmp, "hx_epoch.txt"), "w") as f:
            f.write(str(epoch + 1))
        _hx_shutil.rmtree(old, ignore_errors=True)
        if os.path.isdir(final):
            os.rename(final, old)
        os.rename(tmp, final)
        _hx_shutil.rmtree(old, ignore_errors=True)
    accelerator.wait_for_everyone()


def _hx_resume_load(accelerator, args):
    final = _hx_resume_dir(args)
    for cand in (final, final + ".old"):   # .old: crashed between the two renames
        if os.path.isfile(os.path.join(cand, "hx_epoch.txt")):
            break
    else:
        return None
    accelerator.load_state(cand)
    with open(os.path.join(cand, f"hx_loop_state_{accelerator.process_index}.pkl"), "rb") as f:
        st = pickle.load(f)
    accelerator.print(f"[hx_resume] resumed after epoch {st['epoch'] + 1} from {cand}")
    if accelerator.is_main_process:
        with open(os.path.join(args.checkpoints, "hx_resumed.txt"), "a") as f:
            f.write(f"resumed after epoch {st['epoch'] + 1}\\n")
    return st


_HX_ES_FIELDS = ("counter", "best_score", "val_loss_min", "early_stop", "best_vali_mae", "best_test_mae")
# --- end hx_resume ---

'''

LOOP_OLD = "    for epoch in range(args.train_epochs):\n"
LOOP_NEW = '''    start_epoch, end_epoch = 0, args.train_epochs  # hx_resume
    _hx_st = _hx_resume_load(accelerator, args)
    if _hx_st is not None:
        train_losses, val_losses, test_losses = _hx_st["train_losses"], _hx_st["val_losses"], _hx_st["test_losses"]
        test_metrics_history, best_val_mape = _hx_st["test_metrics_history"], _hx_st["best_val_mape"]
        best_epoch_info, final_train_metrics = _hx_st["best_epoch_info"], _hx_st["final_train_metrics"]
        best_val_loss = _hx_st["best_val_loss"]
        for _k, _v in _hx_st["early_stopping"].items():
            setattr(early_stopping, _k, _v)
        start_epoch = _hx_st["epoch"] + 1
        if _hx_st["stop"]:
            end_epoch = start_epoch           # had stopped early: skip to the summary
    epoch = start_epoch - 1
    for epoch in range(start_epoch, end_epoch):
'''

STOP_OLD = "        if accelerator.check_trigger():\n            break\n"
STOP_NEW = '''        _hx_stop = accelerator.check_trigger()  # hx_resume
        _hx_resume_save(accelerator, args, epoch, {
            "epoch": epoch, "stop": bool(_hx_stop),
            "train_losses": train_losses, "val_losses": val_losses, "test_losses": test_losses,
            "test_metrics_history": test_metrics_history, "best_val_mape": best_val_mape,
            "best_epoch_info": best_epoch_info, "final_train_metrics": final_train_metrics,
            "best_val_loss": best_val_loss,
            "early_stopping": {k: getattr(early_stopping, k) for k in _HX_ES_FIELDS},
        })
        if _hx_stop:
            break
'''

TRAIN_DEF = "def train(model, train_loader, val_loader, test_loader, optimizer, criterion, accelerator, args, scheduler=None):\n"


def main() -> int:
    path = sys.argv[1]
    s = io.open(path, encoding="utf-8").read()
    if MARK in s:
        print(f"{path}: already patched")
        return 0
    for anchor in (TRAIN_DEF, LOOP_OLD, STOP_OLD):
        n = s.count(anchor)
        if n != 1:
            raise SystemExit(f"{path}: anchor found {n} times, expected 1: {anchor.strip()!r}")
    s = s.replace(TRAIN_DEF, HELPERS + TRAIN_DEF)
    s = s.replace(LOOP_OLD, LOOP_NEW)
    s = s.replace(STOP_OLD, STOP_NEW)
    io.open(path, "w", encoding="utf-8").write(s)
    print(f"{path}: epoch-level resume patched in")
    return 0


if __name__ == "__main__":
    sys.exit(main())
