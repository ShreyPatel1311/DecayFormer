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
appends a line to <checkpoints>/resumed.txt, so it can be flagged.

The snapshot is written to .resume.tmp and renamed into place only when every
process has finished writing, so a crash mid-save leaves the previous epoch's
snapshot intact.

Idempotent: a file that already carries the marker is left alone.
"""
import io
import sys

MARK = "# df_resume"

HELPERS = '''
# --- resume: epoch-level checkpoint/restore (scripts/pipeline/patch_resume.py) ---
import shutil as _df_shutil


def _df_resume_dir(args):
    return str(args.checkpoints).rstrip("/") + ".resume"


def _df_resume_save(accelerator, args, epoch, loop_state):
    final = _df_resume_dir(args)
    tmp, old = final + ".tmp", final + ".old"
    if accelerator.is_main_process:
        _df_shutil.rmtree(tmp, ignore_errors=True)
    accelerator.wait_for_everyone()
    accelerator.save_state(tmp)
    os.makedirs(tmp, exist_ok=True)
    with open(os.path.join(tmp, f"resume_loop_state_{accelerator.process_index}.pkl"), "wb") as f:
        pickle.dump(loop_state, f)
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        # Written last: a snapshot without it is incomplete and never loaded.
        with open(os.path.join(tmp, "resume_epoch.txt"), "w") as f:
            f.write(str(epoch + 1))
        _df_shutil.rmtree(old, ignore_errors=True)
        if os.path.isdir(final):
            os.rename(final, old)
        os.rename(tmp, final)
        _df_shutil.rmtree(old, ignore_errors=True)
    accelerator.wait_for_everyone()


def _df_resume_load(accelerator, args):
    final = _df_resume_dir(args)
    for cand in (final, final + ".old"):   # .old: crashed between the two renames
        if os.path.isfile(os.path.join(cand, "resume_epoch.txt")):
            break
    else:
        return None
    accelerator.load_state(cand)
    with open(os.path.join(cand, f"resume_loop_state_{accelerator.process_index}.pkl"), "rb") as f:
        st = pickle.load(f)
    accelerator.print(f"[resume] resumed after epoch {st['epoch'] + 1} from {cand}")
    if accelerator.is_main_process:
        with open(os.path.join(args.checkpoints, "resumed.txt"), "a") as f:
            f.write(f"resumed after epoch {st['epoch'] + 1}\\n")
    return st


_DF_ES_FIELDS = ("counter", "best_score", "val_loss_min", "early_stop", "best_vali_mae", "best_test_mae")
# --- end resume ---

'''

LOOP_OLD = "    for epoch in range(args.train_epochs):\n"
LOOP_NEW = '''    start_epoch, end_epoch = 0, args.train_epochs  # df_resume
    _df_st = _df_resume_load(accelerator, args)
    if _df_st is not None:
        train_losses, val_losses, test_losses = _df_st["train_losses"], _df_st["val_losses"], _df_st["test_losses"]
        test_metrics_history, best_val_mape = _df_st["test_metrics_history"], _df_st["best_val_mape"]
        best_epoch_info, final_train_metrics = _df_st["best_epoch_info"], _df_st["final_train_metrics"]
        best_val_loss = _df_st["best_val_loss"]
        for _k, _v in _df_st["early_stopping"].items():
            setattr(early_stopping, _k, _v)
        start_epoch = _df_st["epoch"] + 1
        if _df_st["stop"]:
            end_epoch = start_epoch           # had stopped early: skip to the summary
    epoch = start_epoch - 1
    for epoch in range(start_epoch, end_epoch):
'''

STOP_OLD = "        if accelerator.check_trigger():\n            break\n"
STOP_NEW = '''        _df_stop = accelerator.check_trigger()  # df_resume
        _df_resume_save(accelerator, args, epoch, {
            "epoch": epoch, "stop": bool(_df_stop),
            "train_losses": train_losses, "val_losses": val_losses, "test_losses": test_losses,
            "test_metrics_history": test_metrics_history, "best_val_mape": best_val_mape,
            "best_epoch_info": best_epoch_info, "final_train_metrics": final_train_metrics,
            "best_val_loss": best_val_loss,
            "early_stopping": {k: getattr(early_stopping, k) for k in _DF_ES_FIELDS},
        })
        if _df_stop:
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
