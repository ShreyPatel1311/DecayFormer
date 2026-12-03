#!/usr/bin/env python3
"""Everything vast_run.sh does on the Hugging Face Hub, with retries.

    hf_sync.py done        <tag>                 exit 0 if <prefix>/<tag>/DONE exists
    hf_sync.py has-local   <fold_root>           exit 0 if fold_root holds a usable state
    hf_sync.py clean       <fold_root>           drop partial runs that have no snapshot
    hf_sync.py pull        <tag> <fold_root>     restore <prefix>/<tag>/inflight/ into fold_root
    hf_sync.py push-inflight <tag> <fold_root>   upload fold_root's current state (one commit)
    hf_sync.py push-final  <tag> <ckpt_dir>      upload results (+ weights), verify, then DONE

Env: HF_DATA_REPO (required), RESULTS_PREFIX, UPLOAD_WEIGHTS=1.

Layout on the Hub, per fold tag:
    <prefix>/<tag>/inflight/...   live copy of the fold's checkpoint root while training
    <prefix>/<tag>/<files>        final results, written once training and eval are done
    <prefix>/<tag>/DONE           written last, only after the final files are verified

Every upload is a single commit (upload_folder), so 20+ boxes sharing one repo
stay well inside the Hub's commit rate, and every call retries with backoff.
"""
import json
import os
import shutil
import socket
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO = os.environ["HF_DATA_REPO"]
PREFIX = os.environ.get("RESULTS_PREFIX", "results/official").rstrip("/")
api = HfApi()
SNAP_SUFFIXES = (".resume", ".resume.old")
SKIP_SUFFIXES = (".resume.tmp", ".resume.old", ".pull")


def log(msg):
    print(f"[hf_sync {datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def retry(fn, what, tries=8):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # network, 429, 5xx, timeouts
            if i == tries - 1:
                raise
            wait = min(600, 15 * 2 ** i)
            log(f"{what} failed ({type(e).__name__}: {str(e)[:200]}); retry {i + 1}/{tries - 1} in {wait}s")
            time.sleep(wait)


def base(tag):
    return f"{PREFIX}/{tag}"


def snapshot_epoch(root: Path, name: str):
    for suf in SNAP_SUFFIXES:
        p = root / (name + suf) / "hx_epoch.txt"
        if p.is_file():
            return p.read_text().strip()
    return None


def run_dirs(root: Path):
    """Checkpoint dirs under a fold root (not snapshots, not scratch)."""
    if not root.is_dir():
        return []
    return [d for d in root.iterdir() if d.is_dir() and not d.name.endswith(SNAP_SUFFIXES + SKIP_SUFFIXES)]


def usable(root: Path):
    return any((d / "training_history.pkl").is_file() or snapshot_epoch(root, d.name) for d in run_dirs(root))


# ---------------------------------------------------------------- commands
def cmd_done(tag):
    ok = retry(lambda: api.file_exists(REPO, f"{base(tag)}/DONE", repo_type="dataset"), "check DONE")
    return 0 if ok else 1


def cmd_has_local(root):
    return 0 if usable(Path(root)) else 1


def cmd_clean(root):
    """A run dir with neither finished training nor a snapshot was interrupted
    before its first snapshot. Their --resume_existing would warm-start from its
    best weights, which is not a resume, so delete it and start that fold fresh."""
    root = Path(root)
    for d in run_dirs(root):
        if (d / "training_history.pkl").is_file() or snapshot_epoch(root, d.name):
            continue
        log(f"no snapshot for partial run {d.name}; starting it fresh")
        shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(root / (d.name + ".resume.tmp"), ignore_errors=True)
        for f in root.glob(d.name + ".*.log"):
            f.unlink()
    return 0


def cmd_pull(tag, root):
    root = Path(root)
    pre = f"{base(tag)}/inflight/"
    files = retry(lambda: [f for f in api.list_repo_files(REPO, repo_type="dataset") if f.startswith(pre)],
                  "list inflight")
    if not files:
        log(f"{tag}: nothing in flight on the Hub; starting fresh")
        return 0
    tmp = root.parent / (root.name + ".pull")
    shutil.rmtree(tmp, ignore_errors=True)
    retry(lambda: snapshot_download(REPO, repo_type="dataset", allow_patterns=[pre + "*"], local_dir=str(tmp)),
          "download inflight")
    src = tmp / pre
    if not usable(src):
        log(f"{tag}: in-flight copy on the Hub has no complete snapshot; starting fresh")
        shutil.rmtree(tmp, ignore_errors=True)
        return 0
    shutil.rmtree(root, ignore_errors=True)
    root.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(root))
    shutil.rmtree(tmp, ignore_errors=True)
    eps = {d.name: snapshot_epoch(root, d.name) for d in run_dirs(root)}
    log(f"{tag}: restored {len(files)} files from the Hub, snapshot epochs {eps}")
    return 0


def _stage_consistent(root: Path, stage: Path):
    """Copy root to stage such that every snapshot in it is complete and from a
    single epoch. A snapshot is replaced by directory rename, so an epoch that
    changes during the copy means the copy may mix two epochs: try again."""
    for _ in range(5):
        before = {d.name: snapshot_epoch(root, d.name) for d in run_dirs(root)}
        shutil.rmtree(stage, ignore_errors=True)
        try:
            shutil.copytree(root, stage, ignore=shutil.ignore_patterns(*("*" + s for s in SKIP_SUFFIXES)))
        except (FileNotFoundError, shutil.Error):
            time.sleep(5)
            continue
        after = {d.name: snapshot_epoch(root, d.name) for d in run_dirs(root)}
        staged = {d.name: snapshot_epoch(stage, d.name) for d in run_dirs(stage)}
        if before == after == staged:
            return True
        time.sleep(5)
    return False


def cmd_push_inflight(tag, root):
    root = Path(root)
    if not usable(root):
        return 0                                  # nothing worth saving yet
    # HF allows 128 commits per hour per repo. Dozens of boxes snapshotting every
    # SYNC_EVERY used it all, so finished folds could not upload their results.
    # Snapshot each fold at most once per INFLIGHT_MIN_INTERVAL seconds (default 1 h).
    stamp = root.parent / f".{root.name}.inflight_stamp"
    min_gap = int(os.environ.get("INFLIGHT_MIN_INTERVAL", "3600"))
    if stamp.exists() and time.time() - stamp.stat().st_mtime < min_gap:
        return 0
    with tempfile.TemporaryDirectory(dir=str(root.parent)) as td:
        stage = Path(td) / "s"
        if not _stage_consistent(root, stage):
            log(f"{tag}: snapshot kept changing during copy; skipping this sync")
            return 0
        retry(lambda: api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(stage),
                                        path_in_repo=f"{base(tag)}/inflight",
                                        commit_message=f"inflight {tag}"), "upload inflight")
    stamp.touch()
    log(f"{tag}: in-flight state synced")
    return 0


def cmd_push_final(tag, ckpt):
    ckpt = Path(ckpt)
    weights = os.environ.get("UPLOAD_WEIGHTS") == "1"
    files = [p for p in ckpt.glob("*.json")]
    files += [p for p in ckpt.parent.glob(ckpt.name + ".*.log")]
    files += [ckpt / n for n in ("training_history.pkl", "label_scaler", "hx_resumed.txt") if (ckpt / n).is_file()]
    wfiles = [p for pat in ("*.safetensors", "*.pth", "*.pt", "*.bin") for p in ckpt.glob(pat)]
    if weights:
        if not any(p.suffix == ".safetensors" for p in wfiles):
            log(f"{tag}: UPLOAD_WEIGHTS=1 but no model.safetensors in {ckpt}")
            return 2
        files += wfiles
    if not any(p.name == "args.json" for p in files):
        log(f"{tag}: no args.json in {ckpt}; refusing to mark done")
        return 2
    with tempfile.TemporaryDirectory(dir=str(ckpt.parent)) as td:
        stage = Path(td)
        for p in files:
            shutil.copy2(p, stage / p.name)
        want = {p.name: p.stat().st_size for p in stage.iterdir()}
        retry(lambda: api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(stage),
                                        path_in_repo=base(tag), commit_message=f"results {tag}"),
              "upload results")

    def listed():
        return {Path(e.path).name: getattr(e, "size", None)
                for e in api.list_repo_tree(REPO, path_in_repo=base(tag), repo_type="dataset")}
    have = retry(listed, "verify results")
    bad = {n: (s, have.get(n)) for n, s in want.items() if have.get(n) != s}
    if bad:
        log(f"{tag}: verification failed (local size, hub size): {bad}")
        return 3
    resumed = (ckpt / "hx_resumed.txt").read_text() if (ckpt / "hx_resumed.txt").is_file() else ""
    done = {"tag": tag, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "host": socket.gethostname(), "files": want, "resumed": resumed.strip().splitlines()}
    retry(lambda: api.upload_file(path_or_fileobj=json.dumps(done, indent=1).encode(), repo_id=REPO,
                                  repo_type="dataset", path_in_repo=f"{base(tag)}/DONE",
                                  commit_message=f"done {tag}"), "write DONE")
    def drop():
        try:
            api.delete_folder(path_in_repo=f"{base(tag)}/inflight", repo_id=REPO, repo_type="dataset",
                              commit_message=f"drop inflight {tag}")
        except Exception as e:
            if "404" not in str(e) and "Not Found" not in str(e):   # already gone is fine
                raise
    try:
        retry(drop, "drop inflight", tries=3)
    except Exception as e:  # leftover in-flight files are harmless
        log(f"{tag}: could not drop inflight ({type(e).__name__}); leaving it")
    log(f"{tag}: {len(want)} files verified on the Hub{' (weights included)' if weights else ''}; DONE written")
    return 0


def main(argv):
    cmds = {"done": (cmd_done, 1), "has-local": (cmd_has_local, 1), "clean": (cmd_clean, 1),
            "pull": (cmd_pull, 2), "push-inflight": (cmd_push_inflight, 2), "push-final": (cmd_push_final, 2)}
    if len(argv) < 2 or argv[1] not in cmds or len(argv) - 2 != cmds[argv[1]][1]:
        print(__doc__)
        return 64
    fn, _ = cmds[argv[1]]
    return fn(*argv[2:])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
