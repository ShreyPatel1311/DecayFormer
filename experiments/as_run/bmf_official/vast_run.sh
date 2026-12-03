#!/usr/bin/env bash
# One vast box (2x RTX 3090 as in their paper, or 1 GPU with NGPU=1): install their pinned env, run
# their data pipeline via prepare.sh, then train + evaluate each fold given in
# FOLDS with train_fold.sh, uploading results to our private HF dataset repo.
#
#   FOLDS="ZN-coin/seed2021 CALB/cond396@100" MODEL=BatteryMFormer \
#     HF_DATA_REPO=user/repo bash vast_run.sh
# A "@N" suffix reruns that fold with training seed N (same split).
# A "#rNN" suffix is a repeat with the fold's own seed: same seed and split, its
# own checkpoint directory, so the spread is run-to-run nondeterminism only.
# The HF token is read from ~/.cache/huggingface/token (staged over stdin).
#
# Restartable at every step. supervise.sh reruns this script after any failure
# or container restart, and vast_fleet.py moves a fold to a new box if its host
# dies; each step below picks up where the last attempt stopped:
#   env    marker file once pip has succeeded (pip retried with backoff)
#   data   BatteryLife download resumes; a crashed pipeline is redone from the
#          pristine download with fewer workers (their pipeline edits in place)
#   folds  skipped once DONE is on the Hub. Otherwise training resumes from the
#          last epoch snapshot (patch_resume.py): the one on this box if it
#          survived, else the in-flight copy synced to the Hub every SYNC_EVERY
#          seconds. A fold is marked done only after its results (and weights,
#          with UPLOAD_WEIGHTS=1) are uploaded and verified on the Hub.
# Exit status: 0 only when every fold in FOLDS is done.
set -euo pipefail
WORK="${WORK:-/workspace}"; HERE="$(cd "$(dirname "$0")" && pwd)"
: "${HF_DATA_REPO:?private results repo}"
# SETUP_ONLY=1: build their environment and data, register the models, stop.
# Used by mechanistic_analysis/, which runs trained models rather than training.
[ "${SETUP_ONLY:-0}" = 1 ] || : "${FOLDS:?space-separated fold ids from folds.py}"
MODEL="${MODEL:-BatteryMFormer}"; RESULTS_PREFIX="${RESULTS_PREFIX:-results/official}"
SYNC_EVERY="${SYNC_EVERY:-900}"
export HF_DATA_REPO RESULTS_PREFIX UPLOAD_WEIGHTS="${UPLOAD_WEIGHTS:-}" HF_HUB_DISABLE_PROGRESS_BARS=1
log() { echo "[$(date +%T)] $*"; }
retry() {  # retry <tries> <base delay s> cmd...
  local n=$1 d=$2 i; shift 2
  for i in $(seq "$n"); do "$@" && return 0; log "attempt $i/$n failed: $*"; [ "$i" -lt "$n" ] && sleep $((d * i)); done
  return 1
}
status() { echo "$*" > "$WORK/STATUS"; }

# Never two at once on one box: a second copy (a restarted supervisor, a manual
# relaunch) waits here until the first, and everything it started, has exited.
exec 8>"$WORK/.vast_run.lock"
flock -n 8 || { log "another vast_run.sh is active on this box; waiting for it"; flock 8; }

# Some hosts ship a broken resolver; fall back to public DNS.
getent hosts huggingface.co >/dev/null || printf 'nameserver 1.1.1.1\nnameserver 8.8.8.8\n' > /etc/resolv.conf

# ---- 1. their code and pinned environment ---------------------------------
if [ ! -f "$WORK/.env_ready" ]; then
  status "setup: environment"
  [ -d "$WORK/BatteryMFormer/.git" ] || retry 5 20 git clone -q https://github.com/Ruifeng-Tan/BatteryMFormer.git "$WORK/BatteryMFormer"
  git -C "$WORK/BatteryMFormer" checkout -q febe174032ad4861fa057b9af23f5bcee8a8fb77
  # Their pins minus `transformers>=4.51` (unsatisfiable with their own
  # huggingface_hub==1.2.3; only used by an optional notebook).
  grep -v '^transformers' "$WORK/BatteryMFormer/requirements.txt" > "$WORK/requirements.notf.txt"
  retry 5 30 pip install -q --retries 10 --timeout 60 -r "$WORK/requirements.notf.txt" openpyxl
  touch "$WORK/.env_ready"
fi

# ---- 2. their data pipeline -----------------------------------------------
# A slice whose folds are all Na-ion, Zn-ion or CALB fetches those domains'
# pre-built inputs instead (prepare.sh BUNDLE_DOMAINS); USE_BUNDLES=0 disables.
BUNDLE_DOMAINS=""
if [ "${USE_BUNDLES:-1}" = 1 ] && [ -n "${FOLDS:-}" ]; then
  doms=$(for e in $FOLDS; do echo "${e%%/*}"; done | sort -u | tr '\n' ' ')
  ok=1; for d in $doms; do case "$d" in NA-ion|ZN-coin|CALB) ;; *) ok=0 ;; esac; done
  [ "$ok" = 1 ] && BUNDLE_DOMAINS="$doms"
fi
if [ ! -f "$WORK/bmf.env" ]; then
  cap=""
  for attempt in 1 2 3; do
    status "setup: data pipeline (attempt $attempt)"
    if [ -f "$WORK/.pipeline_started" ]; then        # an earlier run died part way
      log "previous data pipeline was interrupted; redoing it from the pristine download"
      rm -rf "$WORK/SOH" "$WORK/processed_SOH" "$WORK/.pipeline_started"
    fi
    log "running their data pipeline${cap:+ (at most $cap workers)}"
    if WORK="$WORK" PRISTINE="$WORK/batterylife_v11" SOH_WORKERS_MAX="$cap" BUNDLE_DOMAINS="$BUNDLE_DOMAINS" \
         bash "$HERE/prepare.sh" >> "$WORK/prepare.out" 2>&1; then break; fi
    log "data pipeline failed (attempt $attempt); see prepare.out"
    # An OOM-killed worker shows up as BrokenProcessPool: halve the pool.
    w=$(grep -o 'SOH pipeline workers: [0-9]*' "$WORK/prepare.out" | tail -1 | grep -o '[0-9]*$' || echo 16)
    cap=$(( w > 3 ? w / 2 : 2 ))
  done
  [ -f "$WORK/bmf.env" ] || { log "data pipeline failed 3 times"; exit 1; }
fi
# shellcheck disable=SC1091
source "$WORK/bmf.env"

# ---- 3. models and the resume patch (both idempotent) ---------------------
# hx goes through the identical pipeline: only the model is swapped in.
if [ "${MODEL#HX}" != "$MODEL" ]; then bash "$HERE/install_hx.sh" "$BMF_REPO" "$HERE/src"; fi
python "$HERE/patch_resume.py" "$BMF_REPO/run_main.py"
# Their baselines ship their own fixed recipe (train_<model>.sh) rather than a
# per-fold tuning table, so they use a different runner.
#   IC2ML/TimeBridge: train_baseline_fold.sh, whose hardcoded recipe was
#     verified to match train_ic2ml.sh and train_timebridge.sh flag for flag.
#   every other baseline: their recipes differ from that one (batch size,
#     learning rate, layer counts, epoch budget, and model-specific flags), so
#     drive their own script instead of a transcription.
case "$MODEL" in
  IC2ML|TimeBridge)
      RUNNER=train_baseline_fold.sh ;;
  ConvTimeNet|PatchTST|iTransformer|DLinear|CPMLP|CPTransformer|PatchMLP|TimeMixerPP)
      RUNNER=train_their_script_fold.sh ;;
  *)  RUNNER=train_fold.sh ;;
esac
log "model $MODEL -> $RUNNER"
# NGPU=1 trains on one GPU; train_fold.sh then doubles the per-GPU batch so the
# effective batch equals their 2-GPU recipe. The baseline runners have no such
# adjustment, so they stay on 2 GPUs.
NGPU="${NGPU:-2}"
if [ "$NGPU" != 2 ] && [ "$RUNNER" != train_fold.sh ]; then log "$RUNNER only supports NGPU=2"; exit 1; fi
GPUS=$(seq -s, 0 $((NGPU - 1)))
python -c "import torch,sys; n=torch.cuda.device_count(); print(torch.__version__, n, torch.cuda.get_device_name(0)); sys.exit(0 if n>=$NGPU else 'need $NGPU GPUs')"
if [ "${SETUP_ONLY:-0}" = 1 ]; then status "SETUP_DONE"; log "setup only: done"; exit 0; fi

# ---- 4. folds -------------------------------------------------------------
HF="python $HERE/hf_sync.py"
failed=0
for ENTRY in $FOLDS; do
  REP=""; E="$ENTRY"; case "$E" in *"#"*) REP="${E#*#}"; E="${E%%#*}";; esac
  FOLD="${E%@*}"; SEED=""; [ "$E" != "$FOLD" ] && SEED="${E#*@}"
  tag="${MODEL}__${FOLD//\//__}${SEED:+__s$SEED}${REP:+__$REP}"
  if [ -f "$WORK/done/$tag" ]; then log "skip $tag (done)"; continue; fi
  if $HF done "$tag"; then log "skip $tag (DONE on the Hub)"; mkdir -p "$WORK/done"; touch "$WORK/done/$tag"; continue; fi
  status "training $tag"

  # Each fold has its own checkpoint root, synced to <prefix>/<tag>/inflight.
  FROOT="$WORK/checkpoints/$tag"
  if $HF has-local "$FROOT"; then log "$tag: resuming from the state on this box"
  else retry 3 60 $HF pull "$tag" "$FROOT" || log "$tag: could not reach the Hub; starting fresh"; fi
  $HF clean "$FROOT"
  mkdir -p "$FROOT"

  # Children run as jobs and are waited on, so the TERM trap fires at once and
  # takes a running upload down with it: no stale in-flight commit can land
  # after the fold's final results.
  ( trap 'kill $(jobs -p) 2>/dev/null; exit 0' TERM
    while sleep "$SYNC_EVERY" & wait $!; do $HF push-inflight "$tag" "$FROOT" & wait $! || true; done ) & SYNCER=$!
  ok=0
  for try in 1 2 3; do
    log "train $MODEL $FOLD${SEED:+ seed=$SEED}${REP:+ $REP} (try $try)"
    if FOLD="$FOLD" SEED="$SEED" LR="${LR:-}" BATCH="${BATCH:-}" PATIENCE="${PATIENCE:-}" MODEL="$MODEL" BMF_REPO="$BMF_REPO" ROOT="$ROOT" SOH="$SOH" CACHE="$CACHE" \
         GPUS="$GPUS" PORT=29447 OUT_ROOT="$FROOT" CKPT_RECORD="$WORK/last_ckpt" bash "$HERE/$RUNNER"; then ok=1; break; fi
    log "$tag: try $try failed"
    $HF clean "$FROOT"; sleep 30
  done
  kill "$SYNCER" 2>/dev/null || true; wait "$SYNCER" 2>/dev/null || true
  if [ "$ok" != 1 ]; then
    $HF push-inflight "$tag" "$FROOT" || true      # keep the progress for the next attempt
    log "FAILED $tag"; failed=$((failed + 1)); continue
  fi
  if $HF push-final "$tag" "$(cat "$WORK/last_ckpt")"; then
    mkdir -p "$WORK/done"; touch "$WORK/done/$tag"; log "done $tag"
  else
    log "upload of $tag could not be verified; results stay on this box and the next run retries it"
    failed=$((failed + 1))
  fi
done

if [ "$failed" -gt 0 ]; then log "slice incomplete: $failed fold(s) not done"; exit 3; fi
status "ALL_DONE"
log "slice finished"
