#!/usr/bin/env bash
# CPMLP baseline on one fold, by driving BatteryMFormer's own
# train_eval_scripts/train_cpmlp.sh rather than a transcription of it.
#
# Why this exists: the baselines do NOT share one recipe. Their scripts differ
# in batch size (PatchMLP 32, TimeMixerPP 64, PatchTST 256, others 512),
# learning rate (5e-5 vs 1e-4), layer counts, dropout, epoch budget, and in
# which flags they pass at all (PatchTST has patch_len/stride, TimeMixerPP has
# down_sampling_*/top_k/channel_independence, some omit --use_amp). Hardcoding
# one recipe is only correct for IC2ML/TimeBridge/ConvTimeNet, so anything else
# must come from their script.
#
# Their scripts declare every setting as a top-level `var=value` and assemble
# BASE_CMD from those variables, so overriding just the per-fold and
# per-machine variables leaves the published recipe and the model-specific
# flags exactly as they wrote them.
#
#   FOLD=NA-ion/cond400 GPUS=0,1 BMF_REPO=... ROOT=... SOH=... CACHE=... bash baselines/train_cpmlp.sh
set -euo pipefail
: "${FOLD:?e.g. NA-ion/cond400}" "${BMF_REPO:?their repo checkout}"
MODEL="${MODEL:-CPMLP}"
: "${ROOT:?BatteryLife v11 cleaned data}" "${SOH:?processed_SOH}" "${CACHE:?cache dir}"
GPUS="${GPUS:-0,1}"; PORT="${PORT:-29470}"
NPROC=$(awk -F, '{print NF}' <<<"$GPUS")
FOLDS_PY="$(cd "$(dirname "$0")/.." && pwd)/scripts/pipeline/folds.py"
eval "$(python "$FOLDS_PY" "$BMF_REPO" "$FOLD")"   # dataset fold seed split eol_threshold ...
seed="${SEED:-$seed}"

# Locate their script for this model (train_cpmlp.sh, train_itransformer.sh, ...).
lc=$(printf %s "$MODEL" | tr '[:upper:]' '[:lower:]')
SRC=""
for cand in "$BMF_REPO/train_eval_scripts"/train_*.sh; do
  b=$(basename "$cand" .sh); b=${b#train_}
  [ "$(printf %s "$b" | tr '[:upper:]' '[:lower:]')" = "$lc" ] && { SRC="$cand"; break; }
done
[ -n "$SRC" ] || { echo "no train_<model>.sh for $MODEL in $BMF_REPO/train_eval_scripts"; exit 1; }

split_json_path=./data_provider/split_json/$split
split_tag=$(basename "$split_json_path" .json)
CKPT="${OUT_ROOT:-$BMF_REPO/checkpoints}/${MODEL}_${dataset}_${split_tag}_seed${seed}"
[ -n "${CKPT_RECORD:-}" ] && echo "$CKPT" > "$CKPT_RECORD"
mkdir -p "$(dirname "$CKPT")"

# Copy their script and override ONLY per-fold / per-machine variables.
RUN="$(mktemp -d)/run_${MODEL}.sh"
cp "$SRC" "$RUN"
set_var() {  # replace the whole `name=...` line, so inline comments go too
  local name="$1" val="$2"
  grep -qE "^${name}=" "$RUN" || return 0
  python - "$RUN" "$name" "$val" <<'PY'
import re, sys
path, name, val = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(path).read()
src, n = re.subn(rf'(?m)^{re.escape(name)}=.*$', f'{name}={val}', src, count=1)
assert n == 1, name
open(path, 'w').write(src)
PY
}
set_var gpu_ids "$GPUS"
set_var num_process "$NPROC"
set_var master_port "$PORT"
set_var seed "$seed"                      # their scripts hardcode 2024; use the fold's own
set_var dataset "$dataset"
set_var split_json_path "$split_json_path"
set_var eol_threshold "$eol_threshold"
set_var root_path "$ROOT"
set_var processed_SOH_path "$SOH"
set_var cache_root "$CACHE"
set_var checkpoints "\"$CKPT\""
[ -n "${BATCH:-}" ] && set_var batch_size "$BATCH"
[ -n "${LR:-}" ] && set_var learning_rate "$LR"

# Record exactly what was changed, so a run can be audited against their script.
diff -u "$SRC" "$RUN" > "$CKPT.recipe.diff" || true

cd "$BMF_REPO"
export WANDB_MODE=offline
echo "[$(date +%T)] $MODEL $FOLD seed=$seed via $(basename "$SRC") x$NPROC -> $CKPT"
if [ -f "$CKPT/training_history.pkl" ]; then echo "trained already; skipping to eval"; else
  bash "$RUN" 2>&1 | tee "$CKPT.train.log"
fi

echo "[$(date +%T)] evaluating $CKPT"
CUDA_VISIBLE_DEVICES=$GPUS accelerate launch \
  --mixed_precision fp16 --num_processes "$NPROC" --main_process_port $((PORT + 1)) \
  evaluate_model.py --args_path "$CKPT" --target_dataset "$dataset" 2>&1 | tee "$CKPT.eval.log"
echo "[$(date +%T)] DONE $MODEL $FOLD"
