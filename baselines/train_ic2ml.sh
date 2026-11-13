#!/usr/bin/env bash
# IC2ML baseline on one fold, with BatteryMFormer's released implementation and
# their own fixed IC2ML recipe (train_eval_scripts/train_ic2ml.sh).
#
# The command below is train_eval_scripts/train_<model>.sh's BASE_CMD flag for
# flag. Those scripts carry one fixed recipe for every fold (there is no
# per-fold tuning table for the baselines, unlike BatteryMFormer), so the only
# per-fold values taken from folds.py are dataset, split, seed and
# eol_threshold. Their scripts hardcode seed=2024; we use each fold's own seed
# instead, so these runs are directly comparable with every other model we ran.
#
#   FOLD=NA-ion/cond400 GPUS=0,1 BMF_REPO=... ROOT=... SOH=... CACHE=... bash baselines/train_ic2ml.sh
# IC2ML at batch 512 needs 48 GB per GPU.
set -euo pipefail
: "${FOLD:?e.g. NA-ion/cond400}" "${BMF_REPO:?their repo checkout}"
MODEL="${MODEL:-IC2ML}"
: "${ROOT:?BatteryLife v11 cleaned data}" "${SOH:?processed_SOH}" "${CACHE:?cache dir}"
GPUS="${GPUS:-0,1}"; PORT="${PORT:-29460}"
NPROC=$(awk -F, '{print NF}' <<<"$GPUS")
FOLDS_PY="$(cd "$(dirname "$0")/.." && pwd)/scripts/pipeline/folds.py"
eval "$(python "$FOLDS_PY" "$BMF_REPO" "$FOLD")"   # dataset fold seed split eol_threshold ...
seed="${SEED:-$seed}"

# IC2ML consumes capacity-increment curves; the others take current/voltage.
# (train_ic2ml.sh: "IC2ML requires capacity_increment input mode".)
case "$MODEL" in
  IC2ML) input_mode=capacity_increment ;;
  *)     input_mode=current_voltage ;;
esac

# Fixed recipe of their train_ic2ml.sh.
d_model=128; n_heads=4; e_layers=4; d_layers=2; d_ff=256; dropout=0.2
batch_size="${BATCH:-512}"; train_epochs=250; learning_rate="${LR:-0.00005}"
weight_decay=0.01; patience=50; grad_clip=1.0

split_json_path=./data_provider/split_json/$split
split_tag=$(basename "$split_json_path" .json)
CKPT="${OUT_ROOT:-$BMF_REPO/checkpoints}/${MODEL}_${dataset}_${split_tag}_seed${seed}"

[ -n "${CKPT_RECORD:-}" ] && echo "$CKPT" > "$CKPT_RECORD"
mkdir -p "$(dirname "$CKPT")"      # tee writes $CKPT.train.log beside the dir
cd "$BMF_REPO"
export WANDB_MODE=offline
echo "[$(date +%T)] $MODEL $FOLD seed=$seed mode=$input_mode lr=$learning_rate bs=$batch_size x$NPROC -> $CKPT"
if [ -f "$CKPT/training_history.pkl" ]; then echo "trained already; skipping to eval"; else
CUDA_VISIBLE_DEVICES=$GPUS accelerate launch \
  --mixed_precision fp16 --num_processes "$NPROC" --main_process_port "$PORT" \
  run_main.py \
  --model "$MODEL" --dataset "$dataset" --root_path "$ROOT" --processed_SOH_path "$SOH" \
  --checkpoints "$CKPT" --input_mode "$input_mode" \
  --split_json_path "$split_json_path" --split_tag "$split_tag" \
  --batch_size "$batch_size" --train_epochs "$train_epochs" --learning_rate "$learning_rate" \
  --lradj constant --warmup_epochs 5 --weight_decay "$weight_decay" --patience "$patience" \
  --d_model $d_model --n_heads $n_heads --e_layers $e_layers --d_layers $d_layers \
  --d_ff $d_ff --dropout $dropout --activation gelu --factor 1 \
  --seq_len 1 --pred_len 5000 --eol_threshold "$eol_threshold" \
  --truncate_start_cycle 100 --early_cycle_threshold 100 --charge_discharge_length 300 \
  --task_name soh_forecast --cache_root "$CACHE" --gpu 0 --seed "$seed" \
  --use_amp --accumulation_steps 1 --use_multi_gpu \
  --resume_existing --use_capacity_resample \
  --use_grad_clip --grad_clip $grad_clip 2>&1 | tee "$CKPT.train.log"
fi

echo "[$(date +%T)] evaluating $CKPT"
CUDA_VISIBLE_DEVICES=$GPUS accelerate launch \
  --mixed_precision fp16 --num_processes "$NPROC" --main_process_port $((PORT + 1)) \
  evaluate_model.py --args_path "$CKPT" --target_dataset "$dataset" 2>&1 | tee "$CKPT.eval.log"
echo "[$(date +%T)] DONE $MODEL $FOLD"
