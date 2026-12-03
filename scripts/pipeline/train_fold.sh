#!/usr/bin/env bash
# Train and evaluate one fold in BatteryMFormer's own, unmodified pipeline.
#
# The command below is their train_eval_scripts/train_BattMFormer.sh BASE_CMD,
# flag for flag; the per-fold values come from their
# assets/per_fold_hyperparameters.md (parsed by folds.py, never transcribed).
# MODEL selects the model and is the only thing that differs between
# DecayFormer and BatteryMFormer runs.
#
#   FOLD=NA-ion/cond400 MODEL=DecayFormer GPUS=0 bash scripts/pipeline/train_fold.sh
#   FOLD=Li_ion/seed2024 MODEL=BatteryMFormer GPUS=0,1 bash scripts/pipeline/train_fold.sh
set -euo pipefail
: "${FOLD:?e.g. Li_ion/seed2024}" "${BMF_REPO:?their repo checkout}" "${ROOT:?BatteryLife v11 cleaned data}"
: "${SOH:?processed_SOH from their pipeline}" "${CACHE:?cache dir}"
GPUS="${GPUS:-0,1}"; PORT="${PORT:-29447}"; MODEL="${MODEL:-DecayFormer}"
# DecayFormer uses one configuration on every fold, not BatteryMFormer's
# per-fold table: learning rate 5e-4 and batch 64 per GPU of the 2-GPU recipe.
if [ "$MODEL" = DecayFormer ]; then LR="${LR:-0.0005}"; BATCH="${BATCH:-64}"; fi
NPROC=$(awk -F, '{print NF}' <<<"$GPUS")
HERE="$(cd "$(dirname "$0")" && pwd)"
eval "$(python "$HERE/folds.py" "$BMF_REPO" "$FOLD")"     # dataset fold seed split learning_rate ...
# SEED overrides only the training seed (init, shuffling). The split file
# comes from the fold id, so the test cells stay exactly as published.
seed="${SEED:-$seed}"
# LR / BATCH override their per-fold values (BATCH is per GPU, as their
# --batch_size is).
learning_rate="${LR:-$learning_rate}"; batch_size="${BATCH:-$batch_size}"
# PATIENCE overrides their early-stopping patience (30 in train_BattMFormer.sh).
# Anything else is a departure from their recipe; record it with the results.
patience="${PATIENCE:-30}"
# Their recipe is 2 GPUs, and --batch_size is per process (no DeepSpeed config
# ships with their repo, so --use_multi_gpu is plain DDP): the optimizer sees
# 2 x batch_size samples per step. On one GPU, double the per-GPU batch so each
# step sees the same number of samples and the tuned learning rate still fits.
if [ "$NPROC" = 1 ] && [ "${MATCH_2GPU_BATCH:-1}" = 1 ]; then
  echo "one GPU: per-GPU batch $batch_size x 2 = $((batch_size * 2)), the effective batch of their 2-GPU recipe"
  batch_size=$((batch_size * 2))
fi
stride=$kernel_size                                    # "stride = kernel" (their table)
# SPLIT_OVERRIDE (path under data_provider/split_json/) swaps in another split
# file for the same fold, e.g. a few-shot subset of its training cells.
split="${SPLIT_OVERRIDE:-$split}"
split_json_path=./data_provider/split_json/$split
split_tag=$(basename "$split_json_path" .json)
CKPT="${OUT_ROOT:-$BMF_REPO/checkpoints}/${MODEL}_${dataset}_${split_tag}_seed${seed}"

[ -n "${CKPT_RECORD:-}" ] && echo "$CKPT" > "$CKPT_RECORD"
mkdir -p "$(dirname "$CKPT")"     # tee writes $CKPT.train.log beside the dir
cd "$BMF_REPO"
export WANDB_MODE=offline
echo "[$(date +%T)] $MODEL $FOLD seed=$seed lr=$learning_rate bs=$batch_size x$NPROC gpus=$GPUS -> $CKPT"
# Training already finished (their run_main writes this last): evaluate only.
if [ -f "$CKPT/training_history.pkl" ]; then echo "trained already; skipping to eval"; else
CUDA_VISIBLE_DEVICES=$GPUS accelerate launch \
  --mixed_precision fp16 --num_processes "$NPROC" --main_process_port "$PORT" \
  run_main.py \
  --model "$MODEL" --dataset "$dataset" --root_path "$ROOT" --processed_SOH_path "$SOH" \
  --checkpoints "$CKPT" --input_mode current_voltage \
  --split_json_path "$split_json_path" --split_tag "$split_tag" \
  --batch_size "$batch_size" --train_epochs 300 --learning_rate "$learning_rate" \
  --lradj constant --warmup_epochs 5 --weight_decay 0.0 --patience "$patience" \
  --d_model "$d_model" --n_heads 8 --e_layers "$e_layers" --d_layers "$d_layers" \
  --d_ff "$d_ff" --dropout "$dropout" --activation gelu --factor 1 \
  --seq_len 1 --pred_len 5000 --eol_threshold "$eol_threshold" \
  --truncate_start_cycle 100 --early_cycle_threshold 100 --charge_discharge_length 300 \
  --task_name soh_forecast --d_llm 1024 --cache_root "$CACHE" --gpu 0 --seed "$seed" \
  --use_amp --num_query "$num_query" --accumulation_steps 1 --use_multi_gpu \
  --resume_existing --use_capacity_resample \
  --lambda_recovery 100.0 --num_slots "$num_slots" --temperature 1.0 --top_k 2 \
  --lambda_mem 10.0 --num_segments 50 --lambda_life_loss 0.0 --k_dim "$k_dim" \
  --enc_in 3 --kernel_size "$kernel_size" --cnn_channels 16 --stride "$stride" \
  --d_ffs "$d_ffs" --mem_dim "$mem_dim" 2>&1 | tee "$CKPT.train.log"
fi

echo "[$(date +%T)] evaluating $CKPT"
CUDA_VISIBLE_DEVICES=$GPUS accelerate launch \
  --mixed_precision fp16 --num_processes "$NPROC" --main_process_port $((PORT + 1)) \
  evaluate_model.py --args_path "$CKPT" --target_dataset "$dataset" 2>&1 | tee "$CKPT.eval.log"
echo "[$(date +%T)] DONE $MODEL $FOLD"
