#!/usr/bin/env bash
# BatteryMFormer baseline on one fold: their released model, with their own
# per-fold tuned configuration (assets/per_fold_hyperparameters.md), through
# the same train_fold.sh that trains DecayFormer.
#
#   FOLD=Li_ion/seed2024 GPUS=0,1 BMF_REPO=... ROOT=... SOH=... CACHE=... bash baselines/train_batterymformer.sh
set -euo pipefail
MODEL=BatteryMFormer exec bash "$(cd "$(dirname "$0")/.." && pwd)/scripts/pipeline/train_fold.sh"
