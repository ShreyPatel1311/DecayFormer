#!/usr/bin/env bash
# Fetch BatteryMFormer's released code at the commit every result here used, and
# install its pinned Python environment. Idempotent.
#
#   BMF_REPO=/path/to/BatteryMFormer bash scripts/pipeline/setup_bmf.sh
#
# Their code is fetched at run time rather than included in this repository.
set -euo pipefail
: "${BMF_REPO:?where to clone BatteryMFormer}"
BMF_COMMIT=febe174032ad4861fa057b9af23f5bcee8a8fb77

[ -d "$BMF_REPO/.git" ] || git clone -q https://github.com/Ruifeng-Tan/BatteryMFormer.git "$BMF_REPO"
git -C "$BMF_REPO" checkout -q "$BMF_COMMIT"

# Their pins, minus `transformers>=4.51`: it conflicts with their own
# huggingface_hub==1.2.3 and is only used by an optional notebook of theirs.
REQ="$(mktemp)"
grep -v '^transformers' "$BMF_REPO/requirements.txt" > "$REQ"
pip install -q --retries 10 --timeout 60 -r "$REQ" openpyxl
echo "BatteryMFormer $BMF_COMMIT ready in $BMF_REPO"
