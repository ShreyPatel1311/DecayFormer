#!/usr/bin/env bash
# Register DecayFormer as a model of BatteryMFormer's pipeline, touching nothing else:
#   models/DecayFormer.py                 the adapter (src/decayformer/bmf/adapter.py)
#   models/_decayformer_src/decayformer/  a copy of this package, so no PYTHONPATH is needed
#   run_main.py, evaluate_model.py        one import and one model_dict entry each
# Idempotent.
#
#   bash scripts/pipeline/install_model.sh /path/to/BatteryMFormer
set -euo pipefail
BMF_REPO="${1:?BatteryMFormer checkout}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"

cp "$REPO/src/decayformer/bmf/adapter.py" "$BMF_REPO/models/DecayFormer.py"
rm -rf "$BMF_REPO/models/_decayformer_src"; mkdir -p "$BMF_REPO/models/_decayformer_src"
cp -r "$REPO/src/decayformer" "$BMF_REPO/models/_decayformer_src/"
find "$BMF_REPO/models/_decayformer_src" -name __pycache__ -prune -exec rm -rf {} +

for f in run_main.py evaluate_model.py; do
  p="$BMF_REPO/$f"
  grep -q "^from models import DecayFormer$" "$p" || sed -i "0,/^from models import TimeBridge$/s//from models import TimeBridge\nfrom models import DecayFormer/" "$p"
  grep -q "'DecayFormer': DecayFormer," "$p" || sed -i "0,/'TimeBridge': TimeBridge,/s//'TimeBridge': TimeBridge,\n        'DecayFormer': DecayFormer,/" "$p"
  grep -q "^from models import DecayFormer$" "$p" && grep -q "'DecayFormer': DecayFormer," "$p" || { echo "failed to register DecayFormer in $f"; exit 1; }
done
echo "DecayFormer registered in $BMF_REPO"
