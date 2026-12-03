#!/usr/bin/env bash
# Register hx as model "HX" in a BatteryMFormer checkout, touching nothing else:
#   models/HX.py            our adapter (their Model(args) contract)
#   models/_hx_src/         a copy of our mambaformer package, so no PYTHONPATH
#   run_main.py, evaluate_model.py: one import + one model_dict entry each
# Idempotent.  Usage: install_hx.sh <their repo> <our repo>/src
set -euo pipefail
BMF_REPO="${1:?their repo}"; OUR_SRC="${2:?our repo src dir}"
HERE="$(cd "$(dirname "$0")" && pwd)"

cp "$HERE/hx_adapter/HX.py" "$HERE/hx_adapter/HXF.py" "$HERE/hx_adapter/HXM.py" "$HERE/hx_adapter/HXMFree.py" "$BMF_REPO/models/"
rm -rf "$BMF_REPO/models/_hx_src"; mkdir -p "$BMF_REPO/models/_hx_src"
cp -r "$OUR_SRC/mambaformer" "$BMF_REPO/models/_hx_src/"
find "$BMF_REPO/models/_hx_src" -name __pycache__ -prune -exec rm -rf {} +

for f in run_main.py evaluate_model.py; do
  p="$BMF_REPO/$f"
  for m in HX HXM HXF HXMFree; do
    grep -q "^from models import $m$" "$p" || sed -i "0,/^from models import TimeBridge$/s//from models import TimeBridge\nfrom models import $m/" "$p"
    grep -q "'$m': $m," "$p" || sed -i "0,/'TimeBridge': TimeBridge,/s//'TimeBridge': TimeBridge,\n        '$m': $m,/" "$p"
    grep -q "^from models import $m$" "$p" && grep -q "'$m': $m," "$p" || { echo "failed to register $m in $f"; exit 1; }
  done
done
python -c "import yaml" 2>/dev/null || pip install -q pyyaml
echo "HX, HXM, HXF, HXMFree registered in $BMF_REPO"
