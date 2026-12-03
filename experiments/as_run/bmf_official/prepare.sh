#!/usr/bin/env bash
# Build BatteryMFormer's inputs exactly as their repo does: BatteryLife v11
# cleaned data, then their own process_scripts/run_soh_pipeline.sh (only the
# path placeholders are substituted; ISU raw conversion is skipped because v11
# already ships ISU_ILCC as cleaned pkl files).
#
#   WORK=/workspace bash prepare.sh
# Their code is fetched at runtime (no license; never vendored here).
set -euo pipefail
WORK="${WORK:-/workspace}"
BMF_COMMIT=febe174032ad4861fa057b9af23f5bcee8a8fb77
HF_REV=9022fe33fb                     # BatteryLife_Processed v11 (no tag exists)
# Their generate_soh.py aborts on any missing dataset, so all 17 are needed.
SUBSETS="${SUBSETS:-all}"
LI="CALCE HNEI HUST ISU_ILCC MATR MICH MICH_EXP RWTH SNL Stanford Stanford_2 Tongji UL_PUR XJTU"
[ "$SUBSETS" = all ] && SUBSETS="ZN-coin NA-ion CALB $LI"
BMF_REPO="$WORK/BatteryMFormer"; ROOT="$WORK/cleaned"; SOH="$WORK/processed_SOH"

if [ ! -d "$BMF_REPO/.git" ]; then
  git clone -q https://github.com/"${BMF_GH:-Ruifeng-Tan/BatteryMFormer}".git "$BMF_REPO"
fi
git -C "$BMF_REPO" checkout -q "$BMF_COMMIT"
# Their only repo fix: at febe174, name2agingConditionID.json holds two
# identical JSON objects back to back, so evaluate_model.py's json.load fails.
# Keep one copy (asserted identical first).
python - "$BMF_REPO/name2agingConditionID.json" <<'PY'
import json, sys
p = sys.argv[1]; s = open(p).read(); dec = json.JSONDecoder()
a, end = dec.raw_decode(s); rest = s[end:].strip()
if rest:
    b, _ = dec.raw_decode(rest)
    assert a == b, "the two copies differ; refusing to guess"
    open(p, "w").write(json.dumps(a, indent=4) + "\n")
PY

# BUNDLE_DOMAINS="NA-ion ZN-coin ...": fetch these domains' processed inputs,
# packed once from a box that ran this exact pipeline (cleaned/<domain>, SOH,
# processed_SOH), instead of downloading all 17 datasets (~1,400 files, which
# many boxes at once push past HF's per-token rate limit) and rerunning it.
# Their loader reads only the domain's own cells plus the SOH targets, so the
# training inputs are byte-identical. Any failure falls back to the full path.
BUNDLE_PREFIX="${BUNDLE_PREFIX:-prep_bundles/bmf_febe174_v11_9022fe33fb}"
if [ -n "${BUNDLE_DOMAINS:-}" ]; then
  if python - "$WORK" "$BUNDLE_PREFIX" $BUNDLE_DOMAINS <<'PY'
import hashlib, os, sys, tarfile
from huggingface_hub import hf_hub_download
work, prefix, doms = sys.argv[1], sys.argv[2], sys.argv[3:]
repo, dl = os.environ["HF_DATA_REPO"], os.path.join(sys.argv[1], "bundles")
get = lambda f: hf_hub_download(repo, f"{prefix}/{f}", repo_type="dataset", local_dir=dl)
sums = dict(reversed(l.split()) for l in open(get("SHA256SUMS")) if l.strip())
for name in ["prep_common.tar"] + [f"prep_{d}.tar" for d in doms]:
    p = get(name)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    if h.hexdigest() != sums[name]:
        sys.exit(f"{name}: sha256 mismatch")
    with tarfile.open(p) as t:
        t.extractall(work)
    os.remove(p)
    print(f"bundle {name}: verified and extracted", flush=True)
PY
  then
    printf 'BMF_REPO=%s\nROOT=%s\nSOH=%s\nCACHE=%s\n' "$BMF_REPO" "$ROOT" "$SOH" "$WORK/cache" > "$WORK/bmf.env"
    echo "prepared from bundles ($BUNDLE_DOMAINS): $(ls "$SOH" | tr '\n' ' ')"
    exit 0
  fi
  echo "bundle fetch failed; falling back to the full download and pipeline"
  rm -rf "$WORK/bundles"
fi

# SKIP_DOWNLOAD=1 when the snapshot was fetched elsewhere (Zaratan login node).
# PRISTINE=<dir> downloads into that dir instead and copies it to $ROOT. Their
# pipeline rewrites $ROOT in place, so a crashed run must start again from clean
# data; with PRISTINE set that is a local copy rather than a 64 GB re-download.
# snapshot_download skips files it already has, so the download itself resumes.
DL_DIR="${PRISTINE:-$ROOT}"
[ "${SKIP_DOWNLOAD:-0}" = 1 ] || python - "$DL_DIR" "$HF_REV" $SUBSETS <<'PY'
import sys
from huggingface_hub import snapshot_download
root, rev, subs = sys.argv[1], sys.argv[2], sys.argv[3:]
snapshot_download("Battery-Life/BatteryLife_Processed", repo_type="dataset", revision=rev,
                  local_dir=root, allow_patterns=[f"{s}/*" for s in subs] + ["Stanford_2_labels.json"],
                  max_workers=16)
PY
if [ -n "${PRISTINE:-}" ]; then
  rm -rf "$ROOT"; mkdir -p "$ROOT"
  tar cf - -C "$PRISTINE" --exclude ./.cache . | tar xf - -C "$ROOT"
fi

# From here on cleaned/ is rewritten in place; the sbatch wipes it on restart.
touch "$WORK/.pipeline_started"

# Their pipeline hardcodes NUM_WORKERS=50, which OOM-kills a worker on a small
# box (BrokenProcessPool in generate_soh.py). Cap it to what the machine can
# actually hold: one worker per core, and one per 4 GB of RAM. This only changes
# preprocessing parallelism — each cell is processed independently and
# deterministically, so the generated SOH data is identical either way.
SOH_WORKERS=$(python3 -c "
import os
cores = os.cpu_count() or 4
gb = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024**3
print(max(2, min(50, cores, int(gb // 4))))")
# SOH_WORKERS_MAX lowers it further, e.g. when a retry follows an OOM.
[ -n "${SOH_WORKERS_MAX:-}" ] && [ "$SOH_WORKERS" -gt "$SOH_WORKERS_MAX" ] && SOH_WORKERS=$SOH_WORKERS_MAX
echo "SOH pipeline workers: $SOH_WORKERS (their default is 50)"

# Their pipeline, placeholders substituted, everything else verbatim.
sed -e "s|^INPUT_DIR=.*|INPUT_DIR=\"$ROOT\"|" \
    -e "s|^SOH_DIR=.*|SOH_DIR=\"$WORK/SOH\"|" \
    -e "s|^OUTPUT_DIR=.*|OUTPUT_DIR=\"$SOH\"|" \
    -e "s|^ISU_ILCC_RAW_DIR=.*|ISU_ILCC_RAW_DIR=\"\"|" \
    -e "s|^NUM_WORKERS=.*|NUM_WORKERS=$SOH_WORKERS|" \
    "$BMF_REPO/process_scripts/run_soh_pipeline.sh" > "$BMF_REPO/process_scripts/run_soh_pipeline.local.sh"
(cd "$BMF_REPO" && bash process_scripts/run_soh_pipeline.local.sh) 2>&1 | tee "$WORK/prepare.log"

# Their loader reads root_path/total_MICH for the cleaned curves too.
if [ -d "$ROOT/MICH" ]; then
  mkdir -p "$ROOT/total_MICH"
  cp -rn "$ROOT/MICH"/. "$ROOT/total_MICH/"; cp -rn "$ROOT/MICH_EXP"/. "$ROOT/total_MICH/" 2>/dev/null || true
fi
printf 'BMF_REPO=%s\nROOT=%s\nSOH=%s\nCACHE=%s\n' "$BMF_REPO" "$ROOT" "$SOH" "$WORK/cache" > "$WORK/bmf.env"
echo "prepared: $(ls "$SOH" | tr '\n' ' ')"
