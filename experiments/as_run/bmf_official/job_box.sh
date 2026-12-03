#!/usr/bin/env bash
# One vast box for one job: rent, set up BatteryMFormer's environment and Na-ion data from the bundle,
# register DecayFormer (from ../DecayFormer), run a job script, copy its output back, destroy the box.
# The box is destroyed on exit, success or not.
#
#   bash scripts/bmf_official/job_box.sh <label> <job.sh> [FOLDS for setup, default NA-ion/cond400]
#
# job.sh runs on the box after setup with BMF_REPO, ROOT, SOH, CACHE exported and the DecayFormer
# repo at /workspace/dfrepo; whatever it prints goes to /workspace/job.out and logs/jobs/<label>.out.
set -euo pipefail
LABEL="${1:?label}"; JOB="${2:?job script}"; SETUP_FOLDS="${3:-NA-ion/cond400}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; HERE="$ROOT/scripts/bmf_official"; DF="$ROOT/../DecayFormer"
set -a; . "$ROOT/.env"; set +a
QUERY="${QUERY:-num_gpus=1 gpu_name in [RTX_3090,RTX_4090,RTX_A5000,RTX_A6000] cpu_ram>=60 disk_space>=100 reliability>=0.98 inet_down>=500 direct_port_count>=1 cuda_vers>=12.1 rentable=true verified=true}"
O=(-o LogLevel=ERROR -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=30 -o ServerAliveInterval=15)
OUT="$ROOT/logs/jobs"; mkdir -p "$OUT"
log() { echo "[$(date +%H:%M:%S)] $LABEL: $*"; }
vjson() { local i out; for i in 1 2 3 4 5 6; do out=$(vastai "$@" --raw 2>&1) && { [ "${out:0:1}" = "[" ] || [ "${out:0:1}" = "{" ]; } && ! grep -q '"status_code": 429' <<<"$out" && { echo "$out"; return 0; }; sleep $((10 * i + RANDOM % 10)); done; return 1; }

ID=""
for attempt in 1 2 3; do
  offer=$(vjson search offers "$QUERY" -o dph | python3 -c "import json,sys,random; o=[x for x in json.load(sys.stdin) if x['dph_total']<=float('${MAXDPH:-0.5}')][:6]; x=random.choice(o); print(x['id'], x['dph_total'])")
  read -r OID DPH <<<"$offer"
  log "renting offer $OID (\$$DPH/h)"
  ID=$(vjson create instance "$OID" --image pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime --disk ${DISK:-100} --ssh --direct --label "$LABEL" \
       | python3 -c "import json,sys; print(json.load(sys.stdin).get('new_contract') or '')") || ID=""
  [ -n "$ID" ] && break
  sleep 20
done
[ -n "$ID" ] || { log "could not rent"; exit 1; }
log "instance $ID"
cleanup() { log "destroying $ID"; for i in 1 2 3 4 5; do vastai destroy instance "$ID" -y >/dev/null 2>&1 && break; sleep 15; done; }
trap cleanup EXIT
trap "exit 1" INT TERM HUP     # make Ctrl-C or a closed tab still run cleanup (destroy the box)

st=""
for _ in $(seq 30); do
  read -r st ip port < <(vjson show instance "$ID" | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['actual_status'],d.get('public_ipaddr'),(d.get('ports') or {}).get('22/tcp',[{}])[0].get('HostPort'))") || true
  [ "${st:-}" = running ] && [ "${port:-None}" != None ] && timeout 30 ssh -p "$port" "${O[@]}" root@"$ip" true </dev/null 2>/dev/null && break
  sleep $((45 + RANDOM % 30))
done
[ "${st:-}" = running ] || { log "box never came up"; exit 1; }
S() { timeout "${T:-120}" ssh -p "$port" "${O[@]}" root@"$ip" "$@"; }
log "up at $ip:$port"
T=300 S 'mkdir -p /workspace/harness /workspace/dfrepo && tar xf - -C /workspace/harness' < <(
  tar cf - -C "$HERE" --exclude __pycache__ --exclude 'joblist_*' . -C "$ROOT" --exclude __pycache__ src/mambaformer)
T=300 S 'tar xf - -C /workspace/dfrepo' < <(tar cf - -C "$DF" --exclude __pycache__ --exclude benchmarks/batteryml src/decayformer scripts/pipeline benchmarks)
printf %s "$HF_TOKEN" | S 'mkdir -p ~/.cache/huggingface && umask 077 && cat > ~/.cache/huggingface/token'
S 'cat > /workspace/job_body.sh' < "$JOB"
S "cat > /workspace/job.sh" <<EOF
set -x
cd /workspace
export HF_DATA_REPO=$HF_DATA_REPO HF_HUB_DISABLE_PROGRESS_BARS=1 WANDB_MODE=offline
SETUP_ONLY=1 NGPU=1 FOLDS="$SETUP_FOLDS" MODEL=HXM bash harness/vast_run.sh
set -a; . /workspace/bmf.env; set +a
bash /workspace/dfrepo/scripts/pipeline/install_model.sh \$BMF_REPO
bash /workspace/job_body.sh
echo JOB_EXIT=\$?
EOF
S 'cd /workspace && (setsid nohup bash job.sh > job.out 2>&1 < /dev/null &); echo started'
log "running; polling every 3 min"
fails=0
while true; do
  sleep 180
  if tail=$(S 'tail -c 300 /workspace/job.out' 2>/dev/null); then fails=0; else fails=$((fails + 1)); tail="ssh failed ($fails)"; fi
  log "$(tr '\n' ' ' <<<"$tail" | tail -c 220)"
  grep -q "JOB_EXIT=" <<<"$tail" && break
  [ "$fails" -ge 10 ] && { log "box unreachable for 30 min; giving up"; exit 1; }
done
S 'cat /workspace/job.out' > "$OUT/$LABEL.out" || true
S 'cd /workspace && tar cf - --ignore-failed-read $(cat /workspace/job_fetch 2>/dev/null)' > "$OUT/$LABEL.tar" 2>/dev/null || true
log "done; output in logs/jobs/$LABEL.out"
