#!/usr/bin/env bash
# Start a supervised slice on one rented box once it accepts SSH.
#   vast_launch.sh <instance_id> <MODEL> "<fold ids...>" [RESULTS_PREFIX]
# Env passed through: LR BATCH PATIENCE UPLOAD_WEIGHTS SYNC_EVERY NGPU.
#
# Uploads this directory plus our src/ (for MODEL=HX*), stages the HF token over
# stdin (never on a command line or in a log), writes the run settings to
# /workspace/harness/run.env, makes the container's on-start script restart the
# supervisor, and starts supervise.sh detached. Safe to rerun on the same box:
# finished folds are skipped and unfinished ones resume.
set -euo pipefail
ID="${1:?instance id}"; MODEL="${2:?model}"; FOLDS="${3:?folds}"; PREFIX="${4:-results/official}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; HERE="$ROOT/scripts/bmf_official"
set -a; . "$ROOT/.env"; set +a
O=(-o LogLevel=ERROR -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=30 -o ServerAliveInterval=15)

# Polls gently (every 45-75 s): dozens of boxes launching at once, each asking vast
# every 20 s, pushed the vast API into "429 too frequent" for every fleet.
for _ in $(seq 40); do
  read -r st ip port < <(vastai show instance "$ID" --raw 2>/dev/null | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['actual_status'],d.get('public_ipaddr'),(d.get('ports') or {}).get('22/tcp',[{}])[0].get('HostPort'))") || true
  [ "${st:-}" = running ] && [ "${port:-None}" != None ] && timeout 30 ssh -p "$port" "${O[@]}" root@"$ip" true </dev/null 2>/dev/null && break
  sleep $((45 + RANDOM % 30))
done
[ "${st:-}" = running ] || { echo "$ID never came up"; exit 1; }
S() { timeout "${T:-60}" ssh -p "$port" "${O[@]}" root@"$ip" "$@"; }

T=180 S 'mkdir -p /workspace/harness && tar xf - -C /workspace/harness' < <(
  tar cf - -C "$HERE" --exclude __pycache__ --exclude 'joblist_*' . -C "$ROOT" --exclude __pycache__ src/mambaformer)
printf %s "$HF_TOKEN" | S 'mkdir -p ~/.cache/huggingface && umask 077 && cat > ~/.cache/huggingface/token'
{
  for v in FOLDS MODEL HF_DATA_REPO; do printf '%s=%q\n' "$v" "${!v}"; done
  printf 'RESULTS_PREFIX=%q\n' "$PREFIX"
  for v in LR BATCH PATIENCE UPLOAD_WEIGHTS SYNC_EVERY NGPU; do printf '%s=%q\n' "$v" "${!v:-}"; done
} | S 'cat > /workspace/harness/run.env'
# Restart the supervisor whenever the container starts. vast_fleet.py also sets
# this as the instance's on-start command when it rents the box.
S 'grep -q supervise.sh /root/onstart.sh 2>/dev/null || echo "[ -f /workspace/harness/supervise.sh ] && (setsid nohup bash /workspace/harness/supervise.sh >/dev/null 2>&1 < /dev/null &)" >> /root/onstart.sh' </dev/null
# The supervisor holds /workspace/.supervise.lock for as long as it runs.
S 'cd /workspace && (setsid nohup bash harness/supervise.sh > /dev/null 2>&1 < /dev/null &) ; sleep 3; if flock -n /workspace/.supervise.lock true; then echo "supervisor did not start"; tail -5 /workspace/run.out; exit 1; else echo started; fi' </dev/null
echo "$ID $ip $port"
