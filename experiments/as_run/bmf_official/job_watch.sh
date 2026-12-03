#!/usr/bin/env bash
# Re-attach to a job box started by job_box.sh whose local launcher died (closed terminal):
# poll /workspace/job.out until JOB_EXIT, copy the output back, destroy the box. Destroys on exit.
#   bash scripts/bmf_official/job_watch.sh <label>
set -euo pipefail
LABEL="${1:?label}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
O=(-o LogLevel=ERROR -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=30 -o ServerAliveInterval=15)
OUT="$ROOT/logs/jobs"; mkdir -p "$OUT"
log() { echo "[$(date +%H:%M:%S)] $LABEL: $*"; }
read -r ID ip port < <(vastai show instances --raw | python3 -c "
import json,sys; L=[i for i in json.load(sys.stdin) if i.get('label')=='$LABEL']
i=L[0]; print(i['id'], i.get('public_ipaddr'), (i.get('ports') or {}).get('22/tcp',[{}])[0].get('HostPort'))")
log "watching instance $ID at $ip:$port"
cleanup() { log "destroying $ID"; for i in 1 2 3 4 5; do vastai destroy instance "$ID" -y >/dev/null 2>&1 && break; sleep 15; done; }
trap cleanup EXIT
trap "exit 1" INT TERM HUP
S() { timeout "${T:-120}" ssh -p "$port" "${O[@]}" root@"$ip" "$@"; }
fails=0
while true; do
  if tail=$(S 'tail -c 300 /workspace/job.out' 2>/dev/null); then fails=0; else fails=$((fails + 1)); tail="ssh failed ($fails)"; fi
  log "$(tr '\n' ' ' <<<"$tail" | tail -c 220)"
  grep -q "JOB_EXIT=" <<<"$tail" && break
  [ "$fails" -ge 10 ] && { log "box unreachable for 30 min; giving up"; exit 1; }
  sleep 180
done
S 'cat /workspace/job.out' > "$OUT/$LABEL.out" || true
S 'cd /workspace && tar cf - --ignore-failed-read $(cat /workspace/job_fetch 2>/dev/null)' > "$OUT/$LABEL.tar" 2>/dev/null || true
log "done; output in logs/jobs/$LABEL.out"
