#!/usr/bin/env bash
# Keep vast_run.sh going on this box until every fold in its slice is done.
#
#   bash /workspace/decayformer/scripts/cloud/supervise.sh   (vast_launch.sh starts it)
#
# Reads the run settings from /workspace/decayformer/run.env (written by
# vast_launch.sh), so the same command restarts it after a container restart:
# vast_launch.sh registers it as the instance's on-start command, and
# vast_fleet.py restarts it over SSH if it ever finds it gone.
#
# vast_run.sh is rerun after any failure, with a growing pause; each rerun
# resumes where the last one stopped. After MAX_FAILS consecutive failures the
# box is declared broken (STATUS "FATAL ...") and the supervisor exits, which
# tells vast_fleet.py to replace the box.
#
# /workspace/STATUS holds one line: setup..., training <tag>, ALL_DONE or FATAL.
set -uo pipefail
WORK=/workspace; H="$WORK/decayformer"; MAX_FAILS="${MAX_FAILS:-6}"
exec 9>"$WORK/.supervise.lock"
flock -n 9 || { echo "supervisor already running"; exit 0; }
[ -f "$H/run.env" ] || { echo "no $H/run.env; nothing to supervise"; exit 0; }
set -a; . "$H/run.env"; set +a
export WORK
log() { echo "[$(date +%T)] supervise: $*" >> "$WORK/run.out"; }

fails=0
while :; do
  grep -q '^ALL_DONE' "$WORK/STATUS" 2>/dev/null && { log "slice already finished"; exit 0; }
  log "starting vast_run.sh (consecutive failures so far: $fails)"
  before=$(ls "$WORK/done" 2>/dev/null | wc -l)
  # Own process group, so that whatever it leaves behind (an orphaned trainer
  # or data-pipeline worker) can be killed before the next attempt starts.
  setsid -w bash -c 'echo $$ > "$1/.run.pgid"; exec bash "$2"' _ "$WORK" "$H/scripts/cloud/vast_run.sh" >> "$WORK/run.out" 2>&1; rc=$?
  pg=$(cat "$WORK/.run.pgid" 2>/dev/null || true)
  [ -n "$pg" ] && kill -9 -- "-$pg" 2>/dev/null && log "killed leftovers of the last attempt"
  if [ "$rc" = 0 ]; then log "slice finished"; exit 0; fi
  # A run that finished a fold made progress: only failures in a row count.
  [ "$(ls "$WORK/done" 2>/dev/null | wc -l)" -gt "$before" ] && fails=0
  fails=$((fails + 1))
  log "vast_run.sh exited with $rc"
  if [ "$fails" -ge "$MAX_FAILS" ]; then
    echo "FATAL: vast_run.sh failed $fails times in a row (last exit $rc)" > "$WORK/STATUS"
    log "giving up on this box"; exit 1
  fi
  sleep $((60 * fails))
done
