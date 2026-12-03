#!/usr/bin/env python3
"""Second line of defence for running vast fleets: destroys boxes that vast_fleet.py
would leave billing.

    fleet_watchdog.py <spec> [<spec> ...]      loop until every fleet has exited
    fleet_watchdog.py --once <spec> ...        one round, then exit (for testing)
    fleet_watchdog.py --dry-run <spec> ...     report what it would destroy

vast_fleet.py already replaces a box that never starts, that the host fails, that
SSH cannot reach, or whose STATUS says FATAL. It cannot see a box that is up and
answering SSH but making no progress. This script, every POLL seconds, for every
box whose label starts with one of the specs' RUNSETs:

  - all of the box's folds DONE on the Hub          -> destroy (covers a fleet
                                                       process that died)
  - no progress for STALL_MIN minutes: neither     -> destroy; the fleet rents a
    run.out nor prepare.out written, and /workspace    replacement, which resumes
    disk use unchanged (a download waiting out HF's
    rate limit still writes prepare.out)
    (a stuck download, a hung data pipeline or a       from the Hub's in-flight copy
    hung training process)
  - still in setup SETUP_MAX_MIN after the box      -> destroy
    started running
  - STATUS ALL_DONE but folds not DONE on the Hub   -> ALERT only: destroying would
    for ALLDONE_ALERT_MIN                              lose results not yet uploaded

Boxes of other labels are never touched. Every action goes to logs/fleet_watchdog.log.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vast_fleet as vf  # noqa: E402

POLL = 600
STALL_MIN = 40
SETUP_MAX_MIN = 150
ALLDONE_ALERT_MIN = 30
MIN_AGE_MIN = 20           # leave a fresh box alone while it boots
DISK_STEP = 100 * 2**20    # disk growth that counts as progress (bytes)

PROBE = ('echo "S=$(head -1 /workspace/STATUS 2>/dev/null)"; '
         'echo "M=$(stat -c %Y /workspace/run.out /workspace/prepare.out 2>/dev/null | sort -n | tail -1)"; '
         'echo "U=$(df -B1 --output=used /workspace 2>/dev/null | tail -1 | tr -d " ")"; '
         'echo "N=$(date +%s)"')
LOG = vf.ROOT / "logs" / "fleet_watchdog.log"


def log(msg):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


class Watch:
    def __init__(self, specs, dry):
        self.dry = dry
        self.fleets = {}                      # runset -> vf.Fleet (used for DONE checks and ssh)
        for s in specs:
            f = vf.Fleet(s, dry=True)          # dry: this object never rents or destroys by itself
            f.spec_name = Path(s).name
            self.fleets[f.runset] = f
        self.progress = {}                    # instance id -> (run.out mtime, disk used, last progress time)
        self.setup_since = {}                 # instance id -> first time seen in setup
        self.alldone_since = {}

    def folds(self, label):
        runset, slot = label.split(":", 1)
        f = self.fleets[runset]
        i = int(slot.lstrip("s"))
        return f, (f.slices[i] if i < len(f.slices) else [])

    def destroy(self, inst, why):
        log(f"{inst.get('label')}: DESTROY {inst['id']} ({why})")
        if not self.dry:
            vf.vast("destroy", "instance", str(inst["id"]), "-y", raw=False, check=False)
        for d in (self.progress, self.setup_since, self.alldone_since):
            d.pop(inst["id"], None)

    def check(self, inst, now):
        lab = inst.get("label") or ""
        f, folds = self.folds(lab)
        iid = inst["id"]
        # DONE checks cost HF requests, which the boxes' downloads already push to the
        # rate limit; the fleet checks DONE itself, so only check here when its fleet
        # process is gone.
        if not fleet_alive(f.spec_name) and folds and all(f.is_done(e) for e in folds):
            self.destroy(inst, "all folds DONE on the Hub (its fleet process is gone)")
            return
        if inst.get("actual_status") != "running":
            return                                            # vast_fleet.py handles boxes that are not up
        age_min = (now - (inst.get("start_date") or now)) / 60
        out = f.ssh(inst, PROBE)
        if out is None:
            return                                            # unreachable: vast_fleet.py's GRACE covers it
        kv = dict(l.split("=", 1) for l in out.splitlines() if "=" in l[:2])
        status = kv.get("S", "").strip()
        try:
            mtime, used, box_now = (int(kv.get(k) or 0) for k in ("M", "U", "N"))
        except ValueError:
            return
        prev = self.progress.get(iid)
        if prev is None or abs(used - prev[1]) >= DISK_STEP:
            self.progress[iid] = (mtime, used, now)       # first sight, or the disk is filling
        last = self.progress[iid][2]
        if mtime and box_now:                              # run.out age on the box's own clock
            last = max(last, now - max(0, box_now - mtime))
        stall_min = (now - last) / 60

        if status.startswith("ALL_DONE"):
            t0 = self.alldone_since.setdefault(iid, now)
            if (now - t0) / 60 >= ALLDONE_ALERT_MIN and folds and all(f.is_done(e) for e in folds):
                self.destroy(inst, "ALL_DONE and every fold DONE on the Hub, but still up")
            elif (now - t0) / 60 >= ALLDONE_ALERT_MIN:
                log(f"{lab}: ALERT {iid} reports ALL_DONE for {(now - t0) / 60:.0f} min but not every "
                    f"fold is DONE on the Hub; left running so nothing is lost")
            return
        self.alldone_since.pop(iid, None)
        if age_min < MIN_AGE_MIN:
            return
        if status.startswith("setup"):
            t0 = self.setup_since.setdefault(iid, now)
            if (now - t0) / 60 >= SETUP_MAX_MIN:
                self.destroy(inst, f"still '{status}' after {(now - t0) / 60:.0f} min")
                return
        else:
            self.setup_since.pop(iid, None)
        if stall_min >= STALL_MIN:
            self.destroy(inst, f"no progress for {stall_min:.0f} min (status '{status[:40]}')")

    def round(self):
        now = time.time()
        insts = [i for i in vf.vast("show", "instances")
                 if (i.get("label") or "").split(":")[0] in self.fleets]
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda i: self.safe_check(i, now), insts))
        return len(insts)

    def safe_check(self, inst, now):
        try:
            self.check(inst, now)
        except Exception as e:
            log(f"{inst.get('label')}: check failed ({type(e).__name__}: {e})")


def _fleet_ps():
    import subprocess
    return subprocess.run(["pgrep", "-af", "vast_fleet.py run"], capture_output=True, text=True).stdout


def fleet_alive(spec_name):
    return spec_name in _fleet_ps()


def fleets_alive(spec_names):
    ps = _fleet_ps()
    return any(spec in ps for spec in spec_names)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    vf.load_env()
    w = Watch(a.specs, a.dry_run)
    names = [Path(s).name for s in a.specs]
    log(f"watchdog up for {', '.join(w.fleets)}{' (dry run)' if a.dry_run else ''}")
    while True:
        try:
            n = w.round()
        except Exception as e:
            log(f"round failed: {type(e).__name__}: {e}")
            n = -1
        if a.once or a.dry_run:
            return 0
        if n == 0 and not fleets_alive(names):
            log("no boxes left and no fleet running; watchdog exiting")
            return 0
        time.sleep(POLL)


if __name__ == "__main__":
    sys.exit(main())
