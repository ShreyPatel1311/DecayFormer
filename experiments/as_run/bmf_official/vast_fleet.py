#!/usr/bin/env python3
"""Rent, launch, watch and replace the vast boxes for one fleet spec.

    vast_fleet.py status <spec>            one line per box slice
    vast_fleet.py run    <spec> [--dry-run] keep the fleet going until every fold is DONE
    vast_fleet.py down   <spec>            destroy every box of this spec's RUNSET

A spec file has KEY=VALUE settings, then one line per box listing the folds
that box runs in order (see fleet_decayformer.txt).

Every box is labelled "<RUNSET>:sNN" and this script only ever reads, starts or
destroys instances whose label starts with "<RUNSET>:". Boxes of other
projects and unlabelled boxes are never touched.

What `run` does, every POLL seconds, for each slice:
  - all of its folds DONE on the Hub   -> destroy its box; slice finished
  - no box                             -> rent one (cheapest offer matching QUERY,
                                          skipping machines that failed this run)
                                          and start vast_launch.sh on it
  - box running, harness not uploaded  -> start vast_launch.sh
  - box running, supervisor gone       -> restart supervise.sh over SSH
  - STATUS FATAL on the box            -> destroy it and rent a replacement
  - vast reports the host failed it    -> same, at once: a box that never reached
    (status message with an error, or     running and is "stopped" or errored will
    stopped by the host)                  never start (this also catches a box
                                          stopped by hand from the console)
  - box stopped / offline / exited, or SSH unreachable, for GRACE seconds,
    or stuck loading for LOAD_TIMEOUT  -> destroy it and rent a replacement
A replacement resumes from the in-flight copy on the Hub (vast_run.sh), so a
dead host costs the new box's setup plus at most SYNC_EVERY seconds of
training. After MAX_REPLACE replacements a slice is given up and reported.

Process crashes and container restarts are handled on the box itself by
supervise.sh; this script is what covers a host that disappears. It needs to
keep running (on this machine) for that.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "scripts" / "bmf_official"
LOGDIR = ROOT / "logs" / "fleet"
SSH_OPTS = ["-o", "LogLevel=ERROR", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ConnectTimeout=20", "-o", "BatchMode=yes"]
DEFAULTS = {
    "MODEL": "HXM", "PREFIX": "results/official", "RUNSET": "", "LR": "", "BATCH": "", "UPLOAD_WEIGHTS": "1",
    "SYNC_EVERY": "900", "NGPU": "2", "MAX_DPH": "",   # $/h ceiling per box; empty = none
    "PATIENCE": "",                                     # empty = their 30
    "IMAGE": "pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime", "DISK": "300",
    "QUERY": ("num_gpus=2 gpu_name=RTX_3090 cpu_ram>=64 disk_space>=300 reliability>=0.98 "
              "inet_down>=500 direct_port_count>=1 cuda_vers>=12.1 rentable=true verified=true"),
    "POLL": "90", "GRACE": "900", "LOAD_TIMEOUT": "1500", "MAX_REPLACE": "3",
}
ONSTART = ("[ -f /workspace/harness/supervise.sh ] && "
           "(setsid nohup bash /workspace/harness/supervise.sh >/dev/null 2>&1 </dev/null &)")
PROBE = ("cat /workspace/STATUS 2>/dev/null || echo NOSTATUS; "
         "[ -f /workspace/harness/run.env ] && echo HARNESS || echo NOHARNESS; "
         "if flock -n /workspace/.supervise.lock true 2>/dev/null; then echo SUPDEAD; else echo SUPALIVE; fi; "
         "tail -1 /workspace/run.out 2>/dev/null | cut -c1-120")


def log(msg):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with open(LOGDIR / "fleet.log", "a") as f:
        f.write(line + "\n")


def load_env():
    for line in (ROOT / ".env").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def parse_spec(path):
    cfg, slices = dict(DEFAULTS), []
    for raw in Path(path).read_text().splitlines():
        line = raw.split("#", 1)[0].strip() if not raw.lstrip().startswith("QUERY=") else raw.strip()
        if not line:
            continue
        if "=" in line.split()[0]:
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
        else:
            slices.append(line.split())
    if not cfg["RUNSET"]:
        raise SystemExit("spec needs RUNSET=<short name>; it prefixes every box label")
    return cfg, slices


def tag(model, entry):
    """Same tag as vast_run.sh, so DONE markers line up."""
    rep, e = "", entry
    if "#" in e:
        e, rep = e.split("#", 1)
    fold, seed = (e.split("@", 1) + [""])[:2] if "@" in e else (e, "")
    return f"{model}__{fold.replace('/', '__')}" + (f"__s{seed}" if seed else "") + (f"__{rep}" if rep else "")


def vast(*args, raw=True, check=True, tries=6):
    """Run the vastai CLI. A rate-limited reply (HTTP 429, "API requests too
    frequent") is retried with backoff, and with --raw an empty or error reply
    raises: it must never read as "no instances", or every fleet would rent a
    duplicate box and then destroy the one that was training."""
    import random
    cmd = ["vastai", *args] + (["--raw"] if raw else [])
    for attempt in range(tries):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        # Only the error reply counts: a listing's own numbers (ports, ids) can
        # contain "429", so never search the whole output for it.
        head = p.stdout.lstrip()[:300].lower() + " " + p.stderr.lower()
        if not p.stdout.lstrip().startswith("[") and (
                "status_code\": 429" in head or "too frequent" in head or "too many requests" in head
                or " 429" in p.stderr):
            time.sleep(5 * (attempt + 1) + random.uniform(0, 5))
            continue
        if check and p.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} failed: {p.stderr.strip()[:300]}")
        if not raw:
            return p.stdout
        if not p.stdout.strip():
            raise RuntimeError(f"{' '.join(cmd)} returned nothing (stderr: {p.stderr.strip()[:200]})")
        data = json.loads(p.stdout)
        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError(f"{' '.join(cmd)}: {str(data)[:300]}")
        return data
    raise RuntimeError(f"{' '.join(cmd)}: still rate limited after {tries} tries")


_INST = {"t": 0.0, "data": None}
_DONE = {}


def file_blacklist():
    """Machine ids in logs/vast_blacklist.txt (one per line, # comments): hosts
    found too slow or broken by hand or by the watchdog, never rented again."""
    p = ROOT / "logs" / "vast_blacklist.txt"
    if not p.exists():
        return set()
    return {int(l.split("#")[0]) for l in p.read_text().splitlines() if l.split("#")[0].strip().isdigit()}                                  # prefix -> (time, set of tags with a DONE marker)


def done_markers(hf, prefix, max_age=60):
    """Tags under <prefix>/ that have a DONE marker, from one recursive tree
    listing, shared by every fleet in this process for max_age seconds."""
    import threading
    lock = _DONE.setdefault("_lock", threading.Lock())
    with lock:
        t, tags = _DONE.get(prefix, (0.0, None))
        if tags is None or time.time() - t > max_age:
            tags = {e.path.split("/")[-2] for e in hf.list_repo_tree(
                        os.environ["HF_DATA_REPO"], path_in_repo=prefix, repo_type="dataset", recursive=True)
                    if e.path.endswith("/DONE")}
            _DONE[prefix] = (time.time(), tags)
        return tags


def all_instances(max_age=45):
    """`vastai show instances`, shared by every fleet in this process for
    max_age seconds: one API call per round however many fleets run. Rounds are
    POLL (>= 90 s) apart, so a fleet never acts on a listing from before its own
    last rent or destroy."""
    if _INST["data"] is None or time.time() - _INST["t"] > max_age:
        _INST["data"], _INST["t"] = vast("show", "instances"), time.time()
    return _INST["data"]


class Fleet:
    def __init__(self, spec, dry):
        self.cfg, self.slices = parse_spec(spec)
        self.dry = dry
        self.runset = self.cfg["RUNSET"]
        self.label = lambda i: f"{self.runset}:s{i:02d}"
        self.done_cache = set()
        self.bad_since = {}        # label -> first time seen unhealthy
        self.replaced = {}         # label -> count
        self.blacklist = set()     # machine ids that failed in this run
        self.launches = {}         # label -> Popen of vast_launch.sh
        self.gave_up = set()
        from huggingface_hub import HfApi
        self.hf = HfApi(token=os.environ.get("HF_TOKEN"))

    # ------------------------------------------------------------ state
    def instances(self):
        out = {}
        for i in all_instances():
            lab = i.get("label") or ""
            if lab.startswith(self.runset + ":"):
                out.setdefault(lab, []).append(i)
        return out

    def is_done(self, entry):
        t = tag(self.cfg["MODEL"], entry)
        if t in self.done_cache:
            return True
        # One tree listing per prefix per round (an API call) instead of one file
        # HEAD per fold: with dozens of boxes downloading through the same token,
        # the per-file checks hit HF's resolver rate limit and every fold read
        # as unknown, so finished boxes were never destroyed.
        try:
            done = done_markers(self.hf, self.cfg["PREFIX"])
        except Exception as e:
            log(f"could not list DONE markers under {self.cfg['PREFIX']}: {type(e).__name__}")
            return None                     # unknown: never rent on it (see reconcile)
        ok = t in done
        if ok:
            self.done_cache.add(t)
        return ok

    @staticmethod
    def addr(inst):
        port = ((inst.get("ports") or {}).get("22/tcp") or [{}])[0].get("HostPort")
        return inst.get("public_ipaddr"), port

    def ssh(self, inst, cmd, timeout=40):
        ip, port = self.addr(inst)
        if not ip or not port:
            return None
        try:
            p = subprocess.run(["ssh", "-p", str(port), *SSH_OPTS, f"root@{ip}", cmd],
                               capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return None
        return p.stdout if p.returncode == 0 else None

    def probe(self, inst):
        out = self.ssh(inst, PROBE)
        if out is None:
            return None
        lines = out.splitlines() + ["", "", "", ""]
        return {"status": lines[0], "harness": lines[1] == "HARNESS", "sup": lines[2] == "SUPALIVE",
                "last": lines[3]}

    # ------------------------------------------------------------ actions
    def rent(self, i, busy_machines):
        """Rent the cheapest matching offer on a machine this fleet is not
        already using, so one dead host never takes out two slices."""
        lab = self.label(i)
        try:
            offers = vast("search", "offers", self.cfg["QUERY"], "-o", "dph")
        except Exception as e:
            log(f"{lab}: offer search failed ({e}); will retry")
            return
        cap = float(self.cfg["MAX_DPH"]) if self.cfg["MAX_DPH"] else float("inf")
        offers = [o for o in offers if o.get("machine_id") not in self.blacklist | busy_machines | file_blacklist()
                  and (o.get("dph_total") or 0) <= cap]
        if not offers:
            log(f"{lab}: no offer on an unused machine matches the query right now; will retry")
            return
        o = offers[0]
        busy_machines.add(o.get("machine_id"))
        log(f"{lab}: renting offer {o['id']} ({o.get('num_gpus')}x {o.get('gpu_name')}, "
            f"{o.get('cpu_ram', 0) / 1024:.0f} GB RAM, ${o.get('dph_total', 0):.3f}/h, machine {o.get('machine_id')})")
        if self.dry:
            return
        try:
            r = vast("create", "instance", str(o["id"]), "--image", self.cfg["IMAGE"], "--disk", self.cfg["DISK"],
                     "--ssh", "--direct", "--label", lab, "--onstart-cmd", ONSTART)
            log(f"{lab}: instance {r.get('new_contract')} created")
        except Exception as e:
            log(f"{lab}: create failed ({e}); will retry next round")

    def destroy(self, lab, inst, why, blacklist=False):
        log(f"{lab}: destroying {inst['id']} ({why})")
        if blacklist and inst.get("machine_id"):
            self.blacklist.add(inst["machine_id"])
        if not self.dry:
            vast("destroy", "instance", str(inst["id"]), "-y", raw=False, check=False)
        self.bad_since.pop(lab, None)
        p = self.launches.pop(lab, None)
        if p and p.poll() is None:
            p.kill()

    def replace(self, lab, inst, why):
        n = self.replaced.get(lab, 0) + 1
        self.destroy(lab, inst, why, blacklist=True)
        self.replaced[lab] = n
        if n > int(self.cfg["MAX_REPLACE"]):
            log(f"{lab}: replaced {n - 1} times already; giving up on this slice")
            self.gave_up.add(lab)

    def launch(self, lab, inst, folds):
        p = self.launches.get(lab)
        if p and p.poll() is None:
            return                                  # still waiting for SSH / uploading
        log(f"{lab}: launching on {inst['id']}: {' '.join(folds)}")
        if self.dry:
            return
        env = dict(os.environ, LR=self.cfg["LR"], BATCH=self.cfg["BATCH"], NGPU=self.cfg["NGPU"],
                   PATIENCE=self.cfg["PATIENCE"],
                   UPLOAD_WEIGHTS=self.cfg["UPLOAD_WEIGHTS"], SYNC_EVERY=self.cfg["SYNC_EVERY"])
        LOGDIR.mkdir(parents=True, exist_ok=True)
        out = open(LOGDIR / f"{lab.replace(':', '_')}.launch.log", "a")
        self.launches[lab] = subprocess.Popen(
            ["bash", str(HERE / "vast_launch.sh"), str(inst["id"]), self.cfg["MODEL"], " ".join(folds),
             self.cfg["PREFIX"]], env=env, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    def unhealthy(self, lab, why, limit):
        first = self.bad_since.setdefault(lab, time.time())
        return time.time() - first >= limit, why

    # ------------------------------------------------------------ loop
    @staticmethod
    def host_failed(inst):
        """vast itself says this box will never start: the host stopped it
        (intended status 'stopped' while it never got to running) or reported
        an error such as 'GPU error, unable to start instance'."""
        msg = (inst.get("status_msg") or "").lower()
        never_ran = inst.get("actual_status") != "running"
        return never_ran and (inst.get("intended_status") == "stopped" or "error" in msg)

    def reconcile(self, report_only=False):
        insts = self.instances()
        busy = {b.get("machine_id") for boxes in insts.values() for b in boxes}
        # One box per slice. If there are two, keep the oldest running one (it holds
        # the progress); only when none is running fall back to the newest.
        def keep(bs):
            up = [b for b in bs if b.get("actual_status") == "running"]
            return min(up, key=lambda b: b.get("start_date") or 0) if up else \
                max(bs, key=lambda b: b.get("start_date") or 0)
        newest = {lab: keep(bs) for lab, bs in insts.items()}
        # The slow parts of a round, done in parallel: a DONE check per fold
        # and an SSH probe per running box.
        with ThreadPoolExecutor(max_workers=6) as pool:
            done_map = dict(zip([f for fs in self.slices for f in fs],
                                pool.map(self.is_done, [f for fs in self.slices for f in fs])))
            running = [b for b in newest.values() if b.get("actual_status") == "running"]
            probes = dict(zip([b["id"] for b in running], pool.map(self.probe, running)))
        rows, finished = [], 0
        for i, folds in enumerate(self.slices):
            lab = self.label(i)
            done = [f for f in folds if done_map[f]]
            boxes = insts.get(lab, [])
            inst = newest.get(lab)
            for extra in boxes:
                if inst is not None and extra is not inst and not report_only:
                    self.destroy(lab, extra, "duplicate box for this slice")
            state = inst.get("actual_status") if inst else "-"
            info = ""
            if len(done) == len(folds):
                finished += 1
                info = "all folds DONE"
                if inst and not report_only:
                    self.destroy(lab, inst, "slice finished")
            elif lab in self.gave_up:
                info = "GAVE UP"
            elif inst is None and any(done_map[f] is None for f in folds):
                info = "no box; DONE check failed, not renting this round"
            elif inst is None:
                info = "no box"
                if not report_only:
                    self.rent(i, busy)
            else:
                pr = probes.get(inst["id"]) if state == "running" else None
                if pr:
                    info = f"{pr['status'][:40]} | sup={'up' if pr['sup'] else 'DOWN'} | {pr['last'][:60]}"
                elif self.host_failed(inst):
                    info = f"host failed: {inst.get('status_msg') or 'stopped by host'}"[:80]
                if report_only:
                    pass
                elif self.host_failed(inst):          # no point waiting: it will not start
                    self.replace(lab, inst, info)
                elif state == "running" and pr is not None:
                    self.bad_since.pop(lab, None)
                    if pr["status"].startswith("FATAL"):
                        self.replace(lab, inst, pr["status"])
                    elif not pr["harness"]:
                        self.launch(lab, inst, folds)
                    elif not pr["sup"] and not pr["status"].startswith("ALL_DONE"):
                        log(f"{lab}: supervisor not running on {inst['id']}; restarting it")
                        if not self.dry:
                            self.ssh(inst, ONSTART)
                elif state == "running":           # running but SSH does not answer
                    gone, why = self.unhealthy(lab, "SSH unreachable", int(self.cfg["GRACE"]))
                    info = why
                    if gone:
                        self.replace(lab, inst, why)
                elif state in ("loading", "created", None):
                    gone, why = self.unhealthy(lab, f"stuck {state}", int(self.cfg["LOAD_TIMEOUT"]))
                    if gone:
                        self.replace(lab, inst, why)
                else:                              # exited, offline, stopped, unknown
                    gone, why = self.unhealthy(lab, f"host reports {state}", int(self.cfg["GRACE"]))
                    if gone:
                        self.replace(lab, inst, why)
            rows.append((lab, inst["id"] if inst else "-", state, f"{len(done)}/{len(folds)}", info, folds))
        return rows, finished

    def print_rows(self, rows):
        for lab, iid, st, d, info, folds in rows:
            print(f"  {lab:<12} {str(iid):<10} {str(st):<9} done {d:<5} {info}")
            print(f"  {'':<12} folds: {' '.join(folds)}")

    def run(self):
        log(f"fleet {self.runset}: {len(self.slices)} boxes, {sum(map(len, self.slices))} folds, "
            f"model {self.cfg['MODEL']} -> {self.cfg['PREFIX']}{' (dry run)' if self.dry else ''}")
        while True:
            try:
                rows, finished = self.reconcile()
            except Exception as e:                  # vast API hiccup: try again next round
                log(f"reconcile failed: {type(e).__name__}: {e}")
                time.sleep(60)
                continue
            self.print_rows(rows)
            if finished + len(self.gave_up) >= len(self.slices):
                log(f"fleet {self.runset}: {finished} slices finished, {len(self.gave_up)} given up")
                return 0 if not self.gave_up else 1
            if self.dry:
                return 0
            time.sleep(int(self.cfg["POLL"]) + __import__("random").uniform(0, 30))   # jitter: fleets poll out of step


def run_many(fleets):
    """Several specs in one process, so they share one vast listing per round."""
    for f in fleets:
        log(f"fleet {f.runset}: {len(f.slices)} boxes, {sum(map(len, f.slices))} folds, "
            f"model {f.cfg['MODEL']} -> {f.cfg['PREFIX']}{' (dry run)' if f.dry else ''}")
    active = list(fleets)
    while active:
        for f in list(active):
            try:
                rows, finished = f.reconcile()
            except Exception as e:                  # vast API hiccup: next round
                log(f"{f.runset}: reconcile failed: {type(e).__name__}: {e}")
                continue
            f.print_rows(rows)
            if finished + len(f.gave_up) >= len(f.slices):
                log(f"fleet {f.runset}: {finished} slices finished, {len(f.gave_up)} given up")
                active.remove(f)
        if not active or any(f.dry for f in fleets):
            return 0
        time.sleep(max(int(f.cfg["POLL"]) for f in active) + __import__("random").uniform(0, 30))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["status", "run", "down"])
    ap.add_argument("specs", nargs="+", help="one or more spec files; run shares one vast listing per round")
    ap.add_argument("--dry-run", action="store_true", help="show what run would do, change nothing")
    a = ap.parse_args()
    load_env()
    fleets = [Fleet(s, a.dry_run) for s in a.specs]
    if a.cmd == "status":
        for f in fleets:
            rows, finished = f.reconcile(report_only=True)
            f.print_rows(rows)
            print(f"{f.runset}: {finished}/{len(f.slices)} slices finished")
        return 0
    if a.cmd == "down":
        for f in fleets:
            for lab, boxes in sorted(f.instances().items()):
                for b in boxes:
                    f.destroy(lab, b, "fleet down")
        return 0
    return run_many(fleets) if len(fleets) > 1 else fleets[0].run()


if __name__ == "__main__":
    sys.exit(main())
