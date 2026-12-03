"""Convert the commercial 18650 Na-ion ageing data of Klick et al. (Batteries & Supercaps 2025,
doi:10.1002/batt.202400546) into BatteryLife's cleaned-data format.

Raw layout: <condition>/Cycling_Periods/<cell>_CYC_..._<testID>.ird (CSV after an 11-line header:
Time, Voltage, Current, Ah_counter, Temperature, StepID), check-ups in <condition>/CU_at_25degC/
(skipped), some rate-test conditions keep their files directly in <condition>/. Calendar ageing
(SOC100_*) and half cells are not cycled and are skipped. Condition names: DOD<d>_<c>C<d>C_<temp>.

Per cell, the cycling files are concatenated in test-ID order. A cycle ends with a run of discharge
rows; only cycles whose discharge runs at the condition's discharge rate (>= 80% of it) and whose
charge throughput exceeds half the nominal DoD capacity are kept, which drops the C/20, 0.5C and pulse
reference cycles inside some cycling files. A file that ends during a discharge (test stopped) leaves
a truncated last cycle, which is dropped; so is a DoD-100 cycle whose discharge stops more than 20 mV
above the 1.5 V cut-off (interrupted test). DoD-80/20 discharges end on charge, so only the first rule
applies to them. Capacity within a cycle is integrated from current.

Two outputs per cell, both named NAK_<cell>.pkl:
  early/NAK/  the first --early cycles with full curves (model input)
  full/NAK/   every kept cycle, discharge capacity only (for BatteryMFormer's generate_soh.py)
plus conversion_report.csv. Nominal capacity 1.2 Ah (dataset README); SOC_interval [0, DoD].

usage: python convert_naion_klick.py RAW_ROOT OUT_DIR [--early 100] [--workers N] [--limit K]
"""
import argparse, glob, os, pickle, re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

NOMINAL = 1.2
VMIN = 1.5                                              # lower voltage limit (README)
COND = re.compile(r"^DOD(\d+)_([\d.]+)C([\d.]+)C_(.+)$")


def cells(root):
    out = {}
    for cdir in sorted(glob.glob(os.path.join(root, "DOD*"))):
        m = COND.match(os.path.basename(cdir))
        if not m:
            continue
        dod, cch, cdis, temp = int(m[1]) / 100, float(m[2]), float(m[3]), m[4]
        files = glob.glob(os.path.join(cdir, "Cycling_Periods", "*.ird")) or glob.glob(os.path.join(cdir, "*.ird"))
        for f in files:
            b = os.path.basename(f)
            if os.path.getsize(f) < 2000:
                continue                                # header-only file
            # (cycling files at -10/50 degC are named *_CU_at-10degC_*; the 25 degC check-ups live in
            #  CU_at_25degC/ and are never read)
            cid = b[:-4].split("_")[0]
            tid = re.search(r"_(\d+)\.ird$", f)
            out.setdefault((os.path.basename(cdir), cid), {"dod": dod, "cch": cch, "cdis": cdis, "temp": temp, "files": []})
            out[(os.path.basename(cdir), cid)]["files"].append((int(tid[1]) if tid else 0, f))
    return out


def read_ird(f):
    """Two variants: header of variable length ending at the line after '###'; Time either a timedelta
    string or hours (rate-test files, Latin-1 encoded, Temperature sometimes absent)."""
    with open(f, "rb") as fh:
        for n, line in enumerate(fh):
            if line.strip() == b"###":
                break
    df = pd.read_csv(f, skiprows=n + 1, encoding="latin-1")
    if df["Time"].dtype == object:
        df["t"] = pd.to_timedelta(df["Time"]).dt.total_seconds()
    else:
        df["t"] = df["Time"].astype(float) * 3600.0
    if "Temperature" not in df:
        df["Temperature"] = np.nan
    return df


def file_cycles(df, info, keep_curves):
    I = df["Current"].to_numpy(float)
    t = df["t"].to_numpy(float)
    V = df["Voltage"].to_numpy(float)
    dt = np.diff(t, prepend=t[0])
    dis = I < -0.01
    ends = dis & ~np.r_[dis[1:], False]
    cyc = np.r_[0, np.cumsum(ends)[:-1]]
    rate = info["cdis"] * NOMINAL
    thr = 0.5 * info["dod"] * NOMINAL
    out = []
    bounds = np.r_[0, np.flatnonzero(np.diff(cyc)) + 1, len(cyc)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        sl = np.arange(a, b)
        i, d = I[sl], dis[sl]
        if not d.any():
            continue                                    # trailing part without discharge
        if b == len(cyc) and dis[-1]:
            continue                                    # file ends mid-discharge: truncated cycle
        if info["dod"] >= 1 and V[sl][d][-1] > VMIN + 0.02:
            continue                                    # full-depth discharge stopped before cut-off

        qd = np.cumsum(np.where(i < 0, -i, 0.0) * dt[sl]) / 3600.0
        qc = np.cumsum(np.where(i > 0, i, 0.0) * dt[sl]) / 3600.0
        if qd[-1] < thr or np.median(-i[d]) < 0.8 * rate:
            continue                                    # reference / pulse / partial cycle
        c = {"discharge_capacity_in_Ah": qd.tolist() if keep_curves else [0.0, float(qd[-1])]}
        if keep_curves:
            tt = t[sl] - t[sl][0]
            c.update(time_in_s=tt.tolist(), voltage_in_V=df["Voltage"].to_numpy(float)[sl].tolist(),
                     current_in_A=i.tolist(), charge_capacity_in_Ah=qc.tolist(),
                     temperature_in_C=df["Temperature"].to_numpy(float)[sl].tolist())
        else:
            c.update(time_in_s=[float(t[sl][0]), float(t[sl][-1])], voltage_in_V=[0.0, 0.0], current_in_A=[0.0, 0.0],
                     charge_capacity_in_Ah=[0.0, float(qc[-1])], temperature_in_C=[np.nan, np.nan])
        out.append(c)
    return out


def convert(args):
    (cond, cid), info, out, n_early = args
    name = f"NAK_{cid}.pkl"
    try:
        full, early = [], []
        for _, f in sorted(info["files"]):
            need = len(early) < n_early
            cs = file_cycles(read_ird(f), info, keep_curves=need)
            for c in cs:
                if len(early) < n_early and "voltage_in_V" in c and len(c["voltage_in_V"]) > 2:
                    early.append(c)
                full.append({**c, "discharge_capacity_in_Ah": [0.0, c["discharge_capacity_in_Ah"][-1]],
                             "charge_capacity_in_Ah": [0.0, c["charge_capacity_in_Ah"][-1]],
                             "time_in_s": [c["time_in_s"][0], c["time_in_s"][-1]],
                             "voltage_in_V": [0.0, 0.0], "current_in_A": [0.0, 0.0],
                             "temperature_in_C": [np.nan, np.nan]})
        for i, c in enumerate(early):
            c["cycle_number"] = i + 1
        for i, c in enumerate(full):
            c["cycle_number"] = i + 1
        meta = {"cell_id": name[:-4], "condition": cond, "nominal_capacity_in_Ah": NOMINAL,
                "SOC_interval": [0.0, info["dod"]], "form_factor": "cylindrical_18650",
                "anode_material": None, "cathode_material": None,
                "max_voltage_limit_in_V": 3.8, "min_voltage_limit_in_V": 1.5}
        for sub, cyc in (("early", early), ("full", full)):
            d = os.path.join(out, sub, "NAK")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, name), "wb") as fh:
                pickle.dump({**meta, "cycle_data": cyc}, fh)
        q = [c["discharge_capacity_in_Ah"][-1] for c in full]
        return name, cond, len(info["files"]), len(early), len(full), (q[0] if q else np.nan), (min(q) if q else np.nan), (q[-1] if q else np.nan), None
    except Exception as ex:
        return name, cond, len(info["files"]), 0, 0, np.nan, np.nan, np.nan, repr(ex)[:200]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("--early", type=int, default=100)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conditions", nargs="*", default=None)
    a = ap.parse_args()
    cs = cells(a.root)
    keys = [k for k in sorted(cs) if not a.conditions or k[0] in a.conditions]
    if a.limit:
        keys = keys[:a.limit]
    print(f"{len(keys)} cells found", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(convert, [(k, cs[k], a.out, a.early) for k in keys]):
            rows.append(r)
            print(f"{r[0]} [{r[1]}]: files {r[2]}, early {r[3]}, full {r[4]}, Qd first {r[5]:.4f} min {r[6]:.4f} last {r[7]:.4f}"
                  + (f"  ERROR {r[8]}" if r[8] else ""), flush=True)
    pd.DataFrame(rows, columns=["cell", "condition", "files", "early_cycles", "full_cycles", "qd_first", "qd_min", "qd_last", "error"]
                 ).to_csv(os.path.join(a.out, "conversion_report.csv"), index=False)
