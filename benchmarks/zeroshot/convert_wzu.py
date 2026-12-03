"""Convert Wenzhou Randomized Battery Data (WZU) into BatteryLife's cleaned-data format.

Two outputs per cell, both as BatteryML-style pickles named WZU_<cap>mAh_<id>.pkl:

  early/WZU/  cycles that have released voltage/current curves (the first spreadsheet of each cell,
              typically cycles 1-34; the last, cut-off cycle is dropped). Used by the data loader as
              model input, so only input lengths with real curves are evaluated.
  full/WZU/   every cycle of the cell's life, carrying only that cycle's discharge capacity (from the
              author's processed series, Detail_Final.mat, mA*s -> Ah). Fed to BatteryMFormer's own
              generate_soh.py + preprocess.py to produce the SOH target trajectory.

Charge/discharge capacity curves within a cycle are obtained by integrating current over time, so
they are cumulative across the CC and CV steps. Nothing about the experiment is inferred beyond what
the files contain. WZU is CC BY-ND 4.0: the converted files must not be shared.

usage: python convert_wzu.py WZU_ROOT OUT_DIR [--workers N] [--limit K]
"""
import argparse
import glob
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import scipy.io as sio

PROC = "Processed_Data (by Dr Dongzhen Lyu)"


def cell_dirs(root):
    out = []
    for cap in ("1000mAh", "800mAh"):
        for d in sorted(glob.glob(os.path.join(root, PROC, "1_Early_Current_Voltage_data", f"Data_Original_{cap}", "Dongzhen_Lyu_*"))):
            cid = os.path.basename(d).split("_")[-1]
            fin = glob.glob(os.path.join(root, PROC, "2_Processed_data", f"Data_{cap}_Copy", f"Dongzhen_Lyu_{cid}", "*Detail_Final.mat"))
            xl = glob.glob(os.path.join(d, "*_Detail.xlsx"))
            if fin and xl:
                out.append((cap, cid, xl[0], fin[0]))
    return out


def meta(name, nominal):
    return {"cell_id": name[:-4], "nominal_capacity_in_Ah": nominal, "SOC_interval": [0.0, 1.0],
            "form_factor": None, "anode_material": None, "cathode_material": None,
            "max_voltage_limit_in_V": 4.2, "min_voltage_limit_in_V": 2.7}


def early_cycles(xlsx):
    df = pd.read_excel(xlsx)
    # two header layouts exist: Cycle_Number/Absolute_Time and Cycle/Absolute_Time_(h:min:s.ms)
    ren = {}
    for c in df.columns:
        s = str(c)
        if s in ("Cycle", "Cycle_Number"):
            ren[c] = "Cycle_Number"
        elif s.startswith("Absolute_Time"):
            ren[c] = "Absolute_Time"
        elif s.startswith("Current_(mA)"):
            ren[c] = "Current_(mA)"
        elif s.startswith("Voltage_(V)"):
            ren[c] = "Voltage_(V)"
    df = df.rename(columns=ren)
    missing = {"Cycle_Number", "Absolute_Time", "Current_(mA)", "Voltage_(V)"} - set(df.columns)
    if missing:
        raise KeyError(f"columns not found: {sorted(missing)} in {list(df.columns)}")
    if {"Steps", "State"} <= set(df.columns):
        # The Cycle column is not a reliable cycle index in these files (constant, or a coarse counter).
        # The author's processed series has one entry per CC-discharge step, so a cycle here ends at each
        # run of consecutive CC-discharge steps.
        dis = df["State"].astype(str).str.startswith("Constant_Current_Discharg")
        # back-to-back CC-discharge steps (multi-rate discharge) are one entry in the processed series
        ends = (dis & ~dis.shift(-1, fill_value=False)).astype(int)
        df["Cycle_Number"] = ends.shift(1, fill_value=0).cumsum() + 1   # trailing partial cycle has no discharge -> dropped
    t = pd.to_datetime(df["Absolute_Time"])
    df["t"] = (t - t.iloc[0]).dt.total_seconds()
    cycles = []
    for cyc, g in df.groupby("Cycle_Number", sort=True):
        I = g["Current_(mA)"].to_numpy(float) / 1000.0
        if not (I < -0.01).any():
            continue                                   # no discharge: the cut-off trailing part
        tt = g["t"].to_numpy(float)
        dt = np.diff(tt, prepend=tt[0])
        qc = np.cumsum(np.where(I > 0, I, 0.0) * dt) / 3600.0
        qd = np.cumsum(np.where(I < 0, -I, 0.0) * dt) / 3600.0
        cycles.append({"cycle_number": int(cyc), "time_in_s": tt.tolist(),
                       "voltage_in_V": g["Voltage_(V)"].to_numpy(float).tolist(),
                       "current_in_A": I.tolist(), "charge_capacity_in_Ah": qc.tolist(),
                       "discharge_capacity_in_Ah": qd.tolist(), "temperature_in_C": [np.nan] * len(tt)})
    # keep the leading run of complete, consecutive cycles
    keep = []
    for c in cycles:
        if keep and c["cycle_number"] != keep[-1]["cycle_number"] + 1:
            break
        keep.append(c)
    return keep


def full_cycles(mat):
    m = sio.loadmat(mat)
    qd = np.abs(np.ravel(m["Discharge_capacity"]).astype(float)) / 3.6e6          # mA*s -> Ah
    ts = np.ravel(m["Discharge_datetime_start"]).astype(float)
    ts = ts - ts[0]
    return [{"cycle_number": i + 1, "time_in_s": [ts[i], ts[i] + 1.0], "voltage_in_V": [0.0, 0.0],
             "current_in_A": [0.0, 0.0], "charge_capacity_in_Ah": [0.0, 0.0],
             "discharge_capacity_in_Ah": [0.0, q], "temperature_in_C": [np.nan, np.nan]}
            for i, q in enumerate(qd)]


def convert(args):
    cap, cid, xlsx, mat, out = args
    name = f"WZU_{cap}_{cid}.pkl"
    nominal = 1.0 if cap == "1000mAh" else 0.8
    try:
        e, f = early_cycles(xlsx), full_cycles(mat)
        for sub, cyc in (("early", e), ("full", f)):
            d = os.path.join(out, sub, "WZU")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, name), "wb") as fh:
                pickle.dump({**meta(name, nominal), "cycle_data": cyc}, fh)
        qd_check = max(e[0]["discharge_capacity_in_Ah"]) if e else float("nan")
        return name, len(e), len(f), qd_check, f[0]["discharge_capacity_in_Ah"][1] if f else float("nan"), None
    except Exception as ex:                             # report, never silently drop
        return name, 0, 0, float("nan"), float("nan"), repr(ex)[:200]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cells = cell_dirs(a.root)
    if a.limit:
        cells = cells[:a.limit]
    print(f"{len(cells)} cells found", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(convert, [(*c, a.out) for c in cells]):
            rows.append(r)
            print(f"{r[0]}: early cycles {r[1]}, full cycles {r[2]}, cycle-1 Qd early {r[3]:.4f} / processed {r[4]:.4f}"
                  + (f"  ERROR {r[5]}" if r[5] else ""), flush=True)
    pd.DataFrame(rows, columns=["cell", "early_cycles", "full_cycles", "qd1_early", "qd1_processed", "error"]).to_csv(
        os.path.join(a.out, "conversion_report.csv"), index=False)
