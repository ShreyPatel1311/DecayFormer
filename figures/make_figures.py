"""Figures of the paper that examine the master curve head: the lifetime correction (A1) and the
measured trajectories against the predicted master curve (A3).

    python figures/make_figures.py --raw <folder written by extract_on_box.py> --out <folder>
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
DOM = ["Li_ion", "ZN-coin", "NA-ion", "CALB"]
LAB = {"Li_ion": "Li-ion", "ZN-coin": "Zn-ion", "NA-ion": "Na-ion", "CALB": "CALB"}
COL = {"Li_ion": "#2a78d6", "ZN-coin": "#eb6834", "NA-ion": "#1baf7a", "CALB": "#eda100"}
MRK = {"Li_ion": "o", "ZN-coin": "s", "NA-ion": "^", "CALB": "D"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "lines.linewidth": 2.0, "legend.frameon": False,
})


def spear(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return None
    r = stats.spearmanr(a[ok], b[ok])
    return dict(rho=float(r.statistic), p=float(r.pvalue), n=int(ok.sum()))


def msd(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, n=len(v)) if v else None
PDF_FOR = ("A1_", "A3_")      # figures that go in the manuscript also get a vector PDF


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=170, bbox_inches="tight")
    if name.startswith(PDF_FOR):
        # TrueType fonts embedded (fonttype 42), as journals ask for editable text
        with plt.rc_context({"pdf.fonttype": 42}):
            fig.savefig(FIG / name.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)


def legend_domains(ax, doms, **kw):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL[d], marker=MRK[d], ls="", ms=7, label=LAB[d]) for d in doms]
    ax.legend(handles=h, **kw)


def load(raw):
    folds = []
    for js in sorted(Path(raw).glob("*.json")):
        if js.name.endswith(".ko_layers.json"):
            continue
        meta = json.load(open(js))
        z = np.load(js.with_suffix(".npz"))
        f = {k: z[k] for k in z.files}
        f.update(meta=meta, dom=meta["dataset"], tag=meta["tag"])
        for k in ("x", "cell_w", "cell_a", "cell_dt", "cell_o", "cell_qin", "cell_shape", "per_shape", "traj_true"):
            f[k] = f[k].astype(np.float32)
        f["n"] = f["mask"].sum(1).astype(int)
        kl = js.with_name(js.stem + ".ko_layers.json")
        f["ko_layers"] = json.load(open(kl))["variants"] if kl.exists() else None
        folds.append(f)
    return folds


def by_dom(folds):
    d = defaultdict(list)
    for f in folds:
        d[f["dom"]].append(f)
    return {k: d[k] for k in DOM if k in d}


def render_np(shape, life, level, t):
    """TrajForecaster's rendering: level * s(clamp(t/l, 0, 1)), linear between knots."""
    K = len(shape)
    pos = np.clip(t / life, 0.0, 1.0) * (K - 1)
    return level * np.interp(pos, np.arange(K), shape)


def censored(f, c):
    """Data end before end of life: normalised SOH still clearly above 0 at the last cycle."""
    e = int(f["eol_true"][c])
    return e < 2 or float(f["traj_true"][c, e - 1]) > 0.05


def implied_eol(shape, life, level):
    """Cycle where the predicted curve reaches end of life (normalised 0); NaN if never."""
    v = level * shape
    i = np.nonzero(v <= 0)[0]
    if not len(i):
        return np.nan
    k = i[0]
    frac = 0.0 if k == 0 else (v[k - 1]) / (v[k - 1] - v[k])
    return life * ((k - 1 + frac) / (len(shape) - 1) if k else 0.0)


class Pool:
    def __init__(self, eol):
        self.eol, self.s, self.n = eol, 0.0, 0

    def add(self, pred, target):
        pr, tr = pred * (1 - self.eol) + self.eol, target * (1 - self.eol) + self.eol
        ok = tr > 0.01
        self.s += float(np.abs((tr[ok] - pr[ok]) / tr[ok]).sum()); self.n += int(ok.sum())

    def v(self):
        return 100 * self.s / max(self.n, 1)
LGRID = np.geomspace(10, 1e5, 241)


def a1_oracle(D, R):
    """Split each fold's error into lifetime and shape parts without assuming l is the EOL.
    On prefixes 10, 20, ..., 100 of every test cell:
      model        the model's own forecast (checked against the full-test MAPE)
      best l       same shape and level, l chosen per sample to minimise its error:
                   what is left is the error of the shape (and start level)
    and, for cells whose data reach end of life, the model's implied EOL (where its
    curve crosses the threshold) against the true EOL."""
    out, sc = {}, defaultdict(list)
    for d, fs in D.items():
        per = []
        for f in fs:
            eol_thr = f["meta"]["eol_threshold"]
            full_pool, pm, pb = Pool(eol_thr), Pool(eol_thr), Pool(eol_thr)
            for i in range(len(f["per_cell"])):
                c, u, e = int(f["per_cell"][i]), int(f["per_usable"][i]), int(f["per_eol"][i])
                if e <= u:
                    continue
                t = np.arange(u, e, dtype=float); y = f["traj_true"][c, u:e]
                pred = render_np(f["per_shape"][i], f["per_life"][i], f["per_level"][i], t)
                full_pool.add(pred, y)
                if u % 10:
                    continue
                pm.add(pred, y)
                tr = y * (1 - eol_thr) + eol_thr; ok = tr > 0.01
                errs = [np.abs((tr[ok] - (render_np(f["per_shape"][i], L, f["per_level"][i], t) * (1 - eol_thr) + eol_thr)[ok]) / tr[ok]).sum()
                        for L in LGRID]
                pb.add(render_np(f["per_shape"][i], LGRID[int(np.argmin(errs))], f["per_level"][i], t), y)
            ie, te, ncens = [], [], 0
            for c in range(len(f["eol_true"])):
                if censored(f, c):
                    ncens += 1; continue
                v = implied_eol(f["cell_shape"][c], f["cell_life"][c], f["cell_level"][c])
                ie.append(v); te.append(float(f["eol_true"][c]))
                sc[d].append((float(f["eol_true"][c]), v))
            ie, te = np.array(ie), np.array(te)
            reach = np.isfinite(ie)
            per.append(dict(tag=f["tag"], mape_reported=f["meta"]["mape"]["model"], mape_recomputed=full_pool.v(),
                            mape_subset=pm.v(), mape_best_lifetime=pb.v(),
                            lifetime_share=1 - pb.v() / pm.v() if pm.v() > 0 else None,
                            n_cells=len(f["eol_true"]), n_censored=ncens,
                            share_curve_reaches_eol=float(reach.mean()) if len(ie) else None,
                            median_abs_log_implied_over_true=float(np.median(np.abs(np.log(ie[reach] / te[reach])))) if reach.any() else None,
                            median_implied_over_true=float(np.median(ie[reach] / te[reach])) if reach.any() else None,
                            median_l_over_true=float(np.median(f["cell_life"] / np.maximum(f["eol_true"], 1)))))
        pts = np.array(sc[d]) if sc[d] else np.zeros((0, 2))
        ok = np.isfinite(pts[:, 1]) if len(pts) else np.array([], bool)
        out[d] = dict(folds=per, model=msd([p["mape_subset"] for p in per]), best_lifetime=msd([p["mape_best_lifetime"] for p in per]),
                      lifetime_share=msd([p["lifetime_share"] for p in per]),
                      recompute_vs_reported_max_abs=float(max(abs(p["mape_recomputed"] - p["mape_reported"]) for p in per)),
                      implied_vs_true_eol=spear(np.log(pts[ok, 0]), np.log(pts[ok, 1])) if ok.sum() >= 4 else None,
                      share_curve_reaches_eol=float(ok.mean()) if len(ok) else None,
                      median_abs_log_implied_over_true=float(np.median(np.abs(np.log(pts[ok, 1] / pts[ok, 0])))) if ok.any() else None,
                      n_uncensored_cells=int(len(pts)))
    R["A1_oracle"] = out

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axs[0]; w = 0.36
    for i, d in enumerate(D):
        for j, (k, a) in enumerate((("model", 1.0), ("best_lifetime", 0.4))):
            v = out[d][k]
            ax.bar(i + (j - 0.5) * w, v["mean"], w - 0.04, color=COL[d], alpha=a, edgecolor=COL[d], linewidth=1)
            ax.errorbar(i + (j - 0.5) * w, v["mean"], yerr=v["std"], color=INK2, lw=1, capsize=2)
        ax.text(i, out[d]["model"]["mean"] + out[d]["model"]["std"] + 0.15, f"{100 * out[d]['lifetime_share']['mean']:.0f}%\nfrom $\\ell$",
                ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(D)), [LAB[d] for d in D]); ax.set_ylabel("test MAPE (%)")
    ax.set_ylim(0, 1.3 * max(out[d]["model"]["mean"] + out[d]["model"]["std"] for d in D))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=INK2, alpha=1, label="model"), Patch(facecolor=INK2, alpha=0.4, label="best lifetime $\\ell$ (shape error only)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=7.5)
    ax.set_title("A1  How much of the error the lifetime scalar causes", loc="left")
    ax = axs[1]
    for d in D:
        p = np.array(sc[d]) if sc[d] else np.zeros((0, 2)); ok = np.isfinite(p[:, 1]) if len(p) else []
        if len(p):
            ax.scatter(p[ok, 0], p[ok, 1], s=24, color=COL[d], marker=MRK[d], alpha=0.75, edgecolors=SURF, linewidths=0.6)
    lim = [30, 6000]; ax.plot(lim, lim, color=INK2, lw=1, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("true end of life (cycle)"); ax.set_ylabel("implied end of life (cycle)")
    ax.set_title("Where the forecast crosses EOL vs where the cell did", loc="left")
    legend_domains(ax, D, loc="upper left", fontsize=8)
    save(fig, "A1_oracle_decomposition.png")


def knee(s):
    """Point of largest departure from the chord; type from its sign."""
    u = np.linspace(0, 1, len(s))
    dev = s - (s[0] + (s[-1] - s[0]) * u)
    i = int(np.argmax(np.abs(dev)))
    return float(u[i]), ("accelerating" if dev[i] > 0 else "decelerating")
UG = np.linspace(0, 1, 101)


def measured_on(f, c, scale):
    """Measured remaining-health fraction y(t)/level on the axis u = t/scale (NaN past the data)."""
    e = int(f["eol_true"][c]); y = f["traj_true"][c, :e]
    lvl = max(float(np.mean(f["soh"][c, :max(1, min(5, f["n"][c]))])), 0.05)
    t = UG * scale
    v = np.interp(t, np.arange(e), y) / lvl
    v[t > e - 1] = np.nan
    return v


def a3_master(D, R):
    """Time-lifetime superposition test. If l is a true shift factor, the measured
    trajectories rescaled by the model's own l should collapse onto one curve, and
    that curve should be the learned s(u)."""
    out, allS, alldom = {}, [], []
    fig, axs = plt.subplots(1, len(D), figsize=(3.2 * len(D), 3.3), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, (d, fs) in zip(axs, D.items()):
        P, ML, ME, kp, kt = [], [], [], [], []
        for f in fs:
            K = f["cell_shape"].shape[1]
            for c in range(len(f["eol_true"])):
                s = np.interp(UG * (K - 1), np.arange(K), f["cell_shape"][c])
                P.append(s); ML.append(measured_on(f, c, float(f["cell_life"][c])))
                if not censored(f, c):
                    ME.append(measured_on(f, c, float(f["eol_true"][c]) - 1))
                    kp.append(f["cell_life"][c] * knee(f["cell_shape"][c])[0])
                    yt = measured_on(f, c, float(f["eol_true"][c]) - 1)
                    kt.append((f["eol_true"][c] - 1) * knee(yt)[0])
        P, ML = np.array(P), np.array(ML); ME = np.array(ME) if ME else np.zeros((0, len(UG)))
        disp = lambda M: float(np.nanmean(np.nanstd(M[:, (np.isfinite(M).sum(0) >= 3)], 0))) if len(M) and (np.isfinite(M).sum(0) >= 3).any() else None
        resid = np.where(np.isfinite(ML).mean(0) >= 0.5, ML - P, np.nan)
        out[d] = dict(n_cells=len(P),
                      collapse_spread_on_model_l=disp(ML), collapse_spread_on_true_eol=disp(ME),
                      rmse_measured_on_l_vs_learned_s=float(np.sqrt(np.nanmean(resid ** 2))),
                      share_observed_range_u=float(np.nanmean(np.isfinite(ML))),
                      knee_cycle_rank_corr=spear(kp, kt) if len(kp) >= 4 else None,
                      knee_cycle_median_abs_log_ratio=float(np.median(np.abs(np.log(np.array(kp) / np.maximum(np.array(kt), 1))))) if kp else None,
                      share_accelerating_learned=float(np.mean([knee(p)[1] == "accelerating" for p in P])))
        med = np.nanmedian(ML, 0); lo, hi = np.nanpercentile(ML, 25, 0), np.nanpercentile(ML, 75, 0)
        ax.plot(UG, np.nanmedian(P, 0), color=COL[d], label="learned s(u)")
        ax.fill_between(UG, np.nanpercentile(P, 25, 0), np.nanpercentile(P, 75, 0), color=COL[d], alpha=0.15, lw=0)
        # past the point where half the cells have reached end of life, the measured
        # median is carried only by the slower cells: draw it dotted there.
        cov = np.isfinite(ML).mean(0); okc = cov >= 0.5
        ax.plot(UG[okc], med[okc], color=INK2, ls="--", lw=1.6, label="measured, time ÷ model $\\ell$")
        ax.plot(UG[~okc], med[~okc], color=INK2, ls=":", lw=1.2, label="measured, <50% of cells left")
        ax.fill_between(UG[okc], lo[okc], hi[okc], color=INK2, alpha=0.08, lw=0)
        out[d]["u_where_half_cells_reach_eol"] = float(UG[okc][-1]) if okc.any() else None
        ax.set_title(f"{LAB[d]}  (n={len(P)} cells)"); ax.set_xlabel("u = t / $\\ell$")
        allS += list(P); alldom += [d] * len(P)
    axs[0].set_ylabel("remaining health fraction"); axs[0].legend(loc="lower left", fontsize=7.5)
    fig.suptitle("A3  Measured trajectories rescaled by the model's own lifetime scalar, against the learned master curve (median, IQR)", x=0.01, ha="left", fontsize=10)
    save(fig, "A3_master_curves.png")

    S = np.array(allS); mu = S.mean(0); _, sv, Vt = np.linalg.svd(S - mu, full_matrices=False)
    ev = sv ** 2 / np.sum(sv ** 2); scr = (S - mu) @ Vt[:3].T
    kpos = np.array([knee(s)[0] for s in S]); early = 1 - S[:, 10]; endv = S[:, -1]
    out["pca"] = dict(explained=ev[:5].tolist(),
                      pc1=dict(vs_knee=spear(scr[:, 0], kpos), vs_early_drop=spear(scr[:, 0], early), vs_end_level=spear(scr[:, 0], endv)),
                      pc2=dict(vs_knee=spear(scr[:, 1], kpos), vs_early_drop=spear(scr[:, 1], early), vs_end_level=spear(scr[:, 1], endv)),
                      end_level_median_by_domain={LAB[d]: float(np.median(endv[np.array(alldom) == d])) for d in D})
    R["A3_master_curve"] = out
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, c in zip(range(3), ["#2a78d6", "#eb6834", "#6250d6"]):
        axs[0].plot(UG, Vt[k], color=c, label=f"PC{k + 1}  ({100 * ev[k]:.1f}% var)")
    axs[0].axhline(0, color=INK2, lw=0.8); axs[0].set_xlabel("u = t / $\\ell$"); axs[0].set_ylabel("loading")
    axs[0].set_title("A3  Principal modes of the learned master curves", loc="left"); axs[0].legend(fontsize=8)
    for d in D:
        m = np.array(alldom) == d
        axs[1].scatter(scr[m, 0], scr[m, 1], s=18, color=COL[d], marker=MRK[d], alpha=0.75, edgecolors=SURF, linewidths=0.5)
    axs[1].set_xlabel("PC1 score"); axs[1].set_ylabel("PC2 score"); axs[1].set_title("Cells in shape space", loc="left")
    legend_domains(axs[1], D, fontsize=8, loc="best")
    save(fig, "A3_master_curve_pca.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default=str(HERE))
    a = ap.parse_args()
    global FIG
    FIG = Path(a.out)
    FIG.mkdir(parents=True, exist_ok=True)
    D, R = by_dom(load(a.raw)), {}
    a1_oracle(D, R)
    a3_master(D, R)
    json.dump(R, open(FIG / "figure_numbers.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
