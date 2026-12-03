"""Paper tables from per-run results. Used by make_tables.py and the notebooks."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
DOMAINS = {"Li_ion": "Li-ion", "CALB": "CALB", "NA-ion": "Na-ion", "ZN-coin": "Zn-ion"}
MODELS = ["BatteryMFormer", "IC2ML", "CPMLP", "DecayFormer"]
VARIANTS = {"DecayFormer": ("single_run", "DecayFormer"),
            "w/o side inputs": ("single_run", "DecayFormer_no_side_inputs"),
            "w/ LLM embedding": ("single_run", "DecayFormer_llm_embedding"),
            "w/o master curve head": ("head_ablation", "DecayFormer_free_head")}

# Values as printed in the paper, so that a rebuilt table can be checked against it.
PAPER = {
    "table1": {"BatteryMFormer": ["2.313 ± 0.131", "2.869 ± 2.029", "1.181 ± 0.526", "5.900 ± 1.392"],
               "IC2ML": ["2.634 ± 0.251", "2.336 ± 1.303", "1.931 ± 0.788", "7.038 ± 1.170"],
               "CPMLP": ["2.564 ± 0.106", "3.362 ± 1.789", "1.393 ± 0.483", "7.395 ± 1.336"],
               "DecayFormer": ["2.282 ± 0.107", "3.005 ± 2.006", "0.980 ± 0.331", "7.030 ± 0.252"]},
    "table1_single_run": {"BatteryMFormer": ["2.421 ± 0.160", "2.809 ± 2.052", "1.099 ± 0.402", "5.907 ± 1.348"],
                          "IC2ML": ["2.692 ± 0.265", "2.361 ± 1.297", "1.944 ± 0.789", "6.172 ± 0.615"],
                          "CPMLP": ["2.565 ± 0.090", "3.434 ± 1.906", "1.366 ± 0.479", "7.526 ± 1.549"],
                          "DecayFormer": ["2.252 ± 0.111", "2.763 ± 2.095", "0.950 ± 0.303", "7.185 ± 0.385"]},
    "table2": {"Li-ion": ["2.252 ± 0.111", "2.395 ± 0.166", "2.358 ± 0.137", "2.769 ± 0.277"],
               "CALB": ["2.763 ± 2.095", "2.687 ± 2.134", "2.408 ± 2.017", "not run"],
               "Na-ion": ["0.950 ± 0.303", "0.947 ± 0.447", "1.040 ± 0.377", "1.421 ± 0.636"],
               "Zn-ion": ["7.185 ± 0.385", "7.182 ± 0.739", "7.409 ± 0.533", "6.879 ± 0.309"]},
    "table3": {"IC2ML": ["24.76 ± 0.76", "15.03 ± 0.13"], "CPMLP": ["23.64 ± 0.22", "13.38 ± 0.06"],
               "DecayFormer": ["6.40 ± 0.60", "10.70 ± 2.22"]},
}


def load(path=HERE / "per_run.csv"):
    return pd.read_csv(path, dtype={"fold": str, "train_seed": str})


def ms(x, d=3):
    return f"{np.mean(x):.{d}f} ± {np.std(x, ddof=1):.{d}f}"


def fold_means(runs, exp, model, dom):
    """Test MAPE per fold, averaged over training seeds."""
    r = runs[(runs.experiment == exp) & (runs.model == model) & (runs.domain == dom)]
    return r.groupby("fold").mape.mean()


def seed_exp(runs, model, dom):
    """BatteryMFormer's Na-ion seeds exist only in the earlier cluster set."""
    r = runs[(runs.experiment == "seeds3") & (runs.model == model) & (runs.domain == dom)]
    return "seeds3" if len(r) else "seeds3_cluster"


def table1(runs, single_run=False):
    out = {}
    for m in MODELS:
        out[m] = {}
        for d, lab in DOMAINS.items():
            v = fold_means(runs, "single_run" if single_run else seed_exp(runs, m, d), m, d)
            out[m][f"{lab}"] = ms(v) if len(v) > 1 else "not run"
    return pd.DataFrame(out).T


def per_seed(runs):
    rows = []
    for d, lab in DOMAINS.items():
        for m in MODELS:
            r = runs[(runs.experiment == seed_exp(runs, m, d)) & (runs.model == m) & (runs.domain == d)]
            rows.append({"Domain": lab, "Model": m, **{f"seed {s}": x for s, x in r.groupby("train_seed").mape.mean().items()}})
    return pd.DataFrame(rows).set_index(["Domain", "Model"]).round(3)


def paired(runs):
    rows = []
    for d, lab in DOMAINS.items():
        a = fold_means(runs, seed_exp(runs, "DecayFormer", d), "DecayFormer", d)
        for m in MODELS[:-1]:
            b = fold_means(runs, seed_exp(runs, m, d), m, d).loc[a.index]
            rows.append({"Domain": lab, "Baseline": m, "DecayFormer lower on": f"{(a < b).sum()} of {len(a)}",
                         "Wilcoxon p": f"{wilcoxon(a, b).pvalue:.4f}" if len(a) >= 12 else ""})
    return pd.DataFrame(rows).set_index(["Domain", "Baseline"])


def table2(runs):
    out = {}
    for d, lab in DOMAINS.items():
        out[lab] = {}
        for name, (e, m) in VARIANTS.items():
            v = fold_means(runs, e, m, d)
            out[lab][name] = ms(v) if len(v) > 1 else "not run"
    return pd.DataFrame(out).T


def ablation_folds(runs):
    """On how many folds each variant has a higher error than DecayFormer."""
    rows = []
    for d, lab in DOMAINS.items():
        a = fold_means(runs, "single_run", "DecayFormer", d)
        for name, (e, m) in list(VARIANTS.items())[1:]:
            b = fold_means(runs, e, m, d)
            if len(b) < 2:
                continue
            b = b.loc[a.index]
            rows.append({"Domain": lab, "Variant": name, "change in MAPE": round(b.mean() - a.mean(), 3),
                         "variant worse on": f"{(b > a).sum()} of {len(a)}",
                         "Wilcoxon p": f"{wilcoxon(a, b).pvalue:.4f}" if len(a) >= 12 else ""})
    return pd.DataFrame(rows).set_index(["Domain", "Variant"])


def load_cross(path=HERE / "cross_dataset.csv"):
    x = pd.read_csv(path)
    x[["model", "source"]] = x["model__source_fold"].str.split("__", n=1, expand=True)
    return x


def table3(x):
    out = {}
    for m in ("IC2ML", "CPMLP", "DecayFormer"):
        out[m] = {lab: ms(x[(x.evaluation == e) & (x.model == m)].mape, 2)
                  for e, lab in (("zeroshot_wzu", "WZU, Li-ion"), ("zeroshot_naion", "Klick, Na-ion"))}
    return pd.DataFrame(out).T


def klick_tests(x):
    k = x[x.evaluation == "zeroshot_naion"].pivot(index="source", columns="model", values="mape")
    return pd.DataFrame([{"Baseline": m, "DecayFormer lower on": f"{(k.DecayFormer < k[m]).sum()} of {len(k)}",
                          "Wilcoxon p": f"{wilcoxon(k.DecayFormer, k[m]).pvalue:.4f}"} for m in ("IC2ML", "CPMLP")]).set_index("Baseline")


def check(df, name):
    """Compare every cell with the value printed in the paper."""
    bad = [(r, c, df.loc[r, c], p) for r, vals in PAPER[name].items() for c, p in zip(df.columns, vals) if df.loc[r, c] != p]
    n = sum(map(len, PAPER[name].values()))
    print(f"{name}: {n - len(bad)} of {n} cells equal the paper" + "".join(f"\n  {r} / {c}: here {h}, paper {p}" for r, c, h, p in bad))
    return not bad
