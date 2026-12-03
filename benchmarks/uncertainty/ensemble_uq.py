"""Predictive uncertainty from seed ensembles (cloud box): each model's independently trained seed runs
(same split, different initialisation and data order) form a deep ensemble.

For one model and one fold, every member predicts the test samples of their own loader (identical
order, no shuffling); per sample and cycle the ensemble gives a mean mu and spread sigma (std over
members). Scored in real SOH on the masked forecast region, as their metric is:

  mape_member   mean of the members' own MAPE (what one run scores)
  mape_ens      MAPE of the ensemble mean
  cov@p         share of true SOH inside mu +- z_p * sigma, p in 50/80/90/95% (Gaussian intervals)
  width@90      mean width of the 90% interval (sharpness)
  crps          Gaussian CRPS, averaged over positions (lower is better; proper score)
  eol_*         end of life (first cycle under the EOL threshold): per-member predicted EOL gives an
                interval [min, max] and mu +- z*sd; coverage of the true EOL and MAPE of the mean

    python ensemble_uq.py --bmf $BMF_REPO --root $ROOT --soh $SOH --work /workspace/uq \
        --model HXM --fold NA-ion/cond400 --members <ckpt_dir> <ckpt_dir> <ckpt_dir>
"""
import argparse, json, math, os, sys
from pathlib import Path

import numpy as np
import torch

Z = {50: 0.6745, 80: 1.2816, 90: 1.6449, 95: 1.9600}


def forward(model, batch, mode):
    (cyc, cmask, soh_in, soh_traj, tmask, cond, soc, cfeat, life, names) = batch
    if mode == "current_voltage":
        return model(cycle_curve_data=cyc, curve_attn_mask=cmask, aging_condition_embedding=cond,
                     soh_trajectory=soh_traj, trajectory_mask=tmask, soc_input=soc, soh_input=soh_in,
                     cycle_level_features=cfeat)
    if mode == "capacity_increment":
        return model(capacity_increment=cyc, capacity_mask=cmask)[1]
    return model(soh_input=soh_in)


def predict(member, a, split_json, dataset):
    import joblib
    from accelerate.utils import load_checkpoint_in_model
    from data_provider.data_factory import data_provider_soh
    import evaluate_model as E
    args = json.loads(Path(member, "args.json").read_text())
    args.update(root_path=a.root, processed_SOH_path=a.soh, cache_root=str(Path(a.work) / "cache"),
                split_json_path=split_json, dataset=dataset)
    ns = argparse.Namespace(**args)
    _, loader = data_provider_soh(ns, "test", ns.input_mode, joblib.load(Path(member, "label_scaler")))
    model = E.get_model(ns)
    load_checkpoint_in_model(model, str(Path(member, "model.safetensors")))
    model = model.cuda().eval()
    P, T, M, U = [], [], [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b in loader:
            b = tuple(x.cuda() if torch.is_tensor(x) else x for x in b)
            P.append(forward(model, b, ns.input_mode).float().cpu().numpy())
            T.append(b[3].float().cpu().numpy()); M.append(b[4].float().cpu().numpy())
    M = np.concatenate(M)
    # Observed cycles = where the forecast mask starts (their loader sets mask[u:] = 1). The input
    # mask can't be used: its shape differs between models (IC2ML's capacity-increment input).
    U = np.argmax(M > 0, axis=1)
    return np.concatenate(P), np.concatenate(T), M, U.astype(int)


def first_below(x, thr, start):
    """first index >= start where x < thr, per row; len if never."""
    idx = np.arange(x.shape[1])[None, :]
    hit = (x < thr) & (idx >= start[:, None])
    return np.where(hit.any(1), hit.argmax(1), x.shape[1])


def main():
    ap = argparse.ArgumentParser()
    for k in ("bmf", "root", "soh", "work", "model", "fold"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--members", nargs="+", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.bmf); os.chdir(a.bmf)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "pipeline"))
    from folds import parse
    f = parse(Path(a.bmf))[a.fold]
    dataset, split_json = f["dataset"], f"./data_provider/split_json/{f['split']}"
    eol = 0.9 if dataset == "CALB" else 0.8

    preds, ref = [], None
    for m in a.members:
        p, t, mask, u = predict(m, a, split_json, dataset)
        if ref is None:
            ref = (t, mask, u)
        assert np.allclose(ref[0], t) and (ref[2] == u).all(), "members saw different samples"
        preds.append(p)
    t, mask, u = ref
    R = lambda x: x * (1 - eol) + eol                     # normalised -> real SOH, as their metric
    P, Tr = R(np.stack(preds)), R(t)                      # [K, N, H], [N, H]
    v = mask > 0
    mu, sd = P.mean(0), P.std(0, ddof=1) + 1e-6
    ok = v & (Tr > 0.01)                                   # their metric skips targets <= 0.01 (calculate_masked_metrics)
    ape = lambda pr: float(np.mean(np.abs((Tr[ok] - pr[ok]) / Tr[ok])) * 100)
    out = {"model": a.model, "fold": a.fold, "members": len(a.members), "samples": int(len(t)),
           "mape_member": float(np.mean([ape(p) for p in P])), "mape_ens": ape(mu)}
    for p, z in Z.items():
        out[f"cov@{p}"] = float(np.mean(np.abs(Tr[v] - mu[v]) <= z * sd[v]))
    out["width@90"] = float(np.mean(2 * Z[90] * sd[v]))
    w = (Tr[v] - mu[v]) / sd[v]
    pdf, cdf = np.exp(-w ** 2 / 2) / math.sqrt(2 * math.pi), 0.5 * (1 + np.vectorize(math.erf)(w / math.sqrt(2)))
    out["crps"] = float(np.mean(sd[v] * (w * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))))
    # end of life: true = one past the last masked cycle; predicted per member from the observed point on
    true_eol = v.shape[1] - np.argmax(v[:, ::-1], axis=1)
    m_eol = np.stack([first_below(p, eol, u) for p in P]).astype(float)   # [K, N]
    e_mu, e_sd = m_eol.mean(0), m_eol.std(0, ddof=1) + 1e-6
    out["eol_mape_ens"] = float(np.mean(np.abs(e_mu - true_eol) / true_eol) * 100)
    out["eol_cov_minmax"] = float(np.mean((true_eol >= m_eol.min(0)) & (true_eol <= m_eol.max(0))))
    out["eol_cov@90"] = float(np.mean(np.abs(true_eol - e_mu) <= Z[90] * e_sd))
    out["eol_width@90_cycles"] = float(np.mean(2 * Z[90] * e_sd))
    Path(a.work).mkdir(parents=True, exist_ok=True)
    tag = f"{a.model}__{a.fold.replace('/', '__')}"
    Path(a.work, f"{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
