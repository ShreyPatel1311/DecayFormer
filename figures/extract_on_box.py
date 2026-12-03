#!/usr/bin/env python3
"""Extract everything the mechanistic analyses need from the trained DecayFormer folds.

Runs on a box where BatteryMFormer's pipeline is prepared (scripts/bmf_official/
vast_run.sh with SETUP_ONLY=1), from inside their repo, so their own test loader
and target generation are used:

    cd /workspace/BatteryMFormer
    python extract_on_box.py --out /workspace/ma_out <hf_dir> [<hf_dir> ...]

Each <hf_dir> is a fold directory in HF_DATA_REPO, e.g.
results/decayformer_weights/HXM__NA-ion__cond400. For each fold it rebuilds the
model from args.json, loads model.safetensors, runs their test loader and writes
<out>/<tag>.npz and <out>/<tag>.json.

What is saved (see mechanistic_analysis/README in RESULTS.md for the analyses):
  every test sample (all 100 prefix lengths of every test cell)
      lifetime l, start level, master curve s(u) on its 200 knots, true EOL,
      and exact MAPE sums for the model, for the model with the TRUE lifetime
      (shape error only) and for the true curve warped by the PREDICTED lifetime
      (lifetime error only)
  each test cell at its longest prefix (all observed cycles)
      inputs, per-block decay a and step dt, attention weights per head,
      per-head attention outputs, the attention query input, SOC-interval
      late-early contrasts, integrated-gradient attributions of log l and of the
      mean master curve onto SOC intervals and cycles, input gradients of log l,
      and per-head attributions of the attention logits onto the key curves
  per-head knockouts over the whole test set (MAPE, change in log l and shape)
  per-cell metadata (pkl fields, aging-condition id, protocol prompt text)

The forward pass is re-implemented here to expose internals; it is checked
against the model's own forward on the first batch of every fold.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def eol_threshold(ds):  # same rule as their run_main.py / evaluate_model.py
    return 0.9 if ds == "CALB" else 0.8


# ----------------------------------------------------------------------------- model internals
def split_heads(x, h):
    b, t, d = x.shape
    return x.view(b, t, h, d // h).transpose(1, 2)  # [B, H, T, dh]


def block_forward(blk, z, mask, ko_head=None, detach_q=False, capture=False):
    """FusedBlock.forward for ssm_core='diagonal', attn_on='hx', no delta values."""
    ssm, att = blk.ssm, blk.attn_hx
    scan = importlib.import_module(type(ssm).__module__).parallel_scan
    u = ssm.norm(z)
    dt = F.softplus(ssm.to_dt(u))
    a = torch.exp(-dt * torch.exp(ssm.A_log))
    bb = ssm.to_b(u) * dt
    m = mask.unsqueeze(-1)
    a = a * m + (1.0 - m)
    bb = bb * m
    hs = scan(a, bb)
    h = z + torch.sigmoid(ssm.to_gate(u)) * (hs + ssm.D * u)

    h_prev = F.pad(h[:, :-1], (0, 0, 1, 0))
    qin = att.nq(h_prev)
    q = split_heads(att.q(qin), att.h)
    if detach_q:
        q = q.detach()
    kvn = att.nkv(z)
    k, v = split_heads(att.k(kvn), att.h), split_heads(att.v(kvn), att.h)
    t = z.shape[1]
    scores = (q @ k.transpose(-2, -1)) / (att.dh ** 0.5)
    causal = torch.ones(t, t, dtype=torch.bool, device=z.device).triu(1)
    scores = scores.masked_fill(causal, float("-inf"))
    scores = scores.masked_fill(~mask.bool()[:, None, None, :], float("-inf"))
    scores = torch.where(scores.isinf().all(-1, keepdim=True), torch.zeros_like(scores), scores)
    w = scores.softmax(-1)
    o = w @ v                                                     # [B, H, T, dh]
    if ko_head is not None:
        o = o.clone()
        o[:, ko_head] = 0.0          # an int or a list of heads
    out = att.o(o.transpose(1, 2).reshape(z.shape[0], t, -1)) * mask.unsqueeze(-1)
    h = h + out
    y = blk.C(h) + blk.Dp(z)
    y = y + blk.ff(blk.norm(y))
    cap = None
    if capture:
        cap = dict(dt=dt, a=a, w=w, o=o, qin=qin, scores=scores)
    return y, cap


def soc_forward(soc, x, mask):
    """SOCView.forward, also returning the per-interval late-early contrast."""
    b, s, ln, c = x.shape
    z = soc.conv(x.reshape(b * s, ln, c).transpose(1, 2))
    z = z.reshape(b, s, -1, soc.n_intervals).permute(0, 3, 1, 2)
    m = mask[:, None, :, None]
    n = m.sum(2).clamp(min=1.0)
    mu = (z * m).sum(2) / n
    var = ((z - mu.unsqueeze(2)) ** 2 * m).sum(2) / n
    cum = mask.cumsum(1)
    n_vis = mask.sum(1, keepdim=True).clamp(min=1.0)
    early = ((cum <= n_vis * soc.early_frac) & mask.bool()).float()[:, None, :, None]
    late = ((cum > n_vis * (1 - soc.early_frac)) & mask.bool()).float()[:, None, :, None]
    e = (z * early).sum(2) / early.sum(2).clamp(min=1.0)
    lt = (z * late).sum(2) / late.sum(2).clamp(min=1.0)
    feats = torch.cat([mu, torch.log(var + 1e-6), lt - e], dim=-1)
    return soc.proj(feats), lt - e                               # [B, M, d], [B, M, d]


def render(shape, life, level, t_max):
    """Same sampling as TrajForecaster: s(clamp(t/l, 0, 1)) by bilinear grid_sample."""
    t = torch.arange(t_max, device=shape.device, dtype=shape.dtype)
    u = (t[None, :] / life[:, None]).clamp(0.0, 1.0)
    grid = torch.stack([u * 2.0 - 1.0, torch.zeros_like(u)], dim=-1)
    out = F.grid_sample(shape[:, None, None, :], grid[:, None], mode="bilinear", align_corners=True)[:, 0, 0]
    return out * level.unsqueeze(-1)


def run_net(net, x, mask, soh, cyc, ko=None, detach_q_layer=None, capture=False,
            scale_cyc=None, scale_soc=None):
    """TrajForecaster.forward (rateshape head, SOC view, SOH history, CE/EE) with
    internals exposed. ko=(layer, head), or a list of them, zeroes those heads' attention outputs.
    scale_cyc / scale_soc multiply the cycle tokens / SOC-interval tokens (for
    integrated gradients)."""
    e = net.embed(x) + net.soh_proj(soh) + net.cyc_proj(cyc)
    if scale_cyc is not None:
        e = e * scale_cyc
    z = net.pos(e) * mask.unsqueeze(-1)
    caps = []
    for li, blk in enumerate(net.blocks):
        kos = [h for (l, h) in ([ko] if isinstance(ko, tuple) else (ko or [])) if l == li]
        z, c = block_forward(blk, z, mask, ko_head=(kos if kos else None),
                             detach_q=(detach_q_layer == li), capture=capture)
        caps.append(c)
    feats = net.pool(z, mask)
    socfeat, delta = soc_forward(net.soc, x, mask)
    if scale_soc is not None:
        socfeat = socfeat * scale_soc
    feats = torch.cat([feats, net.soc_proj(socfeat)], dim=-1)
    knots = net.head(feats)
    shape = 1.0 - torch.cumsum(F.softplus(knots) * (1.0 / net.n_knots), dim=-1)
    loglife_raw = net.life_head(feats).squeeze(-1)
    life = torch.exp(loglife_raw).clamp(10.0, 1e5)
    n0 = mask[:, :5].sum(1).clamp(min=1.0)
    level = ((soh[:, :5, 0] * mask[:, :5]).sum(1) / n0).clamp(min=0.05)
    out = render(shape, life, level, net.t_max)
    return dict(out=out, shape=shape, life=life, loglife=torch.log(life), level=level,
                caps=caps, delta=delta, socfeat=socfeat)


def unpack(batch):
    cv, cmask, soh, traj, tmask, _cond, socc, cyc, _life, names = batch
    x = torch.cat([cv, socc.unsqueeze(2)], dim=2).permute(0, 1, 3, 2).float()   # [B, S, L, 4]
    return (x.to(DEV), cmask.float().to(DEV), soh.float().to(DEV), cyc.float().to(DEV),
            traj.float().to(DEV), tmask.float().to(DEV), list(names))


# ----------------------------------------------------------------------------- metrics
class MapeSum:
    """Their calculate_masked_metrics, accumulated exactly across batches."""

    def __init__(self, eol):
        self.eol, self.s, self.n = eol, 0.0, 0

    def add(self, pred, target, mask):
        pr = pred * (1 - self.eol) + self.eol
        tr = target * (1 - self.eol) + self.eol
        valid = (mask > 0) & (tr > 0.01)
        self.s += float((torch.abs((tr - pr) / tr))[valid].sum())
        self.n += int(valid.sum())

    def value(self):
        return 100.0 * self.s / max(self.n, 1)


def eol_index(tmask):
    """Their trajectory_mask is 1 from the usable cycle to eol_cycle-1."""
    idx = torch.arange(tmask.shape[1], device=tmask.device)
    last = torch.where(tmask > 0, idx, torch.full_like(idx, -1)).max(1).values
    return last + 1                                                # 0 where nothing to predict


def warp_true(traj, eol, life_pred, t_max):
    """True normalised curve time-warped by the predicted lifetime:
    y(t) = y_true(min(t * EOL / l_pred, EOL - 1)), linear in between."""
    t = torch.arange(t_max, device=traj.device, dtype=traj.dtype)
    src = (t[None, :] * eol[:, None].float() / life_pred[:, None]).clamp(max=(eol - 1).clamp(min=0)[:, None].float())
    lo = src.floor().long()
    hi = (lo + 1).clamp(max=(eol - 1).clamp(min=0)[:, None])
    fr = src - lo.float()
    return traj.gather(1, lo) * (1 - fr) + traj.gather(1, hi) * fr


# ----------------------------------------------------------------------------- per fold
def load_fold(bmf, hf_dir, cache):
    from huggingface_hub import hf_hub_download
    from accelerate import load_checkpoint_in_model
    import joblib
    repo = os.environ["HF_DATA_REPO"]
    d = Path(cache) / hf_dir.replace("/", "__")
    d.mkdir(parents=True, exist_ok=True)
    for f in ("args.json", "label_scaler", "model.safetensors"):
        hf_hub_download(repo, f"{hf_dir}/{f}", repo_type="dataset", local_dir=str(d))
    src = d / hf_dir
    args = argparse.Namespace(**json.load(open(src / "args.json")))
    args.batch_size = 200
    sys.path.insert(0, str(bmf))
    model_mod = importlib.import_module(f"models.{args.model}")
    model = model_mod.Model(args)
    load_checkpoint_in_model(model, str(src))
    model = model.to(DEV).eval()
    scaler = joblib.load(src / "label_scaler")
    return args, model, scaler, src


def cell_metadata(dataset, names, bmf):
    """Raw pkl fields (minus cycle data), aging-condition id and protocol prompt text."""
    try:
        n2c = json.load(open(Path(bmf) / "name2agingConditionID.json"))
    except Exception:
        n2c = {}
    flat = {}
    stack = [n2c]
    while stack:
        cur = stack.pop()
        for k, v in cur.items():
            if isinstance(v, dict):
                stack.append(v)
            else:
                flat[k] = v
    prompt_mod = {"NA-ion": "NA", "ZN-coin": "ZNcoin", "CALB": "CALB", "MATR": "MATR", "HUST": "HUST",
                  "SNL": "SNL", "CALCE": "CALCE", "HNEI": "HNEI", "MICH": "MICH", "RWTH": "RWTH",
                  "UL-PUR": "UL_PUR", "Tongji": "Tongji", "Stanford": "Stanford", "ISU-ILCC": "ISU_ILCC",
                  "XJTU": "XJTU"}
    out = {}
    for nm in names:
        rec = {}
        try:
            data = dataset.read_cell_data_according_to_prefix(nm)
            for k, v in data.items():
                if k == "cycle_data":
                    rec["n_cycles"] = len(v)
                    continue
                try:
                    json.dumps(v)
                    rec[k] = v
                except TypeError:
                    rec[k] = str(v)[:2000]
        except Exception as e:
            rec["pkl_error"] = repr(e)[:300]
        key = next((k for k in (nm, nm.replace(".pkl", ""), nm + ".pkl") if k in flat), None)
        cid = flat.get(key) if key else None
        rec["condition_id"] = cid
        pre = next((p for p in prompt_mod if nm.startswith(p)), None)
        if pre and cid is not None:
            try:
                mod = importlib.import_module(f"Prompts.{prompt_mod[pre]}_protocol_prompt")
                cls = getattr(mod, f"{prompt_mod[pre]}_protocol_prompt")
                pp = cls.Protocols_prompts
                rec["prompt"] = pp.get(float(cid), pp.get(int(float(cid)), pp.get(str(cid))))
            except Exception as e:
                rec["prompt_error"] = repr(e)[:300]
        out[nm] = rec
    return out


def integrated_gradients(net, x, mask, soh, cyc, which, target, steps=16):
    """IG of target ('loglife' or 'sbar') w.r.t. the cycle tokens or SOC tokens,
    baseline = zero tokens, attributions summed over the token dimension."""
    tot = None
    for a in torch.linspace(1.0 / steps, 1.0, steps):
        if which == "soc":
            r = run_net(net, x, mask, soh, cyc, scale_soc=float(a))
            tok = r["socfeat"]                                             # a * raw token
            f = r["loglife"] if target == "loglife" else r["shape"].mean(-1)
            g = torch.autograd.grad(f.sum(), tok)[0]                       # d f / d (a*tok)
            contrib = (g * tok / float(a)).sum(-1)                         # tok/a = raw token
        else:
            # recompute with an explicit leaf for the cycle tokens
            e = (net.embed(x) + net.soh_proj(soh) + net.cyc_proj(cyc)).detach()
            e_s = (e * float(a)).requires_grad_(True)
            z = net.pos(e_s) * mask.unsqueeze(-1)
            for blk in net.blocks:
                z, _ = block_forward(blk, z, mask)
            feats = net.pool(z, mask)
            socfeat, _ = soc_forward(net.soc, x, mask)
            feats = torch.cat([feats, net.soc_proj(socfeat)], dim=-1)
            if target == "loglife":
                f = torch.log(torch.exp(net.life_head(feats).squeeze(-1)).clamp(10.0, 1e5))
            else:
                knots = net.head(feats)
                f = (1.0 - torch.cumsum(F.softplus(knots) / net.n_knots, -1)).mean(-1)
            g = torch.autograd.grad(f.sum(), e_s)[0]
            contrib = (g * e).sum(-1) * mask
        tot = contrib if tot is None else tot + contrib
    return (tot / steps).detach()


def process_fold(bmf, hf_dir, out_dir, cache):
    from data_provider.data_factory import data_provider_soh
    t0 = time.time()
    args, model, scaler, src = load_fold(bmf, hf_dir, cache)
    net = model.net
    tag = hf_dir.rstrip("/").split("/")[-1]
    coll = hf_dir.rstrip("/").split("/")[-2]
    ds = args.dataset
    eol_thr = eol_threshold(ds)
    _, loader = data_provider_soh(args, "test", args.input_mode, scaler)
    print(f"[{tag}] {coll}: {len(loader.dataset)} test samples", flush=True)

    m_model, m_life, m_shape = MapeSum(eol_thr), MapeSum(eol_thr), MapeSum(eol_thr)
    per = {k: [] for k in ("cell", "usable", "life", "level", "eol", "shape")}
    names_all, full = [], {}
    checked = False
    with torch.no_grad():
        for batch in loader:
            x, mask, soh, cyc, traj, tmask, names = unpack(batch)
            r = run_net(net, x, mask, soh, cyc)
            if not checked:
                ref = model(cycle_curve_data=batch[0].to(DEV).float(), curve_attn_mask=mask,
                            soh_input=soh, soc_input=batch[6].to(DEV).float(), cycle_level_features=cyc)
                err = float((ref - r["out"]).abs().max())
                assert err < 1e-4, f"re-implemented forward differs from the model by {err}"
                checked = True
            eol = eol_index(tmask)
            m_model.add(r["out"], traj, tmask)
            life_true = eol.float().clamp(min=1.0)
            m_life.add(render(r["shape"], life_true, r["level"], net.t_max), traj, tmask)
            ok = eol > 0
            if ok.any():
                m_shape.add(warp_true(traj[ok], eol[ok], r["life"][ok], net.t_max), traj[ok], tmask[ok])
            usable = mask.sum(1).long()
            for i, nm in enumerate(names):
                if nm not in full:
                    names_all.append(nm)
                    full[nm] = None
                ci = names_all.index(nm)
                per["cell"].append(ci)
                per["usable"].append(int(usable[i]))
                per["life"].append(float(r["life"][i]))
                per["level"].append(float(r["level"][i]))
                per["eol"].append(int(eol[i]))
                per["shape"].append(r["shape"][i].float().cpu().numpy().astype(np.float16))
                # keep the longest prefix of each cell for the per-cell analyses
                if full[nm] is None or int(usable[i]) > full[nm][0]:
                    full[nm] = (int(usable[i]), x[i].cpu(), mask[i].cpu(), soh[i].cpu(), cyc[i].cpu(),
                                traj[i, :int(eol[i])].cpu(), int(eol[i]))
    print(f"[{tag}] MAPE model {m_model.value():.3f} | true lifetime {m_life.value():.3f} | "
          f"true shape {m_shape.value():.3f}  ({time.time() - t0:.0f}s)", flush=True)

    # ---- per-cell analyses at the longest prefix
    C = len(names_all)
    X = torch.stack([full[n][1] for n in names_all]).to(DEV)
    MK = torch.stack([full[n][2] for n in names_all]).to(DEV)
    SH = torch.stack([full[n][3] for n in names_all]).to(DEV)
    CY = torch.stack([full[n][4] for n in names_all]).to(DEV)
    res = {k: [] for k in ("w", "a", "dt", "o", "qin", "delta", "ig_soc_life", "ig_soc_sbar",
                           "ig_cyc_life", "ig_cyc_sbar", "gx_life", "keyattr", "life", "shape", "level")}
    bs = 32
    for s0 in range(0, C, bs):
        sl = slice(s0, s0 + bs)
        x, mk, sh, cy = X[sl], MK[sl], SH[sl], CY[sl]
        with torch.no_grad():
            r = run_net(net, x, mk, sh, cy, capture=True)
        res["w"].append(torch.stack([c["w"] for c in r["caps"]], 1).half().cpu())          # [b, L, H, S, S]
        res["a"].append(torch.stack([c["a"] for c in r["caps"]], 1).half().cpu())          # [b, L, S, D]
        res["dt"].append(torch.stack([c["dt"] for c in r["caps"]], 1).half().cpu())
        res["o"].append(torch.stack([c["o"] for c in r["caps"]], 1).half().cpu())          # [b, L, H, S, dh]
        res["qin"].append(torch.stack([c["qin"] for c in r["caps"]], 1).half().cpu())      # [b, L, S, D]
        res["delta"].append(r["delta"].norm(dim=-1).float().cpu())                          # [b, M]
        res["life"].append(r["life"].cpu()); res["shape"].append(r["shape"].half().cpu())
        res["level"].append(r["level"].cpu())
        for tgt in ("life", "sbar"):
            t_ = "loglife" if tgt == "life" else "sbar"
            res[f"ig_soc_{tgt}"].append(integrated_gradients(net, x, mk, sh, cy, "soc", t_).cpu())
            res[f"ig_cyc_{tgt}"].append(integrated_gradients(net, x, mk, sh, cy, "cyc", t_).cpu())
        # input gradient x input of log l, per SOC point and channel, summed over cycles
        xg = x.clone().requires_grad_(True)
        rr = run_net(net, xg, mk, sh, cy)
        g = torch.autograd.grad(rr["loglife"].sum(), xg)[0]
        res["gx_life"].append((g * xg).detach().sum(1).cpu())                               # [b, L, C]
        # which SOC points of the KEY cycles drive each head's attention logits:
        # gradient of the expected logit sum_{s,j} w_sj * score_sj with the query detached
        ka = torch.zeros(x.shape[0], len(net.blocks), net.blocks[0].attn_hx.h, x.shape[2], x.shape[3])
        for li in range(len(net.blocks)):
            xg = x.clone().requires_grad_(True)
            rr = run_net(net, xg, mk, sh, cy, capture=True, detach_q_layer=li)
            c = rr["caps"][li]
            sc = torch.where(torch.isfinite(c["scores"]), c["scores"], torch.zeros_like(c["scores"]))
            for hh in range(sc.shape[1]):
                tgt = (c["w"][:, hh].detach() * sc[:, hh]).sum()
                g = torch.autograd.grad(tgt, xg, retain_graph=hh < sc.shape[1] - 1)[0]
                ka[:, li, hh] = (g * xg).detach().abs().sum(1).cpu()
        res["keyattr"].append(ka)
    cat = {k: torch.cat(v).numpy() for k, v in res.items()}

    # ---- head knockouts over the whole test set
    nl, nh = len(net.blocks), net.blocks[0].attn_hx.h
    ko = {"base": m_model.value(), "heads": []}
    base_life, base_shape = {}, {}
    with torch.no_grad():
        for li in range(nl):
            for hh in range(nh):
                mm, dl, ds_, n = MapeSum(eol_thr), 0.0, 0.0, 0
                for bi, batch in enumerate(loader):
                    x, mask, soh, cyc, traj, tmask, _ = unpack(batch)
                    if bi not in base_life:
                        r0 = run_net(net, x, mask, soh, cyc)
                        base_life[bi], base_shape[bi] = r0["loglife"], r0["shape"]
                    r = run_net(net, x, mask, soh, cyc, ko=(li, hh))
                    mm.add(r["out"], traj, tmask)
                    dl += float((r["loglife"] - base_life[bi]).sum())
                    ds_ += float((r["shape"] - base_shape[bi]).abs().mean(-1).sum())
                    n += x.shape[0]
                ko["heads"].append(dict(layer=li, head=hh, mape=mm.value(), dloglife=dl / n, dshape=ds_ / n))
    print(f"[{tag}] knockouts done ({time.time() - t0:.0f}s)", flush=True)

    sd = {k: v.detach().float().cpu().numpy() for k, v in net.state_dict().items()
          if any(s in k for s in ("attn_hx.q.weight", "attn_hx.k.weight", "attn_hx.v.weight",
                                  "attn_hx.o.weight", "ssm.A_log", "ssm.D"))}
    trajs = np.zeros((C, max(full[n][6] for n in names_all)), dtype=np.float16)
    for i, n in enumerate(names_all):
        trajs[i, :full[n][6]] = full[n][5].numpy()
    np.savez_compressed(
        Path(out_dir) / f"{tag}.npz",
        x=X.half().cpu().numpy(), mask=MK.cpu().numpy(), soh=SH[..., 0].cpu().numpy(), cyc=CY.cpu().numpy(),
        traj_true=trajs, eol_true=np.array([full[n][6] for n in names_all]),
        per_cell=np.array(per["cell"], np.int16), per_usable=np.array(per["usable"], np.int16),
        per_life=np.array(per["life"], np.float32), per_level=np.array(per["level"], np.float32),
        per_eol=np.array(per["eol"], np.int32), per_shape=np.stack(per["shape"]),
        **{f"cell_{k}": v for k, v in cat.items()},
        **{f"w_{k.replace('.', '_')}": v for k, v in sd.items()},
    )
    meta = dict(tag=tag, collection=coll, hf_dir=hf_dir, dataset=ds, eol_threshold=eol_thr,
                n_samples=len(per["cell"]), cells=names_all,
                mape=dict(model=m_model.value(), true_lifetime=m_life.value(), true_shape=m_shape.value()),
                knockout=ko, cell_meta=cell_metadata(loader.dataset, names_all, bmf),
                n_knots=int(net.n_knots), t_max=int(net.t_max), stride=int(net.stride))
    json.dump(meta, open(Path(out_dir) / f"{tag}.json", "w"), indent=1, default=str)
    print(f"[{tag}] saved ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/workspace/ma_ckpt")
    ap.add_argument("--bmf", default=os.getcwd())
    ap.add_argument("folds", nargs="+")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    for hf_dir in a.folds:
        tag = hf_dir.rstrip("/").split("/")[-1]
        if (Path(a.out) / f"{tag}.json").exists():
            print(f"[{tag}] already extracted", flush=True)
            continue
        process_fold(a.bmf, hf_dir, a.out, a.cache)


if __name__ == "__main__":
    main()
