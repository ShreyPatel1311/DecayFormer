"""hx as a drop-in model for BatteryMFormer's run_main.py / evaluate_model.py.

Copied into their models/ by install_hx.sh, so their data loader, targets,
training loop, early stopping and evaluation are used unchanged: only the model
differs. The training recipe (lr, batch, epochs, patience, fp16, 2 GPUs) comes
from their per-fold table via the command line; hx keeps its own architecture,
which is the configuration the hx results in this project were tuned with.

Their batch -> hx:
  cycle_curve_data [B, S, C, L]  ->  [B, S, L, C]   (hx embeds per cycle)
  curve_attn_mask  [B, S]           observed-cycle mask, as hx expects
  soh_input        [B, S, 1]        their normalised SOH ((soh-eol)/(1-eol)),
                                    zero beyond the usable cycles
Output is a [B, pred_len] trajectory in the same normalised space as their
soh_trajectory, so their masked MSE and denormalised MAPE apply directly.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

# Our package: HX_SRC points at <our repo>/src (set by install_hx.sh).
_src = os.environ.get("HX_SRC") or os.path.join(os.path.dirname(__file__), "_hx_src")
if _src not in sys.path:
    sys.path.insert(0, _src)

from mambaformer.config import ModelConfig  # noqa: E402
from mambaformer.models.traj import TrajForecaster  # noqa: E402

# hx's own architecture (bmf_eval.py / run_fold.py defaults for the
# "socview+rateshape+soh" variant). Not taken from their per-fold table, whose
# d_model/layers/dropout were tuned for BatteryMFormer's architecture.
HX_ARCH = dict(d_model=96, n_layers=3, n_heads=4, dropout=0.1, attn_on="hx",
               embed_type="flatten", embed_patch=25, ssm_core="diagonal",
               soc_view=True, soc_patch=25, head_type="rateshape",
               soh_history=True, stride=25)


class Model(nn.Module):
    # HXM / HXF set these. full_inputs: the measured side inputs BatteryMFormer
    # gets (SOC curve channel, per-cycle CE/EE). use_condition: also its Qwen3
    # LLM embedding of the test-protocol text (HXF only, kept as an ablation).
    full_inputs = False
    use_condition = False
    # Entries of HX_ARCH a subclass replaces (HXMFree: head_type="free").
    arch_override: dict = {}

    def __init__(self, configs):
        super().__init__()
        a = {**HX_ARCH, **self.arch_override}
        full = self.full_inputs
        mc = ModelConfig(name="fused", d_model=a["d_model"], d_ff=2 * a["d_model"],
                         n_layers=a["n_layers"], n_heads=a["n_heads"],
                         attn_on=a["attn_on"], dropout=a["dropout"])
        for k in ("embed_type", "embed_patch", "ssm_core", "soc_view", "soc_patch",
                  "head_type", "soh_history"):
            setattr(mc, k, a[k])
        if full:
            mc.cycle_feat_dim = 2                         # CE, EE per cycle
        if full and self.use_condition:
            mc.cond_dim = configs.d_llm                   # Qwen3 condition embedding
        self.net = TrajForecaster(
            mc, max_cycles=configs.early_cycle_threshold,
            curve_len=configs.charge_discharge_length,
            # +1: the SOC curve as an extra channel, as BatteryMFormer appends it
            in_ch=configs.enc_in + (1 if full else 0),
            t_max=configs.pred_len, stride=a["stride"], backbone="fused")

    def forward(self, cycle_curve_data=None, curve_attn_mask=None, soh_input=None,
                soc_input=None, cycle_level_features=None,
                aging_condition_embedding=None, **_unused):
        if self.full_inputs:
            # their collate already zeroes curves (incl. SOC) beyond usable cycles
            x = torch.cat([cycle_curve_data, soc_input.unsqueeze(2)], dim=2)
            x = x.permute(0, 1, 3, 2)                     # [B, S, L, C+1]
            out = self.net(x, curve_attn_mask, soh_input,
                           cycle_feats=cycle_level_features,
                           cond=aging_condition_embedding if self.use_condition else None)
        else:
            x = cycle_curve_data.permute(0, 1, 3, 2)      # [B, S, L, C]
            out = self.net(x, curve_attn_mask, soh_input)
        # run_main.py unpacks 5 values in training (as for CPTransformer); the
        # extra BatteryMFormer losses only enter its loss when model == BatteryMFormer.
        if self.training:
            return out, 0.0, 0.0, 0.0, 0.0
        return out
