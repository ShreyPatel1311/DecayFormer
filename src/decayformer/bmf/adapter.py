"""DecayFormer as a model of BatteryMFormer's released pipeline.

scripts/pipeline/install_model.sh copies this file into their models/ as
DecayFormer.py, and this package into models/_decayformer_src/, so their data
loader, target generation, training loop, early stopping and evaluation are
used unchanged and only the model differs.

Their batch -> DecayFormer:
  cycle_curve_data      [B, S, 3, L]  voltage, current, capacity
  soc_input             [B, S, L]     SOC curve, appended as a fourth channel
  curve_attn_mask       [B, S]        observed cycles
  soh_input             [B, S, 1]     their normalised SOH, (SOH - EOL) / (1 - EOL)
  cycle_level_features  [B, S, 2]     coulombic and energy efficiency
The output is a [B, pred_len] trajectory in the same normalised space as their
targets, so their masked loss and MAPE apply directly.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_decayformer_src")
if _src not in sys.path:
    sys.path.insert(0, _src)

from decayformer.config import DecayFormerConfig  # noqa: E402
from decayformer.model import DecayFormer  # noqa: E402


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        cfg = DecayFormerConfig(
            max_cycles=configs.early_cycle_threshold,
            curve_len=configs.charge_discharge_length,
            in_channels=configs.enc_in + 1,          # + the SOC curve
            horizon=configs.pred_len,
        )
        self.net = DecayFormer(cfg)

    def forward(self, cycle_curve_data=None, curve_attn_mask=None, soh_input=None,
                soc_input=None, cycle_level_features=None, **_unused):
        x = torch.cat([cycle_curve_data, soc_input.unsqueeze(2)], dim=2).permute(0, 1, 3, 2)  # [B, S, L, 4]
        out = self.net(x, curve_attn_mask, soh_input, cycle_level_features)
        # Their training loop unpacks five values (BatteryMFormer's auxiliary
        # losses enter its loss only when the model is BatteryMFormer).
        if self.training:
            return out, 0.0, 0.0, 0.0, 0.0
        return out
