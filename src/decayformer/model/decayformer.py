"""DecayFormer: early cycles -> full SOH trajectory.

Inputs (one batch of cells):
    x            [B, S, L, C]  curves of the S observed cycles, resampled to L points
                               along SOC; channels voltage, current, capacity, SOC
    mask         [B, S]        1 for observed cycles
    soh          [B, S, 1]     measured SOH of the observed cycles, normalised as
                               (SOH - EOL) / (1 - EOL), zero beyond the observed ones
    cycle_feats  [B, S, 2]     per-cycle coulombic and energy efficiency
Output:
    [B, T] normalised SOH at every cycle t = 0 .. T-1

Submodule names match the released checkpoints.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..config import DecayFormerConfig
from .encoder import MeanLogVarPool, StateAttentionBlock
from .heads import master_curve, mlp_head, render, start_level
from .soc_branch import SOCBranch
from .tokenizer import CycleTokenizer, PositionalEncoding


class DecayFormer(nn.Module):
    def __init__(self, cfg: DecayFormerConfig | None = None):
        super().__init__()
        cfg = cfg or DecayFormerConfig()
        self.cfg = cfg
        d = cfg.d_model
        self.t_max, self.stride = cfg.horizon, cfg.knot_stride
        self.n_knots = (cfg.horizon + cfg.knot_stride - 1) // cfg.knot_stride

        # Creation order matters only for initialisation under a fixed seed; it
        # follows the order the released models were trained with.
        self.embed = CycleTokenizer(cfg.curve_len * cfg.in_channels, d, cfg.d_ff, 2, cfg.dropout)
        self.pos = PositionalEncoding(d, max(4096, cfg.max_cycles + 1))
        self.blocks = nn.ModuleList(
            StateAttentionBlock(d, cfg.d_ff, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_layers)
        )
        self.pool = MeanLogVarPool()
        self.soc = SOCBranch(cfg.in_channels, d, cfg.curve_len, cfg.soc_patch, cfg.dropout)
        self.soc_proj = nn.Sequential(
            nn.Flatten(1), nn.LayerNorm(self.soc.n_intervals * d), nn.Linear(self.soc.n_intervals * d, d)
        )
        # measured side inputs, zero-initialised: the untrained model ignores them
        self.soh_proj = nn.Linear(1, d)
        self.cyc_proj = nn.Linear(cfg.cycle_features, d)
        for lin in (self.soh_proj, self.cyc_proj):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

        pool_dim = 3 * d          # mean + log variance of cycle tokens, + SOC branch
        self.head = mlp_head(pool_dim, d, self.n_knots)        # master curve knots
        self.life_head = mlp_head(pool_dim, d, 1)              # log lifetime scalar
        nn.init.zeros_(self.life_head[-1].weight)
        nn.init.constant_(self.life_head[-1].bias, math.log(cfg.lifetime_init))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, -4.0)   # softplus(-4) = 0.018: starts near no fade

    def encode(self, x, mask, soh, cycle_feats) -> torch.Tensor:
        """Shared representation psi in R^{3d}."""
        e = self.embed(x) + self.soh_proj(soh) + self.cyc_proj(cycle_feats)
        z = self.pos(e) * mask.unsqueeze(-1)
        for blk in self.blocks:
            z = blk(z, mask)
        return torch.cat([self.pool(z, mask), self.soc_proj(self.soc(x, mask))], dim=-1)

    def components(self, x, mask, soh, cycle_feats) -> dict[str, torch.Tensor]:
        """Forecast together with its parts: master curve s(u) on K knots,
        lifetime scalar l (cycles) and start level."""
        psi = self.encode(x, mask, soh, cycle_feats)
        shape = master_curve(self.head(psi))
        lifetime = torch.exp(self.life_head(psi).squeeze(-1)).clamp(10.0, 1e5)
        level = start_level(soh, mask)
        return dict(trajectory=render(shape, lifetime, level, self.t_max),
                    master_curve=shape, lifetime=lifetime, level=level)

    def forward(self, x, mask, soh, cycle_feats) -> torch.Tensor:
        return self.components(x, mask, soh, cycle_feats)["trajectory"]
