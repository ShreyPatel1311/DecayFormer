"""Master curve head: a non-increasing shape s(u) and a lifetime scalar l."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp_head(in_dim: int, d_model: int, out_dim: int) -> nn.Sequential:
    """LayerNorm -> Linear(d) -> GELU -> Linear(out); same structure for both heads."""
    return nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d_model), nn.GELU(), nn.Linear(d_model, out_dim))


def master_curve(knots: torch.Tensor) -> torch.Tensor:
    """s_k = 1 - (1/K) sum_{j<=k} softplus(kappa_j): non-increasing by construction.

    Dividing by K makes the output bias set the total fade over the horizon
    rather than the fade per knot. knots: [B, K] -> shape on u in [0, 1]: [B, K].
    """
    return 1.0 - torch.cumsum(F.softplus(knots) * (1.0 / knots.shape[-1]), dim=-1)


def render(shape: torch.Tensor, lifetime: torch.Tensor, level: torch.Tensor, horizon: int) -> torch.Tensor:
    """Trajectory y_t = level * s(clamp(t / l, 0, 1)), linear between knots.

    shape: [B, K], lifetime: [B], level: [B] -> [B, horizon]
    """
    t = torch.arange(horizon, device=shape.device, dtype=shape.dtype)
    u = (t[None, :] / lifetime[:, None]).clamp(0.0, 1.0)
    grid = torch.stack([u * 2.0 - 1.0, torch.zeros_like(u)], dim=-1)          # grid_sample wants [-1, 1]
    out = F.grid_sample(shape[:, None, None, :], grid[:, None], mode="bilinear", align_corners=True)[:, 0, 0]
    return out * level.unsqueeze(-1)


def start_level(soh: torch.Tensor, mask: torch.Tensor, n: int = 5) -> torch.Tensor:
    """Mean measured (normalised) SOH of the first n observed cycles, the anchor
    that turns s(u) into a fraction of remaining health. soh: [B, S, 1]."""
    n0 = mask[:, :n].sum(1).clamp(min=1.0)
    return ((soh[:, :n, 0] * mask[:, :n]).sum(1) / n0).clamp(min=0.05)
