"""SOC branch: one token per SOC interval, summarised across observed cycles.

Adapted from BatteryMFormer's SOC-localised view.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SOCBranch(nn.Module):
    """[B, S, L, C] -> [B, M, d] with M = L / patch interval tokens.

    A strided convolution patches each cycle's curve along the SOC axis, so an
    interval token is built only from points in its SOC window. Each interval's
    trajectory across the observed cycles is summarised by its masked mean, log
    variance and a late-minus-early contrast (a learned, per-interval
    generalisation of Q_late(V) - Q_early(V)). The early and late quartiles
    follow the observation mask, so prefixes of different length give
    comparable contrasts.
    """

    def __init__(self, in_ch: int, d_model: int, curve_len: int = 300, patch: int = 25,
                 dropout: float = 0.0, early_frac: float = 0.25):
        super().__init__()
        if curve_len % patch:
            raise ValueError(f"curve_len {curve_len} not divisible by patch {patch}")
        self.patch = patch
        self.n_intervals = curve_len // patch
        self.early_frac = early_frac
        self.conv = nn.Conv1d(in_ch, d_model, kernel_size=patch, stride=patch)
        self.proj = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, s, ln, c = x.shape
        z = self.conv(x.reshape(b * s, ln, c).transpose(1, 2))              # [B*S, d, M]
        z = z.reshape(b, s, -1, self.n_intervals).permute(0, 3, 1, 2)       # [B, M, S, d]
        m = mask[:, None, :, None]
        n = m.sum(2).clamp(min=1.0)
        mu = (z * m).sum(2) / n
        var = ((z - mu.unsqueeze(2)) ** 2 * m).sum(2) / n
        cum = mask.cumsum(1)
        n_vis = mask.sum(1, keepdim=True).clamp(min=1.0)
        early = ((cum <= n_vis * self.early_frac) & mask.bool()).float()[:, None, :, None]
        late = ((cum > n_vis * (1 - self.early_frac)) & mask.bool()).float()[:, None, :, None]
        e = (z * early).sum(2) / early.sum(2).clamp(min=1.0)
        lt = (z * late).sum(2) / late.sum(2).clamp(min=1.0)
        feats = torch.cat([mu, torch.log(var + 1e-6), lt - e], dim=-1)      # [B, M, 3d]
        return self.proj(feats)
