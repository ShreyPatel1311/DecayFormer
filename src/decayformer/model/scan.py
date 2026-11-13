"""Two evaluations of the same first-order linear recurrence.

    h_s = a_s * h_{s-1} + b_s,    h_{-1} = 0

`parallel_scan` is the Hillis-Steele prefix scan used by the model
(ceil(log2 S) sequential steps). `decay_attention` materialises the equivalent
causal attention, h_i = sum_{j<=i} (prod_{k=j+1..i} a_k) b_j, whose weights form
a learned, input-dependent decay mask (Mamba-2's state space duality). Both
compute the same function to floating-point tolerance.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def parallel_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve h_s = a_s * h_{s-1} + b_s for all s. a, b: [B, S, ...]."""
    t = a.shape[1]
    d = 1
    while d < t:
        pad = [0, 0] * (a.dim() - 2) + [d, 0]   # shift right along time by d
        a_sh = F.pad(a[:, :-d], pad, value=1.0)  # identity element: a = 1, b = 0
        b_sh = F.pad(b[:, :-d], pad, value=0.0)
        b = b + a * b_sh
        a = a * a_sh
        d *= 2
    return b


def decay_attention(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The same recurrence as causal attention with a decay mask. a, b: [B, S, D]."""
    t = a.shape[1]
    s = torch.cumsum(a.clamp_min(1e-30).log(), dim=1)          # [B, S, D]
    logw = s.unsqueeze(2) - s.unsqueeze(1)                       # [B, S_q, S_k, D]
    causal = torch.ones(t, t, dtype=torch.bool, device=a.device).triu(1)
    w = logw.exp().masked_fill(causal[None, :, :, None], 0.0)
    return (w * b.unsqueeze(1)).sum(dim=2)
