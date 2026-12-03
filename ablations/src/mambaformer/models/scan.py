"""Parallel prefix scan for first-order linear recurrences.

Shared by every SSM in this repo. Both the diagonal SSM over cycle tokens and
Mamba's S6 block reduce to

    h_t = a_t * h_{t-1} + b_t

with a_t and b_t elementwise, which is associative under

    (a2, b2) o (a1, b1) = (a2 a1, a2 b1 + b2)

and therefore admits a prefix scan. That associativity is exactly what a
softmax inside the recurrence would destroy.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def parallel_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve h_t = a_t * h_{t-1} + b_t for all t, with h_{-1} = 0.

    Hillis-Steele scan: ceil(log2 T) sequential steps instead of T. Any trailing
    dimensions are treated elementwise, so this handles both [B, T, D] cycle
    states and Mamba's [B, T, d_inner, d_state] matrix states.
    """
    t = a.shape[1]
    d = 1
    while d < t:
        # shift right along time by d; identity elements are a=1, b=0
        pad = [0, 0] * (a.dim() - 2) + [d, 0]
        a_sh = F.pad(a[:, :-d], pad, value=1.0)
        b_sh = F.pad(b[:, :-d], pad, value=0.0)
        b = b + a * b_sh
        a = a * a_sh
        d *= 2
    return b


def decay_attention(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The same recurrence, evaluated as causal attention with a decay mask.

    Unrolling h_t = a_t * h_{t-1} + b_t with h_{-1} = 0 gives

        h_i = sum_{j<=i} (prod_{k=j+1..i} a_k) b_j

    and with S_i = sum_{k<=i} log a_k the product is exp(S_i - S_j), so

        h = M @ b,   M_ij = exp(S_i - S_j) for j <= i, else 0.

    That is a causal attention operation whose weights come from a learned,
    input-dependent decay mask rather than a softmax over query-key products --
    Mamba-2's state-space duality. `parallel_scan` is the O(T) way to evaluate
    the same thing; this is the O(T^2) way that makes the attention form
    explicit. Outputs agree to floating-point tolerance.

    `a` is elementwise, so the mask is [B, T, T, D] and memory grows with T^2.
    At the cycle counts this model runs (T ~ 100) that is a few hundred MB at
    training batch sizes; the scan remains the default for that reason.
    """
    if a.dim() != 3:
        raise ValueError(
            f"decay_attention expects [B, T, D], got {tuple(a.shape)}; the "
            "matrix-state S6 path has no cheap attention form"
        )
    t = a.shape[1]
    # a in (0, 1]; clamp keeps log finite if a channel underflows, which the
    # scan would have driven to a zero weight anyway.
    s = torch.cumsum(a.clamp_min(1e-30).log(), dim=1)  # [B, T, D]
    logw = s.unsqueeze(2) - s.unsqueeze(1)  # [B, T_q, T_k, D], = S_i - S_j
    causal = torch.ones(t, t, dtype=torch.bool, device=a.device).triu(1)
    w = logw.exp().masked_fill(causal[None, :, :, None], 0.0)
    return (w * b.unsqueeze(1)).sum(dim=2)
