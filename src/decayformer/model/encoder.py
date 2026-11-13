"""State attention encoder: selective recurrence followed by state-queried attention.

Attribute names (ssm, attn_hx, C, Dp, norm, ff, ...) match the released
checkpoints, so their weights load without conversion.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scan import decay_attention, parallel_scan


class SelectiveRecurrence(nn.Module):
    """Per-channel scalar state h_s = a_s * h_{s-1} + b_s with input-dependent
    decay a_s = exp(-Delta_s * e^alpha) and input b_s = (W_b z~_s) * Delta_s.

    Returns the gated residual z_s + sigmoid(W_g z~_s) * (h_s + gamma * z~_s).
    `form` selects how the recurrence is evaluated ("scan" or "attention");
    the function computed is the same.
    """

    def __init__(self, d_model: int, dropout: float = 0.0, form: str = "scan"):
        super().__init__()
        if form not in ("scan", "attention"):
            raise ValueError(f"form must be 'scan' or 'attention', got {form!r}")
        self.form = form
        self.norm = nn.LayerNorm(d_model)
        self.to_dt = nn.Linear(d_model, d_model)       # W_Delta
        self.to_b = nn.Linear(d_model, d_model)        # W_b
        self.to_gate = nn.Linear(d_model, d_model)     # W_g
        self.A_log = nn.Parameter(torch.zeros(d_model))  # alpha
        self.D = nn.Parameter(torch.ones(d_model))       # gamma (skip)
        self.drop = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        u = self.norm(z)
        dt = F.softplus(self.to_dt(u))                 # Delta_s > 0
        a = torch.exp(-dt * torch.exp(self.A_log))     # decay in (0, 1)
        b = self.to_b(u) * dt
        m = mask.unsqueeze(-1)                         # unobserved cycles: a = 1, b = 0
        a = a * m + (1.0 - m)
        b = b * m
        h = parallel_scan(a, b) if self.form == "scan" else decay_attention(a, b)
        gate = torch.sigmoid(self.to_gate(u))
        return z + self.drop(gate * (h + self.D * u))


class StateQueriedAttention(nn.Module):
    """Causal multi-head softmax attention whose query comes from the state."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.h = n_heads
        self.dh = d_model // n_heads
        self.nq, self.nkv = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.h, self.dh).transpose(1, 2)   # [B, H, S, dh]

    def forward(self, state: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, _ = state.shape
        q = self._split(self.q(self.nq(state)))
        kv_n = self.nkv(kv)
        k, v = self._split(self.k(kv_n)), self._split(self.v(kv_n))
        scores = (q @ k.transpose(-2, -1)) / (self.dh ** 0.5)
        causal = torch.ones(t, t, dtype=torch.bool, device=state.device).triu(1)
        scores = scores.masked_fill(causal, float("-inf"))
        scores = scores.masked_fill(~mask.bool()[:, None, None, :], float("-inf"))
        # a fully masked (padded) query row would give NaN under softmax
        scores = torch.where(scores.isinf().all(-1, keepdim=True), torch.zeros_like(scores), scores)
        w = self.drop(scores.softmax(-1))
        out = (w @ v).transpose(1, 2).reshape(b, t, self.h * self.dh)
        return self.o(out) * mask.unsqueeze(-1)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StateAttentionBlock(nn.Module):
    """One encoder block.

        h  = SelectiveRecurrence(z)                       (gated residual)
        h' = h + Attn(q = h_{s-1}, keys/values = z_{1:s})  (state-queried attention)
        y  = W_C h' + W_D z,   y <- y + FFN(LN(y))
    """

    def __init__(self, d_model: int, d_ff: int, n_heads: int, dropout: float):
        super().__init__()
        self.ssm = SelectiveRecurrence(d_model, dropout)
        self.attn_hx = StateQueriedAttention(d_model, n_heads, dropout)
        self.C = nn.Linear(d_model, d_model)
        self.Dp = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.ssm(z, mask)
        # The query is the state before cycle s is absorbed: querying with h_s
        # would let the query attend over content it already encodes.
        h_prev = F.pad(h[:, :-1], (0, 0, 1, 0))
        h = h + self.attn_hx(h_prev, z, mask)
        y = self.C(h) + self.Dp(z)
        return y + self.ff(self.norm(y))


class MeanLogVarPool(nn.Module):
    """Pool cycle tokens over observed cycles by mean and log variance."""

    def forward(self, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1)
        n = m.sum(1).clamp(min=1.0)
        mu = (y * m).sum(1) / n
        var = ((y - mu.unsqueeze(1)) ** 2 * m).sum(1) / n
        return torch.cat([mu, torch.log(var + 1e-6)], dim=-1)
