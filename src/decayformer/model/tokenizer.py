"""Cycle tokenizer: one cycle's resampled curves -> one token."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class CycleTokenizer(nn.Module):
    """Flatten the L x C curve matrix of each cycle and map it to a d-dim token
    with a linear projection and residual feed-forward blocks (CyclePatch)."""

    def __init__(self, cycle_dim: int, d_model: int, d_ff: int, n_layers: int, dropout: float):
        super().__init__()
        self.proj = nn.Linear(cycle_dim, d_model)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
            for _ in range(n_layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(n_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, S, L, C] -> [B, S, d]
        b, s = x.shape[:2]
        z = self.proj(x.reshape(b, s, -1))
        for blk, ln in zip(self.blocks, self.norms, strict=True):
            z = ln(z + blk(z))
        return z


class PositionalEncoding(nn.Module):
    """Sinusoidal encoding over the cycle index."""

    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.pe[:, : z.shape[1]]
