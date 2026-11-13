"""DecayFormer configuration.

The defaults are the configuration used for every released model: one
configuration across all 22 BatteryLife folds, with no per-fold tuning.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class DecayFormerConfig:
    # input
    max_cycles: int = 100          # observed early cycles S
    curve_len: int = 300           # points per cycle along the SOC axis, L
    in_channels: int = 4           # voltage, current, capacity, SOC
    cycle_features: int = 2        # per-cycle coulombic and energy efficiency
    # encoder
    d_model: int = 96
    d_ff: int = 192
    n_layers: int = 3
    n_heads: int = 4
    dropout: float = 0.1
    # SOC branch
    soc_patch: int = 25            # points per SOC interval -> curve_len / soc_patch intervals
    # master curve head
    horizon: int = 5000            # forecast horizon T, in cycles
    knot_stride: int = 25          # cycles between master-curve knots
    lifetime_init: float = 500.0   # initial lifetime scalar (cycles)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "DecayFormerConfig":
        return cls(**json.loads(Path(path).read_text()))
