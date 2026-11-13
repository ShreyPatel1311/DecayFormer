# How DecayFormer works

DecayFormer maps the first `S ≤ 100` cycles of a cell to its SOH at every cycle
`t = 0 … T−1` (`T = 5000`). It has two parallel paths over the same input, a
cycle path and an SOC path, whose summaries feed a master curve head.

```
curves x [B, S, L=300, C=4] ──► CycleTokenizer ──► + SOH, CE, EE ──► + position ──► 3 × StateAttentionBlock ──► mean, log variance ─┐
          (voltage, current,                         (per cycle)                                                                ├─► ψ [B, 3d] ─► master curve head ─► trajectory [B, T]
           capacity, SOC)    ──► SOCBranch: 12 SOC-interval tokens ─────────────────────────────────────────────► flatten, project ─┘
```

`d = 96`, `S` cycles, `L` points per cycle along the state of charge (SOC), `C`
channels, `B` cells. Code: one module per part, in this directory.

## Inputs

| tensor | shape | content |
|---|---|---|
| `x` | `[B, S, L, C]` | each cycle's charge then discharge curves, resampled to `L = 300` points along SOC (150 + 150); channels voltage, current (in C), capacity, SOC |
| `mask` | `[B, S]` | 1 for observed cycles |
| `soh` | `[B, S, 1]` | measured SOH of the observed cycles, normalised as `(SOH − EOL) / (1 − EOL)` |
| `cycle_feats` | `[B, S, 2]` | per-cycle coulombic and energy efficiency |

These are produced by BatteryMFormer's data pipeline; `../bmf/adapter.py` maps
their batch onto these tensors. EOL is the end-of-life SOH threshold (0.8, or
0.9 for CALB).

## Cycle tokenizer (`tokenizer.py`)

Each cycle's `L × C` matrix is flattened (`LC = 1200`) and mapped to a token
`z_s ∈ ℝ^d` by a linear projection and two residual feed-forward blocks of width
`2d`, as in BatteryLife's CyclePatch. The cycle's measured SOH and efficiencies
enter through two zero-initialised linear maps added to its token, followed by a
sinusoidal encoding of the cycle index. Unobserved cycles are zeroed.

## State attention encoder block (`encoder.py`, `scan.py`)

Three identical blocks, each two causal operations over the cycle axis.

**Selective recurrence.** With `z̃_s` the layer-normalised token, every channel
carries one scalar state:

```
h_s = a_s ⊙ h_{s−1} + b_s,   a_s = exp(−Δ_s ⊙ e^α) ∈ (0, 1),
Δ_s = softplus(W_Δ z̃_s),     b_s = (W_b z̃_s) ⊙ Δ_s
```

`Δ_s` and `b_s` depend on the input, so how much of the past is kept is decided
per cycle (Mamba's selectivity); `α` is a learned per-channel parameter.
Unobserved cycles get `a_s = 1, b_s = 0` and leave the state unchanged. The
block passes on the gated residual `z_s + σ(W_g z̃_s) ⊙ (h_s + γ ⊙ z̃_s)`.

Because the recurrence is linear in `h`, it has the closed form

```
h_s = Σ_{j≤s} Λ_{sj} b_j,    Λ_{sj} = Π_{k=j+1..s} a_k,
```

a causal attention whose weights form a learned, input-dependent decay mask
(Mamba-2's state space duality). It is evaluated as a Hillis–Steele prefix scan
(`parallel_scan`, `⌈log₂ S⌉` sequential steps); `decay_attention` materialises
`Λ` and gives the same result.

**State-queried attention.** A 4-head causal softmax attention then reads the
cycle tokens, with its query taken from the state *before* cycle `s` is absorbed:

```
h'_s = h_s + Attn(q = W_q h_{s−1},  keys/values = z_{1:s})
```

Querying with `h_s` would let the query attend over content it already encodes.
The block emits `y_s = W_C h'_s + W_D z_s`, then `y_s ← y_s + FFN(LN(y_s))`.

After the last block the tokens are pooled over observed cycles by their mean
and log variance (`[B, 2d]`). The variance is included because the strongest
hand-crafted predictor of cycle life is the variance of ΔQ(V) between two early
cycles (Severson et al., 2019).

## SOC branch (`soc_branch.py`)

Works on the raw curves. A convolution with kernel and stride 25 splits each
cycle into `M = 12` SOC intervals (6 on charge, 6 on discharge), each token built
only from points inside its window. Across the observed cycles every interval
is summarised by three masked statistics: its mean, its log variance, and the
difference between its mean over the last and the first quarter of observed
cycles. That contrast is a learned, per-interval version of
`Q_late(V) − Q_early(V)`; the quarters follow the observation mask, so prefixes
of any length give comparable contrasts. The 12 tokens are flattened, keeping
interval identity, and projected to `d`.

## Master curve head (`heads.py`, `decayformer.py`)

The pooled cycle path and the projected SOC path form `ψ ∈ ℝ^{3d}`, read by two
heads of identical structure (LayerNorm, Linear to `d`, GELU, Linear).

- The **master curve** head emits `K = 200` values `κ_j` at knots 25 cycles apart
  and integrates them into a non-increasing curve on the normalised life axis
  `u ∈ [0, 1]`:

  ```
  s_k = 1 − (1/K) Σ_{j≤k} softplus(κ_j)
  ```

  Dividing by `K` makes the output bias set the total fade over the horizon
  rather than the fade per knot; capacity loss is cumulative, so emitting
  non-negative decrements makes SOH non-increasing by construction.

- The **lifetime** head emits one scalar, `ℓ = clamp(exp(·), 10, 10⁵)` cycles,
  initialised at 500.

The forecast samples the master curve at `t / ℓ` and anchors it at the cell's
measured starting level, the mean normalised SOH of its first five observed
cycles:

```
ŷ_t = level × s(clamp(t / ℓ, 0, 1)),   linear between knots
```

So `s` is the fraction of remaining health, `ℓ` stretches it in time, and under a
shift in cycle life only `ℓ` has to extrapolate while the curve's shape carries
over. This is the time–lifetime analogue of time–temperature superposition,
with the curve predicted per cell rather than fitted once for a population.

`DecayFormer.components()` returns the forecast together with `s`, `ℓ` and the
starting level.

## Parameters

791,529 in total. `DecayFormerConfig` (`../config.py`) holds the one configuration
used for every released model.
