"""Model invariants that hold for any weights."""

import torch

from decayformer import DecayFormer, DecayFormerConfig
from decayformer.model import decay_attention, parallel_scan


def batch(b=3, s=100, observed=(100, 37, 1)):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(b, s, 300, 4, generator=g)
    mask = torch.zeros(b, s)
    for i, n in enumerate(observed):
        mask[i, :n] = 1
    soh = torch.rand(b, s, 1, generator=g) * mask[..., None]
    cyc = torch.rand(b, s, 2, generator=g) * mask[..., None]
    return x, mask, soh, cyc


def randomised_model():
    torch.manual_seed(0)
    m = DecayFormer()
    with torch.no_grad():                      # move the zero-initialised heads off init
        for p in m.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return m.eval()


def test_parameter_count():
    assert sum(p.numel() for p in DecayFormer().parameters()) == 791_529


def test_output_shape_and_finite():
    y = randomised_model()(*batch())
    assert y.shape == (3, DecayFormerConfig().horizon)
    assert torch.isfinite(y).all()


def test_forecast_is_non_increasing():
    y = randomised_model()(*batch())
    assert (y[:, 1:] <= y[:, :-1] + 1e-6).all()


def test_scan_equals_decay_attention():
    g = torch.Generator().manual_seed(1)
    a = torch.rand(2, 100, 8, generator=g) * 0.9 + 0.05
    b = torch.randn(2, 100, 8, generator=g)
    assert torch.allclose(parallel_scan(a, b), decay_attention(a, b), atol=1e-5)


def test_unobserved_cycles_are_inert():
    m = randomised_model()
    x, mask, soh, cyc = batch()
    x2 = x.clone()
    x2[1, 37:] = torch.randn_like(x2[1, 37:]) * 100      # change only cycles the mask hides
    with torch.no_grad():
        assert torch.allclose(m(x, mask, soh, cyc)[1], m(x2, mask, soh, cyc)[1], atol=1e-5)


def test_components_reassemble_the_forecast():
    m = randomised_model()
    with torch.no_grad():
        c = m.components(*batch())
    assert c["master_curve"].shape == (3, m.n_knots)
    assert (c["lifetime"] >= 10).all() and (c["lifetime"] <= 1e5).all()
    assert torch.allclose(c["trajectory"][:, 0], c["level"] * c["master_curve"][:, 0], atol=1e-6)
