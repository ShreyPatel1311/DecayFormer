"""Released weights load from the Hugging Face Hub (needs network access).

Skipped when DECAYFORMER_OFFLINE is set.
"""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(bool(os.environ.get("DECAYFORMER_OFFLINE")), reason="offline")


@pytest.mark.parametrize("fold", ["Li-ion/seed2021", "Zn-ion/seed42", "Na-ion/cond401", "CALB/cond399"])
def test_load_fold(fold):
    from decayformer import load_fold

    m = load_fold(fold)
    x = torch.randn(1, 100, 300, 4)
    with torch.no_grad():
        y = m(x, torch.ones(1, 100), torch.full((1, 100, 1), 0.5), torch.ones(1, 100, 2))
    assert y.shape == (1, 5000) and torch.isfinite(y).all()


def test_all_folds_listed():
    from decayformer import FOLDS

    assert len(FOLDS) == 22
    assert sum(f.startswith("Na-ion/") for f in FOLDS) == 12
