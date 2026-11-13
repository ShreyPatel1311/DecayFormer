"""Released DecayFormer weights on the Hugging Face Hub, one model per fold.

    from decayformer import load_fold
    model = load_fold("Na-ion/cond400")          # DecayFormer with that fold's weights

Each fold directory on the Hub holds model.safetensors, args.json (the training
arguments used in BatteryMFormer's pipeline) and label_scaler (the label scaler
that pipeline's data loader expects).
"""

from __future__ import annotations

from pathlib import Path

import torch

from .config import DecayFormerConfig
from .model import DecayFormer

HF_REPO = "Godseye1311/DecayFormer"

# fold id on the Hub -> (BatteryMFormer dataset name, fold name in their split files)
FOLDS: dict[str, tuple[str, str]] = {
    **{f"Li-ion/{s}": ("Li_ion", s) for s in ("seed2021", "seed42", "seed2024")},
    **{f"Zn-ion/{s}": ("ZN-coin", s) for s in ("seed2021", "seed42", "seed2024")},
    **{f"Na-ion/cond{c}": ("NA-ion", f"cond{c}") for c in range(400, 412)},
    **{f"CALB/cond{c}": ("CALB", f"cond{c}") for c in range(396, 400)},
}
FOLD_FILES = ("model.safetensors", "args.json", "label_scaler")


def download_fold(fold: str, repo_id: str = HF_REPO, cache_dir: str | None = None) -> Path:
    """Download one fold's files and return the local directory holding them."""
    from huggingface_hub import hf_hub_download

    if fold not in FOLDS:
        raise KeyError(f"unknown fold {fold!r}; one of {sorted(FOLDS)}")
    path = None
    for name in FOLD_FILES:
        path = hf_hub_download(repo_id, f"{fold}/{name}", cache_dir=cache_dir)
    return Path(path).parent


def load_config(repo_id: str = HF_REPO, cache_dir: str | None = None) -> DecayFormerConfig:
    from huggingface_hub import hf_hub_download

    return DecayFormerConfig.load(hf_hub_download(repo_id, "config.json", cache_dir=cache_dir))


def load_fold(fold: str, device: str | torch.device = "cpu", repo_id: str = HF_REPO,
              cache_dir: str | None = None) -> DecayFormer:
    """DecayFormer with the released weights of one fold, in eval mode.

    The checkpoints were saved from BatteryMFormer's pipeline, where the model
    sits under the attribute `net`; that prefix is stripped here.
    """
    from safetensors.torch import load_file

    folder = download_fold(fold, repo_id, cache_dir)
    state = {k.removeprefix("net."): v for k, v in load_file(str(folder / "model.safetensors")).items()}
    model = DecayFormer(load_config(repo_id, cache_dir))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
