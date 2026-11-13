"""DecayFormer: a compact hybrid state space / attention model for forecasting
battery SOH trajectories from early cycles."""

from .config import DecayFormerConfig
from .model import DecayFormer
from .pretrained import FOLDS, HF_REPO, download_fold, load_fold

__all__ = ["DecayFormer", "DecayFormerConfig", "FOLDS", "HF_REPO", "download_fold", "load_fold"]
__version__ = "1.0.0"
