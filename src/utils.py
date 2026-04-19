"""Shared utilities for Geminet."""

import random
import numpy as np
import torch


def set_seed(seed: int = 521000):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device():
    """Return cuda if available, else cpu."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_size(x):
    """Normalize traffic demand / capacity to consistent units.

    Match FIGRET: convert bps-scale values to gbps-scale values.
    """
    return SizeConsts.BPS_TO_GBPS(x) if isinstance(x, (int, float, np.ndarray)) else x


class SizeConsts:
    """Size conversion constants matching FIGRET conventions."""

    @staticmethod
    def GBPS_TO_BPS(x):
        return x * 1e9

    @staticmethod
    def BPS_TO_GBPS(x):
        return x / 1e9
