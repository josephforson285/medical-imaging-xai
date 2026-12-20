"""Seeding and deterministic mode (protocol Section 4, amendment A4).

Call seed_everything(seed) and set_deterministic() at the start of every
training and Grad-CAM run, before building models and loaders.
"""

import random

import numpy as np
import torch


def seed_everything(seed):
    """Seed Python, NumPy and PyTorch (torch.manual_seed covers all devices)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def set_deterministic():
    """cuDNN deterministic, no autotuning, and strict mode (A4): an operation
    without a deterministic implementation raises RuntimeError."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
