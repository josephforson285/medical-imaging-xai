"""Seeding and deterministic mode (protocol Section 4, amendment A4).

At the start of every training and Grad-CAM run, before building models and
loaders: seed_everything(seed), set_deterministic(), check_strict_mode(device).
"""

import random

import numpy as np
import torch
import torch.nn.functional as F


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


def _canary_backward(device):
    # Backward of adaptive average pooling to 2 x 2 (the 1 x 1 case is a plain
    # mean in torch and is deterministic). The torch.use_deterministic_algorithms
    # docstring lists AdaptiveAvgPool2d backward on CUDA as raising in strict mode.
    x = torch.ones(1, 1, 4, 4, device=device, requires_grad=True)
    F.adaptive_avg_pool2d(x, 2).sum().backward()


def check_strict_mode(device):
    """Stop the run unless strict mode is on and, on CUDA, actually stops a
    non-deterministic operation (A4 self-check, replaces a one-off negative
    control). On CPU only the flags are checked: the canary operation is
    non-deterministic only on CUDA."""
    if (not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()):
        raise RuntimeError("strict mode is not on (call set_deterministic first)")
    if torch.device(device).type != "cuda":
        return
    try:
        _canary_backward(device)
    except RuntimeError as e:
        # torch's message says the operation "does not have a deterministic
        # implementation" (docstring example, torch 2.16)
        if "deterministic" in str(e):
            return
        raise
    raise RuntimeError("strict mode did not stop a non-deterministic CUDA operation")
