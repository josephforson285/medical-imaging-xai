"""Grad-CAM (protocol Section 8, amendment A8).

gradcam: 7 x 7 maps at gradcam_target(model) for a batch of images.

Map (A8; Selvaraju et al., entry 3, Eq. 1-2): feature maps A (K x 7 x 7) at
the target layer; score s = z for pneumonia, s = -z for normal; weights
alpha_k = mean over the 7 x 7 positions of ds/dA_k; map L = ReLU(sum_k alpha_k A_k).
"""

import torch

from src.models import gradcam_target


def gradcam(model, x, positive, target=None):
    """Grad-CAM maps and logits for a batch.

    model: in eval mode (A8), so images in a batch do not affect each other.
    x: (B, C, H, W) normalised input. positive: bool tensor (B,): True maps
    the score z (pneumonia), False maps -z (normal). target: the layer whose
    output is A; default gradcam_target(model).

    Returns (maps (B, h, w), logits z (B,)), both detached. The gradient of
    sum_i s_i is taken with torch.autograd.grad: in eval mode s_i depends only
    on image i, so this gives each image's own ds_i/dA_i, and no parameter's
    .grad is touched.
    """
    if model.training:
        raise ValueError("model must be in eval mode (A8)")
    positive = torch.as_tensor(positive, dtype=torch.bool, device=x.device)
    if positive.shape != (x.shape[0],):
        raise ValueError(f"positive has shape {tuple(positive.shape)}, expected ({x.shape[0]},)")
    if target is None:
        target = gradcam_target(model)

    stored = []
    handle = target.register_forward_hook(lambda m, inputs, output: stored.append(output))
    try:
        with torch.enable_grad():
            z = model(x).squeeze(1)
    finally:
        handle.remove()
    if len(stored) != 1:
        raise RuntimeError(f"target layer ran {len(stored)} times in one forward pass")
    A = stored[0]
    if A.dim() != 4 or not A.requires_grad:
        raise RuntimeError("target output must be a (B, K, h, w) tensor that requires grad")

    sign = torch.where(positive, 1.0, -1.0).to(z.dtype)
    (dA,) = torch.autograd.grad((sign * z).sum(), A)
    alpha = dA.mean(dim=(2, 3), keepdim=True)           # (B, K, 1, 1)
    maps = torch.relu((alpha * A).sum(dim=1))           # (B, h, w)
    return maps.detach(), z.detach()
