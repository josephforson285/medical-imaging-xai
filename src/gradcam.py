"""Grad-CAM (protocol Section 8, amendment A8).

gradcam: 7 x 7 maps at gradcam_target(model) for a batch of images.
upsample, normalise_sum1, border_mask, uniform_border_share, border_share,
mean_map, scale_for_display: the whole-test-set summary and the display.

Map (A8; Selvaraju et al., entry 3, Eq. 1-2): feature maps A (K x 7 x 7) at
the target layer; score s = z for pneumonia, s = -z for normal; weights
alpha_k = mean over the 7 x 7 positions of ds/dA_k; map L = ReLU(sum_k alpha_k A_k).
"""

import torch
import torch.nn.functional as F

from src.models import gradcam_target

IMAGE_SIZE = 224
BORDER_FRACTION = 0.1   # Section 8: the outer 10 % of the width or height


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


def _check_maps(maps):
    if maps.dim() != 3:
        raise ValueError(f"maps must have shape (B, h, w), got {tuple(maps.shape)}")
    if not torch.isfinite(maps).all() or (maps < 0).any():
        raise ValueError("Grad-CAM maps must be finite and >= 0")


def upsample(maps, size=IMAGE_SIZE):
    """(B, h, w) -> (B, size, size), bilinear, align_corners=False (A8).

    Output pixel d reads source position (d + 0.5) * h / size - 0.5, clamped
    at 0 (torch 2.16 source, ATen/native/UpSample.h): at 7 -> 224 each inner
    cell's value lands at its 32 x 32 block's centre and the outer 16 pixels
    repeat the edge cells. Bilinear weights are >= 0, so the result is >= 0.
    """
    _check_maps(maps)
    return F.interpolate(maps[:, None], size=(size, size), mode="bilinear",
                         align_corners=False)[:, 0]


def normalise_sum1(maps):
    """Divide each map by its sum, in float64 (A8).

    Returns (normalised (B, h, w), defined (B,) bool). An all-zero map cannot
    be normalised: its row is NaN and defined is False, so it is counted and
    left out (a forgotten filter then gives NaN, not a silent number).
    """
    _check_maps(maps)
    maps = maps.to(torch.float64)
    sums = maps.sum(dim=(1, 2))
    defined = sums > 0
    out = torch.full_like(maps, float("nan"))
    out[defined] = maps[defined] / sums[defined][:, None, None]
    return out, defined


def border_mask(size=IMAGE_SIZE, fraction=BORDER_FRACTION):
    """Pixels whose centre lies in the outer `fraction` of the width or height
    (A8): pixel i covers [i, i + 1), centre i + 0.5. At 224: 22 pixels per side."""
    centre = torch.arange(size, dtype=torch.float64) + 0.5
    edge = fraction * size
    outer = (centre < edge) | (centre > size - edge)
    return outer[:, None] | outer[None, :]


def uniform_border_share(mask):
    """Share of a uniform map's mass in the border, from the same mask (A8):
    1 - (180/224)^2 = 0.3543 at 224."""
    return mask.to(torch.float64).mean().item()


def border_share(normalised, mask):
    """Mass in the border of each sum-1 map, (B,); NaN where undefined."""
    return (normalised * mask.to(normalised.dtype)).sum(dim=(1, 2))


def mean_map(normalised, defined, select):
    """Mean of the defined sum-1 maps among `select` (bool (B,)), and the
    number of maps used and left out (all-zero). Section 8: mean map per
    predicted class. Returns (mean (h, w) or None if none defined, n_used,
    n_zero)."""
    use = select & defined
    n_used, n_zero = int(use.sum()), int((select & ~defined).sum())
    if n_used == 0:
        return None, 0, n_zero
    return normalised[use].mean(dim=0), n_used, n_zero


def scale_for_display(maps):
    """Each map divided by its own maximum, to [0, 1] (A8). Returns (scaled,
    blank): an all-zero map stays zero and is marked blank."""
    _check_maps(maps)
    peak = maps.amax(dim=(1, 2))
    blank = peak == 0
    scaled = torch.zeros_like(maps)
    scaled[~blank] = maps[~blank] / peak[~blank][:, None, None]
    return scaled, blank
