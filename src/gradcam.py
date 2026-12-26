"""Grad-CAM (protocol Section 8, amendment A8).

gradcam: 7 x 7 maps at gradcam_target(model) for a batch of images.
upsample, normalise_sum1, border_mask, uniform_border_share, border_share,
mean_map, scale_for_display: the whole-test-set summary and the display.
spearman, summarise_similarity: the randomisation check's similarity (A8).
cells, select_display: TP / TN / FP / FN at threshold (b) and the displayed images.
side_changes: images whose recomputed logit lies on the other side of t (job check).
randomisation_blocks, reinit_block, cascade: cascading model parameter
randomisation (A8; Adebayo et al., entry 6, Sec. 3.1); state_dict_sha256 records them.

Map (A8; Selvaraju et al., entry 3, Eq. 1-2): feature maps A (K x 7 x 7) at
the target layer; score s = z for pneumonia, s = -z for normal; weights
alpha_k = mean over the 7 x 7 positions of ds/dA_k; map L = ReLU(sum_k alpha_k A_k).
"""

import copy
import hashlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from src.models import CustomCNN, gradcam_target

IMAGE_SIZE = 224
BORDER_FRACTION = 0.1   # Section 8: the outer 10 % of the width or height
CELLS = ("TP", "TN", "FP", "FN")   # A8: cells in this order
DISPLAY_SEED = 20261221           # A8: numpy.random.default_rng(20261221), one per model
DISPLAY_PER_CELL = 8              # Section 8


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


def average_ranks(x):
    """Ranks 1..n of a 1-D array, tied values given their average rank."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    below = np.cumsum(counts) - counts          # values smaller than each distinct value
    return (below + (counts + 1) / 2)[inverse]


def spearman(a, b):
    """Spearman rank correlation of each pair of maps (A8), in float64.

    a, b: arrays (n, ...) of equal shape; each row is flattened (49 values
    for 7 x 7 maps). Returns (n,): the Pearson correlation of the average
    ranks, NaN (undefined) where either map is constant (including all
    zero) or has a non-finite value. Unlike scipy.stats.spearmanr, which
    ranks inf as a value, any non-finite value makes the pair undefined.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim < 2:
        raise ValueError(f"need two arrays (n, ...) of equal shape, got {a.shape} and {b.shape}")
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    out = np.full(len(a), np.nan)
    for i, (x, y) in enumerate(zip(a, b)):
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            continue
        if x.min() == x.max() or y.min() == y.max():
            continue
        rx, ry = average_ranks(x), average_ranks(y)
        rx, ry = rx - rx.mean(), ry - ry.mean()
        out[i] = (rx @ ry) / np.sqrt((rx @ rx) * (ry @ ry))
    return out


def summarise_similarity(rho):
    """Median, minimum, maximum over the defined values, and the counts (A8)."""
    rho = np.asarray(rho, dtype=np.float64)
    ok = ~np.isnan(rho)
    summary = {"n_defined": int(ok.sum()), "n_undefined": int((~ok).sum())}
    if ok.any():
        summary.update(median=float(np.median(rho[ok])), min=float(rho[ok].min()),
                       max=float(rho[ok].max()))
    else:
        summary.update(median=None, min=None, max=None)
    return summary


def cells(y, z, t):
    """Test indices per cell at threshold t: predicted pneumonia if z >= t
    (A7 decision rule), label 1 = pneumonia. Returns {cell: sorted indices}."""
    y, z = np.asarray(y), np.asarray(z, dtype=np.float64)
    if y.ndim != 1 or y.shape != z.shape:
        raise ValueError(f"y and z must be 1-D of equal length, got {y.shape} and {z.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    if not (np.isfinite(z).all() and np.isfinite(t)):
        raise ValueError("logits and threshold must be finite")
    pred, pos = z >= t, y == 1
    return {"TP": np.flatnonzero(pos & pred), "TN": np.flatnonzero(~pos & ~pred),
            "FP": np.flatnonzero(~pos & pred), "FN": np.flatnonzero(pos & ~pred)}


def side_changes(z_stored, z_new, t):
    """Indices (sorted) where z_stored >= t and z_new >= t disagree.

    The Grad-CAM job takes cells and classes from the stored test logits and
    stops if a recomputed logit lies on the other side of t (A8,
    Implementation). Compared in float64, as cells() and src/metrics.py do:
    under NumPy 2 a float32 array compared with a Python float is compared
    in float32, which can move a logit just below t to the other side.
    """
    z_stored = np.asarray(z_stored, dtype=np.float64)
    z_new = np.asarray(z_new, dtype=np.float64)
    if z_stored.ndim != 1 or z_stored.shape != z_new.shape:
        raise ValueError(f"need two 1-D arrays of equal length, got {z_stored.shape} and {z_new.shape}")
    if not (np.isfinite(z_stored).all() and np.isfinite(z_new).all() and np.isfinite(t)):
        raise ValueError("logits and threshold must be finite")
    t = np.float64(t)
    return np.flatnonzero((z_stored >= t) != (z_new >= t))


def select_display(cell_indices, seed=DISPLAY_SEED, per_cell=DISPLAY_PER_CELL):
    """Displayed images of one model (A8): one default_rng(seed); for the
    cells TP, TN, FP, FN in this order, rng.choice of min(per_cell, n) of the
    cell's indices (sorted ascending), without replacement; returned in
    ascending order. choice is called even when all n are taken, as A8
    states: for n > 1 it consumes random state, which changes later cells."""
    rng = np.random.default_rng(seed)
    out = {}
    for name in CELLS:
        population = np.sort(np.asarray(cell_indices[name]))
        chosen = rng.choice(population, size=min(per_cell, len(population)), replace=False)
        out[name] = np.sort(chosen)
    return out


def randomisation_blocks(model):
    """Blocks re-initialised in turn, from the top (A8): list of (name, modules).

    Custom CNN: fc, stages[5], ..., stages[0] (7 steps). ResNet18: fc,
    layer4, layer3, layer2, layer1, stem (conv1, bn1) (6 steps).
    """
    if isinstance(model, CustomCNN):
        n = len(model.stages)
        return [("fc", [model.fc])] + [(f"stages[{i}]", [model.stages[i]])
                                       for i in reversed(range(n))]
    if isinstance(model, torchvision.models.ResNet):
        return [("fc", [model.fc]), ("layer4", [model.layer4]), ("layer3", [model.layer3]),
                ("layer2", [model.layer2]), ("layer1", [model.layer1]),
                ("stem", [model.conv1, model.bn1])]
    raise TypeError(f"no randomisation blocks defined for {type(model).__name__}")


def reinit_block(modules):
    """Re-initialise the modules in place with the model's own initialisation (A8).

    torch.manual_seed(0) immediately before, so the block's random weights
    depend only on its architecture, not on earlier steps. Modules are visited
    in .modules() order. Conv2d: Kaiming-normal, mode fan_out, nonlinearity
    relu (as A3 and torchvision ResNet.__init__); BatchNorm2d: reset_parameters
    (weight 1, bias 0, running mean 0, running variance 1); Linear:
    reset_parameters (PyTorch's default).

    CPU only: a random draw on a GPU tensor uses the GPU's generator, so the
    same seed would give other weights there; re-initialising on the CPU
    makes the random networks the same on every machine. The global random
    states are restored afterwards (torch.random.fork_rng).
    """
    for root in modules:
        for t in list(root.parameters()) + list(root.buffers()):
            if t.device.type != "cpu":
                raise ValueError("re-initialise on the CPU, then move the model (A8)")
    with torch.random.fork_rng():
        torch.manual_seed(0)
        for root in modules:
            for m in root.modules():
                if isinstance(m, nn.Conv2d):
                    if m.bias is not None:
                        raise TypeError("A3/A8 define no initialisation for a conv bias")
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                elif isinstance(m, (nn.BatchNorm2d, nn.Linear)):
                    m.reset_parameters()
                elif (any(True for _ in m.parameters(recurse=False))
                      or any(True for _ in m.buffers(recurse=False))):
                    raise TypeError(f"no initialisation defined for {type(m).__name__}")


def state_dict_sha256(model):
    """SHA-256 over the model's state_dict in order: for each entry its name,
    dtype, shape and raw bytes (on the CPU). Records the random networks of
    the cascade, so they can be compared across machines and versions."""
    h = hashlib.sha256()
    for name, t in model.state_dict().items():
        t = t.detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def cascade(model):
    """Cascading randomisation (A8): yields (step, block name, model) for
    steps 1..n; at step k the top k blocks are re-initialised and the rest
    keep the trained weights. Each yielded model is a separate CPU copy;
    `model` itself is not changed."""
    current = copy.deepcopy(model)
    for step, (name, modules) in enumerate(randomisation_blocks(current), start=1):
        reinit_block(modules)
        yield step, name, copy.deepcopy(current)
