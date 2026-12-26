"""Summary of the Grad-CAM job's maps (protocol Section 8, amendment A8).

Inputs: the job's maps and recomputed logits (gradcam.npz), the evaluation
logits (results/evaluation/logits.npz) and thresholds (b)
(results/evaluation/analysis.json). Every reported Grad-CAM number is
computed here, not in the job.

Per model (the seed-0 model of each configuration):
- checks: same test labels; no recomputed logit on the other side of t_b and
  none further than LOGIT_ATOL from the stored one (A8, Implementation);
  t_b recomputed from the validation logits equals the stored one;
- cells TP / TN / FP / FN at t_b from the stored test logits, and the
  displayed images (A8);
- border share of each trained map (upsampled to 224 in float64, divided by
  its sum), per predicted class: mean over the defined maps (equal to the
  border share of the mean map, checked), median, minimum, maximum, and the
  number of all-zero maps left out (A8, Implementation);
- mean map per predicted class (Section 8);
- Spearman rank correlation between the trained and each randomised 7 x 7
  map, summarised over all test images and over the displayed images (A8).
"""

import numpy as np
import torch

from src.gradcam import (
    BORDER_FRACTION, CELLS, DISPLAY_PER_CELL, DISPLAY_SEED, IMAGE_SIZE, border_mask,
    border_share, cells, mean_map, normalise_sum1, randomisation_blocks, select_display,
    side_changes, spearman, summarise_similarity, uniform_border_share, upsample,
)
from src.metrics import youden_threshold
from src.models import CustomCNN, resnet18
from src.train import CONFIGS

GRADCAM_RUNS = [f"{c}_seed0" for c in CONFIGS]   # Section 8: seed-0 model of each configuration
MAP_SIZE = 7          # both target layers give 7 x 7 maps at 224 (A8)
LOGIT_ATOL = 1e-4     # recomputed vs stored logit (A8, Implementation)
MEAN_IDENTITY_ATOL = 1e-12   # mean of border shares vs border share of the mean map
CLASSES = ("pneumonia", "normal")


def block_names(run):
    """Names of the randomisation steps of a run's architecture, top first (A8)."""
    arch = CONFIGS[run.split("_seed")[0]][0]
    with torch.random.fork_rng():      # building a model draws random weights; leave no trace
        model = CustomCNN() if arch == "custom" else resnet18(pretrained=False)
    return [name for name, _ in randomisation_blocks(model)]


def gradcam_keys(names):
    """Keys of gradcam.npz, given {run: block names}."""
    keys = {"test_labels"}
    for r, steps in names.items():
        keys |= {f"{r}_trained", f"{r}_z"}
        keys |= {f"{r}_step{k}" for k in range(1, len(steps) + 1)}
        keys |= {f"{r}_z_step{k}" for k in range(1, len(steps) + 1)}
    return keys


def load_gradcam(path, names):
    """Read gradcam.npz and check keys and shapes. Trained maps must be finite
    and >= 0 (they feed the border share); randomised maps are not checked
    here: A8 makes a non-finite map's similarity undefined.
    Returns (test labels, {run: {"trained", "z", "steps", "z_steps"}})."""
    with np.load(path) as d:
        keys, want = set(d.files), gradcam_keys(names)
        if keys != want:
            raise ValueError(f"gradcam file keys: missing {sorted(want - keys)}, "
                             f"unexpected {sorted(keys - want)}")
        y = d["test_labels"]
        runs = {r: {"trained": d[f"{r}_trained"], "z": d[f"{r}_z"],
                    "steps": [d[f"{r}_step{k}"] for k in range(1, len(s) + 1)],
                    "z_steps": [d[f"{r}_z_step{k}"] for k in range(1, len(s) + 1)]}
                for r, s in names.items()}
    if y.ndim != 1 or not np.isin(y, (0, 1)).all():
        raise ValueError("test labels must be 1-D, 0 or 1")
    n = len(y)
    for r, a in runs.items():
        maps = [a["trained"]] + a["steps"]
        if any(m.shape != (n, MAP_SIZE, MAP_SIZE) for m in maps):
            raise ValueError(f"{r}: maps must have shape ({n}, {MAP_SIZE}, {MAP_SIZE})")
        if any(z.shape != (n,) for z in [a["z"]] + a["z_steps"]):
            raise ValueError(f"{r}: logits must have shape ({n},)")
        if not (np.isfinite(a["trained"]).all() and (a["trained"] >= 0).all()):
            raise ValueError(f"{r}: trained maps must be finite and >= 0")
    return y.astype(np.int64), runs


def border_summary(shares, defined, select):
    """Border share over the selected images with a defined (not all-zero) map."""
    use = select & defined
    out = {"n_images": int(select.sum()), "n_used": int(use.sum()),
           "n_zero": int((select & ~defined).sum())}
    v = shares[use]
    if len(v):
        out.update(mean=float(v.mean()), median=float(np.median(v)),
                   min=float(v.min()), max=float(v.max()))
    else:
        out.update(mean=None, median=None, min=None, max=None)
    return out


def summarise_run(y_val, z_val, y, z_stored, t_b, data, names):
    """Summary and arrays for one model: validation labels and logits, test
    labels and stored test logits (logits.npz), its threshold (b) from
    analysis.json, its gradcam.npz arrays and block names."""
    z_stored = np.asarray(z_stored, dtype=np.float64)
    t_refit, _ = youden_threshold(y_val, z_val)
    if t_refit != t_b:
        raise ValueError(f"threshold (b) {t_b!r} != {t_refit!r} recomputed from validation")
    z_new = np.asarray(data["z"], dtype=np.float64)
    crossed = side_changes(z_stored, z_new, t_b)
    if crossed.size:
        raise ValueError(f"recomputed logits on the other side of t_b at {crossed.tolist()}")
    max_dz = float(np.abs(z_new - z_stored).max())
    if not max_dz <= LOGIT_ATOL:
        raise ValueError(f"recomputed logits differ from the stored ones by up to {max_dz}")

    cell_idx = cells(y, z_stored, t_b)
    predicted = z_stored >= np.float64(t_b)          # the mapped class (A8)
    shown = select_display(cell_idx)
    displayed = np.sort(np.concatenate([shown[c] for c in CELLS]))

    mask = border_mask()
    norm, defined = normalise_sum1(upsample(torch.from_numpy(data["trained"].astype(np.float64))))
    shares = border_share(norm, mask).numpy()
    defined_np = defined.numpy()
    border, arrays = {}, {"border_share": shares}
    for cls, sel in zip(CLASSES, (predicted, ~predicted)):
        border[cls] = border_summary(shares, defined_np, sel)
        mean, _, _ = mean_map(norm, defined, torch.from_numpy(sel))
        if mean is None:
            border[cls]["mean_map_border_share"] = None
            continue
        b = float(border_share(mean[None], mask)[0])
        if abs(b - border[cls]["mean"]) > MEAN_IDENTITY_ATOL:
            raise RuntimeError(f"{cls}: mean border share {border[cls]['mean']} != that of the mean map {b}")
        border[cls]["mean_map_border_share"] = b
        arrays[f"mean_{cls}"] = mean.numpy()

    similarity = []
    for k, name in enumerate(names, start=1):
        rho = spearman(data["trained"], data["steps"][k - 1])
        arrays[f"rho_step{k}"] = rho
        similarity.append({"step": k, "block": name, "all": summarise_similarity(rho),
                           "displayed": summarise_similarity(rho[displayed])})

    summary = {
        "threshold_b": t_b,
        "max_abs_logit_difference": max_dz,
        "cells": {c: len(cell_idx[c]) for c in CELLS},
        "displayed": {c: shown[c].tolist() for c in CELLS},
        "n_displayed": len(displayed),
        "n_zero_trained_maps": int((~defined_np).sum()),
        "border_share": border,
        "similarity": similarity,
    }
    return summary, arrays


def settings():
    mask = border_mask()
    return {"runs": GRADCAM_RUNS, "image_size": IMAGE_SIZE, "map_size": MAP_SIZE,
            "border_fraction": BORDER_FRACTION,
            "border_pixels_per_side": int((~mask[IMAGE_SIZE // 2]).nonzero()[0]),
            "border_pixels": int(mask.sum()), "uniform_border_share": uniform_border_share(mask),
            "display_seed": DISPLAY_SEED, "display_per_cell": DISPLAY_PER_CELL,
            "logit_atol": LOGIT_ATOL, "classes": CLASSES, "cells": CELLS}


def summarise(y_val, y_test, logits, thresholds, y_gradcam, gradcam, names):
    """All models. logits: {run: {"val", "test"}} (src.analysis.load_logits);
    thresholds: {run: t_b}; gradcam, names: from load_gradcam and block_names.
    Returns (summary dict, {"<run>_<array>": array})."""
    if not np.array_equal(y_gradcam, y_test):
        raise ValueError("gradcam file test labels differ from the evaluation labels")
    out, arrays = {"settings": settings(), "runs": {}}, {}
    for r in GRADCAM_RUNS:
        s, a = summarise_run(y_val, logits[r]["val"], y_test, logits[r]["test"],
                             thresholds[r], gradcam[r], names[r])
        out["runs"][r] = s
        arrays.update({f"{r}_{k}": v for k, v in a.items()})
    return out, arrays
