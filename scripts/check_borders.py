"""Border intensities and augmentation fill area (protocol amendment A2).

1. How dark are the image borders? The outermost row and column on each side
   of every 224 training image, on the [0, 1] scale.
2. How much of an image does the augmentation fill? The geometric step of
   src.data.augmentation is applied to an all-ones image with fill 0; pixels
   below 0.5 count as filled (bilinear edges are partly filled). 2,000 draws,
   seed 0.

Writes results/data_checks/borders.json (decision D2).
Usage: python scripts/check_borders.py (from any directory)
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import augmentation, load_split  # noqa: E402

DATA = "data/pneumoniamnist_224.npz"
PATH = ROOT / DATA
OUT = ROOT / "results/data_checks/borders.json"
DRAWS = 2000

images, _ = load_split(PATH, "train")
border = np.concatenate(
    [images[:, 0, :], images[:, -1, :], images[:, :, 0], images[:, :, -1]], axis=1
).astype(np.float64) / 255
per_image = border.mean(axis=1)

torch.manual_seed(0)
affine = augmentation(fill=0.0).transforms[0]
ones = torch.ones(1, 224, 224)
filled = np.array([(affine(ones) < 0.5).float().mean().item() for _ in range(DRAWS)])

result = {
    "data": DATA,
    "split": "train",
    "border_pixels": {
        "mean": float(border.mean()),
        "median": float(np.median(border)),
        "share_below_0.05": float((border < 0.05).mean()),
    },
    "per_image_border_mean_percentiles": {
        p: float(np.percentile(per_image, int(p))) for p in ("5", "50", "95")
    },
    "image_mean": float(images.mean() / 255),
    "augmentation_filled_fraction": {
        "draws": DRAWS,
        "seed": 0,
        "mean": float(filled.mean()),
        "p95": float(np.percentile(filled, 95)),
        "max": float(filled.max()),
    },
}
OUT.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
