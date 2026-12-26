"""Run the 15 trained models of the study on one image supplied by the user.

A demonstration. It is not part of the pre-registered study, writes nothing
under results/, and gives no evidence of performance. Not for medical use.

What happens to an image:
1. Read as 8-bit grey (deeper images are refused: turning them into 8 bits
   needs a display window that we would have to guess).
2. Centre crop to the short edge, resize to 224 x 224. MedMNIST+ states the same
   two steps (github.com/MedMNIST/MedMNIST, on_medmnist_plus.md) but not the
   interpolation; bicubic is our assumption, from the MedMNIST v2 paper (28 x 28).
3. Compared with every image of the dataset (exact pixels, then the study's
   near-duplicate rule, rho >= 0.98). A match with a test image is refused
   before any model runs; a match with a training or validation image is run
   and marked, since the models have already seen it.
4. Each run's own normalisation, logit z, decision z >= threshold (b) and
   calibrated probability sigmoid(z / T), with the threshold and temperature
   fitted on validation in the study.
"""

import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import NormaliseSingle, ToImageNet, load_split, to_unit_range, train_mean_std  # noqa: E402
from src.gradcam import gradcam, scale_for_display, upsample  # noqa: E402
from src.metrics import sigmoid  # noqa: E402
from src.models import CustomCNN, resnet18, sha256_of  # noqa: E402

CONFIGS = {"C1": "Custom CNN", "C2": "Custom CNN + augmentation", "R1": "Pretrained ResNet18",
           "R2": "Pretrained ResNet18 + augmentation", "S1": "ResNet18 from scratch"}
SEEDS = (0, 1, 2)
SIZE = 224
SPLITS = ("test", "val", "train")          # test first: a test match decides


class Refused(ValueError):
    """The image is not run through the models; the message says why."""


def _duplicates_module():
    # by file path: an installed package called "scripts" could shadow ours
    spec = importlib.util.spec_from_file_location("check_duplicates", ROOT / "scripts/check_duplicates.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_image(data):
    """bytes -> ((224, 224) uint8 grey, list of warnings)."""
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception as e:                  # Pillow raises many types on bad files
        raise Refused(f"Not a readable image file ({type(e).__name__}). Use PNG or JPEG.") from e
    im = ImageOps.exif_transpose(im)
    if im.mode.startswith(("I", "F")):
        raise Refused(f"This image has more than 8 bits per pixel (mode {im.mode}). "
                      "Export it as an ordinary 8-bit PNG or JPEG first.")
    warnings = []
    rgb = np.asarray(im.convert("RGB")).astype(int)
    if (rgb.max(axis=2) - rgb.min(axis=2)).max() > 40:
        warnings.append("The image has colour. Chest X-rays are grey; annotations or a photo of a screen "
                        "can change the answer.")
    grey = im.convert("L")
    w, h = grey.size
    side = min(w, h)
    if side < SIZE:
        warnings.append(f"The image is small ({w} × {h}); it is enlarged to {SIZE} × {SIZE}.")
    left, top = (w - side) // 2, (h - side) // 2
    grey = grey.crop((left, top, left + side, top + side))
    if side != SIZE:
        grey = grey.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    out = np.array(grey, dtype=np.uint8)
    if out.min() == out.max():
        raise Refused("The image is one flat colour.")
    return out, warnings


class DatasetIndex:
    """Finds an image that is already in the dataset. Compares pixels; no model."""

    def __init__(self, npz):
        self.dup = _duplicates_module()
        self.hashes, self.vectors = {}, {}
        for s in SPLITS:
            images, _ = load_split(npz, s)
            self.hashes[s] = {hashlib.sha256(im.tobytes()).hexdigest() for im in images}
            self.vectors[s] = self.dup.ncc_vectors(images)

    def match(self, image):
        """(split or None, highest rho with any image). Any test match gives "test"."""
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        v = self.dup.ncc_vectors(image[None])[0]
        rho = {s: float((self.vectors[s] @ v).max()) for s in SPLITS}
        for s in SPLITS:
            if digest in self.hashes[s] or rho[s] >= self.dup.THRESHOLD:
                return s, rho[s]
        return None, max(rho.values())


class Models:
    def __init__(self, weights, npz):
        fitted = json.loads((ROOT / "results/evaluation/analysis.json").read_text())["runs"]
        expected = json.loads((ROOT / "results/confirmatory/weights_sha256.json").read_text())["files"]
        single = NormaliseSingle(*train_mean_std(npz))
        self.runs = {}
        for c in CONFIGS:
            for s in SEEDS:
                run = f"{c}_seed{s}"
                path = Path(weights) / run / "best.pt"
                if not path.exists():
                    raise SystemExit(f"Weights not found: {path}")
                if sha256_of(path) != expected[run]:
                    raise SystemExit(f"{path} is not the study's file (SHA-256 differs)")
                model = CustomCNN() if c.startswith("C") else resnet18(pretrained=False)
                state = torch.load(path, map_location="cpu", weights_only=True)["model"]
                model.load_state_dict(state, strict=True)
                f = fitted[run]["fitted_on_validation"]
                self.runs[run] = (model.eval(), single if c.startswith("C") else ToImageNet(),
                                  f["threshold_b"], f["temperature"])

    def logits(self, image):
        x = torch.from_numpy(to_unit_range(image))[None]
        with torch.no_grad():
            return {r: float(m(norm(x)[None])[0, 0]) for r, (m, norm, _, _) in self.runs.items()}

    def predict(self, image):
        """One record per run: logit, calibrated probability, decision."""
        out = {}
        for r, z in self.logits(image).items():
            _, _, t, temp = self.runs[r]
            out[r] = {"logit": z, "probability": float(sigmoid(np.array([z / temp]))[0]),
                      "pneumonia": bool(z >= t)}
        return out

    def heatmap(self, image, run, positive):
        """(224, 224) Grad-CAM map in [0, 1] for the decision `positive`; None if all zero."""
        model, norm, _, _ = self.runs[run]
        x = norm(torch.from_numpy(to_unit_range(image))[None])[None]
        maps, _ = gradcam(model, x, torch.tensor([positive]))
        scaled, blank = scale_for_display(upsample(maps))
        return None if bool(blank[0]) else scaled[0].numpy()


class Demo:
    def __init__(self, weights, npz=ROOT / "data/pneumoniamnist_224.npz"):
        if not Path(npz).exists():
            raise SystemExit(f"Dataset not found: {npz} (see the main README, Data)")
        self.index = DatasetIndex(npz)
        self.models = Models(weights, npz)

    def run(self, data):
        """bytes of an image file -> result dict; raises Refused."""
        image, warnings = read_image(data)
        split, rho = self.index.match(image)
        if split == "test":
            raise Refused("This X-ray is in the study's test set. It is not run: the study used its test set "
                          "once, and trying test images one by one would undo that.")
        if split:
            warnings.append(f"Not a fair test: this X-ray is in the study's "
                            f"{'training' if split == 'train' else 'validation'} set, so the models "
                            "were built with it.")
        return {"image": image, "warnings": warnings, "seen_in": split, "best_rho": rho,
                "runs": self.models.predict(image)}


def tally(entries):
    """Counts for the fair, labelled entries: {config: {label: [right, asked]}}.

    "asked" counts decisions: three seeds per image. Images are counted once
    (by file hash or by the pixels the models saw), the first time they were tried; images from the
    dataset, refused images and images without a label are left out.
    """
    out = {c: {"pneumonia": [0, 0], "normal": [0, 0]} for c in CONFIGS}
    seen, images = set(), 0
    for e in entries:
        keys = {k for k in (e["file_sha256"], e.get("pixels_sha256")) if k}
        first = not (keys & seen)
        seen |= keys
        if not first or e.get("refused") or e["seen_in"] or e["label"] not in ("pneumonia", "normal"):
            continue
        images += 1
        for r, p in e["runs"].items():
            cell = out[r.split("_")[0]][e["label"]]
            cell[1] += 1
            cell[0] += p["pneumonia"] == (e["label"] == "pneumonia")
    return {"images": images, "configs": out}
