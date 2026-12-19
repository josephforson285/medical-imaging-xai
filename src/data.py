"""PneumoniaMNIST data loading (protocol Section 2).

Piece 1: load a split from the MedMNIST+ .npz file and scale pixels to [0, 1].
Piece 2: normalisation (training statistics for the custom CNN, ImageNet
statistics for ResNet18). Augmentation is added in piece 3.

File layout (checked on data/pneumoniamnist_224.npz, 2026-12-20):
  {split}_images  uint8, shape (N, H, W), values 0..255
  {split}_labels  uint8, shape (N, 1), values 0 (normal) or 1 (pneumonia)
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = ("train", "val", "test")


def load_split(path, split):
    """Return (images, labels) for one split, as stored in the file.

    images: uint8 array (N, H, W). labels: float32 array (N,), 0.0 or 1.0.
    Labels are float because BCEWithLogitsLoss needs float targets with the
    same shape as the model output (checked with torch, 2026-12-20).
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    with np.load(Path(path)) as d:
        images = d[f"{split}_images"]
        labels = d[f"{split}_labels"].reshape(-1).astype(np.float32)
    return images, labels


def to_unit_range(images):
    """Scale uint8 pixels 0..255 to float32 0..1 (x / 255)."""
    if images.dtype != np.uint8:
        raise TypeError(f"expected uint8 images, got {images.dtype}")
    return images.astype(np.float32) / 255.0


# --- Piece 2: normalisation (protocol Section 2, Preprocessing) -------------

# ImageNet statistics used by torchvision's ResNet18_Weights.IMAGENET1K_V1
# (read from the installed weights' transforms(), torchvision 0.29.2, and
# https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_mean_std(path, chunk=256):
    """Mean and standard deviation of all training pixels, on the [0, 1] scale.

    Reads the train split only. With M pixels and raw values v (0..255):
        mean = sum(v) / (255 M),  var = sum(v^2) / (255^2 M) - mean^2
    The sums are exact integer sums; only the final division is floating point.
    Population variance (divide by M); with M ~ 2e8 the M - 1 version differs
    by a factor of about 1 + 2e-9.
    """
    images, _ = load_split(path, "train")
    s1 = s2 = 0
    for start in range(0, len(images), chunk):
        block = images[start:start + chunk].astype(np.int64)
        s1 += int(block.sum())
        s2 += int((block * block).sum())
    m = images.size
    mean = s1 / (255 * m)
    var = s2 / (255 ** 2 * m) - mean ** 2
    return mean, var ** 0.5


class NormaliseSingle:
    """Custom CNN input: one channel, (x - mean) / std with training statistics."""

    def __init__(self, mean, std):
        self.mean, self.std = float(mean), float(std)

    def __call__(self, x):
        return (x - self.mean) / self.std


class ToImageNet:
    """ResNet18 input (R1, R2, S1): copy the grey channel to 3 channels, then
    normalise each channel with the ImageNet mean and standard deviation."""

    def __init__(self):
        self.mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def __call__(self, x):
        if x.shape[0] != 1:
            raise ValueError(f"expected one channel, got shape {tuple(x.shape)}")
        return (x.expand(3, -1, -1) - self.mean) / self.std


class PneumoniaDataset(Dataset):
    """One split. Item i is (image, label).

    image: float32 tensor (1, H, W) in [0, 1], then `transform` if given
    (e.g. NormaliseSingle or ToImageNet). label: float32 scalar tensor.
    Images stay uint8 in memory and are scaled per item: the 224 data are
    about 294 MB as uint8 and four times that as float32.
    """

    def __init__(self, path, split, transform=None):
        self.split = split
        self.transform = transform
        self.images, self.labels = load_split(path, split)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image = torch.from_numpy(to_unit_range(self.images[i])).unsqueeze(0)
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(self.labels[i])
        return image, label
