"""PneumoniaMNIST data loading (protocol Section 2).

Piece 1: load a split from the MedMNIST+ .npz file and scale pixels to [0, 1].
Normalisation and augmentation are added in later pieces.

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


class PneumoniaDataset(Dataset):
    """One split. Item i is (image, label).

    image: float32 tensor (1, H, W) in [0, 1]. label: float32 scalar tensor.
    Images stay uint8 in memory and are scaled per item: the 224 data are
    about 294 MB as uint8 and four times that as float32.
    """

    def __init__(self, path, split):
        self.split = split
        self.images, self.labels = load_split(path, split)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image = torch.from_numpy(to_unit_range(self.images[i])).unsqueeze(0)
        label = torch.tensor(self.labels[i])
        return image, label
