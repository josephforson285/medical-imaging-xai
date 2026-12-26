"""PneumoniaMNIST data loading (protocol Section 2).

Piece 1: load a split from the MedMNIST+ .npz file and scale pixels to [0, 1].
Piece 2: normalisation (training statistics for the custom CNN, ImageNet
statistics for ResNet18).
Piece 3: training-only augmentation (amendment A2) and seeded loaders.

File layout (checked on data/pneumoniamnist_224.npz, 2026-12-20):
  {split}_images  uint8, shape (N, H, W), values 0..255
  {split}_labels  uint8, shape (N, 1), values 0 (normal) or 1 (pneumonia)
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

SPLITS = ("train", "val", "test")


def load_split(path, split):
    """Return (images, labels) for one split, as stored in the file.

    images: uint8 array (N, H, W). labels: float32 array (N,), 0.0 or 1.0.
    Labels are float because BCEWithLogitsLoss needs float targets with the
    same shape as its input (checked with torch, 2026-12-20). A batch of
    labels is (B,); the model's single-output layer gives (B, 1), so the
    training loop must squeeze the logits to (B,) before the loss.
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


# --- Piece 3: augmentation and loaders (protocol Section 3 and amendment A2) --


class RandomAffineFill:
    """v2.RandomAffine (bilinear) whose uncovered pixels take the value `fill`.

    Computed as affine(x - fill) + fill, with zeros outside the image. A pixel
    that is a fraction m inside the image becomes m*v + (1 - m)*fill.
    torchvision's own fill (0.29.2, _apply_grid_transform) gives
    m*(m*v - fill) + fill instead, which darkens the fill edge by up to 25 %
    (observed 2026-12-20; see amendment A2).
    """

    def __init__(self, fill, **affine_kwargs):
        self.fill = float(fill)
        self.affine = v2.RandomAffine(
            **affine_kwargs, interpolation=v2.InterpolationMode.BILINEAR, fill=None)

    def __call__(self, x):
        return self.affine(x - self.fill) + self.fill


def augmentation(fill):
    """Training-only augmentation on the [0, 1] image, before normalisation.

    Ranges from protocol Section 3; fill, interpolation and order from A2.
    No horizontal flip. Random draws use torch's global generator, which the
    DataLoader seeds per worker (see make_loader).
    """
    return v2.Compose([
        RandomAffineFill(
            fill,                        # training mean, not black (A2)
            degrees=10,                  # rotation in [-10, 10] degrees
            translate=(0.05, 0.05),      # shift up to 5 % of width / height
            scale=(0.95, 1.05),
        ),
        v2.ColorJitter(brightness=0.1, contrast=0.1),  # factors in [0.9, 1.1]
    ])


class PneumoniaDataset(Dataset):
    """One split. Item i is (image, label).

    image: float32 tensor (1, H, W) in [0, 1], then `augment` (train only),
    then `transform` (NormaliseSingle or ToImageNet). label: float32 scalar.
    Images stay uint8 in memory and are scaled per item: the 224 data are
    about 294 MB as uint8 and four times that as float32.
    """

    def __init__(self, path, split, augment=None, transform=None):
        if augment is not None and split != "train":
            raise ValueError("augmentation is for the training split only")
        self.split = split
        self.augment = augment
        self.transform = transform
        self.images, self.labels = load_split(path, split)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image = torch.from_numpy(to_unit_range(self.images[i])).unsqueeze(0)
        if self.augment is not None:
            image = self.augment(image)
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(self.labels[i])
        return image, label


MODELS = ("custom", "resnet")


def build_datasets(path, model, augment, splits=SPLITS):
    """Datasets for one configuration (protocol Section 3), keyed by split.

    model: "custom" (one channel, training mean/std) or "resnet" (3 channels,
    ImageNet mean/std; used by R1, R2 and S1). augment: True for C2 and R2.
    Statistics and fill come from the training split only. splits: which
    splits to read; training passes ("train", "val"), so the test images are
    not even read into memory.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    if not splits or any(s not in SPLITS for s in splits):
        raise ValueError(f"splits must be a non-empty subset of {SPLITS}, got {splits!r}")
    mean, std = train_mean_std(path)
    norm = NormaliseSingle(mean, std) if model == "custom" else ToImageNet()
    aug = augmentation(fill=mean) if augment else None
    return {s: PneumoniaDataset(path, s, augment=aug if s == "train" else None,
                                transform=norm)
            for s in splits}


def make_loader(dataset, batch_size, shuffle, seed, num_workers=0):
    """DataLoader whose shuffle order and augmentation draws repeat for a seed.

    The generator sets the shuffle order and, with num_workers > 0, each
    worker's torch seed (base_seed + worker_id, PyTorch 2.11 docs,
    "Randomness in multi-process data loading"). The draws therefore also
    depend on num_workers, which must be recorded. With num_workers = 0 the
    augmentation uses the main process's global generator: call
    torch.manual_seed(seed) first (protocol Section 4 sets all seeds).
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=generator, num_workers=num_workers)
