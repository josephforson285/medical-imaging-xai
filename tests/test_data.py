"""Tests for src/data.py: piece 1 (load and scale), piece 2 (normalisation).

Reference values come from results/data_checks/split_counts.json, written by
scripts/check_splits.py (separate code, checked against published counts).
Tests that need the data files are skipped when data/ is missing.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import src.data as data_module
from src.data import (
    IMAGENET_MEAN, IMAGENET_STD, SPLITS, NormaliseSingle, PneumoniaDataset, ToImageNet,
    load_split, to_unit_range, train_mean_std,
)
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
FILES = {28: ROOT / "data/pneumoniamnist.npz", 224: ROOT / "data/pneumoniamnist_224.npz"}
REFERENCE = json.loads((ROOT / "results/data_checks/split_counts.json").read_text())["splits"]


def need(size):
    if not FILES[size].exists():
        pytest.skip(f"{FILES[size]} not present")
    return FILES[size]


# --- no data needed --------------------------------------------------------

def test_scaling_endpoints_and_dtype():
    x = np.array([[0, 51, 255]], dtype=np.uint8)
    y = to_unit_range(x)
    assert y.dtype == np.float32
    np.testing.assert_allclose(y, [[0.0, 0.2, 1.0]], rtol=0, atol=1e-7)


def test_scaling_rejects_non_uint8():
    # Scaling twice (float input) would silently give values near 0.
    with pytest.raises(TypeError):
        to_unit_range(np.zeros((2, 2), dtype=np.float32))


def test_unknown_split_rejected():
    with pytest.raises(ValueError):
        load_split(FILES[28], "validation")


# --- with data ---------------------------------------------------------------

@pytest.mark.parametrize("size", [28, 224])
@pytest.mark.parametrize("split", SPLITS)
def test_counts_match_reference(size, split):
    images, labels = load_split(need(size), split)
    ref = REFERENCE[split][f"size_{size}"]
    assert len(images) == len(labels) == ref["n"]
    assert list(images.shape[1:]) == ref["image_shape"]
    assert labels.dtype == np.float32 and labels.ndim == 1
    assert set(np.unique(labels)) <= {0.0, 1.0}
    assert int((labels == 0).sum()) == ref["counts"]["normal"]
    assert int((labels == 1).sum()) == ref["counts"]["pneumonia"]


@pytest.mark.parametrize("size", [28, 224])
def test_items_are_scaled_copies_of_raw_pixels(size):
    path = need(size)
    ds = PneumoniaDataset(path, "train")
    raw_images, raw_labels = load_split(path, "train")
    for i in (0, 1, len(ds) - 1):
        image, label = ds[i]
        assert image.dtype == torch.float32 and image.shape == (1, size, size)
        assert 0.0 <= image.min() and image.max() <= 1.0
        expected = torch.from_numpy(raw_images[i].astype(np.float32) / 255.0)
        assert torch.equal(image[0], expected)
        assert label.dtype == torch.float32 and label.shape == ()
        assert label.item() == raw_labels[i]


def test_dataset_keeps_uint8_in_memory():
    ds = PneumoniaDataset(need(28), "val")
    assert ds.images.dtype == np.uint8


# --- Piece 2: normalisation ---------------------------------------------------

def histogram_mean_std(images):
    """Reference by a different method: pixel histogram, then weighted moments."""
    counts = np.bincount(images.ravel(), minlength=256).astype(np.float64)
    values = np.arange(256) / 255.0
    mean = (counts * values).sum() / counts.sum()
    var = (counts * (values - mean) ** 2).sum() / counts.sum()
    return mean, var ** 0.5


@pytest.mark.parametrize("size", [28, 224])
def test_train_stats_match_histogram_reference(size):
    path = need(size)
    mean, std = train_mean_std(path)
    ref_mean, ref_std = histogram_mean_std(load_split(path, "train")[0])
    assert mean == pytest.approx(ref_mean, rel=1e-12)
    assert std == pytest.approx(ref_std, rel=1e-12)


def test_train_stats_match_torch_reference():
    path = need(28)
    x = torch.from_numpy(load_split(path, "train")[0]).double() / 255
    std_ref, mean_ref = torch.std_mean(x, correction=0)
    mean, std = train_mean_std(path)
    assert mean == pytest.approx(mean_ref.item(), rel=1e-12)
    assert std == pytest.approx(std_ref.item(), rel=1e-12)


def test_train_stats_read_train_split_only(monkeypatch):
    path = need(28)
    seen = []
    real = data_module.load_split

    def spy(p, split):
        seen.append(split)
        return real(p, split)

    monkeypatch.setattr(data_module, "load_split", spy)
    train_mean_std(path)
    assert seen == ["train"]


def test_train_stats_differ_from_all_splits():
    # Shows the train-only rule is visible in the numbers: pooling all splits
    # would give different statistics.
    path = need(28)
    pooled = np.concatenate([load_split(path, s)[0] for s in SPLITS])
    assert train_mean_std(path) != pytest.approx(histogram_mean_std(pooled), rel=1e-6)


def test_normalised_train_set_has_mean_0_std_1():
    path = need(28)
    norm = NormaliseSingle(*train_mean_std(path))
    ds = PneumoniaDataset(path, "train", transform=norm)
    x = torch.stack([ds[i][0] for i in range(len(ds))]).double()
    assert x.mean().item() == pytest.approx(0.0, abs=1e-6)
    assert x.std(correction=0).item() == pytest.approx(1.0, abs=1e-6)


def test_val_uses_training_statistics():
    path = need(28)
    mean, std = train_mean_std(path)
    ds = PneumoniaDataset(path, "val", transform=NormaliseSingle(mean, std))
    raw = torch.from_numpy(load_split(path, "val")[0][0].astype(np.float32) / 255)
    torch.testing.assert_close(ds[0][0][0], (raw - mean) / std)


def test_imagenet_matches_torchvision_normalize():
    x = torch.rand(1, 224, 224)
    expected = TF.normalize(x.repeat(3, 1, 1), mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))
    out = ToImageNet()(x)
    assert out.shape == (3, 224, 224)
    torch.testing.assert_close(out, expected)


def test_imagenet_channels_differ_only_by_their_statistics():
    # All three channels come from the same grey image.
    x = torch.rand(1, 8, 8)
    out = ToImageNet()(x)
    for c in range(3):
        torch.testing.assert_close(out[c] * IMAGENET_STD[c] + IMAGENET_MEAN[c], x[0])


def test_imagenet_rejects_three_channel_input():
    with pytest.raises(ValueError):
        ToImageNet()(torch.rand(3, 8, 8))


def test_imagenet_constants_match_torchvision_weights():
    # Independent source: the preprocessing torchvision ships with the weights
    # we use (no download needed for transforms()).
    from torchvision.models import ResNet18_Weights
    t = ResNet18_Weights.IMAGENET1K_V1.transforms()
    assert tuple(t.mean) == IMAGENET_MEAN
    assert tuple(t.std) == IMAGENET_STD
