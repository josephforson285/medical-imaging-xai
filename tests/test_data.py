"""Tests for src/data.py, piece 1 (load and scale).

Reference values come from results/data_checks/split_counts.json, written by
scripts/check_splits.py (separate code, checked against published counts).
Tests that need the data files are skipped when data/ is missing.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data import SPLITS, PneumoniaDataset, load_split, to_unit_range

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
