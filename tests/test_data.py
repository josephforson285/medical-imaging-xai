"""Tests for src/data.py: piece 1 (load and scale), piece 2 (normalisation),
piece 3 (augmentation and loaders).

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
REFERENCE_FILE = ROOT / "results/data_checks/split_counts.json"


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
    if not REFERENCE_FILE.exists():
        pytest.skip(f"{REFERENCE_FILE} not present")
    ref = json.loads(REFERENCE_FILE.read_text())["splits"][split][f"size_{size}"]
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


# --- Piece 3: augmentation and loaders ----------------------------------------
# Expected values are typed from docs/protocol.md (Section 3 and A2), not
# imported from src.data, so a changed constant in the code is caught.

from torchvision.transforms import v2

from src.data import augmentation, build_datasets, make_loader


def test_augmentation_settings_match_protocol():
    wrapper, jitter = augmentation(fill=0.57).transforms
    affine = wrapper.affine
    assert isinstance(affine, v2.RandomAffine) and isinstance(jitter, v2.ColorJitter)
    assert wrapper.fill == 0.57
    assert list(affine.degrees) == [-10, 10]
    assert tuple(affine.translate) == (0.05, 0.05)
    assert tuple(affine.scale) == (0.95, 1.05)
    assert affine.shear is None
    assert affine.interpolation == v2.InterpolationMode.BILINEAR
    assert tuple(jitter.brightness) == (0.9, 1.1)
    assert tuple(jitter.contrast) == (0.9, 1.1)
    assert jitter.saturation is None and jitter.hue is None


def test_no_flip_in_augmentation():
    names = [type(t).__name__ for t in augmentation(fill=0.5).transforms]
    assert not any("Flip" in n for n in names), names


def test_fill_value_is_used():
    torch.manual_seed(0)
    affine = augmentation(fill=0.3).transforms[0]
    # A constant image filled with the same constant stays constant: the fill
    # is exactly the given value and bilinear blending adds nothing else.
    out = torch.stack([affine(torch.full((1, 28, 28), 0.3)) for _ in range(50)])
    torch.testing.assert_close(out, torch.full_like(out, 0.3))
    # With a different fill, some pixels take the fill value.
    out = torch.stack([augmentation(fill=0.0).transforms[0](torch.ones(1, 28, 28)) for _ in range(50)])
    assert (out == 0).any()


def test_fill_edge_is_exact_blend():
    # A pixel a fraction m inside the image must be m*v + (1 - m)*fill.
    # m comes from transforming an all-ones image with fill 0 (same draw).
    t = augmentation(fill=0.6).transforms[0]
    t0 = augmentation(fill=0.0).transforms[0]
    for s in range(20):
        x = torch.rand(1, 28, 28, generator=torch.Generator().manual_seed(100 + s))
        torch.manual_seed(s)
        m = t0(torch.ones(1, 28, 28))
        torch.manual_seed(s)
        v = t0(x)  # m * v, the image part
        torch.manual_seed(s)
        out = t(x)
        torch.testing.assert_close(out, v + (1 - m) * 0.6, rtol=0, atol=1e-6)


def test_augmented_values_stay_in_unit_range():
    torch.manual_seed(0)
    aug = augmentation(fill=0.57)
    for x in (torch.ones(1, 28, 28), torch.zeros(1, 28, 28), torch.rand(1, 28, 28)):
        for _ in range(50):
            y = aug(x)
            assert y.shape == x.shape and y.dtype == torch.float32
            assert y.min() >= 0.0 and y.max() <= 1.0


def test_augmentation_refused_outside_train():
    path = need(28)
    for split in ("val", "test"):
        with pytest.raises(ValueError):
            PneumoniaDataset(path, split, augment=augmentation(fill=0.5))


@pytest.mark.parametrize("model, channels", [("custom", 1), ("resnet", 3)])
def test_build_datasets(model, channels):
    path = need(28)
    ds = build_datasets(path, model, augment=True)
    assert ds["train"].augment is not None
    assert ds["val"].augment is None and ds["test"].augment is None
    # fill is the training mean (A2)
    assert ds["train"].augment.transforms[0].fill == train_mean_std(path)[0]
    for split in SPLITS:
        image, _ = ds[split][0]
        assert image.shape == (channels, 28, 28)
    # val and test are deterministic; augmented train items vary
    torch.testing.assert_close(ds["val"][3][0], ds["val"][3][0])
    assert not torch.equal(ds["train"][3][0], ds["train"][3][0])
    assert build_datasets(path, model, augment=False)["train"].augment is None


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        build_datasets(need(28), "resnet18", augment=False)


def test_build_datasets_selected_splits_only(monkeypatch):
    # Training asks for train and val only: the test split must not be read.
    path = need(28)
    read = []
    original = data_module.load_split
    monkeypatch.setattr(data_module, "load_split",
                        lambda p, split: read.append(split) or original(p, split))
    ds = build_datasets(path, "custom", augment=True, splits=("train", "val"))
    assert set(ds) == {"train", "val"}
    assert "test" not in read
    assert ds["train"].augment is not None and ds["val"].augment is None
    for bad in ((), ("validation",)):
        with pytest.raises(ValueError):
            build_datasets(path, "custom", augment=False, splits=bad)


def first_batches(loader, n=2):
    it = iter(loader)
    return [next(it) for _ in range(n)]


def same(batches_a, batches_b):
    return all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(batches_a, batches_b))


def test_loader_reproducible_without_workers():
    train = build_datasets(need(28), "custom", augment=True)["train"]
    runs = []
    for _ in range(2):
        torch.manual_seed(1)
        runs.append(first_batches(make_loader(train, 16, shuffle=True, seed=1)))
    assert same(*runs)
    torch.manual_seed(2)
    assert not same(runs[0], first_batches(make_loader(train, 16, shuffle=True, seed=2)))


def test_loader_reproducible_with_workers():
    # With workers, the loader's seed alone fixes shuffle and augmentation,
    # whatever the main process's global seed is.
    train = build_datasets(need(28), "custom", augment=True)["train"]
    torch.manual_seed(10)
    a = first_batches(make_loader(train, 16, shuffle=True, seed=1, num_workers=2))
    torch.manual_seed(20)
    b = first_batches(make_loader(train, 16, shuffle=True, seed=1, num_workers=2))
    c = first_batches(make_loader(train, 16, shuffle=True, seed=2, num_workers=2))
    assert same(a, b)
    assert not same(a, c)


def test_unshuffled_val_loader_keeps_file_order():
    path = need(28)
    val = build_datasets(path, "custom", augment=False)["val"]
    labels = torch.cat([y for _, y in make_loader(val, 64, shuffle=False, seed=0)])
    np.testing.assert_array_equal(labels.numpy(), load_split(path, "val")[1])


def test_fill_on_fixed_shift_matches_slicing():
    # Independent of the wrapper: with the draw fixed to a 3-pixel shift to the
    # right (whole pixels, so no interpolation), columns 0-2 must hold the fill
    # and the rest the original columns 0..W-4.
    from src.data import RandomAffineFill
    t = RandomAffineFill(0.6, degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))
    t.affine.make_params = lambda flat: dict(angle=0.0, translate=(3, 0), scale=1.0, shear=(0.0, 0.0))
    x = torch.rand(1, 28, 28, generator=torch.Generator().manual_seed(0))
    y = t(x)
    # atol 1e-5: float32 rounding in (x - fill) + fill and in grid sampling
    # (observed up to 1.8e-6); one grey level is 1/255 = 0.004.
    torch.testing.assert_close(y[:, :, :3], torch.full((1, 28, 3), 0.6), rtol=0, atol=1e-5)
    torch.testing.assert_close(y[:, :, 3:], x[:, :, :-3], rtol=0, atol=1e-5)


def test_colour_jitter_effect_on_constant_image():
    # Contrast leaves a constant image unchanged (it blends with its own mean);
    # brightness multiplies by b in [0.9, 1.1]. So a constant c must stay
    # constant, within [0.9 c, 1.1 c], and the factors must vary.
    jitter = augmentation(fill=0.5).transforms[1]
    torch.manual_seed(0)
    factors = []
    for _ in range(200):
        y = jitter(torch.full((1, 8, 8), 0.5))
        assert torch.allclose(y, y.flatten()[0].expand_as(y))
        factors.append(y.flatten()[0].item() / 0.5)
    assert 0.9 - 1e-6 <= min(factors) and max(factors) <= 1.1 + 1e-6
    assert max(factors) - min(factors) > 0.15  # draws cover most of the range


@pytest.mark.parametrize("num_workers", [0, 2])
def test_epochs_differ_but_repeat_for_a_seed(num_workers):
    train = build_datasets(need(28), "custom", augment=True)["train"]

    def two_epochs():
        torch.manual_seed(3)
        loader = make_loader(train, 16, shuffle=True, seed=3, num_workers=num_workers)
        return [first_batches(loader, 1) for _ in range(2)]

    run1, run2 = two_epochs(), two_epochs()
    assert not same(run1[0], run1[1])                  # epoch 2 != epoch 1
    assert same(run1[0], run2[0]) and same(run1[1], run2[1])  # whole run repeats


@pytest.mark.parametrize("model, channels", [("custom", 1), ("resnet", 3)])
def test_build_datasets_224(model, channels):
    ds = build_datasets(need(224), model, augment=True)
    for split in SPLITS:
        image, label = ds[split][0]
        assert image.shape == (channels, 224, 224) and image.dtype == torch.float32
        assert label.dtype == torch.float32


# --- published counts (independent of any file we generated) -----------------

@pytest.mark.parametrize("size", [28, 224])
def test_counts_match_published(size):
    # Split sizes: MedMNIST v2 dataset description and MedMNIST+ (reading notes,
    # entries 1 and 5). Train + val = Kermany's training set, 3,883 pneumonia / 1,349
    # normal; test = Kermany's test set, 390 / 234 (Cell 172, p. 1127; entry 2).
    path = need(size)
    labels = {s: load_split(path, s)[1] for s in SPLITS}
    assert [len(labels[s]) for s in SPLITS] == [4708, 524, 624]
    train_val = np.concatenate([labels["train"], labels["val"]])
    assert int((train_val == 1).sum()) == 3883 and int((train_val == 0).sum()) == 1349
    assert int((labels["test"] == 1).sum()) == 390 and int((labels["test"] == 0).sum()) == 234
