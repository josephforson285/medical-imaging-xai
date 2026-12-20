"""Tests for src/gradcam.py (protocol Section 8, amendment A8).

References that do not use src/gradcam.py:
- closed form: both models end in global average pooling and a linear layer,
  so s = sign * (sum_k w_k mean(A_k) + b), ds/dA_kij = sign * w_k / 49,
  alpha_k = sign * w_k / 49 and L = ReLU(sign * sum_k w_k A_k / 49) (CAM),
  computed with no autograd from a separate forward pass;
- finite differences, for a toy network whose head is non-linear, so the
  gradient varies over positions and the mean over positions matters;
- a NumPy bilinear resize written from the half-pixel definition;
- the border rule of A8 applied pixel by pixel with exact fractions;
- hand-worked cases (border shares, mean maps);
- scipy.stats.spearmanr and rankdata, scikit-learn's confusion_matrix, hand
  values of Spearman's rho, and A8's selection procedure replayed step by step;
- for side_changes: brute force with Python floats (exact float64), cells(),
  and a constructed case where a float32 comparison gives the wrong answer;
- on a CUDA GPU (Kaggle only; skipped elsewhere): a no_grad forward pass
  (bit for bit), a repeated run, and the same computation on the CPU;
- for re-initialisation: theory (Kaiming-normal standard deviation with fan_out,
  mean 0, normal kurtosis), torch's own nn.Linear constructor, exact BatchNorm
  values, and bit-identical comparison of the blocks not yet re-initialised.
"""

import copy
import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn

import scipy.stats
from sklearn.metrics import confusion_matrix

from src.gradcam import (
    CELLS, DISPLAY_PER_CELL, DISPLAY_SEED, average_ranks, border_mask, border_share,
    cascade, cells, gradcam, mean_map, normalise_sum1, randomisation_blocks,
    reinit_block, scale_for_display, select_display, side_changes, spearman, state_dict_sha256, summarise_similarity,
    uniform_border_share, upsample,
)
from src.models import CustomCNN, gradcam_target, resnet18


def make_model(kind, dtype=torch.float64):
    """Random model in eval mode, with BatchNorm statistics and affine terms
    moved away from their initial values, so eval mode is not an identity."""
    torch.manual_seed(0)
    model = CustomCNN() if kind == "custom" else resnet18(pretrained=False)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.running_mean.uniform_(-0.2, 0.2)
                m.running_var.uniform_(0.5, 1.5)
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.2, 0.2)
    return model.to(dtype).eval()


def make_input(kind, n, dtype=torch.float64, seed=1):
    g = torch.Generator().manual_seed(seed)
    channels = 1 if kind == "custom" else 3
    return torch.randn(n, channels, 224, 224, generator=g, dtype=dtype)


def features_by_hand(model, x):
    """Target-layer output by calling the modules directly (no hooks)."""
    with torch.no_grad():
        if isinstance(model, CustomCNN):
            return model.stages(x)
        h = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        return model.layer4(model.layer3(model.layer2(model.layer1(h))))


def cam_by_hand(model, x, positive):
    """L = ReLU(sign * sum_k w_k A_k / 49) for a GAP + linear head."""
    A = features_by_hand(model, x)
    w = model.fc.weight.detach()[0]                       # (K,)
    sign = torch.where(torch.as_tensor(positive), 1.0, -1.0).to(A.dtype)
    pre = torch.einsum("k,bkij->bij", w, A) / (A.shape[2] * A.shape[3])
    return torch.relu(sign[:, None, None] * pre), pre


KINDS = ["custom", "resnet"]


# --- against the closed form (CAM) -------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_matches_cam_closed_form_float64(kind):
    model, x = make_model(kind), make_input(kind, 3)
    positive = torch.tensor([True, False, True])
    maps, z = gradcam(model, x, positive)
    expected, _ = cam_by_hand(model, x, positive)
    assert maps.shape == (3, 7, 7)
    assert maps.dtype == torch.float64
    torch.testing.assert_close(maps, expected, rtol=1e-10, atol=1e-12)
    assert (maps > 0).any()                               # not trivially zero


@pytest.mark.parametrize("kind", KINDS)
def test_matches_cam_closed_form_float32(kind):
    model, x = make_model(kind, torch.float32), make_input(kind, 2, torch.float32)
    positive = torch.tensor([False, True])
    maps, _ = gradcam(model, x, positive)
    expected, _ = cam_by_hand(model, x, positive)
    scale = expected.abs().max()
    torch.testing.assert_close(maps, expected, rtol=1e-4, atol=1e-5 * scale)


@pytest.mark.parametrize("kind", KINDS)
def test_both_classes_split_the_signed_map(kind):
    # Pneumonia map ReLU(M) and normal map ReLU(-M) of the same image: their
    # difference is M, and they never both exceed 0 at a position.
    model, x = make_model(kind), make_input(kind, 2)
    pos, _ = gradcam(model, x, torch.tensor([True, True]))
    neg, _ = gradcam(model, x, torch.tensor([False, False]))
    _, pre = cam_by_hand(model, x, [True, True])
    torch.testing.assert_close(pos - neg, pre, rtol=1e-10, atol=1e-12)
    assert torch.all(pos * neg == 0)
    assert (pos > 0).any() and (neg > 0).any()


@pytest.mark.parametrize("kind", KINDS)
def test_logits_are_the_models_output(kind):
    model, x = make_model(kind), make_input(kind, 3)
    _, z = gradcam(model, x, torch.tensor([True, False, False]))
    with torch.no_grad():
        expected = model(x)[:, 0]
    assert z.shape == (3,)
    torch.testing.assert_close(z, expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", KINDS)
def test_batch_gives_each_images_own_map(kind):
    model, x = make_model(kind), make_input(kind, 4)
    positive = torch.tensor([True, False, False, True])
    maps, z = gradcam(model, x, positive)
    for i in range(4):
        m_i, z_i = gradcam(model, x[i:i + 1], positive[i:i + 1])
        torch.testing.assert_close(maps[i:i + 1], m_i, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(z[i:i + 1], z_i, rtol=1e-10, atol=1e-12)


# --- toy network with a non-linear head, against finite differences ----------

class Toy(nn.Module):
    """body (conv, ReLU) -> A (3 x 5 x 5) -> head: 1x1 conv, tanh, squared
    mean per channel, linear. ds/dA varies over positions."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(1, 3, 3, padding=1), nn.ReLU())
        self.mix = nn.Conv2d(3, 2, 1)
        self.fc = nn.Linear(2, 1)

    def head(self, A):
        return self.fc(torch.tanh(self.mix(A)).pow(2).mean(dim=(2, 3)))

    def forward(self, x):
        return self.head(self.body(x))


def test_toy_matches_finite_differences():
    torch.manual_seed(3)
    model = Toy().double().eval()
    x = torch.randn(2, 1, 5, 5, dtype=torch.float64)
    positive = torch.tensor([True, False])
    maps, z = gradcam(model, x, positive, target=model.body)

    eps = 1e-6
    with torch.no_grad():
        A = model.body(x)
        for b in range(2):
            sign = 1.0 if positive[b] else -1.0
            grad = torch.zeros_like(A[b])
            for idx in torch.cartesian_prod(*(torch.arange(n) for n in A[b].shape)):
                k, i, j = idx.tolist()
                up, down = A[b:b + 1].clone(), A[b:b + 1].clone()
                up[0, k, i, j] += eps
                down[0, k, i, j] -= eps
                grad[k, i, j] = sign * (model.head(up) - model.head(down)).item() / (2 * eps)
            assert grad.std(dim=(1, 2)).min() > 1e-6       # really varies over positions
            alpha = grad.mean(dim=(1, 2))
            expected = torch.relu(torch.einsum("k,kij->ij", alpha, A[b]))
            torch.testing.assert_close(maps[b], expected, rtol=1e-6, atol=1e-9)
    assert maps.shape == (2, 5, 5)


# --- no side effects, and refusals --------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_no_side_effects(kind):
    model, x = make_model(kind, torch.float32), make_input(kind, 2, torch.float32)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    flags = [p.requires_grad for p in model.parameters()]
    maps, z = gradcam(model, x, torch.tensor([True, False]))
    assert not maps.requires_grad and not z.requires_grad
    assert all(p.grad is None for p in model.parameters())
    assert [p.requires_grad for p in model.parameters()] == flags
    assert not model.training
    assert len(gradcam_target(model)._forward_hooks) == 0
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_hook_removed_when_forward_fails():
    model = make_model("custom", torch.float32)
    with pytest.raises(RuntimeError):
        gradcam(model, torch.zeros(1, 3, 224, 224), torch.tensor([True]))  # 3 channels
    assert len(gradcam_target(model)._forward_hooks) == 0


def test_refuses_train_mode():
    model = make_model("custom", torch.float32).train()
    with pytest.raises(ValueError, match="eval mode"):
        gradcam(model, make_input("custom", 1, torch.float32), torch.tensor([True]))


def test_refuses_wrong_positive_shape():
    model = make_model("custom", torch.float32)
    with pytest.raises(ValueError, match="positive"):
        gradcam(model, make_input("custom", 2, torch.float32), torch.tensor([True]))


def test_works_under_strict_mode():
    from src.repro import check_strict_mode, set_deterministic
    saved = (torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    set_deterministic()
    try:
        check_strict_mode("cpu")
        model, x = make_model("custom", torch.float32), make_input("custom", 1, torch.float32)
        maps, _ = gradcam(model, x, torch.tensor([True]))
        assert maps.shape == (1, 7, 7)
    finally:
        torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[2], saved[3]


# === Piece 2: upsampling, normalisation, border share, display =================

def bilinear_weights(n_in, n_out):
    """(n_out, n_in) weights of half-pixel bilinear resizing: output pixel d
    sits at input position (d + 0.5) n_in / n_out - 0.5, clamped to [0, n_in - 1],
    and mixes the two nearest input cells linearly."""
    W = np.zeros((n_out, n_in))
    for d in range(n_out):
        src = min(max((d + 0.5) * n_in / n_out - 0.5, 0.0), n_in - 1)
        i0 = int(np.floor(src))
        i1 = min(i0 + 1, n_in - 1)
        lam = src - i0
        W[d, i0] += 1 - lam
        W[d, i1] += lam
    return W


def random_maps(n, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 7, 7, generator=g, dtype=dtype)


def test_upsample_matches_numpy_bilinear():
    maps = random_maps(3)
    W = bilinear_weights(7, 224)
    expected = np.stack([W @ m @ W.T for m in maps.numpy()])
    out = upsample(maps)
    assert out.shape == (3, 224, 224) and out.dtype == torch.float64
    np.testing.assert_allclose(out.numpy(), expected, rtol=0, atol=1e-12)
    out32 = upsample(maps.float())
    np.testing.assert_allclose(out32.numpy(), expected, rtol=0, atol=1e-6)


def test_upsample_outer_16_pixels_repeat_edge_cells():
    maps = random_maps(1)
    out = upsample(maps)[0]
    assert torch.all(out[:16, :16] == maps[0, 0, 0])         # corners: exactly the cell
    assert torch.all(out[:16, -16:] == maps[0, 0, -1])
    assert torch.all(out[-16:, :16] == maps[0, -1, 0])
    assert torch.all(out[-16:, -16:] == maps[0, -1, -1])
    assert torch.all(out[:16] == out[0])                     # rows 0..15 repeat row 0
    assert torch.all(out[-16:] == out[-1])
    assert not torch.equal(out[16], out[15])                 # pixel 16 already blends


@pytest.mark.parametrize("c", [1, 2, 3, 4, 5])
def test_upsample_inner_cell_centred_on_its_block(c):
    # One inner cell set to 1: along each axis the profile is 1 - |position - c|,
    # symmetric about pixel 32c + 15.5, the centre of the cell's 32-pixel block.
    maps = torch.zeros(1, 7, 7, dtype=torch.float64)
    maps[0, c, c] = 1.0
    row = upsample(maps)[0, 32 * c + 16]
    for k in range(32):
        assert row[32 * c + 15 - k].item() == pytest.approx(row[32 * c + 16 + k].item(), abs=1e-15)
    # pixels 32c + 15 and 32c + 16 sit 1/64 of a cell either side of the centre;
    # the row 32c + 16 is itself 1/64 off, so each weight is (1 - 1/64)^2
    assert row[32 * c + 15].item() == pytest.approx((1 - 1 / 64) ** 2, abs=1e-15)
    assert row[32 * c + 16].item() == pytest.approx((1 - 1 / 64) ** 2, abs=1e-15)
    # support ends 1 cell from the centre: pixel 32c - 17 is at c - 1 - 1/64
    assert row[32 * c - 17].item() == 0 and row[32 * c + 48].item() == 0
    assert row[32 * c - 16].item() > 0 and row[32 * c + 47].item() > 0


def test_upsample_keeps_zero_and_sign():
    maps = random_maps(2)
    maps[1] = 0
    out = upsample(maps)
    assert torch.all(out[1] == 0)
    assert torch.all(out[0] >= 0) and out[0].sum() > 0


def test_uniform_map_stays_uniform():
    out = upsample(torch.full((1, 7, 7), 0.3, dtype=torch.float64))
    torch.testing.assert_close(out, torch.full((1, 224, 224), 0.3, dtype=torch.float64))


def border_mask_brute_force(size=224):
    """A8 wording, pixel by pixel: the pixel's centre lies in the outer 10 %
    of the width or of the height."""
    def outer(i):
        f = Fraction(2 * i + 1, 2 * size)   # centre as a fraction of the side
        return f < Fraction(1, 10) or f > Fraction(9, 10)
    return np.array([[outer(r) or outer(c) for c in range(size)] for r in range(size)])


def test_border_mask_matches_brute_force_and_hand_counts():
    mask = border_mask()
    assert mask.shape == (224, 224) and mask.dtype == torch.bool
    assert np.array_equal(mask.numpy(), border_mask_brute_force())
    mid = mask[112]                         # a middle row: 22 border pixels per side
    assert mid[:22].all() and not mid[22:202].any() and mid[202:].all()
    assert int(mask.sum()) == 224 ** 2 - 180 ** 2 == 17776


def test_uniform_reference_is_exact():
    ref = uniform_border_share(border_mask())
    assert ref == pytest.approx(1 - (180 / 224) ** 2, abs=1e-15)
    assert ref == float(Fraction(17776, 50176))
    assert round(ref, 4) == 0.3543
    norm, _ = normalise_sum1(torch.ones(1, 224, 224))
    assert border_share(norm, border_mask())[0].item() == pytest.approx(ref, abs=1e-14)


def test_border_share_hand_cases():
    mask = border_mask()
    maps = torch.zeros(3, 224, 224, dtype=torch.float64)
    maps[0, 100:120, 100:120] = 1.0                  # centre only
    maps[1, 0, :] = 2.0                              # top row only
    maps[2, 5, 5], maps[2, 112, 112] = 1.0, 3.0      # 1 in border, 3 inside
    norm, defined = normalise_sum1(maps)
    share = border_share(norm, mask)
    assert defined.all()
    torch.testing.assert_close(share, torch.tensor([0.0, 1.0, 0.25], dtype=torch.float64))


def test_border_share_scale_invariant():
    maps = upsample(random_maps(2))
    a, _ = normalise_sum1(maps)
    b, _ = normalise_sum1(maps * 37.5)
    torch.testing.assert_close(border_share(a, border_mask()), border_share(b, border_mask()))


def test_normalise_sums_to_one_and_marks_zero_maps():
    maps = upsample(random_maps(3, dtype=torch.float32))
    maps[1] = 0
    norm, defined = normalise_sum1(maps)
    assert norm.dtype == torch.float64
    assert defined.tolist() == [True, False, True]
    sums = norm[defined].sum(dim=(1, 2))
    torch.testing.assert_close(sums, torch.ones(2, dtype=torch.float64), rtol=0, atol=1e-12)
    assert torch.isnan(norm[1]).all()
    assert torch.isnan(border_share(norm, border_mask())[1])
    np.testing.assert_allclose(norm[0].numpy(), (maps[0].double() / maps[0].double().sum()).numpy(),
                               rtol=1e-12)


@pytest.mark.parametrize("bad", ["negative", "nan", "inf", "dims"])
def test_maps_checked(bad):
    maps = random_maps(2)
    if bad == "negative":
        maps[0, 3, 3] = -1e-9
    elif bad == "nan":
        maps[1, 0, 0] = float("nan")
    elif bad == "inf":
        maps[1, 0, 0] = float("inf")
    else:
        maps = maps[0]
    for f in (upsample, normalise_sum1, scale_for_display):
        with pytest.raises(ValueError):
            f(maps)


def test_mean_map_hand_case():
    maps = torch.zeros(4, 2, 2, dtype=torch.float64)
    maps[0] = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    maps[1] = torch.tensor([[1.0, 1.0], [1.0, 1.0]])   # sum-1: all 0.25
    maps[3] = torch.tensor([[0.0, 0.0], [0.0, 5.0]])   # sum-1: 1 at (1, 1); map 2 is zero
    norm, defined = normalise_sum1(maps)
    m, n_used, n_zero = mean_map(norm, defined, torch.tensor([True, True, True, False]))
    torch.testing.assert_close(m, torch.tensor([[0.625, 0.125], [0.125, 0.125]], dtype=torch.float64))
    assert (n_used, n_zero) == (2, 1)
    m, n_used, n_zero = mean_map(norm, defined, torch.tensor([False, False, True, True]))
    torch.testing.assert_close(m, torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=torch.float64))
    assert (n_used, n_zero) == (1, 1)
    assert mean_map(norm, defined, torch.tensor([False, False, True, False])) == (None, 0, 1)
    # the zero map 2 is outside this selection, so none is left out
    m, n_used, n_zero = mean_map(norm, defined, torch.tensor([True, True, False, False]))
    torch.testing.assert_close(m, torch.tensor([[0.625, 0.125], [0.125, 0.125]], dtype=torch.float64))
    assert (n_used, n_zero) == (2, 0)


def test_scale_for_display():
    maps = random_maps(3)
    maps[2] = 0
    original = maps.clone()
    scaled, blank = scale_for_display(maps)
    assert torch.equal(maps, original)
    assert blank.tolist() == [False, False, True]
    for i in range(2):
        assert scaled[i].max() == 1.0
        torch.testing.assert_close(scaled[i], maps[i] / maps[i].max(), rtol=0, atol=0)
    assert torch.all(scaled[2] == 0)


# === Piece 3: Spearman, cells, displayed images ================================

def gradcam_like(n, seed, zero_share=0.5):
    """(n, 7, 7) maps >= 0 with many exact zeros (ties), as after the ReLU,
    plus a few rounded values (more ties)."""
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(n, 7, 7))
    m[rng.random((n, 7, 7)) < zero_share] = 0
    m = np.maximum(m, 0)
    m[:, 0, :3] = np.round(m[:, 0, :3], 1)
    return m


def test_average_ranks_against_scipy_and_hand():
    assert average_ranks(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [3.5, 1.0, 3.5, 2.0]
    assert average_ranks(np.array([0.0, 0.0, 0.0])).tolist() == [2.0, 2.0, 2.0]
    for x in gradcam_like(20, 0).reshape(20, -1):
        np.testing.assert_array_equal(average_ranks(x), scipy.stats.rankdata(x, method="average"))


def test_spearman_hand_values():
    # no ties: rho = 1 - 6 sum d^2 / (n (n^2 - 1)) = 1 - 6 * 2 / 60 = 0.8
    assert spearman([[1, 2, 3, 4]], [[1, 3, 2, 4]])[0] == pytest.approx(0.8, abs=1e-15)
    # ties: ranks (1, 2.5, 2.5, 4) and (1, 4, 2.5, 2.5); centred (-1.5, 0, 0, 1.5) and
    # (-1.5, 1.5, 0, 0): 2.25 / sqrt(4.5 * 4.5) = 0.5
    assert spearman([[1, 2, 2, 3]], [[1, 3, 2, 2]])[0] == pytest.approx(0.5, abs=1e-15)
    x = gradcam_like(1, 1)
    assert spearman(x, x)[0] == 1.0
    assert spearman(x, -x)[0] == -1.0
    assert spearman(x, np.exp(3 * x))[0] == 1.0          # rank based: monotone maps agree


def test_spearman_matches_scipy_with_ties():
    a, b = gradcam_like(200, 2), gradcam_like(200, 3)
    b[:50] = a[:50] * 2 + gradcam_like(50, 4, zero_share=0.8)   # related pairs too
    rho = spearman(a, b)
    expected = [scipy.stats.spearmanr(x.ravel(), y.ravel()).statistic for x, y in zip(a, b)]
    assert not np.isnan(rho).any()
    np.testing.assert_allclose(rho, expected, rtol=0, atol=1e-12)
    assert np.all(np.abs(rho) <= 1)
    assert rho[:50].mean() > 0.5 and abs(rho[50:].mean()) < 0.1
    np.testing.assert_array_equal(spearman(b, a), rho)        # symmetric


@pytest.mark.parametrize("case", ["constant", "all_zero", "nan", "inf", "-inf"])
@pytest.mark.parametrize("side", [0, 1])
def test_spearman_undefined(case, side):
    a, b = gradcam_like(3, 5), gradcam_like(3, 6)
    bad = (a, b)[side]
    if case == "constant":
        bad[1] = 0.7
    elif case == "all_zero":
        bad[1] = 0
    else:
        bad[1, 2, 2] = {"nan": np.nan, "inf": np.inf, "-inf": -np.inf}[case]
    with warnings.catch_warnings():
        warnings.simplefilter("error")        # undefined by rule, not by computing 0/0
        rho = spearman(a, b)
    assert np.isnan(rho[1])
    assert not np.isnan(rho[[0, 2]]).any()
    if case == "nan" or case in ("constant", "all_zero"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # scipy warns on constant input
            assert np.isnan(scipy.stats.spearmanr(a[1].ravel(), b[1].ravel()).statistic)
    else:
        # A8 differs from scipy here: scipy ranks inf as a value and returns a number
        assert not np.isnan(scipy.stats.spearmanr(a[1].ravel(), b[1].ravel()).statistic)


def test_spearman_accepts_torch_maps_and_checks_shapes():
    a, b = torch.rand(2, 7, 7), torch.rand(2, 7, 7)
    np.testing.assert_allclose(spearman(a, b), spearman(a.numpy(), b.numpy()))
    with pytest.raises(ValueError):
        spearman(np.zeros((2, 7, 7)), np.zeros((3, 7, 7)))
    with pytest.raises(ValueError):
        spearman(np.zeros(49), np.zeros(49))


def test_summarise_similarity():
    s = summarise_similarity([0.5, np.nan, -0.2, 0.9])
    assert s == {"n_defined": 3, "n_undefined": 1, "median": 0.5, "min": -0.2, "max": 0.9}
    assert summarise_similarity([0.1, 0.3, np.nan, 0.6, 0.2])["median"] == pytest.approx(0.25)
    assert summarise_similarity([np.nan, np.nan]) == {
        "n_defined": 0, "n_undefined": 2, "median": None, "min": None, "max": None}


def test_cells_hand_case_and_tie_at_threshold():
    y = np.array([1, 1, 0, 0, 1, 0])
    z = np.array([2.0, 0.5, 0.5, -1.0, -3.0, 0.49])
    c = cells(y, z, 0.5)                         # z == t counts as pneumonia (A7)
    assert list(c) == list(CELLS)
    assert {k: v.tolist() for k, v in c.items()} == {
        "TP": [0, 1], "TN": [3, 5], "FP": [2], "FN": [4]}


def test_cells_match_sklearn_confusion_matrix():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 624)
    z = rng.normal(size=624) + 1.5 * y
    t = 0.3
    c = cells(y, z, t)
    tn, fp, fn, tp = confusion_matrix(y, (z >= t).astype(int), labels=[0, 1]).ravel()
    assert [len(c[k]) for k in CELLS] == [tp, tn, fp, fn]
    together = np.concatenate([c[k] for k in CELLS])
    assert np.array_equal(np.sort(together), np.arange(624))     # a partition
    assert all(np.all(np.diff(c[k]) > 0) for k in CELLS)          # sorted
    assert np.all(y[c["TP"]] == 1) and np.all(z[c["TP"]] >= t)
    assert np.all(y[c["FN"]] == 1) and np.all(z[c["FN"]] < t)


@pytest.mark.parametrize("bad", ["label2", "shape", "nan_z", "nan_t", "2d"])
def test_cells_refuses_bad_input(bad):
    y, z, t = np.array([0, 1, 1]), np.array([0.1, 0.2, 0.3]), 0.0
    if bad == "label2":
        y = np.array([0, 2, 1])
    elif bad == "shape":
        z = z[:2]
    elif bad == "nan_z":
        z = np.array([0.1, np.nan, 0.3])
    elif bad == "nan_t":
        t = np.nan
    else:
        y, z = y[None], z[None]
    with pytest.raises(ValueError):
        cells(y, z, t)


def test_display_constants_from_a8():
    assert CELLS == ("TP", "TN", "FP", "FN")
    assert DISPLAY_SEED == 20261221 and DISPLAY_PER_CELL == 8


def test_select_display_replays_a8_step_by_step():
    # TP has 3 images: all are taken, but choice still consumes random state
    c = {"TP": np.array([40, 5, 17]), "TN": np.arange(100, 120),
         "FP": np.arange(200, 209), "FN": np.array([], dtype=np.int64)}
    rng = np.random.default_rng(20261221)
    expected = {}
    for name in ("TP", "TN", "FP", "FN"):
        pop = np.sort(c[name])
        expected[name] = np.sort(rng.choice(pop, size=min(8, len(pop)), replace=False))
    got = select_display(c)
    assert list(got) == ["TP", "TN", "FP", "FN"]
    for name in expected:
        np.testing.assert_array_equal(got[name], expected[name])
    assert got["TP"].tolist() == [5, 17, 40] and got["FN"].size == 0
    # skipping the call for a full cell would change the later cells
    rng2 = np.random.default_rng(20261221)
    assert not np.array_equal(np.sort(rng2.choice(np.arange(100, 120), 8, replace=False)),
                              got["TN"])


def test_select_display_properties():
    rng = np.random.default_rng(11)
    perm = rng.permutation(624)
    c = {"TP": np.sort(perm[:350]), "TN": np.sort(perm[350:520]),
         "FP": np.sort(perm[520:620]), "FN": np.sort(perm[620:])}
    got = select_display(c)
    for name in CELLS:
        assert len(got[name]) == min(8, len(c[name]))
        assert np.all(np.diff(got[name]) > 0)                 # ascending, distinct
        assert np.isin(got[name], c[name]).all()
    np.testing.assert_array_equal(got["FN"], c["FN"])
    again = select_display(c)
    assert all(np.array_equal(got[k], again[k]) for k in CELLS)
    other = select_display(c, seed=1)
    assert not all(np.array_equal(got[k], other[k]) for k in CELLS)
    shuffled = {k: rng.permutation(v) for k, v in c.items()}  # input order does not matter
    assert all(np.array_equal(got[k], select_display(shuffled)[k]) for k in CELLS)


def test_select_display_known_answer():
    """Fixed answer computed with NumPy 2.5.5 (laptop): the Kaggle suite
    (NumPy 2.1.3) passing this shows both versions draw the same images."""
    c = {"TP": np.arange(0, 624, 4), "TN": np.arange(1, 624, 4),
         "FP": np.arange(2, 624, 4), "FN": np.array([3, 7, 11])}
    got = {k: v.tolist() for k, v in select_display(c).items()}
    assert got == {"TP": [100, 124, 288, 368, 476, 500, 520, 536],
                   "TN": [121, 201, 257, 289, 345, 449, 541, 545],
                   "FP": [42, 90, 94, 122, 182, 482, 522, 534],
                   "FN": [3, 7, 11]}


# === Piece 4: cascading re-initialisation =====================================

A8_BLOCKS = {   # typed from A8
    "custom": ["fc", "stages[5]", "stages[4]", "stages[3]", "stages[2]", "stages[1]", "stages[0]"],
    "resnet": ["fc", "layer4", "layer3", "layer2", "layer1", "stem"],
}


def trained_like(kind, seed=0):
    """A model whose every parameter and buffer differs from initial values,
    standing in for a trained one."""
    torch.manual_seed(seed)
    model = CustomCNN() if kind == "custom" else resnet18(pretrained=False)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p) + 0.01)
        for name, b in model.named_buffers():
            if name.endswith("num_batches_tracked"):
                b.fill_(1234)
            else:
                b.add_(0.1 * torch.rand_like(b) + 0.05)
    return model.eval()


def block_state(modules):
    """name -> tensor for every parameter and buffer of a block."""
    out = {}
    for j, root in enumerate(modules):
        for name, v in list(root.named_parameters()) + list(root.named_buffers()):
            out[f"{j}.{name}"] = v.detach().clone()
    return out


def first_conv(modules):
    return next(m for root in modules for m in root.modules() if isinstance(m, nn.Conv2d))


@pytest.mark.parametrize("kind", KINDS)
def test_blocks_follow_a8_and_cover_the_model_once(kind):
    model = trained_like(kind)
    blocks = randomisation_blocks(model)
    assert [name for name, _ in blocks] == A8_BLOCKS[kind]
    named = {"fc": [model.fc]}               # each name holds the module it names
    if kind == "custom":
        named.update({f"stages[{i}]": [model.stages[i]] for i in range(6)})
    else:
        named.update({f"layer{i}": [getattr(model, f"layer{i}")] for i in range(1, 5)})
        named["stem"] = [model.conv1, model.bn1]
    for name, modules in blocks:
        assert len(modules) == len(named[name])
        assert all(a is b for a, b in zip(modules, named[name])), name
    seen = []
    for _, modules in blocks:
        for root in modules:
            seen += [id(v) for v in list(root.parameters()) + list(root.buffers())]
    everything = [id(v) for v in list(model.parameters()) + list(model.buffers())]
    assert len(seen) == len(set(seen))                    # no overlap
    assert set(seen) == set(everything)                   # nothing left out


@pytest.mark.parametrize("kind", KINDS)
def test_cascade_reinitialises_top_down_and_keeps_the_rest(kind):
    trained = trained_like(kind)
    before = {k: v.clone() for k, v in trained.state_dict().items()}
    trained_blocks = [block_state(mods) for _, mods in randomisation_blocks(trained)]
    steps = list(cascade(trained))
    assert [s for s, _, _ in steps] == list(range(1, len(A8_BLOCKS[kind]) + 1))
    assert [n for _, n, _ in steps] == A8_BLOCKS[kind]
    for step, _, model in steps:
        assert not model.training
        for j, (_, mods) in enumerate(randomisation_blocks(model)):
            state = block_state(mods)
            if j < step:      # re-initialised: every tensor changed
                assert all(not torch.equal(state[k], trained_blocks[j][k]) for k in state)
            else:             # still trained, bit for bit
                assert all(torch.equal(state[k], trained_blocks[j][k]) for k in state)
    after = trained.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)     # input untouched
    assert len({id(m) for _, _, m in steps}) == len(steps)           # separate copies
    assert steps[0][2] is not trained


@pytest.mark.parametrize("kind", KINDS)
def test_block_weights_depend_only_on_the_seed(kind):
    # A block's random weights are the same at every later step, the same when
    # it is re-initialised alone, and the same for a differently trained model.
    steps = list(cascade(trained_like(kind, seed=0)))
    other = trained_like(kind, seed=1)
    for j, (name, _) in enumerate(randomisation_blocks(other)):
        alone = copy.deepcopy(other)
        reinit_block(randomisation_blocks(alone)[j][1])
        ref = block_state(randomisation_blocks(alone)[j][1])
        for step, _, model in steps[j:]:
            state = block_state(randomisation_blocks(model)[j][1])
            assert all(torch.equal(state[k], ref[k]) for k in ref), (name, step)


@pytest.mark.parametrize("kind", KINDS)
def test_linear_matches_torch_constructor(kind):
    model = trained_like(kind)
    reinit_block([model.fc])
    torch.manual_seed(0)
    ref = nn.Linear(model.fc.in_features, 1)
    assert torch.equal(model.fc.weight, ref.weight) and torch.equal(model.fc.bias, ref.bias)
    bound = 1 / math.sqrt(model.fc.in_features)
    assert model.fc.weight.abs().max() <= bound and model.fc.bias.abs().max() <= bound


@pytest.mark.parametrize("kind", KINDS)
def test_seed_set_immediately_before_each_block(kind):
    model = trained_like(kind)
    for _, modules in randomisation_blocks(model)[1:]:
        torch.manual_seed(123)
        torch.randn(10)                     # disturb the global state first
        reinit_block(modules)
        conv = first_conv(modules)
        torch.manual_seed(0)
        ref = torch.empty_like(conv.weight)
        nn.init.kaiming_normal_(ref, mode="fan_out", nonlinearity="relu")
        assert torch.equal(conv.weight, ref)


@pytest.mark.parametrize("kind", KINDS)
def test_full_randomisation_matches_theory(kind):
    *_, (_, _, model) = cascade(trained_like(kind))
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            w = m.weight.detach().double().ravel()
            n = w.numel()
            out_ch, in_ch, kh, kw = m.weight.shape
            sigma = math.sqrt(2 / (out_ch * kh * kw))              # fan_out, relu gain sqrt(2)
            assert abs(w.std().item() - sigma) < 6 * sigma / math.sqrt(2 * n)
            assert abs(w.mean().item()) < 6 * sigma / math.sqrt(n)
            if n >= 100_000:                                       # normal, not uniform
                k = scipy.stats.kurtosis(w.numpy())                # excess kurtosis: normal 0
                assert abs(k) < 6 * math.sqrt(24 / n)
        elif isinstance(m, nn.BatchNorm2d):
            assert torch.all(m.weight == 1) and torch.all(m.bias == 0)
            assert torch.all(m.running_mean == 0) and torch.all(m.running_var == 1)
            assert m.num_batches_tracked.item() == 0
            assert m.eps == 1e-5 and m.momentum == 0.1


def test_theory_check_tells_fan_out_from_fan_in():
    # The test above would fail for fan_in where in != out (here 16 -> 32: 144 vs 288).
    w = torch.empty(32, 16, 3, 3)
    torch.manual_seed(0)
    nn.init.kaiming_normal_(w, mode="fan_in", nonlinearity="relu")
    sigma_out = math.sqrt(2 / (32 * 9))
    assert abs(w.std().item() - sigma_out) > 6 * sigma_out / math.sqrt(2 * w.numel())


def test_reinit_restores_global_random_state():
    model = trained_like("custom")
    torch.manual_seed(42)
    state = torch.get_rng_state()
    reinit_block([model.stages[3]])
    assert torch.equal(torch.get_rng_state(), state)


def test_reinit_refuses_non_cpu_and_unknown_modules():
    with pytest.raises(ValueError, match="CPU"):
        reinit_block([CustomCNN().to("meta").stages[0]])
    with pytest.raises(TypeError):
        reinit_block([nn.Sequential(nn.Conv2d(1, 2, 3, bias=True))])
    with pytest.raises(TypeError):
        reinit_block([nn.Sequential(nn.GroupNorm(1, 4))])
    with pytest.raises(TypeError):
        randomisation_blocks(nn.Linear(2, 1))


@pytest.mark.parametrize("kind", KINDS)
def test_randomised_models_still_give_maps(kind):
    x = make_input(kind, 2, torch.float32)
    for _, _, model in cascade(trained_like(kind)):
        maps, z = gradcam(model, x, torch.tensor([True, False]))
        assert maps.shape == (2, 7, 7) and torch.isfinite(maps).all() and torch.isfinite(z).all()


# === Piece 5: job checks (side changes) and Grad-CAM on a CUDA GPU ==============

def side_changes_reference(z_stored, z_new, t):
    """Brute force with Python floats (exact float64), one image at a time."""
    return [i for i, (a, b) in enumerate(zip(z_stored, z_new))
            if (float(a) >= float(t)) != (float(b) >= float(t))]


def test_side_changes_hand_cases():
    t = 0.5
    stored = np.array([-1.0, 0.6, 2.0, 0.5, 0.5, 0.4])
    new = np.array([-1.0, 0.49, 2.0, 0.5, 0.4999, 0.5])
    # 1: above -> below; 3: equal to t stays positive; 4: t -> below; 5: below -> exactly t
    assert side_changes(stored, new, t).tolist() == [1, 4, 5]
    assert side_changes(stored, stored, t).tolist() == []
    assert side_changes(new, stored, t).tolist() == [1, 4, 5]      # symmetric


def test_side_changes_at_threshold_zero():
    # S1_seed0's t_b is exactly 0.0; -0.0 >= 0.0 is True in IEEE arithmetic
    stored = np.array([0.0, 0.0, -1e-30, 3.0])
    new = np.array([-0.0, -1e-30, 0.0, 3.0])
    assert side_changes(stored, new, 0.0).tolist() == [1, 2]


def test_side_changes_compares_in_float64():
    # v and its float32 neighbour above; t lies just above v, so float32(t) == v.
    # Exact: v < t <= v_up, so the pair changes side. Compared in float32 it would not.
    v = np.float32(0.524023)
    v_up = np.nextafter(v, np.float32(1))
    t = float(v) + 1e-12
    assert np.float32(t) == v and float(v) < t <= float(v_up)
    stored, new = np.array([v], np.float32), np.array([v_up], np.float32)
    assert (stored >= t).tolist() == (new >= t).tolist() == [True]   # the float32 trap (NumPy 2)
    assert side_changes(stored, new, t).tolist() == [0]
    assert side_changes(stored, new, t).tolist() == side_changes_reference(stored, new, t)


def test_side_changes_matches_brute_force_near_threshold():
    rng = np.random.default_rng(5)
    for t in (0.0, 0.5240232199430466, -1.3, 2.63754940032959):
        stored = (t + rng.normal(0, 1e-6, 2000)).astype(np.float32)
        new = (stored.astype(np.float64) + rng.normal(0, 1e-6, 2000)).astype(np.float32)
        got = side_changes(stored, new, t).tolist()
        assert got == side_changes_reference(stored, new, t)
        assert 100 < len(got) < 1900       # the test exercises both outcomes


def test_side_changes_agrees_with_cells():
    rng = np.random.default_rng(6)
    y = rng.integers(0, 2, 500)
    stored, new, t = rng.normal(0, 1, 500), rng.normal(0, 1, 500), 0.1
    pos_stored = set(np.concatenate([cells(y, stored, t)["TP"], cells(y, stored, t)["FP"]]).tolist())
    pos_new = set(np.concatenate([cells(y, new, t)["TP"], cells(y, new, t)["FP"]]).tolist())
    assert side_changes(stored, new, t).tolist() == sorted(pos_stored ^ pos_new)


@pytest.mark.parametrize("bad", ["shape", "2d", "nan_stored", "inf_new", "nan_t"])
def test_side_changes_refuses_bad_input(bad):
    a, b, t = np.zeros(3), np.zeros(3), 0.0
    if bad == "shape":
        b = np.zeros(1)          # would broadcast silently without the shape check
    elif bad == "2d":
        a, b = np.zeros((3, 1)), np.zeros((3, 1))
    elif bad == "nan_stored":
        a[1] = np.nan
    elif bad == "inf_new":
        b[2] = np.inf
    else:
        t = float("nan")
    with pytest.raises(ValueError):
        side_changes(a, b, t)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU (runs in the Kaggle jobs)")
@pytest.mark.parametrize("kind", KINDS)
def test_gradcam_on_cuda_under_strict_mode(kind):
    """On the GPU, in strict mode, at the job's batch size 64: Grad-CAM's
    backward has a deterministic implementation; its logits equal a no_grad
    forward pass bit for bit (the job's side check relies on recomputed
    logits matching the stored ones); repeated maps are bit-identical; maps
    agree with the CPU computation; randomised models (re-initialised on the
    CPU, then moved) give valid maps."""
    from src.repro import check_strict_mode, set_deterministic
    saved = (torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    set_deterministic()
    try:
        check_strict_mode("cuda")
        model_cpu = make_model(kind, torch.float32)
        x_cpu = make_input(kind, 64, torch.float32)
        positive = torch.arange(64) % 2 == 0
        model, x = copy.deepcopy(model_cpu).cuda(), x_cpu.cuda()

        maps, z = gradcam(model, x, positive)
        with torch.no_grad():
            z_plain = model(x).squeeze(1)
        assert torch.equal(z, z_plain)
        maps_again, z_again = gradcam(model, x, positive)
        assert torch.equal(maps, maps_again) and torch.equal(z, z_again)

        maps_ref, z_ref = gradcam(model_cpu, x_cpu[:8], positive[:8])
        torch.testing.assert_close(z[:8].cpu(), z_ref, rtol=1e-4, atol=1e-4)
        scale = maps_ref.abs().max()
        assert scale > 0 and (maps[:8].cpu() - maps_ref).abs().max() <= 1e-3 * scale

        for _, _, randomised in cascade(model_cpu):
            randomised = randomised.cuda()
            maps_r, z_r = gradcam(randomised, x, positive)
            with torch.no_grad():
                assert torch.equal(z_r, randomised(x).squeeze(1))
            assert maps_r.shape == (64, 7, 7) and torch.isfinite(maps_r).all() and (maps_r >= 0).all()
    finally:
        torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[2], saved[3]


def state_dict_sha256_reference(model):
    """hashlib over the same fields, written out per tensor with numpy."""
    import hashlib
    h = hashlib.sha256()
    for name, t in model.state_dict().items():
        a = t.detach().cpu().numpy()
        h.update(f"{name}|{t.dtype}|{tuple(a.shape)}|".encode() + np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@pytest.mark.parametrize("kind", KINDS)
def test_state_dict_sha256(kind):
    model = make_model(kind, torch.float32)
    h = state_dict_sha256(model)
    assert h == state_dict_sha256_reference(model) == state_dict_sha256(copy.deepcopy(model))
    assert len(h) == 64
    changed = copy.deepcopy(model)
    with torch.no_grad():
        p = next(changed.parameters())
        p.view(-1)[0] = torch.nextafter(p.view(-1)[0], torch.tensor(1.0))   # one value, one ulp
    assert state_dict_sha256(changed) != h
    buffers = copy.deepcopy(model)                                 # buffers count too
    next(m for m in buffers.modules() if isinstance(m, nn.BatchNorm2d)).num_batches_tracked += 1
    assert state_dict_sha256(buffers) != h
    assert state_dict_sha256(model.double()) != h                  # dtype counts


def test_state_dict_sha256_names_and_shapes_count():
    a, b = nn.Linear(2, 3), nn.Linear(2, 3)
    b.load_state_dict(a.state_dict())
    assert state_dict_sha256(a) == state_dict_sha256(b)
    # same bytes, other shape
    c, d = nn.Module(), nn.Module()
    c.register_buffer("x", torch.arange(6.0).reshape(2, 3))
    d.register_buffer("x", torch.arange(6.0).reshape(3, 2))
    assert state_dict_sha256(c) != state_dict_sha256(d)
    e = nn.Module()
    e.register_buffer("y", torch.arange(6.0).reshape(2, 3))     # same bytes, other name
    assert state_dict_sha256(c) != state_dict_sha256(e)
