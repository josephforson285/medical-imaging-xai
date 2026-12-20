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
- hand-worked cases (border shares, mean maps).
"""

from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.gradcam import (
    border_mask, border_share, gradcam, mean_map, normalise_sum1, scale_for_display,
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
