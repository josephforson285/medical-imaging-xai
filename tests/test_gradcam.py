"""Tests for src/gradcam.py (protocol Section 8, amendment A8).

References that do not use src/gradcam.py:
- closed form: both models end in global average pooling and a linear layer,
  so s = sign * (sum_k w_k mean(A_k) + b), ds/dA_kij = sign * w_k / 49,
  alpha_k = sign * w_k / 49 and L = ReLU(sign * sum_k w_k A_k / 49) (CAM),
  computed with no autograd from a separate forward pass;
- finite differences, for a toy network whose head is non-linear, so the
  gradient varies over positions and the mean over positions matters.
"""

import pytest
import torch
import torch.nn as nn

from src.gradcam import gradcam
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
