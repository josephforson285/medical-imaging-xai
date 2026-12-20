"""Tests for src/models.py (amendment A3, protocol Section 3).

Expected values are typed from docs/protocol.md (A3) or derived here by a
separate method (closed-form sums), not taken from src/models.py.
"""

import math
import os

import pytest
import torch
import torch.nn as nn
import torchvision

import shutil

import src.models as models_module
from src.models import (
    RESNET18_V1_SHA256, CustomCNN, count_macs, count_params, ensure_resnet18_weights,
    gradcam_target, resnet18, sha256_of,
)

# A3 table: (output channels, output width) per stage, for a 1 x 224 x 224 input
A3_STAGES = [(16, 224), (32, 112), (64, 56), (128, 28), (256, 14), (256, 7)]


def closed_form_custom():
    """Parameters and multiply-adds of A3 by hand-written sums."""
    params = macs = 0
    c_in = 1
    for c_out, width in A3_STAGES:
        for a, b in ((c_in, c_out), (c_out, c_out)):
            params += 9 * a * b + 2 * b          # conv (no bias) + BN weight and bias
            macs += width * width * b * 9 * a    # each output value: 9 * a MACs
        c_in = c_out
    params += 256 * 1 + 1                        # linear 256 -> 1
    macs += 256
    return params, macs


# --- counters against independent references ---------------------------------

def test_counters_reproduce_torchvision_resnet18():
    model = torchvision.models.resnet18(weights=None)
    meta = torchvision.models.ResNet18_Weights.IMAGENET1K_V1.meta
    assert count_params(model) == meta["num_params"]          # 11,689,512
    assert round(count_macs(model, (3, 224, 224)) / 1e9, 3) == meta["_ops"]  # 1.814


def test_resnet18_one_output_size():
    # 1000-class head (512*1000 + 1000) replaced by a one-output head (512 + 1)
    expected = 11_689_512 - (512 * 1000 + 1000) + (512 + 1)
    model = resnet18(pretrained=False)
    assert count_params(model) == expected == 11_177_025
    assert model.fc.out_features == 1


def test_custom_size_matches_a3_and_closed_form():
    params, macs = closed_form_custom()
    model = CustomCNN()
    assert count_params(model) == params == 2_360_401          # A3
    assert count_macs(model, (1, 224, 224)) == macs
    assert round(macs / 1e9, 3) == 0.874                       # A3


# --- architecture ----------------------------------------------------------------

def test_stage_outputs_match_a3_table():
    model = CustomCNN().eval()
    shapes = []
    hooks = [s.register_forward_hook(lambda m, i, o: shapes.append(tuple(o.shape[1:])))
             for s in model.stages]
    with torch.no_grad():
        out = model(torch.zeros(2, 1, 224, 224))
    for h in hooks:
        h.remove()
    assert shapes == [(c, w, w) for c, w in A3_STAGES]
    assert out.shape == (2, 1)


def test_layer_counts_and_no_dropout():
    model = CustomCNN()
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    assert len(convs) == 12
    assert all(m.kernel_size == (3, 3) and m.padding == (1, 1) and m.bias is None for m in convs)
    assert sum(isinstance(m, nn.BatchNorm2d) for m in model.modules()) == 12
    assert sum(isinstance(m, nn.MaxPool2d) for m in model.modules()) == 5
    assert not any(isinstance(m, nn.Dropout) for m in model.modules())


def test_each_conv_is_followed_by_batchnorm_and_relu():
    layers = [m for m in CustomCNN().modules()
              if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.ReLU, nn.MaxPool2d))]
    kinds = [type(m).__name__ for m in layers if not isinstance(m, nn.MaxPool2d)]
    assert kinds == ["Conv2d", "BatchNorm2d", "ReLU"] * 12


def test_head_is_global_average_then_linear():
    # The logit must equal fc(mean over the 7 x 7 map of each stage-6 channel),
    # and the stage-6 output (after ReLU) must be non-negative.
    torch.manual_seed(0)
    model = CustomCNN().eval()
    x = torch.randn(2, 1, 224, 224)
    with torch.no_grad():
        features = model.stages(x)
        logits = model(x)
    assert features.min() >= 0
    expected = model.fc(features.mean(dim=(2, 3)))
    torch.testing.assert_close(logits, expected)


def test_receptive_field_from_a3_layer_list():
    # Independent of the code: the layer sequence typed from A3.
    ops = [(3, 1), (3, 1)] + [(2, 2), (3, 1), (3, 1)] * 5   # (kernel, stride)
    rf, jump = 1, 1
    for k, stride in ops:
        rf += (k - 1) * jump
        jump *= stride
    assert rf == 284


def test_receptive_field_is_284():
    # rf += (k - 1) * jump; jump *= stride, over conv and pool layers in order
    rf, jump = 1, 1
    for m in CustomCNN().modules():
        if isinstance(m, nn.Conv2d):
            rf += (m.kernel_size[0] - 1) * jump
        elif isinstance(m, nn.MaxPool2d):
            rf += (m.kernel_size - 1) * jump
            jump *= m.stride
    assert rf == 284                                            # A3


@pytest.mark.parametrize("make, shape", [
    (lambda: CustomCNN(), (256, 7, 7)),
    (lambda: resnet18(pretrained=False), (512, 7, 7)),
])
def test_gradcam_target_is_7x7(make, shape):
    model = make().eval()
    in_ch = 1 if isinstance(model, CustomCNN) else 3
    seen = []
    h = gradcam_target(model).register_forward_hook(lambda m, i, o: seen.append(tuple(o.shape[1:])))
    with torch.no_grad():
        model(torch.zeros(1, in_ch, 224, 224))
    h.remove()
    assert seen == [shape]


def test_gradcam_target_rejects_other_models():
    with pytest.raises(TypeError):
        gradcam_target(nn.Linear(2, 1))


# --- initialisation (A3) ----------------------------------------------------------

def test_initialisation():
    torch.manual_seed(0)
    model = CustomCNN()
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    # Kaiming-normal, fan_out, relu: std = sqrt(2) / sqrt(out_channels * 9).
    # Largest layer (589,824 weights): sample std within 1 % of the target.
    big = max(convs, key=lambda m: m.weight.numel())
    target = math.sqrt(2) / math.sqrt(big.out_channels * 9)
    assert big.weight.std().item() == pytest.approx(target, rel=0.01)
    assert abs(big.weight.mean().item()) < 0.01 * target
    # A layer with in != out separates fan_out from fan_in (factor sqrt(2)):
    # first conv of stage 5, 128 -> 256 channels, 294,912 weights.
    first5 = model.stages[4][1]
    assert (first5.in_channels, first5.out_channels) == (128, 256)
    target5 = math.sqrt(2) / math.sqrt(256 * 9)
    assert first5.weight.std().item() == pytest.approx(target5, rel=0.01)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            assert torch.all(m.weight == 1) and torch.all(m.bias == 0)
    # Linear keeps PyTorch's default: uniform in +-1/sqrt(256) = +-0.0625
    assert model.fc.weight.abs().max() <= 1 / 16 and model.fc.bias.abs().max() <= 1 / 16
    # ... and actually spread over that range: uniform(-a, a) has std a / sqrt(3).
    # 256 weights: sample std within about 15 % (several standard errors).
    assert model.fc.weight.std().item() == pytest.approx((1 / 16) / math.sqrt(3), rel=0.15)


def test_same_seed_same_weights():
    def weights(seed):
        torch.manual_seed(seed)
        return torch.cat([p.flatten() for p in CustomCNN().parameters()])
    assert torch.equal(weights(0), weights(0))
    assert not torch.equal(weights(0), weights(1))


# --- behaviour -------------------------------------------------------------------

def test_custom_cnn_can_fit_a_tiny_batch():
    # Sanity check that gradients flow end to end: the loss on 4 fixed images
    # must fall clearly within a few steps (not a measure of anything).
    torch.manual_seed(0)
    model = CustomCNN()
    x = torch.randn(4, 1, 224, 224)
    y = torch.tensor([0.0, 1.0, 1.0, 0.0])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    losses = []
    for _ in range(10):
        opt.zero_grad()
        loss = loss_fn(model(x).squeeze(1), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


def test_count_macs_restores_training_mode():
    model = CustomCNN().train()
    count_macs(model, (1, 224, 224))
    assert model.training


@pytest.mark.parametrize("make, in_ch, shape", [
    (lambda: CustomCNN(), 1, (256, 7, 7)),
    (lambda: resnet18(pretrained=False), 3, (512, 7, 7)),
])
def test_gradient_at_gradcam_target(make, in_ch, shape):
    # Grad-CAM needs d(logit)/d(target output). Both models use in-place ReLU,
    # which can break gradient capture; check it works with a full backward
    # hook, the usual way to collect it.
    torch.manual_seed(0)
    model = make().eval()
    grads = []
    target = gradcam_target(model)
    h = target.register_full_backward_hook(lambda m, gin, gout: grads.append(gout[0]))
    x = torch.randn(1, in_ch, 224, 224)
    model(x)[0, 0].backward()
    h.remove()
    assert len(grads) == 1 and tuple(grads[0].shape[1:]) == shape
    assert grads[0].abs().sum() > 0



def test_gradcam_target_is_the_last_stage_output():
    # A3: the stage-6 output after the last ReLU; Section 3: layer4[-1].
    custom, res = CustomCNN(), resnet18(pretrained=False)
    assert gradcam_target(custom) is custom.stages[5]
    assert gradcam_target(res) is res.layer4[1]
    # Behaviour: the hooked output, passed through the head, gives the logits,
    # so it is exactly what the classifier sees.
    torch.manual_seed(0)
    for model, x, head in (
        (custom.eval(), torch.randn(2, 1, 224, 224), lambda a: custom.fc(a.mean(dim=(2, 3)))),
        (res.eval(), torch.randn(2, 3, 224, 224), lambda a: res.fc(torch.flatten(res.avgpool(a), 1))),
    ):
        seen = []
        h = gradcam_target(model).register_forward_hook(lambda m, i, o: seen.append(o.clone()))
        with torch.no_grad():
            logits = model(x)
        h.remove()
        torch.testing.assert_close(head(seen[0]), logits)


def test_resnet18_weights_choice(monkeypatch):
    # R1/R2 must request ImageNet IMAGENET1K_V1, S1 no weights; checked
    # without downloading by recording what torchvision is asked for.
    asked = []
    real = torchvision.models.resnet18

    def fake(weights=None):
        asked.append(weights)
        return real(weights=None)

    monkeypatch.setattr(torchvision.models, "resnet18", fake)
    monkeypatch.setattr(models_module, "ensure_resnet18_weights", lambda: None)  # offline
    resnet18(pretrained=True)
    resnet18(pretrained=False)
    assert asked[0] is torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    assert asked[0].url.endswith("resnet18-f37072fd.pth")
    assert asked[1] is None


def test_count_macs_on_model_device():
    # Input is created on the model's device (CPU here; CUDA on Kaggle).
    model = CustomCNN()
    assert count_macs(model, (1, 224, 224)) == closed_form_custom()[1]



# --- pretrained weights (R1, R2): verified file, loadable offline -------------

CACHED = os.path.join(torch.hub.get_dir(), "checkpoints", "resnet18-f37072fd.pth")


def need_cached_weights():
    if not os.path.exists(CACHED):
        pytest.skip(f"{CACHED} not present (download once with internet)")
    return CACHED


def test_sha256_of_known_vector(tmp_path):
    # FIPS 180-2 test vector, also checked with sha256sum and openssl
    f = tmp_path / "abc"
    f.write_bytes(b"abc")
    assert sha256_of(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_expected_hash_matches_torchvision_file_name():
    # torch.hub names files <name>-<first 8 hex of SHA-256>.pth
    url = torchvision.models.ResNet18_Weights.IMAGENET1K_V1.url
    assert RESNET18_V1_SHA256.startswith(url.rsplit("-", 1)[1].split(".")[0])


def copy_into_hub(tmp_path, monkeypatch, tamper=False):
    hub = tmp_path / "hub"
    (hub / "checkpoints").mkdir(parents=True)
    target = hub / "checkpoints" / "resnet18-f37072fd.pth"
    shutil.copy(need_cached_weights(), target)
    if tamper:
        with open(target, "r+b") as f:
            f.seek(1000)
            byte = f.read(1)
            f.seek(1000)
            f.write(bytes([byte[0] ^ 0xFF]))
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(hub))

    def no_download(*args, **kwargs):
        raise AssertionError("tried to download")

    monkeypatch.setattr(torch.hub, "download_url_to_file", no_download)
    return target


def test_pretrained_loads_from_copy_without_download(tmp_path, monkeypatch):
    # The Kaggle mechanism: a verified copy in the hub cache, no internet.
    target = copy_into_hub(tmp_path, monkeypatch)
    model = resnet18(pretrained=True)
    state = torch.load(target, map_location="cpu", weights_only=True)
    for name in ("conv1.weight", "layer1.0.conv1.weight", "layer4.1.bn2.running_var"):
        assert torch.equal(model.state_dict()[name], state[name])
    assert model.fc.out_features == 1


def test_tampered_copy_is_refused(tmp_path, monkeypatch):
    copy_into_hub(tmp_path, monkeypatch, tamper=True)
    # match our own message, so a load error from the corrupted file itself
    # cannot make the test pass
    with pytest.raises(ValueError, match="SHA-256"):
        ensure_resnet18_weights()
    with pytest.raises(ValueError, match="SHA-256"):
        resnet18(pretrained=True)


# --- amendment A4: deterministic global average pooling ----------------------

@pytest.mark.parametrize("make", [lambda: CustomCNN(), lambda: resnet18(pretrained=False)])
def test_no_adaptive_avgpool_left(make):
    # A4: AdaptiveAvgPool2d's backward is non-deterministic on CUDA.
    model = make()
    assert not any(isinstance(m, nn.AdaptiveAvgPool2d) for m in model.modules())
    assert sum(isinstance(m, models_module.GlobalAvgPool) for m in model.modules()) == 1


def test_global_avgpool_matches_adaptive_avgpool():
    # Reference: torch's AdaptiveAvgPool2d(1), forward and backward, float64.
    torch.manual_seed(0)
    x = torch.randn(4, 8, 7, 7, dtype=torch.float64, requires_grad=True)
    g = torch.randn(4, 8, 1, 1, dtype=torch.float64)
    ref = nn.AdaptiveAvgPool2d(1)(x)
    out = models_module.GlobalAvgPool()(x)
    assert out.shape == ref.shape == (4, 8, 1, 1)
    torch.testing.assert_close(out, ref, rtol=0, atol=1e-15)
    (g_ref,) = torch.autograd.grad(ref, x, g)
    (g_out,) = torch.autograd.grad(out, x, g)
    torch.testing.assert_close(g_out, g_ref, rtol=0, atol=1e-15)
    # closed form: each input gets its output's gradient / (7 * 7)
    torch.testing.assert_close(g_out, g.expand_as(x) / 49, rtol=0, atol=1e-15)


def test_resnet18_logits_unchanged_by_a4():
    # Same weights, torchvision's own AdaptiveAvgPool2d put back: logits must agree.
    torch.manual_seed(0)
    model = resnet18(pretrained=False).eval()
    ref = resnet18(pretrained=False).eval()
    ref.load_state_dict(model.state_dict())
    ref.avgpool = nn.AdaptiveAvgPool2d(1)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        torch.testing.assert_close(model(x), ref(x), rtol=0, atol=1e-6)
