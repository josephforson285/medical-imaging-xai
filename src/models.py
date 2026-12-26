"""Models (protocol Section 3 and amendment A3).

- CustomCNN: the fixed custom CNN of amendment A3 (C1, C2).
- resnet18: torchvision ResNet18 with a one-output head (R1, R2, S1).
- gradcam_target: the layer whose output Grad-CAM uses (Section 8).
- count_params, count_macs: model size, as reported in A3 and Section 5.
- GlobalAvgPool: global average pooling as a plain mean (amendment A4).

All models return logits of shape (B, 1); the loss needs (B,), so the
training loop squeezes dimension 1.
"""

import hashlib
import os

import torch
import torch.nn as nn
import torchvision

CUSTOM_WIDTHS = (16, 32, 64, 128, 256, 256)  # A3: one entry per stage


def conv_bn_relu(c_in, c_out):
    """3x3 convolution (padding 1, no bias) -> BatchNorm -> ReLU (A3)."""
    return [nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]


class GlobalAvgPool(nn.Module):
    """Mean over height and width; output (B, C, 1, 1), as AdaptiveAvgPool2d(1).

    Amendment A4: AdaptiveAvgPool2d's backward is non-deterministic on CUDA
    (torch.use_deterministic_algorithms docstring, torch 2.16); a mean has a
    deterministic backward (each gradient divided evenly over H x W).
    """

    def forward(self, x):
        return x.mean(dim=(2, 3), keepdim=True)


class CustomCNN(nn.Module):
    """Amendment A3: 6 stages of two conv-BN-ReLU layers, 2x2 max-pool before
    stages 2-6, global average pooling (GlobalAvgPool, A4), linear 256 -> 1.

    Input (B, 1, 224, 224) gives stage outputs 224, 112, 56, 28, 14, 7 pixels
    wide; stage 6 output (B, 256, 7, 7) is the Grad-CAM target.
    """

    def __init__(self, widths=CUSTOM_WIDTHS, in_channels=1):
        super().__init__()
        stages, c_in = [], in_channels
        for i, c_out in enumerate(widths):
            layers = [nn.MaxPool2d(2)] if i > 0 else []
            layers += conv_bn_relu(c_in, c_out) + conv_bn_relu(c_out, c_out)
            stages.append(nn.Sequential(*layers))
            c_in = c_out
        self.stages = nn.Sequential(*stages)
        self.pool = GlobalAvgPool()
        self.fc = nn.Linear(c_in, 1)
        self._init_weights()

    def _init_weights(self):
        # As torchvision ResNet.__init__ (0.29.2): conv Kaiming-normal fan_out,
        # BatchNorm weight 1 / bias 0. The linear layer keeps PyTorch's default.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stages(x)
        return self.fc(torch.flatten(self.pool(x), 1))


# SHA-256 of resnet18-f37072fd.pth (IMAGENET1K_V1), computed 2026-12-20 on the
# file downloaded from download.pytorch.org; torch.hub checked its prefix
# f37072fd on download, and its size (46,830,571 bytes) matches torchvision's
# metadata (44.661 MiB).
RESNET18_V1_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_resnet18_weights():
    """Make sure the verified IMAGENET1K_V1 file is in torch's cache; return its path.

    torch.hub loads a cached file without checking its hash (it checks only
    when downloading; torch 2.16 source), so the full SHA-256 is checked here
    every time. If the file is missing it is downloaded (needs internet).
    """
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    path = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(weights.url))
    if not os.path.exists(path):
        weights.get_state_dict(progress=False, check_hash=True)
    digest = sha256_of(path)
    if digest != RESNET18_V1_SHA256:
        raise ValueError(f"{path}: SHA-256 {digest} is not the IMAGENET1K_V1 file")
    return path


def resnet18(pretrained):
    """torchvision ResNet18 with the final layer replaced by linear 512 -> 1.

    pretrained=True loads IMAGENET1K_V1 (R1, R2) after checking the file's
    SHA-256; False is random init (S1). torchvision's avgpool
    (AdaptiveAvgPool2d) is replaced by GlobalAvgPool (A4); it has no weights.
    """
    weights = None
    if pretrained:
        ensure_resnet18_weights()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    model = torchvision.models.resnet18(weights=weights)
    model.avgpool = GlobalAvgPool()
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model


def gradcam_target(model):
    """Layer whose output Grad-CAM uses: stage 6 (A3) or layer4[-1] (Section 3)."""
    if isinstance(model, CustomCNN):
        return model.stages[-1]
    if isinstance(model, torchvision.models.ResNet):
        return model.layer4[-1]
    raise TypeError(f"no Grad-CAM target defined for {type(model).__name__}")


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_macs(model, input_shape):
    """Multiply-adds for one input of shape (C, H, W), counted with forward hooks.

    Conv2d: output elements x (kernel height x width x input channels per group).
    Linear: in_features x out_features. Other layers (BatchNorm, pooling,
    ReLU) are not counted. With this rule the count for ResNet18 equals
    torchvision's published 1.814 G (tested in tests/test_models.py).
    """
    total = 0

    def hook(m, inputs, output):
        nonlocal total
        if isinstance(m, nn.Conv2d):
            k = m.kernel_size[0] * m.kernel_size[1] * (m.in_channels // m.groups)
            total += output.numel() * k
        else:
            total += m.in_features * m.out_features

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            device = next(model.parameters()).device
            model(torch.zeros(1, *input_shape, device=device))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    return total
