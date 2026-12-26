"""Size and receptive field of the custom CNN designs considered for A3.

All designs: 3x3 conv (padding 1, no bias) -> BatchNorm -> ReLU blocks,
2x2 max-pool between stages, global average pooling, linear -> 1 output,
input 1 x 224 x 224. Design E was chosen (amendment A3); this script makes
the comparison in A3 reproducible (decision D2).
Writes results/design/cnn_candidates.json.
Usage: python scripts/cnn_candidates.py (from any directory)
"""

import json
import sys
from pathlib import Path

import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models import conv_bn_relu, count_macs, count_params  # noqa: E402

# (channels, convs per stage) for each stage
DESIGNS = {
    "A": [(32, 2), (64, 2), (128, 2), (256, 2), (512, 2)],
    "B": [(16, 2), (32, 2), (64, 2), (128, 2), (256, 2)],
    "C": [(16, 1), (32, 1), (64, 2), (128, 2), (256, 2)],
    "D": [(32, 1), (64, 1), (128, 2), (256, 2), (512, 2)],
    "E": [(16, 2), (32, 2), (64, 2), (128, 2), (256, 2), (256, 2)],
    "F": [(16, 1), (32, 1), (64, 2), (128, 2), (256, 2), (256, 2)],
}


def build(stages):
    layers, c_in = [], 1
    for i, (c_out, n) in enumerate(stages):
        if i > 0:
            layers.append(nn.MaxPool2d(2))
        for _ in range(n):
            layers += conv_bn_relu(c_in, c_out)
            c_in = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_in, 1))


def receptive_field(stages):
    """rf += (k - 1) * jump; jump *= stride, over the conv and pool layers."""
    rf, jump = 1, 1
    for i, (_, n) in enumerate(stages):
        if i > 0:
            rf += (2 - 1) * jump
            jump *= 2
        rf += n * (3 - 1) * jump
    return rf


result = {}
for name, stages in DESIGNS.items():
    model = build(stages)
    final = 224 // 2 ** (len(stages) - 1)
    result[name] = {"stages": stages, "params": count_params(model),
                    "macs": count_macs(model, (1, 224, 224)),
                    "final_map": final, "receptive_field_px": receptive_field(stages)}
out = ROOT / "results/design/cnn_candidates.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=2) + "\n")
for name, r in result.items():
    print(f"{name}: params {r['params']:>9,}  GMACs {r['macs'] / 1e9:.3f}  "
          f"final {r['final_map']}x{r['final_map']}  RF {r['receptive_field_px']} px")
