"""Reference values of the ImageNet ResNet18 weights on this machine (D18).

Loads resnet18(pretrained=True) (SHA-256 checked in src.models) and records
two parameter sums, to compare with the Kaggle job kaggle/04_weights/.
Writes results/env_checks/local_weights.json.
Usage: python scripts/weights_reference.py (from any directory; needs the
weights in torch's cache or internet)
"""

import json
import platform
import sys
from pathlib import Path

import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models import resnet18  # noqa: E402

sd = resnet18(pretrained=True).state_dict()
result = {
    "torch": torch.__version__, "torchvision": torchvision.__version__,
    "device": "cpu", "python": platform.python_version(),
    "conv1_sum": sd["conv1.weight"].double().sum().item(),
    "layer4_bn2_running_var_sum": sd["layer4.1.bn2.running_var"].double().sum().item(),
}
(ROOT / "results/env_checks/local_weights.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
