"""Check that the R1/R2 setup works on Kaggle (decision D18).

Job with internet: torchvision downloads resnet18-f37072fd.pth, and
src.models checks its full SHA-256 before loading. Records the hash, two
parameter sums (compared locally with the laptop's values) and a forward
pass on the GPU. Writes /kaggle/working/check_weights.json.
"""

import glob
import json
import os
import shutil
import sys
import tarfile
import time

import torch
import torchvision

out = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
repo = "/tmp/repo"
bundles = glob.glob("/kaggle/input/**/code-*.tar.gz", recursive=True)
if bundles:
    with tarfile.open(bundles[0]) as tar:
        tar.extractall(repo, filter="data")
else:  # Kaggle unpacks archives on upload
    found = glob.glob("/kaggle/input/**/src/data.py", recursive=True)
    assert len(found) == 1, found
    shutil.copytree(os.path.dirname(os.path.dirname(found[0])), repo)
commit_file = os.path.join(repo, "COMMIT")
out["commit"] = open(commit_file).read().strip() if os.path.exists(commit_file) else None
sys.path.insert(0, repo)
from src.models import RESNET18_V1_SHA256, ensure_resnet18_weights, resnet18, sha256_of  # noqa: E402

out.update({"torch": torch.__version__, "torchvision": torchvision.__version__,
            "hub_dir": torch.hub.get_dir()})
cache = os.path.join(torch.hub.get_dir(), "checkpoints", "resnet18-f37072fd.pth")
out["cached_before"] = os.path.exists(cache)

path = ensure_resnet18_weights()          # downloads, then checks the SHA-256
out["weights_path"] = path
out["sha256"] = sha256_of(path)
out["sha256_matches"] = out["sha256"] == RESNET18_V1_SHA256
out["bytes"] = os.path.getsize(path)

model = resnet18(pretrained=True).cuda().eval()
sd = model.state_dict()
out["conv1_sum"] = sd["conv1.weight"].double().sum().item()
out["layer4_bn2_running_var_sum"] = sd["layer4.1.bn2.running_var"].double().sum().item()
with torch.no_grad():
    out["forward_shape"] = list(model(torch.zeros(2, 3, 224, 224, device="cuda")).shape)

out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
with open("/kaggle/working/check_weights.json", "w") as f:
    json.dump(out, f, indent=2)
print("SUMMARY", json.dumps(out))
