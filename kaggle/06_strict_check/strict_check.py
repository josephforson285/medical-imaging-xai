"""A4 self-check on the GPU (Kaggle): does strict mode really stop a
non-deterministic CUDA operation, and is AdaptiveAvgPool2d(1) a plain mean?

No data or model training; the data are linked only for the test suite.
Parts:
1. Full pytest suite.
2. The canary operation (adaptive average pooling to 2 x 2, backward) on CUDA
   with strict mode off: must run.
3. Strict mode on (set_deterministic): the canary must raise; check_strict_mode
   must pass. The raw error text is saved.
4. warn_only=True: the canary must only warn; check_strict_mode must refuse.
5. AdaptiveAvgPool2d(1) on CUDA: backward node name, and whether its backward
   runs under strict mode (A4 correction).
Writes /kaggle/working/strict_check.json and test_output.txt.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import warnings

import torch
import torch.nn as nn
import torchvision

out = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "python": sys.version.split()[0],
       "torch": torch.__version__, "torchvision": torchvision.__version__,
       "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}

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
os.makedirs(f"{repo}/data", exist_ok=True)
for name in ("pneumoniamnist.npz", "pneumoniamnist_224.npz"):
    found = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert len(found) == 1, (name, found)
    os.symlink(found[0], f"{repo}/data/{name}")

# 1. test suite (separate process)
res = subprocess.run([sys.executable, "-m", "pytest", "-v", "-rA", "-W", "default",
                      "-p", "no:cacheprovider"], cwd=repo, capture_output=True, text=True)
with open("/kaggle/working/test_output.txt", "w") as f:
    f.write(res.stdout + "\n--- stderr ---\n" + res.stderr)
out["pytest_exit_code"] = res.returncode
out["pytest_last_line"] = res.stdout.strip().splitlines()[-1]

sys.path.insert(0, repo)
import src.repro as repro  # noqa: E402


def attempt(fn):
    """Run fn; return ('ok'|'error', message, warnings)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            fn()
            status, msg = "ok", None
        except RuntimeError as e:
            status, msg = "error", str(e)[:1000]
    return {"status": status, "message": msg, "warnings": [str(x.message)[:500] for x in w]}


# 2. strict mode off
torch.use_deterministic_algorithms(False)
out["canary_strict_off"] = attempt(lambda: repro._canary_backward("cuda"))

# 5a. backward node of AdaptiveAvgPool2d(1) and (2) on CUDA
x = torch.ones(1, 1, 4, 4, device="cuda", requires_grad=True)
out["grad_fn_adaptive_1x1"] = type(nn.AdaptiveAvgPool2d(1)(x).grad_fn).__name__
out["grad_fn_adaptive_2x2"] = type(nn.AdaptiveAvgPool2d(2)(x).grad_fn).__name__

# 3. strict mode on
repro.set_deterministic()
out["canary_strict_on"] = attempt(lambda: repro._canary_backward("cuda"))
out["check_strict_mode_on"] = attempt(lambda: repro.check_strict_mode("cuda"))

# 5b. AdaptiveAvgPool2d(1) backward under strict mode
def pool_1x1_backward():
    y = torch.randn(2, 8, 7, 7, device="cuda", requires_grad=True)
    nn.AdaptiveAvgPool2d(1)(y).sum().backward()
out["adaptive_1x1_backward_strict_on"] = attempt(pool_1x1_backward)

# 4. warn_only
torch.use_deterministic_algorithms(True, warn_only=True)
out["canary_warn_only"] = attempt(lambda: repro._canary_backward("cuda"))
out["check_strict_mode_warn_only"] = attempt(lambda: repro.check_strict_mode("cuda"))

out["expected_all_met"] = (
    out["canary_strict_off"]["status"] == "ok"
    and out["canary_strict_on"]["status"] == "error"
    and out["check_strict_mode_on"]["status"] == "ok"
    and out["canary_warn_only"]["status"] == "ok" and bool(out["canary_warn_only"]["warnings"])
    and out["check_strict_mode_warn_only"]["status"] == "error"
    and out["adaptive_1x1_backward_strict_on"]["status"] == "ok"
    and out["pytest_exit_code"] == 0)
out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
with open("/kaggle/working/strict_check.json", "w") as f:
    json.dump(out, f, indent=2)
print("SUMMARY", json.dumps(out, indent=2))
