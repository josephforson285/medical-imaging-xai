"""Kaggle environment check (counterpart of notebooks/00_colab_check.ipynb).

Runs as a Kaggle job. It only measures and writes kaggle_check.json; the
comparison against our local checks and the Zenodo MD5s is done locally.

Records: Python/torch/CUDA versions, GPU, a small GPU matmul, where the
dataset is mounted, the MD5 of each .npz, and split sizes and class counts.
"""

import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch

out = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cwd": os.getcwd()}

# 1. Environment
out["python"] = sys.version.split()[0]
out["platform"] = platform.platform()
out["torch"] = torch.__version__
out["cuda_available"] = torch.cuda.is_available()
out["cuda_version"] = torch.version.cuda
out["gpu_count"] = torch.cuda.device_count()
out["gpus"] = [
    {"name": torch.cuda.get_device_name(i),
     "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 2)}
    for i in range(torch.cuda.device_count())
]
try:
    out["nvidia_smi"] = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
except FileNotFoundError:
    out["nvidia_smi"] = None

# 2. GPU works: a small matmul
if torch.cuda.is_available():
    x = torch.randn(2048, 2048, device="cuda")
    out["matmul_mean"] = (x @ x).mean().item()

# 3. Data: find the files without assuming the mount path
files = sorted(glob.glob("/kaggle/input/**/*.npz", recursive=True))
out["npz_files"] = files
out["data"] = {}
for path in files:
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
    entry = {"bytes": os.path.getsize(path), "md5": md5.hexdigest(), "splits": {}}
    with np.load(path) as d:
        for split in ("train", "val", "test"):
            images, labels = d[f"{split}_images"], d[f"{split}_labels"].ravel()
            entry["splits"][split] = {
                "n": int(len(images)),
                "image_shape": list(images.shape[1:]),
                "dtype": str(images.dtype),
                "normal": int((labels == 0).sum()),
                "pneumonia": int((labels == 1).sum()),
            }
    out["data"][os.path.basename(path)] = entry

out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
with open("kaggle_check.json", "w") as f:
    json.dump(out, f, indent=2)
print("SUMMARY", json.dumps({k: out[k] for k in ("python", "torch", "cuda_available", "gpus")}))
