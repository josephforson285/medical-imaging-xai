"""GPU timing on Kaggle (Phase 1, development run: not a result).

Purpose: estimate training time per epoch for ResNet18 at 224, to plan the
run budget (protocol "Choices settled" item 4: 3 or 5 seeds). Training split
only; no validation metrics are computed or used. (Corrected 2026-12-20: an
earlier version said the test set is not loaded. build_datasets reads the test
images into memory, but they are never passed through a model.)

Settings from protocol Section 4: batch 64, BCEWithLogitsLoss, AdamW
(lr 1e-4, weight decay 0.01), cudnn.deterministic = True, benchmark = False.
ResNet18 with random weights (no internet for ImageNet weights; same cost),
3-channel ImageNet normalisation, augmentation on (C2/R2 cost). One GPU.
The training step here is a minimal stand-in, not the project's training code.

Measures:
  A. GPU compute alone: a fixed synthetic batch, 10 warm-up + 30 timed steps.
  B. Data loading alone: one pass over the training loader, num_workers 0/2/4.
  C. Training: 2 epochs per num_workers setting, plus one forward pass over
     the validation images (time only; outputs discarded).
Writes /kaggle/working/timing.json.
"""

import glob
import json
import multiprocessing
import os
import platform
import shutil
import sys
import tarfile
import time

import torch
import torchvision

out = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


# --- code and data ------------------------------------------------------------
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
from src.data import build_datasets, make_loader  # noqa: E402

data = glob.glob("/kaggle/input/**/pneumoniamnist_224.npz", recursive=True)
assert len(data) == 1, data

# --- environment ----------------------------------------------------------------
out.update({
    "python": sys.version.split()[0], "torch": torch.__version__,
    "torchvision": torchvision.__version__, "platform": platform.platform(),
    "cpu_count": os.cpu_count(), "start_method": multiprocessing.get_start_method(),
    "gpu": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count(),
    "settings": {"batch_size": 64, "lr": 1e-4, "weight_decay": 0.01,
                 "cudnn_deterministic": True, "cudnn_benchmark": False,
                 "augment": True, "pin_memory": False, "image_size": 224},
})
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device("cuda:0")
log("env", json.dumps({k: out[k] for k in ("torch", "torchvision", "cpu_count", "gpu", "commit")}))


def new_model():
    torch.manual_seed(0)
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    return model, opt


loss_fn = torch.nn.BCEWithLogitsLoss()


def step(model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(model(x).squeeze(1), y)
    loss.backward()
    opt.step()


# --- A. GPU compute alone ---------------------------------------------------------
model, opt = new_model()
model.train()
x = torch.randn(64, 3, 224, 224, device=device)
y = (torch.rand(64, device=device) > 0.5).float()
for _ in range(10):
    step(model, opt, x, y)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(30):
    step(model, opt, x, y)
torch.cuda.synchronize()
out["A_gpu_seconds_per_step"] = (time.perf_counter() - t0) / 30
log("A gpu s/step", out["A_gpu_seconds_per_step"])

# --- B and C ---------------------------------------------------------------------------
ds = build_datasets(data[0], "resnet", augment=True)
out["n_train"], out["n_val"] = len(ds["train"]), len(ds["val"])
out["runs"] = []
for nw in (0, 2, 4):
    r = {"num_workers": nw}
    torch.manual_seed(1)
    loader = make_loader(ds["train"], 64, shuffle=True, seed=1, num_workers=nw)
    t0 = time.perf_counter()
    n = sum(1 for _ in loader)
    r["B_data_only_seconds"] = time.perf_counter() - t0
    r["batches_per_epoch"] = n
    log(f"B nw={nw} data-only s", r["B_data_only_seconds"])

    model, opt = new_model()
    torch.cuda.reset_peak_memory_stats()
    r["C_train_epoch_seconds"] = []
    for epoch in range(2):
        model.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for xb, yb in loader:
            step(model, opt, xb.to(device), yb.to(device))
        torch.cuda.synchronize()
        r["C_train_epoch_seconds"].append(time.perf_counter() - t0)
        log(f"C nw={nw} epoch {epoch} s", r["C_train_epoch_seconds"][-1])

    model.eval()
    val_loader = make_loader(ds["val"], 64, shuffle=False, seed=0, num_workers=nw)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for xb, _ in val_loader:
            model(xb.to(device))
    torch.cuda.synchronize()
    r["C_val_pass_seconds"] = time.perf_counter() - t0
    r["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
    log(f"C nw={nw} val s", r["C_val_pass_seconds"])
    out["runs"].append(r)

out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
with open("/kaggle/working/timing.json", "w") as f:
    json.dump(out, f, indent=2)
print("SUMMARY", json.dumps(out))
