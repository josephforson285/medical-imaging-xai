"""GPU timing of the custom CNN (A3) and ResNet18 on Kaggle, same session.

Development run, not a result: trains on the training split only; times a
forward pass over the validation images (outputs discarded, no metrics);
test images never passed through a model (build_datasets reads them into
memory; corrected 2026-12-20, an earlier version said "not loaded").
Settings as protocol Section 4 and D17: batch 64,
BCEWithLogitsLoss, AdamW (lr 1e-4, weight decay 0.01), deterministic cuDNN,
num_workers 0, one GPU, augmentation on. ResNet18 with random weights
(same cost as pretrained). The training step is a minimal stand-in.

Per model: A. GPU compute alone (fixed synthetic batch, 10 warm-up + 30
timed steps); C. 3 training epochs; one forward pass over the validation
images (time only, outputs discarded); peak GPU memory.
Writes /kaggle/working/timing_models.json.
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


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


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
from src.data import build_datasets, make_loader  # noqa: E402
from src.models import CustomCNN, count_params, resnet18  # noqa: E402

data = glob.glob("/kaggle/input/**/pneumoniamnist_224.npz", recursive=True)
assert len(data) == 1, data

out.update({"python": sys.version.split()[0], "torch": torch.__version__,
            "torchvision": torchvision.__version__, "cpu_count": os.cpu_count(),
            "gpu": torch.cuda.get_device_name(0),
            "settings": {"batch_size": 64, "lr": 1e-4, "weight_decay": 0.01,
                         "cudnn_deterministic": True, "cudnn_benchmark": False,
                         "num_workers": 0, "augment": True, "epochs": 3}})
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
device = torch.device("cuda:0")
loss_fn = torch.nn.BCEWithLogitsLoss()
log("env", out["commit"], out["torch"], out["gpu"])

MODELS = [("custom", lambda: CustomCNN(), 1), ("resnet18", lambda: resnet18(pretrained=False), 3)]
out["models"] = {}
for name, make, in_ch in MODELS:
    r = {}
    torch.manual_seed(0)
    model = make().to(device)
    r["params"] = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    def step(x, y):
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x).squeeze(1), y).backward()
        opt.step()

    # A. GPU compute alone
    model.train()
    x = torch.randn(64, in_ch, 224, 224, device=device)
    y = (torch.rand(64, device=device) > 0.5).float()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(10):
        step(x, y)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        step(x, y)
    torch.cuda.synchronize()
    r["A_gpu_seconds_per_step"] = (time.perf_counter() - t0) / 30
    log(name, "A s/step", r["A_gpu_seconds_per_step"])

    # C. training epochs on the real data, then a validation forward pass
    ds = build_datasets(data[0], "custom" if name == "custom" else "resnet", augment=True)
    torch.manual_seed(1)
    loader = make_loader(ds["train"], 64, shuffle=True, seed=1, num_workers=0)
    r["C_train_epoch_seconds"] = []
    for epoch in range(3):
        model.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 0
        for xb, yb in loader:
            step(xb.to(device), yb.to(device))
            n += 1
        torch.cuda.synchronize()
        r["C_train_epoch_seconds"].append(time.perf_counter() - t0)
        r["batches_per_epoch"] = n
        log(name, "epoch", epoch, r["C_train_epoch_seconds"][-1])
    model.eval()
    val_loader = make_loader(ds["val"], 64, shuffle=False, seed=0, num_workers=0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for xb, _ in val_loader:
            model(xb.to(device))
    torch.cuda.synchronize()
    r["C_val_pass_seconds"] = time.perf_counter() - t0
    r["peak_gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
    log(name, "val s", r["C_val_pass_seconds"], "peak GB", r["peak_gpu_memory_gb"])
    out["models"][name] = r
    del model, opt
    torch.cuda.empty_cache()

out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
with open("/kaggle/working/timing_models.json", "w") as f:
    json.dump(out, f, indent=2)
print("SUMMARY", json.dumps(out))
