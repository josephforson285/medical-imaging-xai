"""Training loop (protocol Section 4, amendment A6).

- train_run: one run (architecture, augmentation, learning rate, seed), set up
  in the order A6 fixes, then fit.
- fit: the epoch loop with validation, early stopping, checkpoints and resume.
- Helpers: train_one_epoch, validation_loss, EarlyStopping, make_optimizer,
  rng_state / set_rng_state, atomic_save, environment.

Run directory contents:
  checkpoint.pt  everything needed to resume, written after every epoch
  best.pt        weights of the epoch with the lowest validation loss
  run.json       settings, sessions, per-epoch log, best epoch, stop reason
Only the train and validation splits are read; the test split never is.
"""

import json
import math
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from src.data import build_datasets, make_loader
from src.models import CustomCNN, resnet18
from src.repro import check_strict_mode, seed_everything, set_deterministic

ROOT = Path(__file__).resolve().parents[1]

# Protocol Section 4 and A6
BATCH_SIZE = 64
WEIGHT_DECAY = 0.01
T_MAX = 100          # cosine schedule length in epochs; not rescaled by early stopping
MAX_EPOCHS = 100
PATIENCE = 10

# architecture -> (input pipeline in src.data, model builder)
ARCHS = {
    "custom": ("custom", CustomCNN),
    "resnet_pretrained": ("resnet", lambda: resnet18(pretrained=True)),
    "resnet_scratch": ("resnet", lambda: resnet18(pretrained=False)),
}

# protocol Section 3: configuration -> (architecture, augmentation)
CONFIGS = {
    "C1": ("custom", False),
    "C2": ("custom", True),
    "R1": ("resnet_pretrained", False),
    "R2": ("resnet_pretrained", True),
    "S1": ("resnet_scratch", False),
}

TIME_FIELDS = ("train_seconds", "val_seconds")  # the only log fields a resume may change

# environment fields that must not change when a run resumes: another GPU,
# library version or code can change the numbers (A4 limit), so the run would
# no longer continue exactly as an uninterrupted one
RESUME_MUST_MATCH = ("torch", "torchvision", "cuda", "cudnn", "gpu", "gpu_count", "commit")


# --- one epoch ----------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, device):
    """One pass over the loader in train mode; returns the mean training loss.

    The mean is over images: each batch's mean BCE times its size, summed,
    divided by the number of images (A6). It is measured during the epoch,
    so it mixes the weights of all its steps.
    """
    model.train()
    total = torch.zeros((), dtype=torch.float64, device=device)
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        # squeeze(1): logits (B, 1) -> (B,), matching the labels (src/models.py)
        loss = F.binary_cross_entropy_with_logits(model(x).squeeze(1), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += loss.detach().double() * len(y)
        n += len(y)
    return total.item() / n


@torch.no_grad()
def validation_loss(model, loader, device):
    """Mean BCE over all images of the loader, eval mode, no gradients (A6).

    Per-batch sums, added and divided by the number of images, so a smaller
    last batch is not over-weighted.
    """
    model.eval()
    total = torch.zeros((), dtype=torch.float64, device=device)
    n = 0
    for x, y in loader:
        logits = model(x.to(device)).squeeze(1)
        total += F.binary_cross_entropy_with_logits(
            logits, y.to(device), reduction="sum").double()
        n += len(y)
    return total.item() / n


# --- early stopping -------------------------------------------------------------

class EarlyStopping:
    """A6: an epoch improves if its validation loss is strictly lower than the
    best so far (no minimum change; a tie keeps the earlier epoch). Stop after
    `patience` consecutive epochs without improvement. A NaN loss never
    improves (NaN < x is False)."""

    def __init__(self, patience):
        self.patience = patience
        self.best_loss = math.inf
        self.best_epoch = None
        self.bad_epochs = 0

    def update(self, epoch, loss):
        """Record one epoch; return True if it improved."""
        if loss < self.best_loss:
            self.best_loss, self.best_epoch, self.bad_epochs = loss, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self):
        return self.bad_epochs >= self.patience

    def state_dict(self):
        return {"patience": self.patience, "best_loss": self.best_loss,
                "best_epoch": self.best_epoch, "bad_epochs": self.bad_epochs}

    def load_state_dict(self, state):
        if state["patience"] != self.patience:
            raise ValueError(f"checkpoint patience {state['patience']} != {self.patience}")
        self.best_loss = state["best_loss"]
        self.best_epoch = state["best_epoch"]
        self.bad_epochs = state["bad_epochs"]


# --- optimiser and schedule -----------------------------------------------------

def make_optimizer(model, lr):
    """AdamW (weight decay 0.01) and CosineAnnealingLR(T_max=100, eta_min=0).

    The scheduler is stepped once after each epoch, so epoch e (from 0) trains
    at about lr * (1 + cos(pi e / 100)) / 2. torch computes it recursively
    (CosineAnnealingLR.get_lr, torch 2.16 source), so it matches the closed
    form only up to rounding.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_MAX, eta_min=0.0)
    return optimizer, scheduler


# --- random states and files ------------------------------------------------------

def rng_state():
    """Python, NumPy, PyTorch CPU and (if present) CUDA random states.

    NumPy's key array is stored as an int64 tensor: torch.load with
    weights_only=True refuses NumPy arrays (checked, torch 2.16).
    """
    name, key, pos, has_gauss, gauss = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (name, torch.from_numpy(key.astype(np.int64)), int(pos),
                  int(has_gauss), float(gauss)),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    random.setstate(state["python"])
    name, key, pos, has_gauss, gauss = state["numpy"]
    np.random.set_state((name, key.numpy().astype(np.uint32), pos, has_gauss, gauss))
    torch.set_rng_state(state["torch"])
    if ("cuda" in state) != torch.cuda.is_available():
        raise RuntimeError("checkpoint and this machine differ in CUDA availability")
    if "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(obj, path):
    """torch.save to a temporary file, flush it to disk, then rename it over
    `path`. A crash leaves either the old file or the new one, never a part."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def code_commit():
    """Commit of the code: the COMMIT file of a Kaggle code bundle, else git.
    A dirty working tree is marked, since then the commit is not the code."""
    commit_file = ROOT / "COMMIT"
    if commit_file.exists():
        return commit_file.read_text().strip()
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("+dirty" if dirty else "")


def driver_version(nvidia_smi_output):
    """One driver version from nvidia-smi's per-GPU lines. nvidia-smi ignores
    CUDA_VISIBLE_DEVICES and lists every GPU (seen on Kaggle, 2026-12-20);
    the versions are joined with commas only if they differ."""
    versions = sorted(set(nvidia_smi_output.split()))
    return ",".join(versions) or None


def environment():
    """Versions, GPU and commit, recorded for every session of a run (A6)."""
    cuda = torch.cuda.is_available()
    env = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           # str(): torch.__version__ is a TorchVersion, which torch.load with
           # weights_only=True refuses (checked, torch 2.16)
           "python": platform.python_version(), "torch": str(torch.__version__),
           "torchvision": str(torchvision.__version__), "numpy": str(np.__version__),
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
           "gpu": torch.cuda.get_device_name(0) if cuda else None,
           "gpu_count": torch.cuda.device_count() if cuda else 0,
           "driver": None, "commit": code_commit()}
    if cuda:
        try:
            env["driver"] = driver_version(subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True).stdout)
        except OSError:
            pass
    return env


# --- the loop -----------------------------------------------------------------

def fit(run_dir, model, optimizer, scheduler, train_loader, val_loader, device, settings,
        max_epochs=MAX_EPOCHS, patience=PATIENCE, on_epoch=None):
    """Train with validation after every epoch, early stopping and checkpoints.

    If run_dir holds a checkpoint, the run resumes after its last epoch: the
    model, optimiser, scheduler, early-stopping state, log, all random states
    and both loader generators are restored, so it continues exactly as an
    uninterrupted run would (tested in tests/test_train.py). The caller must
    build everything exactly as for a fresh run first; the checkpoint's
    settings must equal `settings`, and versions, GPU and commit must equal
    those of the run's first session (RESUME_MUST_MATCH). A finished run is
    returned unchanged.

    After each epoch: best.pt (if improved), then checkpoint.pt, then run.json,
    then on_epoch(entry). best.pt is written first so that a checkpoint never
    points to a best epoch whose weights are missing; a crash between the two
    repeats the epoch on resume and rewrites best.pt with the same weights.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path, best_path = run_dir / "checkpoint.pt", run_dir / "best.pt"
    stopper = EarlyStopping(patience)
    log, sessions, stopped, start = [], [], None, 0

    if ckpt_path.exists():
        # map_location="cpu": random states must stay CPU tensors; the model and
        # optimiser copy their tensors to the parameters' device on loading.
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ck["settings"] != settings:
            diff = {k: (ck["settings"].get(k), settings.get(k))
                    for k in set(ck["settings"]) | set(settings)
                    if ck["settings"].get(k) != settings.get(k)}
            raise ValueError(f"{ckpt_path}: settings differ (checkpoint, now): {diff}")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        stopper.load_state_dict(ck["early_stopping"])
        train_loader.generator.set_state(ck["train_generator"])
        val_loader.generator.set_state(ck["val_generator"])
        set_rng_state(ck["rng"])
        log, sessions, stopped = ck["log"], ck["sessions"], ck["stopped"]
        start = ck["epoch"] + 1

    def summary():
        return {"settings": settings, "sessions": sessions, "log": log,
                "best_epoch": stopper.best_epoch, "best_val_loss": stopper.best_loss,
                "stopped": stopped}

    if stopped is not None:
        return summary()
    env = environment()
    if sessions:
        changed = {k: (sessions[0].get(k), env.get(k)) for k in RESUME_MUST_MATCH
                   if sessions[0].get(k) != env.get(k)}
        if changed:
            raise RuntimeError(f"{ckpt_path}: environment differs from the run's first "
                               f"session (then, now): {changed}")
    sessions.append({"start_epoch": start, **env})

    for epoch in range(start, max_epochs):
        lr_used = optimizer.param_groups[0]["lr"]
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        t1 = time.perf_counter()   # .item() in train_one_epoch waited for the GPU
        val_loss = validation_loss(model, val_loader, device)
        t2 = time.perf_counter()
        scheduler.step()
        improved = stopper.update(epoch, val_loss)
        entry = {"epoch": epoch, "lr": lr_used, "train_loss": train_loss,
                 "val_loss": val_loss, "improved": improved,
                 "train_seconds": t1 - t0, "val_seconds": t2 - t1}
        log.append(entry)
        if stopper.should_stop:
            stopped = "early_stopping"
        elif epoch + 1 == max_epochs:
            stopped = "max_epochs"

        if improved:
            atomic_save({"epoch": epoch, "val_loss": val_loss, "settings": settings,
                         "model": model.state_dict()}, best_path)
        atomic_save({
            "settings": settings, "epoch": epoch,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "early_stopping": stopper.state_dict(),
            "train_generator": train_loader.generator.get_state(),
            "val_generator": val_loader.generator.get_state(),
            "rng": rng_state(), "log": log, "sessions": sessions, "stopped": stopped,
        }, ckpt_path)
        atomic_write_json(summary(), run_dir / "run.json")
        if on_epoch is not None:
            on_epoch(entry)
        if stopped is not None:
            break
    return summary()


def train_run(run_dir, data_path, arch, augment, lr, seed, device,
              max_epochs=MAX_EPOCHS, patience=PATIENCE, num_workers=0, on_epoch=None):
    """One training run, in the order A6 fixes: seeds, strict mode and its
    self-check (A4), then data, model, optimiser, scheduler, loaders; then fit,
    which resumes from run_dir if it holds a checkpoint.

    arch: a key of ARCHS. Configurations C1-S1 map to (arch, augment) in
    CONFIGS; the learning-rate runs use each arch with augment=False, seed 100.
    """
    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {tuple(ARCHS)}, got {arch!r}")
    device = torch.device(device)
    settings = {"arch": arch, "augment": bool(augment), "lr": float(lr), "seed": int(seed),
                "batch_size": BATCH_SIZE, "weight_decay": WEIGHT_DECAY, "t_max": T_MAX,
                "eta_min": 0.0, "max_epochs": int(max_epochs), "patience": int(patience),
                "num_workers": int(num_workers), "device_type": device.type,
                "data_file": Path(data_path).name}

    seed_everything(seed)
    set_deterministic()
    check_strict_mode(device)

    pipeline, build = ARCHS[arch]
    ds = build_datasets(data_path, pipeline, augment, splits=("train", "val"))
    model = build().to(device)
    optimizer, scheduler = make_optimizer(model, lr)
    train_loader = make_loader(ds["train"], BATCH_SIZE, shuffle=True, seed=seed,
                               num_workers=num_workers)
    val_loader = make_loader(ds["val"], BATCH_SIZE, shuffle=False, seed=seed,
                             num_workers=num_workers)
    return fit(run_dir, model, optimizer, scheduler, train_loader, val_loader, device,
               settings, max_epochs=max_epochs, patience=patience, on_epoch=on_epoch)
