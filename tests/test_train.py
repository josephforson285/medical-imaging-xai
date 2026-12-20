"""Tests for src/train.py (protocol Section 4, amendment A6).

References are independent of the code under test: scikit-learn's log_loss for
the losses, the closed-form cosine for the schedule, hand-worked sequences for
early stopping, and an uninterrupted run for resume.
"""

import json
import math
import random

import numpy as np
import pytest
import torch
import torch.nn as nn
from sklearn.metrics import log_loss
from torch.utils.data import DataLoader, Dataset, TensorDataset

import src.train as train
from src.data import make_loader
from src.repro import seed_everything, set_deterministic
from src.train import (
    EarlyStopping, atomic_save, fit, make_optimizer, rng_state, set_rng_state,
    train_one_epoch, train_run, validation_loss,
)


@pytest.fixture(autouse=True)
def restore_torch_flags():
    saved = (torch.are_deterministic_algorithms_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    yield
    torch.use_deterministic_algorithms(saved[0])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[1], saved[2]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# --- losses ---------------------------------------------------------------------

def fixed_data(n=10, d=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    y = (torch.rand(n, generator=g) < 0.6).float()
    return x, y


def test_validation_loss_is_mean_over_images():
    # 10 images in batches of 3: the last batch has 1 image.
    x, y = fixed_data()
    torch.manual_seed(0)   # fixed weights: for some draws the two means nearly coincide
    model = nn.Linear(3, 1)
    loader = DataLoader(TensorDataset(x, y), batch_size=3)
    got = validation_loss(model, loader, "cpu")
    with torch.no_grad():
        z = model(x).squeeze(1).double().numpy()
    expected = log_loss(y.numpy(), sigmoid(z), labels=[0, 1])
    assert got == pytest.approx(expected, rel=1e-6)
    # the mean of the per-batch means is a different number, so the test can
    # tell the two apart
    batch_means = [log_loss(y[i:i + 3].numpy(), sigmoid(z[i:i + 3]), labels=[0, 1])
                   for i in range(0, 10, 3)]
    assert abs(np.mean(batch_means) - expected) > 1e-3


class GradProbe(nn.Linear):
    """Records whether autograd was on during its forward pass."""

    def forward(self, x):
        self.grad_enabled = torch.is_grad_enabled()
        return super().forward(x)


def test_validation_loss_runs_without_autograd():
    x, y = fixed_data()
    model = GradProbe(3, 1)
    validation_loss(model, DataLoader(TensorDataset(x, y), batch_size=4), "cpu")
    assert model.grad_enabled is False


def test_validation_loss_uses_eval_mode_and_no_gradients():
    x, y = fixed_data(n=8, d=4)
    model = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Linear(4, 1))
    model.train()
    bn = model[1]
    before = bn.running_mean.clone()
    validation_loss(model, DataLoader(TensorDataset(x, y), batch_size=3), "cpu")
    assert not model.training
    assert torch.equal(bn.running_mean, before)       # eval mode: statistics unchanged
    assert all(p.grad is None for p in model.parameters())


def test_train_one_epoch_mean_over_images_and_updates():
    # lr = 0 keeps the weights fixed (AdamW's decay is lr * weight_decay), so
    # every batch sees the same model and the mean can be checked exactly.
    x, y = fixed_data()
    torch.manual_seed(0)
    model = nn.Linear(3, 1)
    loader = DataLoader(TensorDataset(x, y), batch_size=3)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0)
    with torch.no_grad():
        z = model(x).squeeze(1).double().numpy()
    got = train_one_epoch(model, loader, opt, "cpu")
    assert model.training
    assert got == pytest.approx(log_loss(y.numpy(), sigmoid(z), labels=[0, 1]), rel=1e-6)
    # with lr > 0 the weights change
    before = [p.clone() for p in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    train_one_epoch(model, loader, opt, "cpu")
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


# --- early stopping -------------------------------------------------------------

def run_stopper(losses, patience):
    s = EarlyStopping(patience)
    for epoch, loss in enumerate(losses):
        s.update(epoch, loss)
        if s.should_stop:
            return s, epoch
    return s, None


def test_early_stopping_strict_improvement_and_patience():
    # best at epoch 2 (0.5); epoch 3 ties it (not an improvement); 3 bad
    # epochs (3, 4, 5) with patience 3 -> stop after epoch 5
    s, stop = run_stopper([0.9, 0.7, 0.5, 0.5, 0.6, 0.55, 0.1], patience=3)
    assert (s.best_epoch, s.best_loss, stop) == (2, 0.5, 5)


def test_early_stopping_counter_resets_on_improvement():
    s, stop = run_stopper([1.0, 1.1, 1.2, 0.9, 1.0, 1.0, 1.0], patience=3)
    assert (s.best_epoch, stop) == (3, 6)
    s, stop = run_stopper([1.0, 1.1, 0.8, 0.9], patience=3)
    assert (s.best_epoch, stop) == (2, None)


def test_early_stopping_nan_never_improves():
    s, stop = run_stopper([0.5, float("nan"), float("nan")], patience=2)
    assert (s.best_epoch, stop) == (0, 2)
    s, stop = run_stopper([float("nan")], patience=1)
    assert (s.best_epoch, stop) == (None, 0)


def test_early_stopping_state_round_trip():
    s, _ = run_stopper([0.9, 0.7, 0.8], patience=5)
    t = EarlyStopping(5)
    t.load_state_dict(s.state_dict())
    assert t.state_dict() == s.state_dict()
    with pytest.raises(ValueError):
        EarlyStopping(4).load_state_dict(s.state_dict())


# --- optimiser and schedule -----------------------------------------------------

def test_optimizer_settings():
    opt, _ = make_optimizer(nn.Linear(2, 1), lr=3e-4)
    assert isinstance(opt, torch.optim.AdamW)
    group = opt.param_groups[0]
    assert (group["lr"], group["weight_decay"]) == (3e-4, 0.01)


def test_schedule_matches_closed_form():
    lr = 1e-3
    opt, sched = make_optimizer(nn.Linear(2, 1), lr=lr)
    used = []
    for _ in range(100):
        used.append(opt.param_groups[0]["lr"])
        opt.step()          # no gradients, so no change; keeps torch's step order
        sched.step()
    expected = [lr * (1 + math.cos(math.pi * e / 100)) / 2 for e in range(100)]
    assert used[0] == lr
    np.testing.assert_allclose(used, expected, rtol=1e-9, atol=1e-18)
    assert used[99] == pytest.approx(lr * (1 + math.cos(0.99 * math.pi)) / 2, rel=1e-9)


# --- random states and files ------------------------------------------------------

def draws():
    return random.random(), float(np.random.rand()), torch.rand(1).item()


def test_rng_state_round_trip_through_file(tmp_path):
    seed_everything(3)
    state = rng_state()
    a = draws()
    atomic_save(state, tmp_path / "rng.pt")
    seed_everything(4)                        # move all generators elsewhere
    set_rng_state(torch.load(tmp_path / "rng.pt", weights_only=True))
    assert draws() == a


def test_atomic_save_keeps_old_file_on_crash(tmp_path, monkeypatch):
    path = tmp_path / "x.pt"
    atomic_save({"v": torch.tensor(1)}, path)

    def crash(obj, f):
        f.write(b"partial")
        raise OSError("disk full")
    monkeypatch.setattr(torch, "save", crash)
    with pytest.raises(OSError):
        atomic_save({"v": torch.tensor(2)}, path)
    monkeypatch.undo()
    assert torch.load(path, weights_only=True)["v"].item() == 1


def test_driver_version_one_line_per_gpu():
    # the Kaggle output that showed the problem: two GPUs, one driver
    assert train.driver_version("580.178.04\n580.178.04\n") == "580.178.04"
    assert train.driver_version("1.0\n2.0\n") == "1.0,2.0"
    assert train.driver_version("") is None


# --- fit: resume, stopping, refusal -------------------------------------------------

class NoisyData(Dataset):
    """Items draw from Python's, NumPy's and torch's global generators, like
    augmentation does, so a resume that misses any of them is detected."""

    def __init__(self, n=40, seed=0, noisy=True):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 4, generator=g)
        self.y = (self.x[:, 0] > 0).float()
        self.noisy = noisy

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        if not self.noisy:    # validation: no randomness, as in the real pipeline
            return self.x[i], self.y[i]
        noise = 0.1 * (torch.randn(4) + float(np.random.randn()) + random.random())
        return self.x[i] + noise, self.y[i]


SETTINGS = {"test": True}


def build_small(seed=7, lr=0.05):
    """Everything in A6's order, as train_run does, on a tiny problem."""
    seed_everything(seed)
    set_deterministic()
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.ReLU(), nn.Linear(8, 1))
    opt, sched = make_optimizer(model, lr)
    train_loader = make_loader(NoisyData(seed=0), 6, shuffle=True, seed=seed)  # 40 = 6*6 + 4
    val_loader = make_loader(NoisyData(n=10, seed=1, noisy=False), 4, shuffle=False,
                             seed=seed)
    return model, opt, sched, train_loader, val_loader


def run_small(run_dir, max_epochs, patience=100, interrupt_after=None):
    model, opt, sched, tl, vl = build_small()

    def on_epoch(entry):
        if interrupt_after is not None and entry["epoch"] == interrupt_after:
            raise KeyboardInterrupt
    out = fit(run_dir, model, opt, sched, tl, vl, "cpu", SETTINGS,
              max_epochs=max_epochs, patience=patience, on_epoch=on_epoch)
    return out, model, opt


def without_times(log):
    return [{k: v for k, v in e.items() if k not in train.TIME_FIELDS} for e in log]


def assert_same_state(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_resume_is_bit_identical(tmp_path):
    ref, ref_model, ref_opt = run_small(tmp_path / "ref", max_epochs=6)
    with pytest.raises(KeyboardInterrupt):
        run_small(tmp_path / "cut", max_epochs=6, interrupt_after=2)
    out, model, opt = run_small(tmp_path / "cut", max_epochs=6)
    assert [e["epoch"] for e in out["log"]] == list(range(6))
    assert without_times(out["log"]) == without_times(ref["log"])
    assert_same_state(model.state_dict(), ref_model.state_dict())
    a, b = opt.state_dict()["state"], ref_opt.state_dict()["state"]
    for k in b:
        for name in b[k]:
            assert torch.equal(a[k][name], b[k][name])
    best_a = torch.load(tmp_path / "cut/best.pt", weights_only=True)
    best_b = torch.load(tmp_path / "ref/best.pt", weights_only=True)
    assert best_a["epoch"] == best_b["epoch"]
    assert_same_state(best_a["model"], best_b["model"])
    assert [s["start_epoch"] for s in out["sessions"]] == [0, 3]
    assert out["stopped"] == ref["stopped"] == "max_epochs"


def test_resume_detects_missing_random_state(tmp_path, monkeypatch):
    # Deliberate mistake: restore nothing random. The resumed run must then
    # differ from the uninterrupted one, so the test above can fail.
    ref, ref_model, _ = run_small(tmp_path / "ref", max_epochs=5)
    with pytest.raises(KeyboardInterrupt):
        run_small(tmp_path / "cut", max_epochs=5, interrupt_after=1)
    monkeypatch.setattr(train, "set_rng_state", lambda state: None)
    out, model, _ = run_small(tmp_path / "cut", max_epochs=5)
    assert without_times(out["log"]) != without_times(ref["log"])
    assert not torch.equal(model[0].weight, ref_model[0].weight)


def test_logged_lr_follows_schedule_and_best_weights_reproduce_val_loss(tmp_path):
    out, _, _ = run_small(tmp_path / "r", max_epochs=5)
    lrs = [e["lr"] for e in out["log"]]
    np.testing.assert_allclose(
        lrs, [0.05 * (1 + math.cos(math.pi * e / 100)) / 2 for e in range(5)], rtol=1e-9)
    best_epoch = min(range(5), key=lambda e: (out["log"][e]["val_loss"], e))
    assert out["best_epoch"] == best_epoch
    best = torch.load(tmp_path / "r/best.pt", weights_only=True)
    model, _, _, _, vl = build_small()
    model.load_state_dict(best["model"])
    assert validation_loss(model, vl, "cpu") == out["log"][best_epoch]["val_loss"]
    saved = json.loads((tmp_path / "r/run.json").read_text())
    assert saved["best_epoch"] == best_epoch and len(saved["log"]) == 5


def test_early_stopping_ends_run_and_finished_run_is_not_retrained(tmp_path):
    # lr 0: the weights never change, so no epoch after the first improves
    # (BatchNorm statistics do change, so improvement is still possible in
    # principle; checked below from the log itself)
    model, opt, sched, tl, vl = build_small(lr=0.0)
    out = fit(tmp_path / "s", model, opt, sched, tl, vl, "cpu", SETTINGS,
              max_epochs=50, patience=3)
    improved = [e["epoch"] for e in out["log"] if e["improved"]]
    last_improvement = improved[-1]
    assert out["stopped"] == "early_stopping"
    assert len(out["log"]) == last_improvement + 1 + 3
    again = fit(tmp_path / "s", *build_small(lr=0.0), "cpu", SETTINGS,
                max_epochs=50, patience=3)
    assert again["log"] == out["log"] and again["sessions"] == out["sessions"]


def test_resume_in_a_run_without_improvement_stops_at_the_same_epoch(tmp_path):
    # Interrupt right after the best epoch, so the resumed run must carry on
    # the count of epochs without improvement (and the best loss) correctly.
    def run(name, interrupt_after=None):
        model, opt, sched, tl, vl = build_small(lr=0.0)

        def on_epoch(entry):
            if entry["epoch"] == interrupt_after:
                raise KeyboardInterrupt
        return fit(tmp_path / name, model, opt, sched, tl, vl, "cpu", SETTINGS,
                   max_epochs=50, patience=3, on_epoch=on_epoch)

    ref = run("ref")
    assert ref["stopped"] == "early_stopping"
    cut_at = ref["best_epoch"] + 1        # first epoch of the final run without improvement
    assert cut_at < len(ref["log"]) - 1   # the interruption falls inside that run
    with pytest.raises(KeyboardInterrupt):
        run("cut", interrupt_after=cut_at)
    out = run("cut")
    assert without_times(out["log"]) == without_times(ref["log"])
    assert (out["best_epoch"], out["stopped"]) == (ref["best_epoch"], ref["stopped"])
    a = torch.load(tmp_path / "cut/best.pt", weights_only=True)
    b = torch.load(tmp_path / "ref/best.pt", weights_only=True)
    assert a["epoch"] == b["epoch"]
    assert_same_state(a["model"], b["model"])


def test_resume_refuses_other_environment(tmp_path, monkeypatch):
    with pytest.raises(KeyboardInterrupt):
        run_small(tmp_path / "x", max_epochs=3, interrupt_after=0)
    real = train.environment
    monkeypatch.setattr(train, "environment", lambda: {**real(), "gpu": "another GPU"})
    with pytest.raises(RuntimeError, match="environment differs"):
        run_small(tmp_path / "x", max_epochs=3)


def test_resume_refuses_other_settings(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run_small(tmp_path / "x", max_epochs=3, interrupt_after=0)
    with pytest.raises(ValueError, match="settings differ"):
        fit(tmp_path / "x", *build_small(), "cpu", {"test": False}, max_epochs=3)


# --- train_run: real models, real pipeline, small fake data file -------------------

def fake_npz(path, size=64, n_train=20, n_val=7, seed=0):
    """Train and val only: if train_run read the test split, np.load would fail."""
    rng = np.random.default_rng(seed)
    np.savez(path,
             train_images=rng.integers(0, 256, (n_train, size, size), dtype=np.uint8),
             train_labels=rng.integers(0, 2, (n_train, 1), dtype=np.uint8),
             val_images=rng.integers(0, 256, (n_val, size, size), dtype=np.uint8),
             val_labels=rng.integers(0, 2, (n_val, 1), dtype=np.uint8))
    return path


@pytest.mark.parametrize("arch, augment", [("custom", True), ("resnet_scratch", False)])
def test_train_run_resume_is_bit_identical(tmp_path, monkeypatch, arch, augment):
    data = fake_npz(tmp_path / "fake.npz")
    monkeypatch.setattr(train, "BATCH_SIZE", 8)   # 20 images: batches of 8, 8, 4

    def run(name, interrupt=False):
        def on_epoch(entry):
            if interrupt and entry["epoch"] == 0:
                raise KeyboardInterrupt
        return train_run(tmp_path / name, data, arch, augment, lr=1e-3, seed=0,
                         device="cpu", max_epochs=2, on_epoch=on_epoch)

    ref = run("ref")
    with pytest.raises(KeyboardInterrupt):
        run("cut", interrupt=True)
    out = run("cut")
    assert without_times(out["log"]) == without_times(ref["log"])
    a = torch.load(tmp_path / "cut/checkpoint.pt", weights_only=True)
    b = torch.load(tmp_path / "ref/checkpoint.pt", weights_only=True)
    assert_same_state(a["model"], b["model"])
    assert out["settings"]["batch_size"] == 8 and out["settings"]["arch"] == arch
    assert out["sessions"][0]["torch"] == str(torch.__version__)
