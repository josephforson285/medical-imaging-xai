"""Tests for src/repro.py (protocol Section 4, amendment A4)."""

import random

import numpy as np
import pytest
import torch

from src.repro import seed_everything, set_deterministic


@pytest.fixture
def restore_torch_flags():
    saved = (torch.are_deterministic_algorithms_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    yield
    torch.use_deterministic_algorithms(saved[0])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[1], saved[2]


def draws():
    return random.random(), np.random.rand(), torch.rand(1).item()


def test_seed_everything_repeats_all_three_generators():
    seed_everything(5)
    a = draws()
    seed_everything(5)
    assert draws() == a
    seed_everything(6)
    b = draws()
    assert all(x != y for x, y in zip(a, b))  # each generator depends on the seed


def test_set_deterministic_sets_all_flags(restore_torch_flags):
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True
    set_deterministic()
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark


# --- check_strict_mode (A4 self-check) ----------------------------------------

import src.repro as repro  # noqa: E402
from src.repro import check_strict_mode  # noqa: E402

NOT_DETERMINISTIC = RuntimeError(
    "adaptive_avg_pool2d_backward_cuda does not have a deterministic implementation")


def test_check_refuses_when_strict_mode_off(restore_torch_flags):
    torch.use_deterministic_algorithms(False)
    with pytest.raises(RuntimeError, match="strict mode is not on"):
        check_strict_mode("cpu")


def test_check_refuses_warn_only(restore_torch_flags):
    torch.use_deterministic_algorithms(True, warn_only=True)
    with pytest.raises(RuntimeError, match="strict mode is not on"):
        check_strict_mode("cpu")


def test_check_passes_on_cpu_with_strict_mode(restore_torch_flags):
    set_deterministic()
    check_strict_mode("cpu")


# The CUDA branch, with the GPU operation replaced (no GPU on the laptop; the
# real operation is checked on Kaggle, kaggle/06_strict_check).
def test_cuda_branch_passes_when_operation_is_stopped(restore_torch_flags, monkeypatch):
    def stopped(device):
        raise NOT_DETERMINISTIC
    monkeypatch.setattr(repro, "_canary_backward", stopped)
    set_deterministic()
    check_strict_mode("cuda")


def test_cuda_branch_fails_when_operation_runs(restore_torch_flags, monkeypatch):
    monkeypatch.setattr(repro, "_canary_backward", lambda device: None)
    set_deterministic()
    with pytest.raises(RuntimeError, match="did not stop"):
        check_strict_mode("cuda")


def test_cuda_branch_passes_other_errors_on(restore_torch_flags, monkeypatch):
    def broken(device):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(repro, "_canary_backward", broken)
    set_deterministic()
    with pytest.raises(RuntimeError, match="out of memory"):
        check_strict_mode("cuda")


def test_canary_runs_on_cpu_without_error(restore_torch_flags):
    # On CPU the operation is deterministic, so strict mode lets it run.
    set_deterministic()
    repro._canary_backward("cpu")
