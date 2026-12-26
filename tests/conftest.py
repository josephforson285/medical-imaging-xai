"""Shared test helpers, loaded by pytest itself.

Helpers live here as fixtures instead of being imported from another test
file: `from tests.test_x import ...` fails where another installed package
named `tests` shadows this folder (seen in a Kaggle job, 2026-12-20).
"""

import numpy as np
import pytest


def write_fake_npz(path, size=64, n_train=20, n_val=7, seed=0):
    """Train and val only: if train_run read the test split, np.load would fail."""
    rng = np.random.default_rng(seed)
    np.savez(path,
             train_images=rng.integers(0, 256, (n_train, size, size), dtype=np.uint8),
             train_labels=rng.integers(0, 2, (n_train, 1), dtype=np.uint8),
             val_images=rng.integers(0, 256, (n_val, size, size), dtype=np.uint8),
             val_labels=rng.integers(0, 2, (n_val, 1), dtype=np.uint8))
    return path


@pytest.fixture
def fake_npz():
    """The writer: fake_npz(path) writes a small fake data file and returns path."""
    return write_fake_npz
