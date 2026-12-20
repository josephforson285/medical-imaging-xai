"""Tests for src/timing.py (A7 cost): call counts, modes, record format."""

import pytest
import torch
import torch.nn as nn

from src.analysis import inference_seconds_per_image
from src.timing import INPUT_SHAPES, repeat_seconds, timing_record


class Counter(nn.Module):
    """Records each forward call: input shape, training flag, grad mode."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(1, 1)
        self.calls = []

    def forward(self, x):
        self.calls.append((tuple(x.shape), self.training, torch.is_grad_enabled()))
        return x.flatten(1)[:, :1]


def test_warmup_and_repeats_call_counts_and_modes():
    m = Counter().train()
    times = repeat_seconds(m, (1, 4, 4), "cpu", batch_size=3, warmup=2, per_repeat=4, repeats=5)
    assert len(times) == 5 and all(t > 0 for t in times)
    assert len(m.calls) == 2 + 5 * 4
    assert set(m.calls) == {((3, 1, 4, 4), False, False)}   # eval mode, no gradients


def test_defaults_follow_a7():
    m = Counter()
    repeat_seconds(m, (1, 2, 2), "cpu")
    assert len(m.calls) == 10 + 5 * 10 and m.calls[0][0] == (64, 1, 2, 2)


def test_input_shapes():
    assert INPUT_SHAPES == {"custom": (1, 224, 224), "resnet18": (3, 224, 224)}


def test_record_is_accepted_by_the_analysis(monkeypatch):
    monkeypatch.setattr("src.timing.INPUT_SHAPES", {"custom": (1, 2, 2), "resnet18": (3, 2, 2)})
    rec = timing_record({"custom": Counter(), "resnet18": Counter()}, "cpu", {"device": "cpu"})
    per_image = inference_seconds_per_image(rec)
    assert set(per_image) == {"custom", "resnet18"}
    assert per_image["custom"] == pytest.approx(sorted(rec["models"]["custom"])[2] / 640)
