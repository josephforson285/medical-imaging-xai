"""Tests for scripts/time_cpu.py (A7 cost, laptop CPU): refusals, environment, record."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from src.analysis import inference_seconds_per_image


def load_script():
    """Loaded by file path: `import scripts.time_cpu` can be shadowed by an
    installed package named `scripts` (see tests/test_analysis.py)."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "time_cpu.py"
    spec = importlib.util.spec_from_file_location("time_cpu_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def restore_torch_flags():
    saved = (torch.are_deterministic_algorithms_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    yield
    torch.use_deterministic_algorithms(saved[0])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[1], saved[2]


class Tiny(nn.Module):
    """Stands in for both models; counts forward calls and records the mode."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(1, 1)
        self.calls = []

    def forward(self, x):
        self.calls.append((tuple(x.shape), self.training, torch.is_grad_enabled(),
                           torch.are_deterministic_algorithms_enabled()))
        return x.flatten(1)[:, :1]


@pytest.fixture
def script(monkeypatch):
    """The script with tiny inputs and stand-in models, and a clean commit."""
    m = load_script()
    monkeypatch.setattr("src.timing.INPUT_SHAPES", {"custom": (1, 2, 2), "resnet18": (3, 2, 2)})
    made = {}
    monkeypatch.setattr(m, "CustomCNN", lambda: made.setdefault("custom", Tiny()))
    monkeypatch.setattr(m, "resnet18", lambda pretrained: made.setdefault(f"resnet18_{pretrained}", Tiny()))
    monkeypatch.setattr(m, "code_commit", lambda: "abc123")
    m.made = made
    return m


# --- refusals -------------------------------------------------------------------

def test_refuses_existing_output(script, tmp_path):
    out = tmp_path / "cpu_timing.json"
    out.write_text("earlier measurement")
    with pytest.raises(SystemExit, match="exists"):
        script.main([str(out)])
    assert out.read_text() == "earlier measurement"
    assert script.made == {}            # refused before any timing


@pytest.mark.parametrize("commit", ["abc123+dirty", None])
def test_refuses_dirty_or_unknown_commit(script, tmp_path, monkeypatch, commit):
    monkeypatch.setattr(script, "code_commit", lambda: commit)
    out = tmp_path / "t.json"
    with pytest.raises(SystemExit, match="commit"):
        script.main([str(out)])
    assert not out.exists() and script.made == {}


def test_allow_dirty_for_dry_runs(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "code_commit", lambda: "abc123+dirty")
    out = tmp_path / "t.json"
    script.main([str(out), "--allow-dirty"])
    assert json.loads(out.read_text())["environment"]["commit"] == "abc123+dirty"


def test_allow_dirty_does_not_allow_unknown_commit(script, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "code_commit", lambda: None)
    with pytest.raises(SystemExit, match="commit"):
        script.main([str(tmp_path / "t.json"), "--allow-dirty"])


# --- the record -----------------------------------------------------------------

def test_record_settings_models_and_environment(script, tmp_path):
    out = tmp_path / "sub" / "cpu_timing.json"
    script.main([str(out)])
    rec = json.loads(out.read_text())

    # the A7 settings, and the format the analysis reads
    assert (rec["batch_size"], rec["warmup_batches"], rec["batches_per_repeat"]) == (64, 10, 10)
    per_image = inference_seconds_per_image(rec)
    assert set(per_image) == {"custom", "resnet18"}

    # ResNet18 from scratch (no weight download), as in the GPU job; each model
    # called 10 + 5 x 10 times, eval mode, no gradients, strict mode on
    assert set(script.made) == {"custom", "resnet18_False"}
    assert script.made["custom"].calls[0][0] == (64, 1, 2, 2)
    assert script.made["resnet18_False"].calls[0][0] == (64, 3, 2, 2)
    for m in script.made.values():
        assert len(m.calls) == 60
        assert {c[1:] for c in m.calls} == {(False, False, True)}

    env = rec["environment"]
    assert env["device"] == "cpu" and env["commit"] == "abc123"
    assert env["threads"] == torch.get_num_threads()
    assert env["interop_threads"] == torch.get_num_interop_threads()
    assert env["deterministic"] is True
    assert env["torch"] == str(torch.__version__)
    for key in ("cpu_model", "logical_cpus", "on_ac_power", "governor", "mkldnn", "python",
                "numpy", "omp_num_threads_env", "started", "finished"):
        assert key in env
    # fields added after the timing reach the file
    assert len(env["loadavg_before"]) == 3 and len(env["loadavg_after"]) == 3
    assert env["started"] <= env["finished"]


def test_no_host_or_user_name_in_record(script, tmp_path):
    import getpass
    import socket
    out = tmp_path / "t.json"
    script.main([str(out)])
    text = out.read_text()
    assert socket.gethostname() not in text
    assert getpass.getuser() not in text


# --- helpers --------------------------------------------------------------------

def test_cpu_model_parsing(tmp_path):
    m = load_script()
    f = tmp_path / "cpuinfo"
    f.write_text("processor\t: 0\nvendor_id\t: X\nmodel name\t: Example CPU @ 2.0GHz\n"
                 "processor\t: 1\nmodel name\t: Example CPU @ 2.0GHz\n")
    assert m.cpu_model(str(f)) == "Example CPU @ 2.0GHz"


def test_on_ac_power(tmp_path):
    m = load_script()
    assert m.on_ac_power(str(tmp_path / "missing")) is None

    def supply(name, kind, online=None):
        d = tmp_path / name
        d.mkdir()
        (d / "type").write_text(kind + "\n")
        if online is not None:
            (d / "online").write_text(online + "\n")

    supply("BAT0", "Battery")
    assert m.on_ac_power(str(tmp_path)) is None          # battery only
    supply("AC", "Mains", "0")
    assert m.on_ac_power(str(tmp_path)) is False
    (tmp_path / "AC" / "online").write_text("1\n")
    assert m.on_ac_power(str(tmp_path)) is True
