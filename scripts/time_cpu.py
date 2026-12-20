"""Laptop CPU inference timing (protocol Section 5, amendment A7, cost).

Same measurement as the GPU timing in kaggle/10_evaluation (src/timing.py):
random inputs, batch 64, eval mode, no gradients, 10 warm-up batches, then
5 repeats of 10 batches; fresh models (the computation does not depend on the
weights), after seed_everything(0) and set_deterministic(), as in the job.
PyTorch's default thread count is used and recorded, with the CPU model,
power source and load, since these change CPU timings.

Refuses to run on a dirty working tree (the commit would not identify the
code) or to overwrite an existing output. The output is the --cpu-timing input
of scripts/analyse.py.
Usage: python scripts/time_cpu.py <out.json> [--allow-dirty]   (dry runs only)
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.analysis import inference_seconds_per_image  # noqa: E402
from src.models import CustomCNN, resnet18  # noqa: E402
from src.repro import check_strict_mode, seed_everything, set_deterministic  # noqa: E402
from src.timing import timing_record  # noqa: E402
from src.train import code_commit  # noqa: E402


def read_text(path):
    """Stripped contents of a system file, or None if it cannot be read."""
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def cpu_model(cpuinfo="/proc/cpuinfo"):
    """The 'model name' line of /proc/cpuinfo (Linux); platform.processor() is often empty there."""
    text = read_text(cpuinfo) or ""
    for line in text.splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or None


def on_ac_power(supply_dir="/sys/class/power_supply"):
    """True/False from the first mains supply's 'online' file; None if there is none."""
    root = Path(supply_dir)
    if not root.is_dir():
        return None
    for d in sorted(root.iterdir()):
        if read_text(d / "type") == "Mains":
            online = read_text(d / "online")
            if online in ("0", "1"):
                return online == "1"
    return None


def cpu_environment():
    """No host name or user name: the file is committed."""
    return {
        "device": "cpu", "cpu_model": cpu_model(), "logical_cpus": os.cpu_count(),
        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"),
        "mkldnn": torch.backends.mkldnn.is_available(),
        "governor": read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "on_ac_power": on_ac_power(),
        "python": platform.python_version(), "torch": str(torch.__version__),
        "numpy": str(np.__version__), "os": platform.system(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "commit": code_commit(),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--allow-dirty", action="store_true", help="dry runs only")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; the measurement is not overwritten")
    commit = code_commit()
    if commit is None or (commit.endswith("+dirty") and not args.allow_dirty):
        raise SystemExit(f"code commit {commit}: commit the code first")

    seed_everything(0)
    set_deterministic()
    check_strict_mode("cpu")
    env = cpu_environment()
    env["started"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    env["loadavg_before"] = list(os.getloadavg())
    record = timing_record({"custom": CustomCNN(), "resnet18": resnet18(pretrained=False)}, "cpu", env)
    # record["environment"] is env itself, so these two fields reach the file
    env["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    env["loadavg_after"] = list(os.getloadavg())

    per_image = inference_seconds_per_image(record)   # the analysis's own checks, before writing
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(f"wrote {out}; ms per image: "
          + ", ".join(f"{k} {1000 * v:.3f}" for k, v in per_image.items()))


if __name__ == "__main__":
    main()
