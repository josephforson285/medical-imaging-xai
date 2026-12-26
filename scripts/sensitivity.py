"""Exploratory sensitivity checks of the bootstrap intervals (protocol A10).

Uses only the stored logits. The main results stay those of results/evaluation/analysis.json.
Output: results/evaluation/sensitivity.json (refuses to overwrite).

Usage: python scripts/sensitivity.py [--out FILE]
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import analysis, stats  # noqa: E402

DROP = (311, 401, 538)          # second image of each identical test pair (A10)
LEVELS = (0.95, 1 - 0.05 / 6, 0.995)


def one(job):
    n_boot, drop = job
    y_val, y, runs = analysis.load_logits(ROOT / "results/evaluation/logits.npz")
    keep = np.setdiff1d(np.arange(len(y)), drop)
    runs = {r: {"val": z["val"], "test": z["test"][keep]} for r, z in runs.items()}
    original = stats.compare
    analysis.compare = lambda *a: original(*a, levels=LEVELS)
    out = analysis.analyse(y_val, y[keep], runs, n_boot=n_boot)
    return analysis.to_json_safe({
        "n_boot": n_boot, "seed": analysis.SEED, "n_test": int(len(keep)), "levels": list(LEVELS),
        "comparisons": out["comparisons"], "temperature_effect": out["temperature_effect"]})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results/evaluation/sensitivity.json")
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "src", "scripts"], cwd=ROOT, text=True):
        raise SystemExit("uncommitted changes in src/ or scripts/")
    with ProcessPoolExecutor(2) as ex:
        distinct, more = ex.map(one, [(2000, DROP), (10000, ())])
    a.out.write_text(json.dumps({"protocol": "A10 (exploratory)", "code_commit": commit, "dropped_test_indices": DROP,
                                 "distinct_images": distinct, "more_resamples": more}, indent=1) + "\n")


if __name__ == "__main__":
    main()
