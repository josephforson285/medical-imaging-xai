"""results/evaluation/sensitivity.json (A10) against a separate computation: ranks via scipy,
own bootstrap loop, scikit-learn-free. Intervals are compared to Monte Carlo accuracy."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "results/evaluation/sensitivity.json"
pytestmark = pytest.mark.skipif(not FILE.exists(), reason="sensitivity.json not present")


def auc(z, n0):
    """Mann-Whitney AUC for rows of z whose first n0 columns are the normal images."""
    n1 = z.shape[1] - n0
    r = rankdata(z, axis=1)[:, n0:].sum(1)
    return (r - n1 * (n1 + 1) / 2) / (n0 * n1)


@pytest.mark.parametrize("part,drop,n", [("distinct_images", True, 621), ("more_resamples", False, 624)])
def test_auc_comparisons(part, drop, n):
    s = json.loads(FILE.read_text())[part]
    d = np.load(ROOT / "results/evaluation/logits.npz")
    y = d["test_labels"].astype(int)
    keep = np.ones(len(y), bool)
    if drop:
        keep[[311, 401, 538]] = False
    y = y[keep]
    assert s["n_test"] == len(y) == n
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    order = np.r_[neg, pos]
    rng = np.random.default_rng(7)               # another seed: agreement to Monte Carlo error only
    idx = np.c_[rng.choice(neg, (4000, len(neg))), rng.choice(pos, (4000, len(pos)))]
    point, boot = {}, {}
    for c in ("C1", "R1", "R2", "S1"):
        z = [d[f"{c}_seed{k}_test"][keep].astype(float) for k in range(3)]
        point[c] = [auc(a[order][None], len(neg))[0] for a in z]
        boot[c] = np.mean([auc(a[idx], len(neg)) for a in z], axis=0)
    for a, b in (("C1", "R1"), ("R1", "R2"), ("C1", "S1")):
        r = s["comparisons"]["roc_auc"][f"{a}-{b}"]
        assert np.allclose(r["per_seed"], np.subtract(point[a], point[b]), atol=1e-12)
        lo, hi = np.percentile(boot[a] - boot[b], [2.5, 97.5])
        assert np.allclose(r["intervals"]["0.95"], [lo, hi], atol=0.0012)
        assert r["intervals"]["0.995"][0] < r["intervals"]["0.95"][0]
