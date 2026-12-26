"""README results block: up to date, and equal to values recomputed from the logits
with scikit-learn (not with src/). Skipped where the README is absent (Kaggle bundle)."""

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
pytestmark = pytest.mark.skipif(not README.exists(), reason="README.md not present")


def rows():
    text = README.read_text(encoding="utf-8").split("<!-- RESULTS")[1].split("<!-- END")[0]
    return [[c.strip().replace("−", "-") for c in line.strip("|").split("|")]
            for line in text.splitlines() if line.startswith("|")]


def test_block_is_up_to_date():
    subprocess.run([sys.executable, str(ROOT / "scripts/readme_results.py"), "--check"], check=True)


def ece15(y, p):
    # 15 equal-width bins on P(pneumonia); no p lies on an inner bin edge in these data
    b = np.minimum((p * 15).astype(int), 14)
    return sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(15) if (b == k).any())


def test_table_matches_the_logits():
    d = np.load(ROOT / "results/evaluation/logits.npz")
    runs = json.loads((ROOT / "results/evaluation/analysis.json").read_text())["runs"]
    y = d["test_labels"].astype(int)
    auc = {}
    seen = 0
    for r in rows():
        if r[0] not in ("C1", "C2", "R1", "R2", "S1"):
            continue
        vals = []
        for s in range(3):
            run = f"{r[0]}_seed{s}"
            z = d[f"{run}_test"].astype(float)
            tn, fp, fn, tp = confusion_matrix(y, z >= runs[run]["fitted_on_validation"]["threshold_b"]).ravel()
            sens, spec = tp / (tp + fn), tn / (tn + fp)
            vals.append([roc_auc_score(y, z), (sens + spec) / 2, sens, spec, ece15(y, 1 / (1 + np.exp(-z)))])
        vals = np.array(vals)
        auc[r[0]] = vals[:, 0]
        for shown, m, sd in zip(r[2:], vals.mean(0), vals.std(0, ddof=1), strict=True):
            assert shown == f"{m:.3f} ± {sd:.3f}"
        seen += 1
    assert seen == 5
    order = ("C1-R1", "C2-R2", "C1-C2", "R1-R2", "S1-R1", "C1-S1")
    diffs = [r for r in rows() if r[-1] in ("yes", "no")]
    assert len(diffs) == 6
    for name, r in zip(order, diffs):
        a, b = name.split("-")
        d_seed = auc[a] - auc[b]
        assert r[1] == f"{d_seed.mean():+.3f}"
        lo, hi = map(float, re.findall(r"[+-]\d\.\d+", r[2]))
        same_sign = (d_seed > 0).all() or (d_seed < 0).all()
        assert r[3] == ("yes" if same_sign and lo * hi > 0 else "no")


def test_numbers_in_the_prose():
    text = " ".join(README.read_text(encoding="utf-8").split())
    d = np.load(ROOT / "results/evaluation/logits.npz")
    runs = json.loads((ROOT / "results/evaluation/analysis.json").read_text())["runs"]
    normal = {k: d[f"{k}_labels"] == 0 for k in ("val", "test")}
    flags = {k: {r: d[f"{r}_{k}"][normal[k]].astype(float) >= runs[r]["fitted_on_validation"]["threshold_b"]
                 for r in runs} for k in normal}
    votes = sum(f.astype(int) for f in flags["test"].values())
    assert len(runs) == 15
    assert (f"At least one model raised a false alarm on {(votes > 0).sum()} of the {len(votes)}, "
            f"and all 15 did on {(votes == 15).sum()}.") in text
    share = {k: [100 * np.mean([flags[k][f"{c}_seed{s}"].mean() for s in range(3)])
                 for c in ("C1", "C2", "R1", "R2", "S1")] for k in flags}
    assert f"wrongly flagged {min(share['val']):.1f} to {max(share['val']):.1f} % of normal X-rays" in text
    assert f"they flagged {min(share['test']):.0f} to {max(share['test']):.0f} %" in text
    aucs = [np.mean([roc_auc_score(d["test_labels"], d[f"{c}_seed{s}_test"]) for s in range(3)])
            for c in ("C1", "C2", "R1", "R2", "S1")]
    assert min(aucs) > 0.95 and "Every setup scored above 0.95 out of 1, on average" in text


def test_overlap_examples():
    """Counts, and the rule for the pages shown: the two smallest regions that both raters marked."""
    text = README.read_text(encoding="utf-8")
    with open(ROOT / "results/a9/per_map.csv", newline="") as f:
        maps = list(csv.DictReader(f))
    both = {k: sorted((m for m in maps if m[f"joseph_{k}"] == m[f"claude_{k}"] == "yes"),
                      key=lambda m: float(m["r_area"])) for k in ("marker", "device")}
    assert (f"checked {len(maps)} maps" in text and f"in the bright area in {len(both['marker'])} maps "
            f"and a device in {len(both['device'])}." in text)
    shown = [int(i) for i in re.findall(r"part2_item(\d+)\.png", text)]
    assert shown[0::2] == [int(m["item"]) for m in both["marker"][:2]]
    assert shown[1::2] == [int(m["item"]) for m in both["device"][:2]]


def test_local_links_exist():
    for page in (README, ROOT / "docs/reproduce.md"):
        for link in re.findall(r"\]\(([^)#]+)[^)]*\)", page.read_text(encoding="utf-8")):
            assert link.startswith("http") or (page.parent / link).exists(), f"{page.name}: {link}"
