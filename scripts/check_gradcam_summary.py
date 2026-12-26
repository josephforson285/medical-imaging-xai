"""Independent check of results/gradcam/summary.json (protocol Section 8, A8): every value is
recomputed from the Grad-CAM job output without src.gradcam or src.gradcam_analysis.

Independent pieces: bilinear upsampling by an explicit 224 x 7 weight matrix (align_corners=False,
source index clamped at 0), the border by an integer pixel rule (22 pixels per side), Spearman's rho
by scipy.stats.spearmanr, statistics by Python's statistics module, A8's display selection replayed,
cells by brute force (also checked against the threshold-(b) confusion matrices in analysis.json).
Counts and indices must agree exactly, numbers to within 1e-12.

Usage: python scripts/check_gradcam_summary.py [--summary F] [--arrays summary_arrays.npz] [--planted]
  --arrays   also check a summary_arrays.npz from scripts/analyse_gradcam.py (mean maps, undefined rho)
  --planted  plant 10 mistakes in copies of summary.json, one at a time; each must be detected
"""

import argparse
import copy
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import scipy.stats

ROOT = Path(__file__).resolve().parents[1]
CELLS = ("TP", "TN", "FP", "FN")


def weights_224():
    """Bilinear weights W (224 x 7): upsampled row d = sum_i W[d, i] * row i."""
    w = np.zeros((224, 7))
    for d in range(224):
        s = max((d + 0.5) * 7 / 224 - 0.5, 0.0)
        i0 = int(np.floor(s))
        i1 = min(i0 + 1, 6)
        w[d, i0] += 1 - (s - i0)
        w[d, i1] += s - i0
    return w


def border_mask():
    outer = np.array([i < 22 or i >= 202 for i in range(224)])
    return outer[:, None] | outer[None, :]


def expected_values(gradcam, logits, analysis, arrays=None):
    """Everything summary.json reports, recomputed. If arrays is given, its mean maps and
    undefined-rho pattern are checked here as well."""
    W, B = weights_224(), border_mask()
    y = logits["test_labels"]
    runs = {}
    for run in sorted(k[:-len("_trained")] for k in gradcam.files if k.endswith("_trained")):
        t = analysis[run]["fitted_on_validation"]["threshold_b"]
        z = logits[f"{run}_test"]
        pred = np.array([float(v) >= float(t) for v in z])
        cells = {"TP": [i for i in range(624) if pred[i] and y[i] == 1],
                 "TN": [i for i in range(624) if not pred[i] and y[i] == 0],
                 "FP": [i for i in range(624) if pred[i] and y[i] == 0],
                 "FN": [i for i in range(624) if not pred[i] and y[i] == 1]}
        cm = analysis[run]["test"]["threshold_b"]
        assert [cm["tp"], cm["tn"], cm["fp"], cm["fn"]] == [len(cells[c]) for c in CELLS], run
        rng = np.random.default_rng(20261221)
        shown = {}
        for c in CELLS:
            pop = np.array(sorted(cells[c]), dtype=np.int64)
            shown[c] = sorted(rng.choice(pop, size=min(8, len(pop)), replace=False).tolist())
        disp = sorted(i for v in shown.values() for i in v)
        M = gradcam[f"{run}_trained"].astype(np.float64)
        border = {}
        for cls, sel in (("pneumonia", pred), ("normal", ~pred)):
            idx = [i for i in range(624) if sel[i]]
            used = [i for i in idx if M[i].sum() > 0]
            U = [W @ M[i] @ W.T for i in used]
            U = [u / u.sum() for u in U]
            sh = [u[B].sum() for u in U]
            mean_map = np.mean(U, axis=0)
            border[cls] = {"n_images": len(idx), "n_used": len(used), "n_zero": len(idx) - len(used),
                           "mean": statistics.fmean(sh), "median": statistics.median(sh),
                           "min": min(sh), "max": max(sh), "mean_map_border_share": mean_map[B].sum()}
            if arrays is not None:
                assert np.abs(arrays[f"{run}_mean_{cls}"] - mean_map).max() < 1e-15, (run, cls)
        similarity = []
        k = 1
        while f"{run}_step{k}" in gradcam.files:
            Sk = gradcam[f"{run}_step{k}"].astype(np.float64)
            rho = []
            for i in range(624):
                a, b = M[i].ravel(), Sk[i].ravel()
                undefined = np.ptp(a) == 0 or np.ptp(b) == 0 or not np.isfinite(b).all()
                rho.append(np.nan if undefined else scipy.stats.spearmanr(a, b).statistic)
            rho = np.array(rho)
            if arrays is not None:
                assert np.array_equal(np.isnan(rho), np.isnan(arrays[f"{run}_rho_step{k}"])), (run, k)
            step = {"step": k}
            for part, idx in (("all", range(624)), ("displayed", disp)):
                v = [rho[i] for i in idx if not np.isnan(rho[i])]
                step[part] = {"n_defined": len(v), "n_undefined": len(idx) - len(v),
                              "median": statistics.median(v) if v else None,
                              "min": min(v) if v else None, "max": max(v) if v else None}
            similarity.append(step)
            k += 1
        runs[run] = {"cells": {c: len(cells[c]) for c in CELLS}, "displayed": shown,
                     "border_share": border, "similarity": similarity}
    return {"runs": runs, "uniform_border_share": float(B.mean())}


def compare(summary, expected, tol=1e-12):
    """Raise AssertionError at the first disagreement; return (values compared, worst difference)."""
    n, worst = 0, 0.0

    def close(a, b):
        nonlocal n, worst
        n += 1
        if a is None or b is None:
            assert a is None and b is None, (a, b)
            return
        worst = max(worst, abs(a - b))
        assert abs(a - b) <= tol, (a, b)

    assert sorted(summary["runs"]) == sorted(expected["runs"]), "runs"
    for run, e in expected["runs"].items():
        s = summary["runs"][run]
        assert s["cells"] == e["cells"], (run, "cells")
        assert s["displayed"] == e["displayed"], (run, "displayed")
        assert s["n_displayed"] == sum(len(v) for v in e["displayed"].values()), (run, "n_displayed")
        for cls, eb in e["border_share"].items():
            sb = s["border_share"][cls]
            for key in ("n_images", "n_used", "n_zero"):
                assert sb[key] == eb[key], (run, cls, key)
            for key in ("mean", "median", "min", "max", "mean_map_border_share"):
                close(sb[key], eb[key])
        assert len(s["similarity"]) == len(e["similarity"]), (run, "steps")
        for ss, es in zip(s["similarity"], e["similarity"]):
            assert ss["step"] == es["step"], (run, "step")
            for part in ("all", "displayed"):
                for key in ("n_defined", "n_undefined"):
                    assert ss[part][key] == es[part][key], (run, ss["step"], part, key)
                for key in ("median", "min", "max"):
                    close(ss[part][key], es[part][key])
    close(summary["settings"]["uniform_border_share"], expected["uniform_border_share"])
    assert expected["uniform_border_share"] == 17776 / 50176
    return n, worst


def plants():
    """10 realistic mistakes, each applied to its own copy of summary.json."""
    def p(path, change):
        def apply(d):
            *keys, last = path
            for k in keys:
                d = d[k]
            d[last] = change(d[last])
        return apply
    R = ("runs",)
    return {
        "border mean +1e-9": p(R + ("C1_seed0", "border_share", "pneumonia", "mean"), lambda v: v + 1e-9),
        "border median +1e-6": p(R + ("S1_seed0", "border_share", "normal", "median"), lambda v: v + 1e-6),
        "rho median +1e-6": p(R + ("R2_seed0", "similarity", 3, "all", "median"), lambda v: v + 1e-6),
        "n_undefined +1": p(R + ("C1_seed0", "similarity", 0, "all", "n_undefined"), lambda v: v + 1),
        "displayed index +1": p(R + ("C2_seed0", "displayed", "FP", 0), lambda v: v + 1),
        "cell count -1": p(R + ("R1_seed0", "cells", "TN"), lambda v: v - 1),
        "displayed rho max -1e-6": p(R + ("S1_seed0", "similarity", 5, "displayed", "max"), lambda v: v - 1e-6),
        "mean-map share +1e-9": p(R + ("C2_seed0", "border_share", "normal", "mean_map_border_share"), lambda v: v + 1e-9),
        "uniform 0.36": p(("settings", "uniform_border_share"), lambda v: 0.36),
        "rho min -> undefined": p(R + ("R1_seed0", "similarity", 0, "all", "min"), lambda v: None),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(ROOT / "results/gradcam/summary.json"))
    ap.add_argument("--arrays", default=None)
    ap.add_argument("--planted", action="store_true")
    args = ap.parse_args(argv)
    summary = json.loads(Path(args.summary).read_text())
    expected = expected_values(np.load(ROOT / "results/gradcam/gradcam.npz"),
                               np.load(ROOT / "results/evaluation/logits.npz"),
                               json.loads((ROOT / "results/evaluation/analysis.json").read_text())["runs"],
                               np.load(args.arrays) if args.arrays else None)
    n, worst = compare(summary, expected)
    print(f"all checks passed; {n} values compared; worst abs difference {worst:.2e}")
    if args.planted:
        missed = []
        for name, plant in plants().items():
            planted = copy.deepcopy(summary)
            plant(planted)
            try:
                compare(planted, expected)
            except AssertionError:
                print(f"planted: {name}: detected")
            else:
                print(f"planted: {name}: MISSED")
                missed.append(name)
        if missed:
            raise SystemExit(f"{len(missed)} planted mistakes missed")
        print(f"all {len(plants())} planted mistakes detected")


if __name__ == "__main__":
    main()
