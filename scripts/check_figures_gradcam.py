"""Check results/figures/gradcam_figures.json (written by scripts/figures_gradcam.py) against the
source files, independently of src.gradcam and of the figure script.

Checks: input hashes; the data file is the published one (MD5) and the run was not a dry run, from a
clean commit; presentation settings as fixed before the run; every displayed panel (cell order,
indices from summary.json, cell recomputed from the stored logit, labels from logits.npz and the data
file, z, map maximum, blank flag, and that the 3-decimal z and t_b shown cannot be read on the wrong
side of each other); each mean map recomputed here (own bilinear upsampling) with n, border share
(against summary.json), sum and value range, and the shared colour maximum; the randomisation values
against summary.json; the PNG hashes and sizes.

Usage: python scripts/check_figures_gradcam.py [--figures DIR] [--data F] [--planted]
  --planted  plant 14 mistakes in copies of gradcam_figures.json, one at a time; each must be detected
Exit code 1 on any problem.
"""

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RUNS = ["C1_seed0", "C2_seed0", "R1_seed0", "R2_seed0", "S1_seed0"]
CELLS = ["TP", "TN", "FP", "FN"]
PNGS = [f"gradcam_displayed_{r[:2]}.png" for r in RUNS] + ["gradcam_mean_maps.png", "gradcam_randomisation.png"]
PRESENTATION = {"cmap": "viridis", "alpha": 0.5, "border_px": 22, "dpi": 330, "xray_range": [0, 255],
                "logit_decimals": 3}


def upsample_224(m):
    """Bilinear 7 -> 224, align_corners=False: output pixel d reads source (d + 0.5) / 32 - 0.5,
    clipped to [0, 6]; separable, so rows then columns."""
    src = np.clip((np.arange(224) + 0.5) / 32 - 0.5, 0, 6)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, 6)
    fr = src - lo
    rows = m[lo, :] * (1 - fr)[:, None] + m[hi, :] * fr[:, None]
    return rows[:, lo] * (1 - fr)[None, :] + rows[:, hi] * fr[None, :]


def facts(figdir, data_path):
    R = ROOT / "results"
    with np.load(R / "gradcam/gradcam.npz") as g:
        trained = {r: g[f"{r}_trained"].astype(np.float64) for r in RUNS}
        y_g = g["test_labels"].astype(np.int64)
    with np.load(R / "evaluation/logits.npz") as d:
        y = d["test_labels"].astype(np.int64)
        z = {r: d[f"{r}_test"].astype(np.float64) for r in RUNS}
    with np.load(data_path) as d:
        y_data = d["test_labels"].reshape(-1).astype(np.int64)
    border = np.zeros((224, 224), bool)
    border[:22, :] = border[-22:, :] = border[:, :22] = border[:, -22:] = True
    means = {}
    for r in RUNS:
        means[r] = {}
        pred = z[r] >= json.loads((R / "evaluation/analysis.json").read_text())["runs"][r]["fitted_on_validation"]["threshold_b"]
        for cls, sel in (("pneumonia", pred), ("normal", ~pred)):
            ups = [upsample_224(trained[r][i]) for i in np.flatnonzero(sel)]
            used = [u / u.sum() for u in ups if u.sum() > 0]
            m = np.mean(used, axis=0)
            means[r][cls] = {"n_used": len(used), "n_zero": len(ups) - len(used), "share": float(m[border].sum()),
                             "sum": float(m.sum()), "min": float(m.min() * 50176), "max": float(m.max() * 50176)}
    return {"trained": trained, "y": y, "y_g": y_g, "y_data": y_data, "z": z, "means": means,
            "summary": json.loads((R / "gradcam/summary.json").read_text()),
            "analysis": json.loads((R / "evaluation/analysis.json").read_text())["runs"],
            "md5_published": json.loads((R / "data_checks/md5.json").read_text())["files"]["pneumoniamnist_224.npz"]["published"],
            "data_md5": hashlib.md5(Path(data_path).read_bytes()).hexdigest(),
            "sha": {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in
                    {"gradcam": R / "gradcam/gradcam.npz", "logits": R / "evaluation/logits.npz",
                     "analysis": R / "evaluation/analysis.json", "summary": R / "gradcam/summary.json"}.items()},
            "png_sha": {n: hashlib.sha256((figdir / n).read_bytes()).hexdigest() for n in PNGS},
            "png_size": {n: Image.open(figdir / n).size for n in PNGS}}


def check(rec, F):
    problems = []
    bad = problems.append
    S, A = F["summary"], F["analysis"]
    if not (np.array_equal(F["y"], F["y_g"]) and np.array_equal(F["y"], F["y_data"])):
        bad("test labels differ between logits.npz, gradcam.npz and the data file")
    for k in ("gradcam", "logits", "analysis", "summary"):
        if rec["inputs"][k]["sha256"] != F["sha"][k]:
            bad(f"input {k} hash")
    for k in ("gradcam", "logits", "analysis"):
        if S["inputs"][k]["sha256"] != F["sha"][k]:
            bad(f"summary.json was computed from another {k}")
    if rec["dry_run"] or not rec["data"]["published_md5"] or rec["data"]["md5"] != F["md5_published"] \
            or F["data_md5"] != F["md5_published"]:
        bad("not a run on the published data file")
    c = rec["code_commit"]
    if not c or c.endswith("+dirty") or subprocess.run(["git", "merge-base", "--is-ancestor", c, "HEAD"],
                                                      cwd=ROOT, capture_output=True).returncode:
        bad(f"code commit {c} not a clean commit in this history")
    if rec["presentation"] != PRESENTATION:
        bad(f"presentation {rec['presentation']}")
    if sorted(rec["displayed"]) != RUNS:
        bad("displayed runs")
    for r in RUNS:
        d = rec["displayed"].get(r, {"t_b": None, "panels": []})
        t = A[r]["fitted_on_validation"]["threshold_b"]
        if d["t_b"] != t:
            bad(f"{r} t_b")
        want = [(cell, i) for cell in CELLS for i in S["runs"][r]["displayed"][cell]]
        if [(p["cell"], p["index"]) for p in d["panels"]] != want:
            bad(f"{r}: panels differ from summary.json's displayed images")
        if any(S["runs"][r]["displayed"][cell] != sorted(S["runs"][r]["displayed"][cell]) for cell in CELLS):
            bad(f"{r}: displayed not ascending")
        for p in d["panels"]:
            i, zi = p["index"], F["z"][r][p["index"]]
            yi = int(F["y"][i])
            cell = ("T" if (zi >= t) == (yi == 1) else "F") + ("P" if zi >= t else "N")
            if p["cell"] != cell:
                bad(f"{r} {i}: cell {p['cell']} vs {cell}")
            if p["label"] != yi or p["z"] != zi:
                bad(f"{r} {i}: label or z")
            mx = float(F["trained"][r][i].max())
            if p["map_max"] != mx or p["blank"] != (mx == 0):
                bad(f"{r} {i}: map maximum or blank")
            zs, ts = round(zi, 3), round(t, 3)
            if zs == ts or (zs >= ts) != (zi >= t):
                bad(f"{r} {i}: z {zi:.3f} and t_b {t:.3f} as shown could be read on the wrong side")
    vmax = 0.0
    for r in RUNS:
        for cls in ("pneumonia", "normal"):
            m, e = rec["mean_maps"][r][cls], F["means"][r][cls]
            if (m["n_used"], m["n_zero"]) != (e["n_used"], e["n_zero"]):
                bad(f"{r} {cls}: counts")
            if abs(m["border_share"] - e["share"]) > 1e-12 or \
                    abs(m["border_share"] - S["runs"][r]["border_share"][cls]["mean_map_border_share"]) > 1e-12:
                bad(f"{r} {cls}: border share")
            if abs(m["sum"] - 1) > 1e-12 or abs(e["sum"] - 1) > 1e-12:
                bad(f"{r} {cls}: sum")
            if abs(m["ratio_min"] - e["min"]) > 1e-9 or abs(m["ratio_max"] - e["max"]) > 1e-9:
                bad(f"{r} {cls}: value range")
            vmax = max(vmax, e["max"])
    if abs(rec["mean_maps_vmax"] - vmax) > 1e-9:
        bad("mean-map colour maximum")
    for r in RUNS:
        sim = S["runs"][r]["similarity"]
        want = {"blocks": [s["block"] for s in sim], **{q: [s["all"][q] for s in sim] for q in ("median", "min", "max")}}
        if rec["randomisation"].get(r) != want:
            bad(f"{r}: randomisation values")
    if rec["outputs"] != F["png_sha"]:
        bad("PNG hashes")
    for n, (w, h) in F["png_size"].items():
        if min(w, h) < 400:
            bad(f"{n}: {w} x {h} pixels")
    return problems


def plants():
    def at(path, change):
        def apply(d):
            *keys, last = path
            for k in keys:
                d = d[k]
            d[last] = change(d[last])
        return apply
    D = ("displayed",)
    return {
        "panel index": at(D + ("C1_seed0", "panels", 0, "index"), lambda v: v + 1),
        "panel cell": at(D + ("R2_seed0", "panels", 9, "cell"), lambda v: "FP"),
        "panel label": at(D + ("S1_seed0", "panels", 3, "label"), lambda v: 1 - v),
        "panel z": at(D + ("C2_seed0", "panels", 20, "z"), lambda v: v + 1e-9),
        "panel dropped": at(D + ("R1_seed0", "panels"), lambda v: v[:-1]),
        "map max": at(D + ("C1_seed0", "panels", 5, "map_max"), lambda v: v * 1.0001),
        "blank flag": at(D + ("R1_seed0", "panels", 2, "blank"), lambda v: True),
        "t_b": at(D + ("S1_seed0", "t_b"), lambda v: 0.001),
        "mean n": at(("mean_maps", "C2_seed0", "normal", "n_used"), lambda v: v - 1),
        "mean share": at(("mean_maps", "R1_seed0", "pneumonia", "border_share"), lambda v: v + 1e-6),
        "colour max": at(("mean_maps_vmax",), lambda v: v * 0.99),
        "rho median": at(("randomisation", "R2_seed0", "median", 0), lambda v: v + 1e-6),
        "alpha": at(("presentation", "alpha"), lambda v: 0.6),
        "dry run": at(("dry_run",), lambda v: True),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", default=str(ROOT / "results/figures"))
    ap.add_argument("--data", default=str(ROOT / "data/pneumoniamnist_224.npz"))
    ap.add_argument("--planted", action="store_true")
    args = ap.parse_args(argv)
    figdir = Path(args.figures)
    rec = json.loads((figdir / "gradcam_figures.json").read_text())
    F = facts(figdir, args.data)
    problems = check(rec, F)
    print("\n".join(problems) if problems else "figures OK: every panel and value agrees with the source files")
    if problems:
        sys.exit(1)
    if args.planted:
        missed = []
        for name, plant in plants().items():
            planted = copy.deepcopy(rec)
            plant(planted)
            found = check(planted, F)
            print(f"planted: {name}: {'detected: ' + found[0][:60] if found else 'MISSED'}")
            if not found:
                missed.append(name)
        if missed:
            sys.exit(f"{len(missed)} planted mistakes missed")
        print(f"all {len(plants())} planted mistakes detected")


if __name__ == "__main__":
    main()
