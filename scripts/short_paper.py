"""Figures, table and extra numbers of the short paper (paper/short.tex): plotting only, no model is run.

Everything comes from committed results; the short paper reports the same study as paper/main.tex. The figures
are descriptive and were fixed in protocol A11 before they were computed. Outputs (checked by
scripts/check_short_paper.py):
  short_wall.png    all 234 normal test images, coloured by how many of the 15 runs call them pneumonia at their
      own threshold (b); ordered by that number, then by test index.
  short_scores.pdf  (a) distribution of z - t_b by true label, three seeds pooled (Gaussian kernel, one bandwidth);
      (b) NLL before and after temperature scaling, one line per seed.
  short_xrays.png   four test X-rays with the seed-0 Grad-CAM map of each configuration. Rule: the first (lowest
      index) displayed image of A8 in each outcome cell of R2, the highest mean ROC-AUC. Maps as in
      scripts/figures_gradcam.py: predicted class at threshold (b), bilinear, divided by their own maximum.
  short_melt.png    the maps of one image (first displayed true positive of R2) for C1 and R2, trained and after
      re-initialising 1, 2, ... blocks from the output; Spearman's rho with the trained map.
  short_roc.pdf     the 15 test ROC curves in one plot; inset: enlarged, with each run's point at threshold (b).
  short_overlap.png  X-ray and outlined region R (A9) of the two marker maps and the two device maps with the smallest R
      among those both raters marked in Part 2 (results/a9/per_map.csv).
  table.tex, numbers.tex, record.json

Usage: python scripts/short_paper.py [--out DIR] [--force] [--allow-dirty]
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from src.a9_sheet import region  # noqa: E402
from src.gradcam import scale_for_display, spearman, upsample  # noqa: E402
from src.train import code_commit  # noqa: E402

C = ["C1", "C2", "R1", "R2", "S1"]
CELLS = ["TP", "TN", "FP", "FN"]
NAMES = {"C1": ("Custom CNN", "no"), "C2": ("Custom CNN", "yes"), "R1": ("ResNet18, ImageNet", "no"),
         "R2": ("ResNet18, ImageNet", "yes"), "S1": ("ResNet18, scratch", "no")}
BLUE, ORANGE, RED, INK = "#257de0", "#f47230", "#c81e1e", "0.15"
BETTER, WORSE = "#12806a", "#8e5bb5"          # panel (b); red is kept for false alarms
BANDWIDTH, HEIGHT = 0.6, 3.6          # logits; rows per unit of density
ROC = {"C1": "#7db4f0", "C2": "#1f5fb5", "R1": "#f7a072", "R2": "#c81e1e", "S1": "#2ca58d"}   # hue: model; darker: augmented
WALL = matplotlib.colors.LinearSegmentedColormap.from_list("wall", ["#ffffff", "#ffd9a0", "#ff8a4c", "#e02020"])
FONT, DPI = 8, 330
SOURCES = {"analysis": "results/evaluation/analysis.json", "summary": "results/gradcam/summary.json",
           "gradcam": "results/gradcam/gradcam.npz", "data": "data/pneumoniamnist_224.npz",
           "logits": "results/evaluation/logits.npz", "per_map": "results/a9/per_map.csv"}
FILES = ["short_xrays.png", "short_wall.png", "short_scores.pdf", "short_melt.png", "short_roc.pdf", "short_overlap.png", "table.tex",
         "numbers.tex", "record.json"]


def xrays_figure(A, S, path):
    with np.load(ROOT / SOURCES["data"]) as d:
        images, labels = d["test_images"], d["test_labels"].ravel()
    shown = S["runs"]["R2_seed0"]["displayed"]
    rows = [(cell, shown[cell][0]) for cell in CELLS]
    fig, axes = plt.subplots(4, 6, figsize=(6.4, 5.2), dpi=DPI)
    rec = []
    with np.load(ROOT / SOURCES["gradcam"]) as g:
        for r, (cell, i) in enumerate(rows):
            ax = axes[r, 0]
            ax.imshow(images[i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_ylabel("label:\n" + ("pneumonia" if labels[i] else "normal"), fontsize=FONT)
            ax.set_xlabel(f"test image {i}", fontsize=FONT - 1, labelpad=2)
            for c, name in enumerate(C, start=1):
                run = f"{name}_seed0"
                z, t = float(g[f"{run}_z"][i]), A["runs"][run]["fitted_on_validation"]["threshold_b"]
                scaled, blank = scale_for_display(upsample(torch.from_numpy(g[f"{run}_trained"][i:i + 1].astype(np.float64))))
                pred = z >= t
                ax = axes[r, c]
                ax.imshow(images[i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                ax.imshow(scaled[0].numpy(), cmap="viridis", alpha=0.5, vmin=0, vmax=1, interpolation="nearest")
                right = pred == bool(labels[i])
                text = f"{'pneumonia' if pred else 'normal'} {'✓' if right else '✗'}"
                ax.set_xlabel(text, fontsize=FONT - 1, labelpad=2, color=INK if right else "#b3261e",
                              fontweight="normal" if right else "bold")
                rec.append({"image": int(i), "r2_cell": cell, "label": int(labels[i]), "run": run, "z": z, "text": text,
                            "blank": bool(blank[0]), "map_mean": float(scaled[0].mean())})
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for c, name in enumerate(["X-ray"] + C):
        axes[0, c].set_title(name, fontsize=FONT + 1, pad=4)
    fig.subplots_adjust(left=0.075, right=0.997, top=0.953, bottom=0.085, wspace=0.04, hspace=0.17)
    cax = fig.add_axes([0.40, 0.028, 0.32, 0.012])
    cax.imshow(np.linspace(0, 1, 256)[None], cmap="viridis", aspect="auto")
    cax.set_xticks([])
    cax.set_yticks([])
    fig.text(0.39, 0.034, "Grad-CAM, each map on its own scale:  zero", fontsize=FONT - 0.5, ha="right", va="center")
    fig.text(0.73, 0.034, "maximum", fontsize=FONT - 0.5, ha="left", va="center")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return rec


def wall_counts(A):
    """Per test image, the number of the 15 runs that predict pneumonia at their own threshold (b)."""
    with np.load(ROOT / SOURCES["logits"]) as L:
        y = L["test_labels"].astype(int)
        n = sum((L[f"{r}_test"].astype(np.float64) >= A["runs"][r]["fitted_on_validation"]["threshold_b"]).astype(int)
                for r in A["runs"])
    return y, n


def wall_figure(A, path):
    from PIL import Image
    y, n = wall_counts(A)
    with np.load(ROOT / SOURCES["data"]) as d:
        images, labels = d["test_images"], d["test_labels"].ravel()
    if not np.array_equal(labels, y):
        raise SystemExit("test labels differ between the data file and logits.npz")
    idx = sorted(np.flatnonzero(y == 0).tolist(), key=lambda i: (n[i], i))
    rows, cols, px, gap = 9, 26, 84, 5
    if len(idx) != rows * cols:
        raise SystemExit("the wall does not fit its grid")
    canvas = np.ones((rows * (px + gap) - gap, cols * (px + gap) - gap, 3))
    for k, i in enumerate(idx):
        r, c = divmod(k, cols)
        tile = np.asarray(Image.fromarray(images[i]).resize((px, px), Image.Resampling.BOX), dtype=float)[..., None] / 255
        canvas[r * (px + gap):r * (px + gap) + px, c * (px + gap):c * (px + gap) + px] = tile * np.array(WALL(n[i] / 15)[:3])
    fig = plt.figure(figsize=(7.0, 2.82), dpi=DPI)
    ax = fig.add_axes([0, 0.135, 1, 0.862])
    ax.imshow(canvas, interpolation="nearest", aspect="auto")
    ax.axis("off")
    cax = fig.add_axes([0.40, 0.062, 0.30, 0.04])
    cax.imshow(np.array([[WALL(k / 15)[:3] for k in range(16)]]), aspect="auto", interpolation="nearest")
    cax.set_xticks([0, 5, 10, 15])
    cax.set_yticks([])
    cax.tick_params(labelsize=FONT - 0.5, length=0, pad=2)
    for s in cax.spines.values():
        s.set_linewidth(0.4)
    fig.text(0.39, 0.082, "models that call it pneumonia, of 15:", fontsize=FONT, ha="right", va="center")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return {"order": idx, "flagged": [int(n[i]) for i in idx]}


def validation_view(A):
    """Per configuration, means over the seeds at each run's threshold (b): share of normal and of pneumonia images
    called pneumonia on validation and test; and ROC-AUC on validation (protocol A11, item 5)."""
    out = {}
    with np.load(ROOT / SOURCES["logits"]) as L:
        yv, yt = L["val_labels"], L["test_labels"]
        for c in C:
            rows = []
            for s in range(3):
                b = A["runs"][f"{c}_seed{s}"]["fitted_on_validation"]["threshold_b"]
                v, z = (L[f"{c}_seed{s}_{k}"].astype(np.float64) for k in ("val", "test"))
                pos, neg = v[yv == 1][:, None], v[yv == 0][None]
                rows.append([(v[yv == 0] >= b).mean(), (z[yt == 0] >= b).mean(), (v[yv == 1] >= b).mean(),
                             (z[yt == 1] >= b).mean(), (pos > neg).mean() + 0.5 * (pos == neg).mean()])
            out[c] = dict(zip(("fpr_val", "fpr_test", "sens_val", "sens_test", "auc_val"), map(float, np.mean(rows, 0))))
            out[c]["flagged"] = [[int(round(r[0] * (yv == 0).sum())), int(round(r[1] * (yt == 0).sum()))] for r in rows]
        out["C1"]["n0_val"] = int((yv == 0).sum())
    return out


def kde(v, x):
    return np.exp(-0.5 * ((x[:, None] - v[None]) / BANDWIDTH) ** 2).mean(1) / (BANDWIDTH * np.sqrt(2 * np.pi))


def scores_figure(A, path):
    order = sorted(C, key=lambda c: -A["summaries"][c]["roc_auc"]["mean"])
    x = np.linspace(-14, 14, 1121)                     # contains 0 (index 560)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw={"width_ratios": [0.370, 0.273]})
    view = validation_view(A)
    rec = {"view": view, "order": order, "share": {}, "range": {}, "normal": {}, "pneumonia": {}, "nll": {}, "printed": {}}
    with np.load(ROOT / SOURCES["logits"]) as L:
        y = L["test_labels"].astype(int)
        for row, c in enumerate(order):
            m = np.concatenate([L[f"{c}_seed{s}_test"].astype(np.float64) -
                                A["runs"][f"{c}_seed{s}"]["fitted_on_validation"]["threshold_b"] for s in range(3)])
            yy, base = np.tile(y, 3), -row
            dn, dp = kde(m[yy == 0], x), kde(m[yy == 1], x)
            up = lambda d: base + d * HEIGHT                     # noqa: E731
            z = 2 * row
            ax.fill_between(x, base, up(dp), color=ORANGE, alpha=0.30, linewidth=0, zorder=z)
            ax.plot(x, up(dp), color=ORANGE, linewidth=1.1, zorder=z)
            ax.fill_between(x, base, up(dn), color=BLUE, alpha=0.30, linewidth=0, zorder=z + 1)
            ax.fill_between(x[x >= 0], base, up(dn)[x >= 0], color=RED, alpha=0.95, linewidth=0, zorder=z + 1)
            ax.plot(x, up(dn), color=BLUE, linewidth=1.1, zorder=z + 1)
            share = float((m[yy == 0] >= 0).mean())
            ax.text(-14.4, base + 0.27, c, fontsize=FONT + 1, fontweight="bold", ha="right", va="bottom")
            ax.text(-14.4, base + 0.24, f"{A['summaries'][c]['roc_auc']['mean']:.4f}", fontsize=FONT - 1, color="0.35",
                    ha="right", va="top", linespacing=1.05)
            ax.text(15.6, base + 0.12, f"{100 * view[c]['fpr_val']:.1f} %", fontsize=FONT + 0.5, color="0.35", ha="left", va="bottom")
            ax.text(21.0, base + 0.14, "→", fontsize=FONT + 0.5, color="0.35", ha="left", va="bottom")
            ax.text(23.3, base + 0.08, f"{100 * share:.1f} %", fontsize=FONT + 3, fontweight="bold", color=RED, ha="left", va="bottom")
            rec["printed"][c] = [ax.texts[-3].get_text(), ax.texts[-1].get_text()]     # read back from the figure
            rec["share"][c], rec["range"][c] = share, [float(m.min()), float(m.max())]
            rec["normal"][c], rec["pneumonia"][c] = [float(v) for v in dn[::40]], [float(v) for v in dp[::40]]
    ax.axvline(0, color=INK, linewidth=0.9, zorder=50)
    ax.text(-0.3, 1.10, "called normal ←", fontsize=FONT - 0.5, ha="right", va="center")
    ax.text(0.3, 1.10, "→ called pneumonia", fontsize=FONT - 0.5, ha="left", va="center")
    ax.text(-11.6, 0.42, "normal X-rays", fontsize=FONT, color=BLUE, ha="left")
    ax.text(13.9, 0.74, "pneumonia X-rays", fontsize=FONT, color="#c2521a", ha="right")
    ax.text(15.6, 1.10, "false alarms", fontsize=FONT, color=RED, ha="left", va="center")
    ax.text(-14.4, 0.80, "AUC", fontsize=FONT - 1, color="0.35", ha="right", va="center")
    ax.text(15.6, 0.80, "validation", fontsize=FONT - 1, color="0.35", ha="left", va="center")
    ax.text(23.3, 0.80, "test", fontsize=FONT - 1, color=RED, ha="left", va="center")
    ax.set_xlim(-14, 14)
    ax.set_ylim(-4.05, 1.20)
    ax.set_yticks([])
    ax.set_xlabel("model score relative to its decision threshold (logit)", fontsize=FONT)
    ax.set_title("(a) False alarms on new images\n      (taller = larger share of its group)", fontsize=FONT + 0.5, loc="left", pad=5)
    rec["runs_better"] = {}
    for i, c in enumerate(C):
        for s in range(3):
            v = [A["runs"][f"{c}_seed{s}"]["test"][k] for k in ("nll", "nll_ts")]
            better = v[1] < v[0]
            bx.annotate("", xy=(i + 0.26, v[1]), xytext=(i - 0.26, v[0]), zorder=3,
                        arrowprops={"arrowstyle": "-|>,head_width=0.16,head_length=0.32", "color": BETTER if better else WORSE,
                                    "linewidth": 1.5, "shrinkA": 0, "shrinkB": 0, "linestyle": "-"})
            bx.plot([i - 0.26], [v[0]], color=BETTER if better else WORSE, marker="o", markersize=3.4, markeredgewidth=0)
            q = bx.texts[-1]
            rec["nll"][f"{c}_seed{s}"] = [float(q.xyann[1]), float(q.xy[1]), "down" if better else "up"]
        n = sum(rec["nll"][f"{c}_seed{s}"][2] == "down" for s in range(3))
        rec["runs_better"][c] = n
        bx.text(i, 0.105, f"{n} of 3", fontsize=FONT, fontweight="bold" if n == 3 else "normal", ha="center", va="center",
                color=BETTER if n == 3 else "0.25")
    bx.text(-0.5, 0.142, "runs improved:", fontsize=FONT - 0.5, color="0.35", ha="left", va="center")
    bx.set_xticks(range(5), C)
    bx.set_xlim(-0.55, 4.5)
    bx.set_ylim(0.08, 0.66)
    bx.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6])
    bx.set_ylabel("penalty for wrong confidence (NLL)", fontsize=FONT, labelpad=3)
    bx.text(0.6, 0.64, "improved", color=BETTER, fontsize=FONT, fontweight="bold", ha="left", va="center")
    bx.text(2.4, 0.64, "got worse", color=WORSE, fontsize=FONT, fontweight="bold", ha="left", va="center")
    bx.set_title("(b) Does temperature scaling\n      improve the probabilities?", fontsize=FONT + 0.5, loc="left", pad=5)
    bx.grid(axis="y", color="0.92", linewidth=0.6)
    for a in (ax, bx):
        a.tick_params(labelsize=FONT - 0.5, length=2, pad=2)
        a.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.062, right=0.995, top=0.885, bottom=0.11, wspace=0.902)
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)
    return rec


def melt_figure(S, path):
    i = S["runs"]["R2_seed0"]["displayed"]["TP"][0]
    with np.load(ROOT / SOURCES["data"]) as d:
        image = d["test_images"][i]
    fig, axes = plt.subplots(2, 8, figsize=(7.0, 2.2), dpi=DPI)
    rec = {"image": int(i), "rho": {}, "blank": {}}
    with np.load(ROOT / SOURCES["gradcam"]) as g:
        for r, c in enumerate(("C1", "R2")):
            run = f"{c}_seed0"
            steps = len(S["runs"][run]["similarity"])
            maps = [g[f"{run}_trained"][i]] + [g[f"{run}_step{k}"][i] for k in range(1, steps + 1)]
            rho = [float(spearman(maps[0][None], m[None])[0]) for m in maps]
            rec["rho"][c], rec["blank"][c] = [None if np.isnan(q) else q for q in rho], []
            for k in range(8):
                ax = axes[r, k]
                ax.set_xticks([])
                ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(False)
                if k > steps:
                    ax.set_facecolor("none")
                    continue
                scaled, blank = scale_for_display(upsample(torch.from_numpy(maps[k][None].astype(np.float64))))
                rec["blank"][c].append(bool(blank[0]))
                ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                if blank[0]:
                    ax.text(112, 112, "empty map", ha="center", va="center", fontsize=FONT - 1, color="white")
                else:
                    ax.imshow(scaled[0].numpy(), cmap="viridis", alpha=0.6, vmin=0, vmax=1, interpolation="nearest")
                ax.set_xlabel("undefined" if np.isnan(rho[k]) else f"ρ = {rho[k]:.2f}".replace("-", "−"), fontsize=FONT - 0.5, labelpad=2)
                if r == 0:
                    ax.set_title("trained" if k == 0 else f"{k} erased", fontsize=FONT, pad=3)
            axes[r, 0].set_ylabel(c, fontsize=FONT + 1, fontweight="bold")
    fig.subplots_adjust(left=0.03, right=0.998, top=0.925, bottom=0.065, wspace=0.05, hspace=0.2)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return rec


def roc_curve(y, z):
    """Vertices (fpr, tpr) of the empirical ROC curve, one per distinct score, from (0, 0) to (1, 1)."""
    cuts = np.unique(z)[::-1]
    return [np.concatenate([[0.0], [(z[y == k] >= t).mean() for t in cuts]]) for k in (0, 1)]


def roc_figure(A, path):
    fig = plt.figure(figsize=(3.4, 3.05))
    ax = fig.add_axes([0.15, 0.205, 0.835, 0.785])
    ix = ax.inset_axes([0.33, 0.10, 0.655, 0.60])
    rec = {}
    ax.plot([0, 1], [0, 1], color="0.75", linewidth=0.8, linestyle=(0, (4, 3)), zorder=0)
    with np.load(ROOT / SOURCES["logits"]) as L:
        y = L["test_labels"].astype(int)
        for c in C:
            for s in range(3):
                run = f"{c}_seed{s}"
                fpr, tpr = roc_curve(y, L[f"{run}_test"].astype(np.float64))
                for a, w in ((ax, 1.0), (ix, 1.2)):
                    a.plot(fpr, tpr, color=ROC[c], linewidth=w, alpha=0.9, solid_joinstyle="round")
                b = A["runs"][run]["test"]["threshold_b"]
                ix.plot([1 - b["specificity"]], [b["sensitivity"]], marker="o", markersize=5, color=ROC[c],
                        markeredgecolor="white", markeredgewidth=0.7, linestyle="none", zorder=5, clip_on=False)
                q = ix.lines[-1]
                rec[run] = {"vertices": len(fpr), "area": float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)),
                            "fpr_every_20": [float(v) for v in ax.lines[-1].get_xdata()[::20]],
                            "tpr_every_20": [float(v) for v in ax.lines[-1].get_ydata()[::20]],
                            "point": [float(q.get_xdata()[0]), float(q.get_ydata()[0])]}
    pts = np.array([r["point"] for r in rec.values()])
    ix.set_xlim(0, 0.36)
    ix.set_ylim(0.80, 1.004)
    if pts[:, 0].max() > 0.36 or pts[:, 1].min() < 0.80:
        raise SystemExit("an operating point lies outside the inset")
    ix.set_xticks([0, 0.1, 0.2, 0.3], ["0", "0.1", "0.2", "0.3"])
    ix.set_yticks([0.8, 0.9, 1.0])
    ix.tick_params(labelsize=FONT - 1.5, length=2, pad=1.5)
    ix.grid(color="0.92", linewidth=0.5)
    ix.set_axisbelow(True)
    ix.text(0.35, 0.812, "dots: the chosen thresholds", fontsize=FONT - 1, color="0.3", ha="right", va="bottom")
    ax.indicate_inset_zoom(ix, edgecolor="0.55", linewidth=0.7)
    ax.set_xlim(-0.012, 1.0)
    ax.set_ylim(0, 1.012)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.tick_params(labelsize=FONT - 0.5, length=2, pad=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("false alarms (1 − specificity)", fontsize=FONT, labelpad=2)
    ax.set_ylabel("pneumonia caught (sensitivity)", fontsize=FONT, labelpad=2)
    h = [plt.Line2D([], [], color=ROC[c], linewidth=2.2, label=t) for c, t in
         (("C1", "C1"), ("C2", "C2"), ("R1", "R1"), ("R2", "R2"), ("S1", "S1"))]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=FONT, frameon=False, handlelength=1.3, columnspacing=1.5,
               bbox_to_anchor=(0.55, -0.005))
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)
    return rec


def overlap_figure(path):
    with open(ROOT / SOURCES["per_map"], newline="") as f:
        maps = list(csv.DictReader(f))
    with np.load(ROOT / SOURCES["data"]) as d:
        images = d["test_images"]
    fig, axes = plt.subplots(2, 4, figsize=(3.4, 1.62), dpi=2 * DPI)
    rec = []
    with np.load(ROOT / SOURCES["gradcam"]) as g:
        for r, (q, name) in enumerate((("marker", "text marker"), ("device", "device"))):
            both = [m for m in maps if m[f"joseph_{q}"] == m[f"claude_{q}"] == "yes"]
            for k, m in enumerate(sorted(both, key=lambda m: float(m["r_area"]))[:2]):
                i = int(m["test_index"])
                R, _ = region(g[f"{m['run']}_trained"][i])
                for ax in axes[r, 2 * k:2 * k + 2]:
                    ax.imshow(images[i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for s in ax.spines.values():
                        s.set_visible(False)
                ax.imshow(np.where(R, 1.0, np.nan), cmap=matplotlib.colors.ListedColormap([ORANGE]), alpha=0.22, interpolation="nearest")
                ax.contour(R.astype(float), levels=[0.5], colors=[ORANGE], linewidths=1.0)
                rec.append({"question": q, "run": m["run"], "image": i, "area": float(R.mean())})
            axes[r, 0].set_ylabel(name, fontsize=FONT, labelpad=3)
    fig.subplots_adjust(left=0.06, right=0.994, top=0.995, bottom=0.005, wspace=0.03, hspace=0.04)
    for r in (0, 1):                                    # pairs: wider gap between the two examples
        for c, dx in enumerate((-0.004, -0.004, 0.004, 0.004)):
            b = axes[r, c].get_position()
            axes[r, c].set_position([b.x0 + dx, b.y0, b.width, b.height])
    fig.savefig(path, dpi=2 * DPI)
    plt.close(fig)
    return rec


def table(A):
    cols = [("roc_auc", "ROC-AUC"), ("sensitivity_b", "Sensitivity"), ("specificity_b", "Specificity"), ("nll", "NLL"),
            ("ece", "ECE")]
    out = ["% generated by scripts/short_paper.py; do not edit by hand", "\\begin{tabular}{@{}lllccccc@{}}", "\\toprule",
           " & Model & Augm. & " + " & ".join(t for _, t in cols) + " \\\\", "\\midrule"]
    for c in C:
        v = [A["summaries"][c][k] for k, _ in cols]
        out.append(f"{c} & {NAMES[c][0]} & {NAMES[c][1]} & " + " & ".join(f"{x['mean']:.4f} ({x['sd']:.4f})" for x in v) + " \\\\")
    return "\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n"


def numbers(A):
    fpr = {c: 100 * (1 - A["summaries"][c]["specificity_b"]["mean"]) for c in C}
    y, n = wall_counts(A)
    nrm, pne = n[y == 0], n[y == 1]
    W = {"wall.normal": len(nrm), "wall.none": (nrm == 0).sum(), "wall.any": (nrm > 0).sum(), "wall.all": (nrm == 15).sum(),
         "miss.n": len(pne), "miss.any": (pne < 15).sum(), "miss.all": (pne == 0).sum()}
    view = validation_view(A)
    low = min(A["summaries"][c]["roc_auc"]["mean"] for c in C)
    V = {**{k: str(int(v)) for k, v in W.items()}, "wall.runs": str(len(A["runs"])),
         "val.fpr.min": f"{100 * min(q['fpr_val'] for q in view.values()):.1f}",
         "val.fpr.max": f"{100 * max(q['fpr_val'] for q in view.values()):.1f}",
         "val.auc.min": f"{min(q['auc_val'] for q in view.values()):.4f}", "auc.floor": f"{np.floor(low * 100) / 100:.2f}",
         "val.n0": str(view["C1"]["n0_val"]),
         **{f"{k}.fp.{g.__name__}": str(g(p[j] for q in view.values() for p in q["flagged"]))
            for j, k in enumerate(("val", "test")) for g in (min, max)},
         "fpr.r2": f"{fpr['R2']:.0f}", "fpr.max": f"{max(fpr.values()):.0f}"}
    return "% generated by scripts/short_paper.py; do not edit by hand\n\\makeatletter\n" + "".join(
        f"\\@namedef{{pn@{k}}}{{{v}}}\n" for k, v in V.items()) + "\\makeatother\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "paper/short"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    commit = code_commit()
    if not args.allow_dirty and (commit is None or commit.endswith("+dirty")):
        raise SystemExit(f"code commit {commit}: run from a clean, committed tree")
    if not args.force and any((out / f).exists() for f in FILES):
        raise SystemExit("outputs exist; use --force to replace them")
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": FONT, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    A, S = (json.loads((ROOT / SOURCES[k]).read_text()) for k in ("analysis", "summary"))
    rec = {"code_commit": commit, "sources": {k: {"path": p, "sha256": hashlib.sha256((ROOT / p).read_bytes()).hexdigest()}
                                              for k, p in SOURCES.items()}}
    rec["xrays"] = xrays_figure(A, S, out / FILES[0])
    rec["wall"] = wall_figure(A, out / FILES[1])
    rec["scores"] = scores_figure(A, out / FILES[2])
    rec["melt"] = melt_figure(S, out / FILES[3])
    rec["roc"] = roc_figure(A, out / FILES[4])
    rec["overlap"] = overlap_figure(out / FILES[5])
    (out / "table.tex").write_text(table(A))
    (out / "numbers.tex").write_text(numbers(A))
    rec["outputs"] = {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in FILES[:-1]}
    (out / FILES[-1]).write_text(json.dumps(rec, indent=1, allow_nan=False) + "\n")
    print(f"wrote {len(FILES)} files to {out} (commit {commit})")


if __name__ == "__main__":
    main()
