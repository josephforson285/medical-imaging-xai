"""Figures, table and extra numbers of the short paper (paper/short/short.tex): plotting only, no model is run.

Everything comes from committed results; the short paper reports the same study as paper/main.tex and
contains no new analysis. Outputs (checked by scripts/check_short_paper.py):
  short_xrays.png   four test X-rays (rows) with the seed-0 Grad-CAM map of each configuration (columns).
      Selection rule, no choice by eye: the first (lowest index) displayed image of A8 in each outcome
      cell of R2, the configuration with the highest mean ROC-AUC. Maps as in scripts/figures_gradcam.py: predicted
      class at the model's threshold (b), bilinear, divided by their own maximum, viridis, 50 % opacity.
  short_glance.pdf  (a) ROC-AUC, (b) sensitivity and specificity at threshold (b), (c) NLL before and
      after temperature scaling (seeds and means), (d) median Spearman rho by randomisation step.
  table.tex, numbers.tex, record.json

Usage: python scripts/short_paper.py [--out DIR] [--force] [--allow-dirty]
"""

import argparse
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

from src.gradcam import scale_for_display, upsample  # noqa: E402
from src.train import code_commit  # noqa: E402

C = ["C1", "C2", "R1", "R2", "S1"]
CELLS = ["TP", "TN", "FP", "FN"]
NAMES = {"C1": ("Custom CNN", "no"), "C2": ("Custom CNN", "yes"), "R1": ("ResNet18, ImageNet", "no"),
         "R2": ("ResNet18, ImageNet", "yes"), "S1": ("ResNet18, scratch", "no")}
BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "0.15", "0.6"
FONT, DPI = 8, 330
SOURCES = {"analysis": "results/evaluation/analysis.json", "summary": "results/gradcam/summary.json",
           "gradcam": "results/gradcam/gradcam.npz", "data": "data/pneumoniamnist_224.npz"}
FILES = ["short_xrays.png", "short_glance.pdf", "table.tex", "numbers.tex", "record.json"]


def xrays_figure(A, S, path):
    with np.load(ROOT / SOURCES["data"]) as d:
        images, labels = d["test_images"], d["test_labels"].ravel()
    shown = S["runs"]["R2_seed0"]["displayed"]
    rows = [(cell, shown[cell][0]) for cell in CELLS]
    fig, axes = plt.subplots(4, 6, figsize=(6.4, 4.95), dpi=DPI)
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
    fig.subplots_adjust(left=0.075, right=0.997, top=0.95, bottom=0.035, wspace=0.04, hspace=0.17)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return rec


def glance_figure(A, S, path):
    run = lambda c, k: [A["runs"][f"{c}_seed{s}"]["test"][k] for s in range(3)]             # noqa: E731
    at_b = lambda c, k: [A["runs"][f"{c}_seed{s}"]["test"]["threshold_b"][k] for s in range(3)]   # noqa: E731
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.25), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})

    def dots(ax, vals, x, colour, marker, gid):
        ax.plot([x - 0.09, x, x + 0.09], vals, linestyle="none", marker=marker, markersize=3.2, color=colour,
                markeredgewidth=0, alpha=0.75, gid=gid + ":seeds")
        ax.plot([x - 0.24, x + 0.24], [float(np.mean(vals))] * 2, color=colour, linewidth=1.8, gid=gid + ":mean")

    for i, c in enumerate(C):
        dots(axes[0], run(c, "roc_auc"), i, INK, "o", f"auc:{c}")
        dots(axes[1], at_b(c, "sensitivity"), i, BLUE, "o", f"sens:{c}")
        dots(axes[1], at_b(c, "specificity"), i, ORANGE, "s", f"spec:{c}")
        dots(axes[2], run(c, "nll"), i - 0.2, INK, "o", f"nll:{c}")
        dots(axes[2], run(c, "nll_ts"), i + 0.27, BLUE, "s", f"nll_ts:{c}")
        med = [st["all"]["median"] for st in S["runs"][f"{c}_seed0"]["similarity"]]
        axes[3].plot(range(len(med) + 1), [1.0] + med, color=ORANGE if c == "R2" else GREY,
                     linewidth=1.8 if c == "R2" else 1.1, marker="o", markersize=2.6, zorder=3 if c == "R2" else 2,
                     gid=f"rho:{c}")
    axes[1].text(4.45, 0.955, "sensitivity", color=BLUE, fontsize=FONT - 0.5, ha="right", va="top")
    axes[1].text(-0.4, 0.64, "specificity", color=ORANGE, fontsize=FONT - 0.5, ha="left", va="bottom")
    axes[2].text(4.45, 0.70, "before", color=INK, fontsize=FONT - 0.5, ha="right", va="top")
    axes[2].text(4.45, 0.655, "after scaling", color=BLUE, fontsize=FONT - 0.5, ha="right", va="top")
    axes[3].text(1.2, 0.55, "R2", color=ORANGE, fontsize=FONT, fontweight="bold")
    axes[3].text(2.6, 0.2, "C1, C2, R1, S1", color="0.4", fontsize=FONT - 0.5)
    axes[3].axhline(0, color="0.8", linewidth=0.6, zorder=0)
    for ax, t in zip(axes, ["(a) ROC-AUC", "(b) After thresholding", "(c) NLL (lower is better)",
                            "(d) Median map similarity ρ"]):
        ax.set_title(t, fontsize=FONT, loc="left", pad=4)
        ax.tick_params(labelsize=FONT - 0.5, length=2, pad=2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:3]:
        ax.set_xticks(range(5), C)
        ax.set_xlim(-0.55, 4.6)
        ax.grid(axis="y", color="0.92", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylim(0.94, 1.0)
    axes[1].set_ylim(0.62, 1.01)
    axes[2].set_ylim(0.15, 0.71)
    axes[3].set_xticks(range(8))
    axes[3].set_xlabel("blocks re-initialised", fontsize=FONT - 0.5, labelpad=2)
    axes[3].set_ylim(-0.3, 1.05)
    fig.tight_layout(pad=0.3, w_pad=0.9)
    rec = {ln.get_gid(): [float(y) for y in ln.get_ydata()] for ax in axes for ln in ax.lines if ":" in (ln.get_gid() or "")}
    for ax in axes:                      # nothing may be cut off by the axis limits
        lo, hi = ax.get_ylim()
        for ln in ax.lines:
            if ":" in (ln.get_gid() or "") and not all(lo <= y <= hi for y in ln.get_ydata()):
                raise SystemExit(f"{ln.get_gid()}: value outside the axis")
    fig.savefig(path, metadata={"CreationDate": None})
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
    V = {"fpr.r2": f"{fpr['R2']:.0f}", "fpr.max": f"{max(fpr.values()):.0f}"}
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
    rec["glance"] = glance_figure(A, S, out / FILES[1])
    (out / "table.tex").write_text(table(A))
    (out / "numbers.tex").write_text(numbers(A))
    rec["outputs"] = {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in FILES[:-1]}
    (out / FILES[-1]).write_text(json.dumps(rec, indent=1, allow_nan=False) + "\n")
    print(f"wrote {len(FILES)} files to {out} (commit {commit})")


if __name__ == "__main__":
    main()
