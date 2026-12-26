"""Grad-CAM figures (protocol Section 8, A8): plotting only, no model is run.

Figures (presentation fixed before the first real run; Joseph, 2026-12-20; redrawn at the paper's text
width with larger text and shorter titles, 2026-12-26: same images, maps, colours and scales):
  gradcam_displayed_<C>.png (one per model): the displayed test images of A8 (summary.json), rows
      TP, TN, FP, FN, ascending index order. Each image is a pair: the X-ray as stored (grey, fixed
      0..255, no contrast stretch) and the same X-ray with the trained map for the predicted class
      overlaid (bilinear upsampling, map / its own maximum, viridis, 50 % opacity; an all-zero map
      is shown blank and marked). Dashed square: the border of the border share (22 pixels per side).
      Labels: test index, true label, stored logit z (3 decimals); t_b (3 decimals) in the title.
  gradcam_mean_maps.png: per model and predicted class, the mean of the sum-1 upsampled maps times
      224 * 224 (1 = a uniform map), one colour scale for all ten panels (0 to the largest value),
      viridis, dashed border; n and the border share of the mean map in each title.
  gradcam_randomisation.png: per model, median Spearman rho by randomisation step with the
      min-max band (all 624 test images), from summary.json; a line at 0.
  gradcam_figures.json: what every panel shows (checked by scripts/check_figures_gradcam.py).

Before drawing it checks: input SHA-256 against summary.json; data file MD5 against the published
one (results/data_checks/md5.json; recorded, required unless --dry-run); test labels equal in the
data file, logits.npz and gradcam.npz; displayed indices recomputed by src.gradcam.select_display
equal summary.json's; each displayed image's cell from its stored logit; each mean map against an
independent computation (scripts/check_gradcam_summary.py, loaded by file path) and its border
share against summary.json.

Usage: python scripts/figures_gradcam.py [--data F] [--out DIR] [--dry-run]
  --dry-run  allow a data file that is not the published one (fake images) and a dirty tree
Refuses to overwrite its outputs.
"""

import argparse
import hashlib
import importlib.util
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
from matplotlib.patches import Rectangle  # noqa: E402

from src.analysis import load_logits  # noqa: E402
from src.gradcam import (CELLS, border_mask, border_share, cells, mean_map, normalise_sum1,  # noqa: E402
                         scale_for_display, select_display, upsample)
from src.gradcam_analysis import CLASSES, GRADCAM_RUNS  # noqa: E402
from src.train import code_commit  # noqa: E402

CMAP = "viridis"          # lightness rises monotonically (checked 2026-12-20; jet does not)
ALPHA = 0.5
BORDER_PX = 22
PIXELS = 224 * 224
WIDTH_IN = 6.0            # the paper's text width, so that text is printed at its nominal size
FONT = 8
DPI = 330                 # an X-ray of the displayed figures keeps about its 224 pixels
OUTPUTS = [f"gradcam_displayed_{r[:2]}.png" for r in GRADCAM_RUNS] + [
    "gradcam_mean_maps.png", "gradcam_randomisation.png", "gradcam_figures.json"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def border_square(ax):
    """Dashed square around the pixels outside the border: pixel i spans [i - 0.5, i + 0.5]."""
    inner = 224 - 2 * BORDER_PX
    ax.add_patch(Rectangle((BORDER_PX - 0.5, BORDER_PX - 0.5), inner, inner, fill=False,
                           edgecolor="white", linestyle="--", linewidth=0.6))


def plain(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def displayed_figure(name, t_b, panels, images, scaled, path):
    n_cols = 8
    fig = plt.figure(figsize=(WIDTH_IN, 7.5), dpi=DPI)
    outer = fig.add_gridspec(4, 1, left=0.055, right=0.995, top=0.925, bottom=0.07, hspace=0.3)
    for row, cell in enumerate(CELLS):
        inner = outer[row].subgridspec(2, n_cols, hspace=0.04, wspace=0.05)
        axes = np.array([[fig.add_subplot(inner[a, b]) for b in range(n_cols)] for a in range(2)])
        mine = [p for p in panels if p["cell"] == cell]
        for col in range(n_cols):
            a_raw, a_map = axes[0, col], axes[1, col]
            if col >= len(mine):
                a_raw.axis("off")
                a_map.axis("off")
                continue
            p = mine[col]
            i = p["index"]
            a_raw.imshow(images[i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            a_raw.set_title(f"{i}, y={p['label']}\nz={p['z']:.3f}", fontsize=FONT - 1, pad=2)
            a_map.imshow(images[i], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            a_map.imshow(scaled[i], cmap=CMAP, alpha=ALPHA, vmin=0, vmax=1, interpolation="nearest")
            if p["blank"]:
                a_map.text(112, 112, "all-zero\nmap", color="red", ha="center", va="center", fontsize=FONT - 1)
            border_square(a_map)
            plain(a_raw)
            plain(a_map)
        if not mine:
            raise SystemExit(f"{name}: no image in cell {cell}")
        axes[0, 0].set_ylabel(cell, fontsize=FONT, fontweight="bold")
        axes[1, 0].set_ylabel("map", fontsize=FONT)
    fig.suptitle(f"{name} (seed 0), threshold (b): z ≥ {t_b:.3f}", fontsize=FONT + 1, y=0.99)
    cax = fig.add_axes([0.3, 0.045, 0.4, 0.009])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap=CMAP), cax=cax,
                      orientation="horizontal")
    cb.ax.tick_params(labelsize=FONT - 1, length=2, pad=1)
    cb.set_label("map ÷ its maximum (colour before blending)", fontsize=FONT - 0.5, labelpad=1)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def mean_maps_figure(means, vmax, path):
    fig, axes = plt.subplots(2, 5, figsize=(WIDTH_IN, 3.0), dpi=DPI)
    for col, r in enumerate(GRADCAM_RUNS):
        for row, cls in enumerate(CLASSES):
            ax = axes[row, col]
            m = means[r][cls]
            ax.imshow(m["ratio"], cmap=CMAP, vmin=0, vmax=vmax, interpolation="nearest")
            border_square(ax)
            plain(ax)
            ax.set_title((f"{r[:2]}\n" if row == 0 else "") + f"n = {m['n_used']}\nshare {m['border_share']:.4f}",
                         fontsize=FONT, pad=3)
    for row, cls in enumerate(CLASSES):
        axes[row, 0].set_ylabel(f"predicted\n{cls}", fontsize=FONT)
    fig.subplots_adjust(left=0.075, right=0.89, top=0.84, bottom=0.02, wspace=0.08, hspace=0.42)
    cax = fig.add_axes([0.91, 0.12, 0.016, 0.62])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, vmax), cmap=CMAP), cax=cax)
    cb.ax.tick_params(labelsize=FONT, length=2)
    cb.set_label("mean map ÷ uniform", fontsize=FONT)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def randomisation_figure(series, path):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN, 4.6), dpi=DPI, sharey=True)
    for ax, r in zip(axes.flat, GRADCAM_RUNS):
        s = series[r]
        x = np.arange(1, len(s["blocks"]) + 1)
        ax.fill_between(x, s["min"], s["max"], color="0.85", label="range over images")
        ax.plot(x, s["median"], "o-", color="C0", markersize=3.5, label="median")
        ax.axhline(0, color="0.4", linewidth=0.6)
        ax.set_xticks(x, s["blocks"], rotation=60, fontsize=FONT)
        ax.tick_params(axis="y", labelsize=FONT, labelleft=True)
        ax.set_ylim(-1, 1)
        ax.set_title(r[:2], fontsize=FONT + 1)
    for ax in axes[:, 0]:
        ax.set_ylabel("Spearman's ρ", fontsize=FONT + 1)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[5].axis("off")
    axes.flat[5].legend(handles, labels, fontsize=FONT + 1, loc="center", frameon=False)
    fig.tight_layout(pad=0.4, h_pad=1.0, w_pad=0.8)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/pneumoniamnist_224.npz"))
    ap.add_argument("--out", default=str(ROOT / "results/figures"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    for name in OUTPUTS:
        if (out / name).exists():
            raise SystemExit(f"{out / name} exists; not overwriting")
    out.mkdir(parents=True, exist_ok=True)
    commit = code_commit()
    if not args.dry_run and (commit is None or commit.endswith("+dirty")):
        raise SystemExit(f"code commit {commit}: run from a clean, committed tree")

    files = {"gradcam": ROOT / "results/gradcam/gradcam.npz", "logits": ROOT / "results/evaluation/logits.npz",
             "analysis": ROOT / "results/evaluation/analysis.json"}
    summary_path = ROOT / "results/gradcam/summary.json"
    summary = json.loads(summary_path.read_text())
    for k, p in files.items():
        if sha256(p) != summary["inputs"][k]["sha256"]:
            raise SystemExit(f"{p.name} differs from the file summary.json was computed from")
    published = json.loads((ROOT / "results/data_checks/md5.json").read_text())["files"]["pneumoniamnist_224.npz"]["published"]
    data_md5 = md5(args.data)
    if data_md5 != published and not args.dry_run:
        raise SystemExit(f"data file MD5 {data_md5} is not the published {published}")

    _, y_test, logits = load_logits(files["logits"])
    analysis = json.loads(files["analysis"].read_text())["runs"]
    with np.load(files["gradcam"]) as g:
        y_gradcam = g["test_labels"].astype(np.int64)
        trained = {r: g[f"{r}_trained"].astype(np.float64) for r in GRADCAM_RUNS}
    with np.load(args.data) as d:
        images = d["test_images"]
        y_data = d["test_labels"].reshape(-1).astype(np.int64)
    if images.shape != (624, 224, 224) or images.dtype != np.uint8:
        raise SystemExit(f"test images {images.shape} {images.dtype}")
    if not (np.array_equal(y_data, y_test) and np.array_equal(y_gradcam, y_test)):
        raise SystemExit("test labels differ between the data file, logits.npz and gradcam.npz")

    indep = load_by_path("check_gradcam_summary", ROOT / "scripts/check_gradcam_summary.py")
    W, B_indep = indep.weights_224(), indep.border_mask()
    mask = border_mask()
    if not np.array_equal(mask.numpy(), B_indep):
        raise SystemExit("border masks differ")

    record = {"code_commit": commit, "matplotlib": matplotlib.__version__, "dry_run": args.dry_run,
              "data": {"file": Path(args.data).name, "md5": data_md5, "published_md5": data_md5 == published},
              "inputs": {**{k: {"file": p.name, "sha256": sha256(p)} for k, p in files.items()},
                         "summary": {"file": summary_path.name, "sha256": sha256(summary_path)}},
              "presentation": {"cmap": CMAP, "alpha": ALPHA, "border_px": BORDER_PX, "dpi": DPI,
                               "xray_range": [0, 255], "logit_decimals": 3},
              "displayed": {}, "mean_maps": {}, "randomisation": {}}
    means = {}
    for r in GRADCAM_RUNS:
        t_b = analysis[r]["fitted_on_validation"]["threshold_b"]
        z = np.asarray(logits[r]["test"], dtype=np.float64)
        cell_idx = cells(y_test, z, t_b)
        shown = select_display(cell_idx)
        if {c: shown[c].tolist() for c in CELLS} != summary["runs"][r]["displayed"]:
            raise SystemExit(f"{r}: displayed indices differ from summary.json")
        up = upsample(torch.from_numpy(trained[r]))
        scaled, blank = scale_for_display(up)
        panels = []
        for c in CELLS:
            for i in shown[c].tolist():
                pred = bool(z[i] >= np.float64(t_b))
                if (c in ("TP", "FP")) != pred or (c in ("TP", "FN")) != bool(y_test[i] == 1):
                    raise SystemExit(f"{r}: image {i} is not in cell {c}")
                panels.append({"cell": c, "index": i, "label": int(y_test[i]), "z": float(z[i]),
                               "map_max": float(trained[r][i].max()), "blank": bool(blank[i])})
        displayed_figure(r[:2], t_b, panels, images, scaled.numpy(), out / f"gradcam_displayed_{r[:2]}.png")
        record["displayed"][r] = {"t_b": t_b, "panels": panels}

        norm, defined = normalise_sum1(up)
        predicted = z >= np.float64(t_b)
        means[r] = {}
        for cls, sel in zip(CLASSES, (predicted, ~predicted)):
            m, n_used, n_zero = mean_map(norm, defined, torch.from_numpy(sel))
            m = m.numpy()
            U = [W @ trained[r][i] @ W.T for i in np.flatnonzero(sel) if trained[r][i].sum() > 0]
            other = np.mean([u / u.sum() for u in U], axis=0)
            if np.abs(m - other).max() > 1e-15:
                raise SystemExit(f"{r} {cls}: mean map differs from the independent computation")
            share = float(border_share(torch.from_numpy(m)[None], mask)[0])
            if abs(share - summary["runs"][r]["border_share"][cls]["mean_map_border_share"]) > 1e-12:
                raise SystemExit(f"{r} {cls}: mean-map border share differs from summary.json")
            means[r][cls] = {"ratio": m * PIXELS, "n_used": n_used, "border_share": share}
            record["mean_maps"].setdefault(r, {})[cls] = {
                "n_used": n_used, "n_zero": n_zero, "border_share": share, "sum": float(m.sum()),
                "ratio_min": float((m * PIXELS).min()), "ratio_max": float((m * PIXELS).max())}
        sim = summary["runs"][r]["similarity"]
        record["randomisation"][r] = {"blocks": [s["block"] for s in sim],
                                      **{q: [s["all"][q] for s in sim] for q in ("median", "min", "max")}}
    vmax = max(v["ratio_max"] for r in GRADCAM_RUNS for v in record["mean_maps"][r].values())
    record["mean_maps_vmax"] = vmax
    mean_maps_figure(means, vmax, out / "gradcam_mean_maps.png")
    randomisation_figure(record["randomisation"], out / "gradcam_randomisation.png")
    record["outputs"] = {name: sha256(out / name) for name in OUTPUTS if name.endswith(".png")}
    (out / "gradcam_figures.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(f"wrote {len(OUTPUTS)} files to {out} (commit {commit})")


if __name__ == "__main__":
    main()
