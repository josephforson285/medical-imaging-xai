"""ROC curves and reliability diagrams (protocol Sections 5 and 6, A7): plotting only, no model is run.

Figures (results/figures/, each as PDF for the paper and PNG for the README):
  eval_roc: per configuration, the test ROC curve of each seed (false-positive rate 1 - specificity
      against sensitivity, pneumonia positive, "pneumonia if z >= t"); open circle: threshold (a),
      t = 0; filled circle: threshold (b), t_b fitted on validation; ROC-AUC per seed in the panel.
  eval_reliability: per configuration and seed, test reliability diagram before temperature scaling:
      observed share of pneumonia against mean predicted P(pneumonia) in each of the 15 equal-width
      bins (empty bins left out), with the number of images per bin below (log scale).
  eval_reliability_ts: the same after temperature scaling (T fitted on validation).
  eval_figures.json: every plotted value (checked by scripts/check_figures_eval.py) and the SHA-256
      of every figure file.

Values: the reliability bins are analysis.json's (A7), asserted equal to src.metrics.reliability on
the logits; ROC vertices are computed here from logits.npz (whose SHA-256 must equal the one
analysis.json was computed from); every AUC and operating point is asserted equal to analysis.json.
Seeds: categorical slots 1-3 of the dataviz skill's reference palette (validator 2026-12-21: colour-blind
and normal-vision separation pass; contrast against white below 3:1 for two colours, so every seed also
has its own line style and marker shape, and the values are in the tables).
eval_figures.json also records what each figure draws, read back from its artists (panel, colour,
style, data of every line and bar set; the legend), so the checker tests the drawing, not only the values.
Width 6.0 in, the MIDL text width (433.62 pt); PDF without a creation date, so a rerun is
byte-identical.

Usage: python scripts/figures_eval.py [--out DIR] [--logits F --analysis F --dry-run]
  --dry-run  allow a dirty tree and inputs other than the committed ones (fake logits)
Refuses to overwrite its outputs.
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
from matplotlib.lines import Line2D  # noqa: E402

from src.analysis import RUNS, load_logits  # noqa: E402
from src.metrics import N_BINS, reliability, roc_auc, threshold_metrics  # noqa: E402
from src.train import code_commit  # noqa: E402

CONFIGS = ["C1", "C2", "R1", "R2", "S1"]
SEEDS = [0, 1, 2]
TITLES = {"C1": "C1: custom CNN,\nno augmentation", "C2": "C2: custom CNN,\naugmentation",
          "R1": "R1: ResNet18 (ImageNet),\nno augmentation", "R2": "R2: ResNet18 (ImageNet),\naugmentation",
          "S1": "S1: ResNet18 (scratch),\nno augmentation"}
COLOURS = ["#257de0", "#f47230", "#00b894"]     # dataviz reference palette, categorical slots 1-3 (light)
STYLES = ["-", "--", ":"]
MARKERS = ["o", "s", "^"]
WIDTH_IN = 6.0
DPI = 300
FONT = 9
DRAWN = {}
OUTPUTS = [f"{n}.{e}" for n in ("eval_roc", "eval_reliability", "eval_reliability_ts") for e in ("pdf", "png")] + [
    "eval_figures.json"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def roc_vertices(y, z):
    """(fpr, tpr) at every distinct threshold, highest first, starting at (0, 0): the rule z >= t."""
    pos, neg = z[y == 1], z[y == 0]
    ts = np.unique(z)[::-1]
    tpr = [0.0] + [float((pos >= t).mean()) for t in ts]
    fpr = [0.0] + [float((neg >= t).mean()) for t in ts]
    return fpr, tpr


def trapezoid(fpr, tpr):
    return float(sum((fpr[i + 1] - fpr[i]) * (tpr[i + 1] + tpr[i]) / 2 for i in range(len(fpr) - 1)))


def style(ax):
    ax.tick_params(labelsize=FONT - 1, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def legend_panel(ax, extra):
    ax.axis("off")
    h = [Line2D([], [], color=COLOURS[s], linestyle=STYLES[s], marker=MARKERS[s], markersize=3.5, linewidth=1.1,
                label=f"seed {s}") for s in SEEDS]
    ax.legend(handles=h + extra, loc="center", fontsize=FONT - 1, frameon=False, handlelength=1.6)


def roc_figure(rec, path_stem):
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH_IN, 4.9), gridspec_kw={
        "left": 0.085, "right": 0.985, "top": 0.925, "bottom": 0.085, "wspace": 0.3, "hspace": 0.5})
    for ax, c in zip(axes.flat, CONFIGS):
        ax.plot([0, 1], [0, 1], color="0.7", linewidth=0.6, zorder=0)
        for s in SEEDS:
            r = rec[f"{c}_seed{s}"]
            ax.plot(r["roc"]["fpr"], r["roc"]["tpr"], color=COLOURS[s], linestyle=STYLES[s], linewidth=1.1,
                    gid=f"{c}_seed{s}:roc")
            for key, face in (("a", "white"), ("b", COLOURS[s])):
                op = r["operating_points"][key]
                ax.plot(op["fpr"], op["tpr"], marker=MARKERS[s], markersize=4, markerfacecolor=face,
                        markeredgecolor=COLOURS[s], markeredgewidth=0.9, linestyle="none", zorder=3,
                        gid=f"{c}_seed{s}:op_{key}")
        aucs = "\n".join(f"{rec[f'{c}_seed{s}']['roc_auc']:.4f}" for s in SEEDS)
        ax.text(0.97, 0.04, f"ROC-AUC, seeds 0, 1, 2:\n{aucs}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FONT - 1.5, linespacing=1.15)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        ax.set_title(TITLES[c], fontsize=FONT - 1)
        ax.set_xlabel("1 − specificity", fontsize=FONT - 1)
        if ax.get_subplotspec().is_first_col():
            ax.set_ylabel("sensitivity", fontsize=FONT - 1)
        ax.set_yticks([0, 0.5, 1])
        style(ax)
    extra = [Line2D([], [], color="0.3", marker="o", markerfacecolor="white", linestyle="none", markersize=4,
                    label="threshold (a): logit 0"),
             Line2D([], [], color="0.3", marker="o", linestyle="none", markersize=4,
                    label="threshold (b): Youden"),
             Line2D([], [], color="0.7", linewidth=0.6, label="chance")]
    legend_panel(axes.flat[5], extra)
    save(fig, path_stem)


def reliability_figure(rec, key, path_stem):
    fig = plt.figure(figsize=(WIDTH_IN, 6.6))
    outer = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.3, left=0.095, right=0.98, top=0.935, bottom=0.07)
    centres = (np.arange(N_BINS) + 0.5) / N_BINS
    bar_w = 1 / N_BINS / 3.4
    for k, c in enumerate(CONFIGS):
        inner = outer[k // 3, k % 3].subgridspec(2, 1, height_ratios=[3, 1.1], hspace=0.08)
        ax, axn = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        ax.plot([0, 1], [0, 1], color="0.7", linewidth=0.6, zorder=0)
        for s in SEEDS:
            b = rec[f"{c}_seed{s}"][key]
            keep = [i for i in range(N_BINS) if b["count"][i] > 0]
            ax.plot([b["mean_p"][i] for i in keep], [b["share_pos"][i] for i in keep], color=COLOURS[s],
                    linestyle=STYLES[s], marker=MARKERS[s], markersize=2.8, linewidth=0.9, gid=f"{c}_seed{s}:bins")
            bars = axn.bar(centres[keep] + (s - 1) * bar_w, [b["count"][i] for i in keep], width=bar_w,
                           color=COLOURS[s], linewidth=0)
            for patch in bars.patches:
                patch.set_gid(f"{c}_seed{s}:count")
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(TITLES[c], fontsize=FONT - 1)
        if k % 3 == 0:
            ax.set_ylabel("observed share pneumonia", fontsize=FONT - 1)
            axn.set_ylabel("images", fontsize=FONT - 1)
        ax.set_xticks([0, 0.5, 1], ["", "", ""])
        axn.set_xticks([0, 0.5, 1])
        axn.set_xlim(0, 1)
        axn.set_yscale("log")
        axn.set_ylim(0.7, 1000)
        axn.set_xlabel("mean predicted P(pneumonia)", fontsize=FONT - 1)
        style(ax)
        style(axn)
    extra = [Line2D([], [], color="0.7", linewidth=0.6, label="perfect calibration")]
    ax = fig.add_subplot(outer[1, 2])
    legend_panel(ax, extra)
    when = "after temperature\nscaling" if key == "reliability_ts" else "before temperature\nscaling"
    ax.text(0.5, 0.06, f"test set, {N_BINS} bins\nof equal width,\n{when};\nempty bins left out",
            transform=ax.transAxes, ha="center", va="center", fontsize=FONT - 1)
    save(fig, path_stem)


def drawn(fig):
    """What the figure actually draws, read back from its artists: every tagged line (panel title, colour,
    style, marker, data) and bar (centre, height), and the legend (labels and colours)."""
    lines, bars, legend = [], {}, []
    for k, ax in enumerate(fig.axes):
        title = ax.get_title()
        for ln in ax.get_lines():
            if ln.get_gid():
                lines.append({"gid": ln.get_gid(), "axes": k, "title": title,
                              "colour": matplotlib.colors.to_hex(ln.get_color()), "linestyle": ln.get_linestyle(),
                              "marker": ln.get_marker(),
                              "facecolour": matplotlib.colors.to_hex(ln.get_markerfacecolor()),
                              "edgecolour": matplotlib.colors.to_hex(ln.get_markeredgecolor()),
                              "x": np.asarray(ln.get_xdata(), dtype=float).tolist(),
                              "y": np.asarray(ln.get_ydata(), dtype=float).tolist()})
        for p in ax.patches:
            if p.get_gid():
                b = bars.setdefault(p.get_gid(), {"gid": p.get_gid(), "axes": k, "title": title, "x": [], "height": [],
                                                  "colour": matplotlib.colors.to_hex(p.get_facecolor())})
                b["x"].append(float(p.get_x() + p.get_width() / 2))
                b["height"].append(float(p.get_height()))
        lg = ax.get_legend()
        if lg is not None:
            legend = [{"label": t.get_text(), "colour": matplotlib.colors.to_hex(h.get_color()),
                       "marker": h.get_marker(), "linestyle": h.get_linestyle()}
                      for t, h in zip(lg.get_texts(), lg.legend_handles)]
    return {"lines": lines, "bars": list(bars.values()), "legend": legend}


def save(fig, path_stem):
    DRAWN[Path(path_stem).name] = drawn(fig)
    fig.savefig(f"{path_stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(f"{path_stem}.png", dpi=DPI)
    plt.close(fig)


def same(a, b):
    """Equal lists of floats, NaN equal to NaN (JSON null)."""
    a = np.array([np.nan if v is None else v for v in a], dtype=float)
    b = np.array([np.nan if v is None else v for v in b], dtype=float)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/figures"))
    ap.add_argument("--logits", default=str(ROOT / "results/evaluation/logits.npz"))
    ap.add_argument("--analysis", default=str(ROOT / "results/evaluation/analysis.json"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    for name in OUTPUTS:
        if (out / name).exists():
            raise SystemExit(f"{out / name} exists; not overwriting")
    commit = code_commit()
    if not args.dry_run and (commit is None or commit.endswith("+dirty")):
        raise SystemExit(f"code commit {commit}: run from a clean, committed tree")
    committed = {"logits": ROOT / "results/evaluation/logits.npz",
                 "analysis": ROOT / "results/evaluation/analysis.json"}
    if not args.dry_run and (Path(args.logits).resolve() != committed["logits"]
                             or Path(args.analysis).resolve() != committed["analysis"]):
        raise SystemExit("use the committed logits.npz and analysis.json (or --dry-run)")
    A = json.loads(Path(args.analysis).read_text())
    if sha256(args.logits) != A["inputs"]["logits"]["sha256"]:
        raise SystemExit("logits file differs from the one analysis.json was computed from")
    n_val, n_test = A["settings"]["n_val"], A["settings"]["n_test"]
    _, y, logits = load_logits(args.logits, {"val": tuple(n_val), "test": tuple(n_test)})
    if RUNS != [f"{c}_seed{s}" for c in CONFIGS for s in SEEDS]:
        raise SystemExit(f"runs {RUNS}")

    rec = {}
    for run in RUNS:
        z = logits[run]["test"]
        a, f = A["runs"][run]["test"], A["runs"][run]["fitted_on_validation"]
        fpr, tpr = roc_vertices(y, z)
        auc = roc_auc(y, z)
        if abs(trapezoid(fpr, tpr) - auc) > 1e-12 or auc != a["roc_auc"]:
            raise SystemExit(f"{run}: ROC-AUC differs (vertices, src.metrics, analysis.json)")
        ops = {}
        for key, t in (("a", 0.0), ("b", f["threshold_b"])):
            m = threshold_metrics(y, z, t)
            if m["sensitivity"] != a[f"threshold_{key}"]["sensitivity"] or \
                    m["specificity"] != a[f"threshold_{key}"]["specificity"]:
                raise SystemExit(f"{run}: operating point {key} differs from analysis.json")
            ops[key] = {"threshold": t, "fpr": 1 - m["specificity"], "tpr": m["sensitivity"]}
        r = {"roc_auc": auc, "roc": {"fpr": fpr, "tpr": tpr}, "operating_points": ops,
             "temperature": f["temperature"]}
        for key, zz in (("reliability", z), ("reliability_ts", z / f["temperature"])):
            mine = reliability(y, zz)
            stored = a[key]
            if not (same(mine["count"].tolist(), stored["count"]) and same(mine["mean_p"].tolist(), stored["mean_p"])
                    and same(mine["share_pos"].tolist(), stored["share_pos"])):
                raise SystemExit(f"{run}: {key} differs from analysis.json")
            r[key] = {k: stored[k] for k in ("count", "mean_p", "share_pos")}
        rec[run] = r

    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": FONT, "pdf.fonttype": 42, "svg.hashsalt": "0"})
    roc_figure(rec, out / "eval_roc")
    reliability_figure(rec, "reliability", out / "eval_reliability")
    reliability_figure(rec, "reliability_ts", out / "eval_reliability_ts")
    record = {"code_commit": commit, "dry_run": args.dry_run, "matplotlib": matplotlib.__version__,
              "inputs": {"logits": {"file": Path(args.logits).name, "sha256": sha256(args.logits)},
                         "analysis": {"file": Path(args.analysis).name, "sha256": sha256(args.analysis)}},
              "presentation": {"colours": COLOURS, "styles": STYLES, "markers": MARKERS, "width_in": WIDTH_IN,
                               "dpi_png": DPI, "font_pt": FONT, "n_bins": N_BINS},
              "figures": {n: sha256(out / n) for n in OUTPUTS if n != "eval_figures.json"},
              "runs": rec, "drawn": DRAWN}
    (out / "eval_figures.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    print(f"wrote {len(OUTPUTS)} files to {out}")


if __name__ == "__main__":
    main()
