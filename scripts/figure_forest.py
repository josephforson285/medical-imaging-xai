"""Forest plot of the six model comparisons (protocol Section 7): plotting only, no model is run.

Two panels, test ROC-AUC and test balanced accuracy at threshold (b). Per comparison: the estimate (diamond),
the 95 % interval (thick line), the 99.17 % interval (thin line) and the three per-seed differences (small
markers below). Every value is read from results/evaluation/analysis.json. forest_figure.json records what is
drawn, read back from the artists, and is checked by scripts/check_figure_forest.py.

Usage: python scripts/figure_forest.py [--out DIR] [--force]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from src.train import code_commit  # noqa: E402

PANELS = [("roc_auc", "ROC-AUC"), ("balanced_accuracy_b", "balanced accuracy, threshold (b)")]
COLOURS, MARKERS = ["#257de0", "#f47230", "#00b894"], ["o", "s", "^"]      # seeds as in scripts/figures_eval.py
WIDTH_IN, HEIGHT_IN, FONT, DPI = 6.0, 3.3, 8, 300
FILES = ["eval_forest.pdf", "eval_forest.png", "forest_figure.json"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/figures"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if not args.force and any((out / f).exists() for f in FILES):
        raise SystemExit("outputs exist; use --force to replace them")
    src = ROOT / "results/evaluation/analysis.json"
    A = json.loads(src.read_text())
    comps, (l95, l99) = A["settings"]["comparisons"], [str(x) for x in A["settings"]["levels"]]
    plt.rcParams.update({"font.size": FONT, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, HEIGHT_IN), sharey=True)
    drawn = {}
    for ax, (key, title) in zip(axes, PANELS):
        ax.axvline(0, color="0.55", linewidth=0.8, zorder=0)
        for i, c in enumerate(comps):
            v = A["comparisons"][key][c]
            for lv, w in ((l99, 0.9), (l95, 2.8)):
                ax.plot(v["intervals"][lv], [i, i], color="0.15", linewidth=w, solid_capstyle="butt", gid=f"{c}:{lv}")
            ax.plot([v["estimate"]], [i], marker="D", markersize=5.5, color="0.15", markeredgecolor="white",
                    markeredgewidth=0.8, linestyle="none", zorder=3, gid=f"{c}:estimate")
            for s, d in enumerate(v["per_seed"]):
                ax.plot([d], [i + 0.3], marker=MARKERS[s], markersize=3.8, color=COLOURS[s], linestyle="none",
                        gid=f"{c}:seed{s}")
        ax.set_title(f"Difference in {title}", fontsize=FONT)
        ax.tick_params(labelsize=FONT - 0.5, length=2)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.locator_params(axis="x", nbins=5)
        drawn[key] = {ln.get_gid(): [[float(x) for x in ln.get_xdata()], [float(y) for y in ln.get_ydata()]]
                      for ln in ax.lines if ":" in (ln.get_gid() or "")}
    axes[0].set_yticks(range(len(comps)), [c.replace("-", " − ") for c in comps])
    axes[0].set_ylim(len(comps) - 0.4, -0.5)
    axes[1].tick_params(axis="y", length=0)
    axes[0].tick_params(axis="y", length=0)
    h = [Line2D([], [], color="0.15", marker="D", markeredgecolor="white", markersize=5.5, linestyle="none",
                label="mean over seeds"),
         Line2D([], [], color="0.15", linewidth=2.8, label="95 % interval"),
         Line2D([], [], color="0.15", linewidth=0.9, label="99.17 % interval")]
    h += [Line2D([], [], color=COLOURS[s], marker=MARKERS[s], markersize=3.8, linestyle="none", label=f"seed {s}")
          for s in range(3)]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=FONT - 0.5, frameon=False, columnspacing=1.1,
               handletextpad=0.4)
    fig.tight_layout(pad=0.4, w_pad=1.2, rect=(0, 0.075, 1, 1))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / FILES[0], metadata={"CreationDate": None})
    fig.savefig(out / FILES[1], dpi=DPI)
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (src, out / FILES[0], out / FILES[1])}
    (out / FILES[2]).write_text(json.dumps({
        "code_commit": code_commit(), "yticks": [t.get_text() for t in axes[0].get_yticklabels()],
        "titles": [ax.get_title() for ax in axes], "sha256": sha, "drawn": drawn}, indent=1) + "\n")
    print(f"wrote {len(FILES)} files to {out}")


if __name__ == "__main__":
    main()
