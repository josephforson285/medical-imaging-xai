"""Independent check of scripts/figure_forest.py: what is drawn (forest_figure.json, read back from the artists)
against per-seed values recomputed from the logits (scripts/check_paper_tables.py, facts) and against a separate
bootstrap; file hashes; a rerun must give the same files.

Usage: python scripts/check_figure_forest.py [--planted]
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "results/figures"
spec = importlib.util.spec_from_file_location("_cpt", ROOT / "scripts/check_paper_tables.py")
CPT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CPT)
COMPS = ["C1-R1", "C2-R2", "C1-C2", "R1-R2", "S1-R1", "C1-S1"]


def check(J, F):
    out = []
    if J["yticks"] != [c.replace("-", " − ") for c in COMPS]:
        out.append("row labels")
    if J["titles"] != ["Difference in ROC-AUC", "Difference in balanced accuracy, threshold (b)"]:
        out.append("titles")
    for k in ("roc_auc", "balanced_accuracy_b"):
        g = J["drawn"][k]
        if len(g) != 36:
            out.append(f"{k}: {len(g)} marks, expected 36")
        for i, c in enumerate(COMPS):
            a, b = c.split("-")
            per = [F["run"][f"{a}_seed{s}"][k] - F["run"][f"{b}_seed{s}"][k] for s in range(3)]
            for name, x, y in [(f"seed{s}", per[s], i + 0.3) for s in range(3)] + [("estimate", statistics.mean(per), i)]:
                (gx,), (gy,) = g[f"{c}:{name}"]
                if abs(gx - x) > 1e-12 or gy != y:
                    out.append(f"{k} {c} {name}: drawn at {gx}, {gy}; expected {x}, {y}")
            for lv in ("0.95", str(1 - 0.05 / 6)):
                gx, gy = g[f"{c}:{lv}"]
                own = F["own_boot"][("more_resamples", k, c)][lv]
                if gx != F["AN"]["comparisons"][k][c]["intervals"][lv] or gy != [i, i]:
                    out.append(f"{k} {c} {lv}: drawn {gx} at {gy}")
                if max(abs(p - q) for p, q in zip(gx, own)) > 0.15 * (gx[1] - gx[0]):
                    out.append(f"{k} {c} {lv}: own bootstrap {own}")
    src = {"analysis.json": ROOT / "results/evaluation/analysis.json"}
    for n, h in J["sha256"].items():
        if hashlib.sha256(src.get(n, D / n).read_bytes()).hexdigest() != h:
            out.append(f"{n}: hash differs")
    return out


PLANTS = [
    ("estimate moved", lambda J: J["drawn"]["roc_auc"]["C1-R1:estimate"][0].__setitem__(0, -0.0275)),
    ("wrong row", lambda J: J["drawn"]["roc_auc"]["R1-R2:0.95"].__setitem__(1, [4, 4])),
    ("bound sign", lambda J: J["drawn"]["roc_auc"][f"R1-R2:{1 - 0.05 / 6}"][0].__setitem__(1, -0.0002)),
    ("seed swapped", lambda J: J["drawn"]["balanced_accuracy_b"].__setitem__(
        "C1-S1:seed0", J["drawn"]["balanced_accuracy_b"]["C1-S1:seed1"])),
    ("panels swapped", lambda J: J.__setitem__("drawn", dict(zip(J["drawn"], list(J["drawn"].values())[::-1])))),
    ("label", lambda J: J["yticks"].reverse()),
    ("hash", lambda J: J["sha256"].__setitem__("eval_forest.pdf", "0")),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planted", action="store_true")
    args = ap.parse_args()
    J, F = json.loads((D / "forest_figure.json").read_text()), CPT.facts()
    problems = check(J, F)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(ROOT / "scripts/figure_forest.py"), "--out", tmp], check=True,
                       capture_output=True)
        for n in ("eval_forest.pdf", "eval_forest.png"):
            if (Path(tmp) / n).read_bytes() != (D / n).read_bytes():
                problems.append(f"{n}: a rerun gives another file")
    if problems:
        sys.exit("\n".join(problems))
    print("forest plot OK: drawn values equal the independent recomputation; a rerun gives the same files")
    if args.planted:
        for name, plant in PLANTS:
            G = copy.deepcopy(J)
            plant(G)
            if not check(G, F):
                sys.exit(f"planted: {name}: MISSED")
        print(f"all {len(PLANTS)} planted mistakes detected")


if __name__ == "__main__":
    main()
