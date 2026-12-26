"""Check of the short paper (paper/short.tex, paper/short/) against values recomputed from the logits, maps and
rating forms by scripts/check_paper_numbers.py and scripts/check_paper_tables.py (scikit-learn, separate code).

- table.tex and numbers.tex: every value;
- short_wall.png: order and count of every X-ray; short_scores.pdf: shares (also as printed), densities (SciPy) and NLL lines;
- short_roc.pdf: curves, areas and operating points (scikit-learn);
- short_xrays.png, short_melt.png: the selection rule, labels, predictions, marks; rho by SciPy;
- short_overlap.png: the selection from the two forms and the key, R by an explicit weight matrix;
- a rerun of scripts/short_paper.py gives identical files;
- short.tex: every macro exists; every verbal claim in CLAIMS appears once and holds; no other digit typed by hand.

Usage: python scripts/check_short_paper.py [--planted] [--allow-dirty] [--final]
"""

import argparse
import copy
import importlib.util
import json
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "paper"
spec = importlib.util.spec_from_file_location("_cpn", ROOT / "scripts/check_paper_numbers.py")
CPN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CPN)
C = ["C1", "C2", "R1", "R2", "S1"]
ALLOWED = [   # (pattern, times or None, reason)
    (r"\\documentclass\[10pt,twocolumn\]", 1, "layout"), (r"\\usepackage\[T1\]", 1, "layout"),
    (r"a4paper,margin=0\.75in,columnsep=0\.28in", 1, "layout"), (r"blue!55!black", 1, "layout"), (r"\\setlength\{\\bibsep\}\{2pt\}", 1, "layout"),
    (r"\\renewcommand\{\\dbltopfraction\}\{0\.9\}\s*\\renewcommand\{\\textfraction\}\{0\.08\}\s*"
     r"\\renewcommand\{\\dblfloatpagefraction\}\{0\.8\}", 1, "layout"),
    (r"\\newcommand\{\\finding\}\[1\]\{\\paragraph\{#1\}\}", 1, "macro"),
    (r"\\@startsection\{paragraph\}\{4\}\{\\z@\}\{1\.8ex plus 0\.4ex\}\{-0\.8em\}", 1, "layout"),
    (r"224\\times224", 1, "image size"), (r"CC BY 4\.0", 1, "licence"), (r"95\\,\\%", 3, "interval level"),
    (r"ResNet18", None, "model"), (r"\b[CRS][12]\b", None, "configurations"), (r"seed-0", 2, "A8"),
    (r"specificity\}-1\$", 1, "Youden"), (r"from 2,000 paired bootstrap", 1, "A7"),
]
neg, mixed = CPN.neg_all, CPN.mixed
CLAIMS = [
    ("More than half of these \\pn{wall.normal} X-rays, \\pn{wall.any}, were flagged by at least one model and "
     "\\pn{wall.all} by every model", lambda K: 2 * sum(v > 0 for v in K["flags"].values()) > len(K["flags"])),
    ("the mean ROC-AUC of every configuration was above \\pn{auc.floor}", lambda K: min(K["aucs"].values()) > 0.95),
    ("of these X-rays were flagged by all \\pn{wall.runs} models", lambda K: max(K["flags"].values()) == 15),
    ("helped only one of five configurations consistently", lambda K: {k[0] for k, d in K["te"].items() if neg(d["ps"])} == {"C1"}),
    ("The pretrained ResNet18 with augmentation had the highest mean ROC-AUC", lambda K: K["auc_order"][-1] == "R2"),
    ("they flagged between \\pn{fpr.r2}\\,\\% and \\pn{fpr.max}\\,\\% of normal test X-rays", lambda K: K["spec"]["R2"] == max(K["spec"].values())),
    ("consistently improved the negative log-likelihood and Brier score of only one configuration",
     lambda K: {k for k, d in K["te"].items() if d["det"] and d["est"] < 0} == {("C1", "nll"), ("C1", "brier")}),
    ("found no copy of a test image", lambda K: K["test_copies"] == 0 and K["near_max"] < 0.98),
    ("leaving out one of each pair changed no conclusion about the comparisons",
     lambda K: all(d == s["detectable"] for (p, _, _, _), (d, s) in K["a10"].items() if p == "distinct_images")),
    ("by a detectable margin", lambda K: K["auc"]["C1-R1"]["det"] and K["auc"]["C1-R1"]["est"] < 0),
    ("with all three seeds in agreement", lambda K: neg(K["auc"]["C1-R1"]["ps"])),
    ("(S1) scored detectably lower than R1", lambda K: K["auc"]["S1-R1"]["det"] and K["auc"]["S1-R1"]["est"] < 0),
    ("although S1 and R1 also differ in learning rate", lambda K: K["lr"]["scratch"] != K["lr"]["pretrained"]),
    ("showed no detectable difference from the custom CNN", lambda K: not K["auc"]["C1-S1"]["det"]),
    ("Augmentation was associated with a higher ROC-AUC for both architectures, less certainly for ResNet18 once the six "
     "comparisons are adjusted for", lambda K: all(K["auc"][p]["det"] and K["auc"][p]["est"] < 0 for p in ("C1-C2", "R1-R2"))
     and K["auc"]["R1-R2"]["hi99"] > 0),
    ("Thresholds that balanced sensitivity and specificity on validation give high sensitivity but lower specificity on test",
     lambda K: all(r["sensitivity_b"] > r["specificity_b"] for r in K["runs"].values())
     and all(abs(v["sens_val"] - 1 + v["fpr_val"]) < 0.025 for v in K["view"].values())),
    ("while sensitivity was no better there than on test", lambda K: all(v["sens_val"] <= v["sens_test"] for v in K["view"].values())),
    ("thresholds that looked almost perfect on validation did not hold on the test set",
     lambda K: all(10 * v["fpr_val"] < v["fpr_test"] for v in K["view"].values()) and min(K["aucs"].values()) > 0.95),
    ("no pneumonia X-ray was missed by all", lambda K: min(K["hits"].values()) > 0),
    ("the C1$-$R1 difference was no longer detectable, because one seed disagreed",
     lambda K: not K["ba"]["C1-R1"]["det"] and CPN.excl0(K["ba"]["C1-R1"]) and sum(x > 0 for x in K["ba"]["C1-R1"]["ps"]) == 1),
    ("in every seed only for C1, whose NLL fell by a detectable amount",
     lambda K: [c for c in C if all(neg(K["te"][(c, m)]["ps"]) for m in ("nll", "brier"))] == ["C1"] and all(K["te"][("C1", m)]["det"] and K["te"][("C1", m)]["est"] < 0 for m in ("nll", "brier"))),
    ("For the other four, the seeds disagreed on the direction",
     lambda K: all(mixed(K["te"][(c, m)]["ps"]) for c in C[1:] for m in ("nll", "brier"))),
    ("Only C1 improves in every run", lambda K: [c for c in C if neg(K["te"][(c, "nll")]["ps"])] == ["C1"]),
    ("after the next block it was near zero for all", lambda K: all(abs(K["sim"][c][1]["all"]["median"]) < 0.11 for c in C)),
    ("or less for four models and to \\pn{rnd.r2.step1} for R2",
     lambda K: max(C, key=lambda c: K["sim"][c][0]["all"]["median"]) == "R2"),
    ("C1 has seven, R2 six", lambda K: [len(K["sim"][c]) for c in ("C1", "R2")] == [7, 6]),
    ("with the lowest (C1) and highest (R2) mean ROC-AUC", lambda K: (K["auc_order"][0], K["auc_order"][-1]) == ("C1", "R2")),
    ("The device maps were all of X-rays labelled pneumonia and the marker maps all of X-rays labelled normal",
     lambda K: {e["cell"] for e in K["both_device"]} <= {"TP", "FN"} and {e["cell"] for e in K["both_marker"]} <= {"TN", "FP"}),
    ("several average differences that looked clear were not shared by all three",
     lambda K: sum(CPN.excl0(d) and mixed(d["ps"]) for g in ("auc", "ba", "te") for d in K[g].values()) >= 3),
    ("committed on \\pn{repro.protocol.date}, before the first training job", lambda K: K["protocol_before_jobs"]),
]


def facts():
    F = CPN.facts(check_pillow=False)
    T = CPN.CPT.facts()
    K = F["claims"]
    m = {k: {c: T["summ"][c][k] for c in C} for k in T["summ"]["C1"]}
    K["aucs"], K["sens"], K["spec"] = ({c: v[0] for c, v in m[k].items()} for k in ("roc_auc", "sensitivity_b", "specificity_b"))
    K["test_copies"], K["near_max"] = F["exact.test_in_train_or_val"], max(F["dup.test_train_max.raw"], F["dup.test_val_max.raw"])
    S = json.loads((ROOT / "results/gradcam/summary.json").read_text())["runs"]
    with np.load(ROOT / "data/pneumoniamnist_224.npz") as d:
        y = d["test_labels"].ravel()
    L = np.load(ROOT / "results/evaluation/logits.npz")
    K["xr"] = []
    for cell in ("TP", "TN", "FP", "FN"):
        i = min(S["R2_seed0"]["displayed"][cell])
        for c in C:
            z = float(L[f"{c}_seed0_test"][i])
            pred = z >= T["run"][f"{c}_seed0"]["threshold_b"]
            K["xr"].append({"image": i, "cell": cell, "label": int(y[i]), "run": f"{c}_seed0", "z": z, "pred": bool(pred),
                            "ok": bool(pred) == bool(y[i])})
            if c == "R2" and cell != ("T" if K["xr"][-1]["ok"] else "F") + ("P" if pred else "N"):
                raise SystemExit("R2 cell differs from the logits")
    K["runs"], roc = T["run"], {}
    for c in C:
        for s in range(3):
            z, r = L[f"{c}_seed{s}_test"].astype(float), T["run"][f"{c}_seed{s}"]
            a, b, _ = roc_curve(y, z, drop_intermediate=False)
            roc[f"{c}_seed{s}"] = {"vertices": len(a), "area": float(roc_auc_score(y, z)), "fpr_every_20": a[::20].tolist(),
                                   "tpr_every_20": b[::20].tolist(), "point": [1 - r["specificity_b"], r["sensitivity_b"]]}
    votes = np.array([[float(z) >= T["run"][f"{c}_seed{s}"]["threshold_b"] for z in L[f"{c}_seed{s}_test"]]
                      for c in C for s in range(3)]).sum(0)
    K["flags"] = {i: int(votes[i]) for i in range(len(y)) if y[i] == 0}
    K["hits"] = {i: int(votes[i]) for i in range(len(y)) if y[i] == 1}
    yv, K["view"] = L["val_labels"], {}
    for c in C:
        K.setdefault("fp", []), K.setdefault("n0", set())
        q = {k: [] for k in ("fpr_val", "fpr_test", "sens_val", "sens_test", "auc_val")}
        for s in range(3):
            r, v = T["run"][f"{c}_seed{s}"], L[f"{c}_seed{s}_val"].astype(float)
            tn, fp, fn, tp = confusion_matrix(yv, v >= r["threshold_b"]).ravel()
            K["fp"].append([int(fp), int(sum(v2 >= r["threshold_b"] for v2 in L[f"{c}_seed{s}_test"].astype(float)[y == 0]))])
            K["n0"].add(int(fp + tn))
            for k, x in zip(q, (fp / (fp + tn), 1 - r["specificity_b"], tp / (tp + fn), r["sensitivity_b"], roc_auc_score(yv, v))):
                q[k].append(x)
        K["view"][c] = {k: statistics.mean(x) for k, x in q.items()}
        K["view"][c]["flagged"] = K["fp"][-3:]
    K["view"]["C1"]["n0_val"] = min(K["n0"])
    grid, sc = np.linspace(-14, 14, 1121)[::40], {"share": {}, "normal": {}, "pneumonia": {}, "nll": {}}
    for c in C:
        d = [L[f"{c}_seed{s}_test"].astype(float) - T["run"][f"{c}_seed{s}"]["threshold_b"] for s in range(3)]
        sc["share"][c] = 1 - K["spec"][c]
        sc.setdefault("printed", {})[c] = [f"{100 * v:.1f} %" for v in (K["view"][c]["fpr_val"], 1 - K["spec"][c])]
        sc.setdefault("view", {})[c] = K["view"][c]
        for name, lab in (("normal", 0), ("pneumonia", 1)):
            v = np.concatenate([q[y == lab] for q in d])
            sc[name][c] = [float(stats.norm.pdf(x, loc=v, scale=0.6).mean()) for x in grid]
        for s in range(3):
            r = T["run"][f"{c}_seed{s}"]
            sc.setdefault("runs_better", {}).setdefault(c, 0)
            sc["runs_better"][c] += r["nll_ts"] < r["nll"]
            sc["nll"][f"{c}_seed{s}"] = [r["nll"], r["nll_ts"], "down" if r["nll_ts"] < r["nll"] else "up"]
    melt = {"image": K["xr"][0]["image"], "rho": {}, "blank": {}}
    with np.load(ROOT / "results/gradcam/gradcam.npz") as G:
        for c in ("C1", "R2"):
            maps = [G[f"{c}_seed0_trained"][melt["image"]]] + [G[f"{c}_seed0_step{k}"][melt["image"]] for k in
                                                              range(1, 8 if c == "C1" else 7)]
            melt["blank"][c] = [not m.any() for m in maps]
            melt["rho"][c] = [None if not m.any() else float(stats.spearmanr(maps[0].ravel(), m.ravel())[0]) for m in maps]
    spec_w = importlib.util.spec_from_file_location("_cgs", ROOT / "scripts/check_gradcam_summary.py")
    cgs = importlib.util.module_from_spec(spec_w)
    spec_w.loader.exec_module(cgs)
    W, overlap = cgs.weights_224(), []
    with np.load(ROOT / "results/gradcam/gradcam.npz") as G:
        for q in ("marker", "device"):
            areas = []
            for e in K[f"both_{q}"]:
                up = W @ G[f"{e['run']}_trained"][e["test_index"]].astype(float) @ W.T
                areas.append((float((up >= up.max() / 2).mean()), e["run"], e["test_index"]))
            overlap += [{"question": q, "run": r, "image": i, "area": a} for a, r, i in sorted(areas)[:2]]
    fpr = {c: 100 * (1 - v) for c, v in K["spec"].items()}
    names = {"C1": "Custom CNN & no", "C2": "Custom CNN & yes", "R1": "ResNet18, ImageNet & no",
             "R2": "ResNet18, ImageNet & yes", "S1": "ResNet18, scratch & no"}
    rows = [f"{c} & {names[c]} & " + " & ".join(f"{m[k][c][0]:.4f} ({m[k][c][1]:.4f})" for k in
            ("roc_auc", "sensitivity_b", "specificity_b", "nll", "ece")) + " \\\\" for c in C]
    fl, hi = list(K["flags"].values()), list(K["hits"].values())
    num = {"wall.runs": "15", "wall.normal": len(fl), "wall.none": fl.count(0), "wall.any": len(fl) - fl.count(0),
           "wall.all": fl.count(15), "miss.n": len(hi), "miss.any": len(hi) - hi.count(15), "miss.all": hi.count(0),
           "auc.floor": "0.95", "val.fpr.min": f"{100 * min(v['fpr_val'] for v in K['view'].values()):.1f}",
           "val.fpr.max": f"{100 * max(v['fpr_val'] for v in K['view'].values()):.1f}",
           "val.n0": "/".join(map(str, K["n0"])), "val.fp.min": min(a for a, _ in K["fp"]), "val.fp.max": max(a for a, _ in K["fp"]),
           "test.fp.min": min(b for _, b in K["fp"]), "test.fp.max": max(b for _, b in K["fp"]),
           "val.auc.min": f"{min(v['auc_val'] for v in K['view'].values()):.4f}"}
    return {"K": K, "scores": sc, "melt": melt, "overlap": overlap, "roc": roc, "rows": rows, "num": {**{k: str(v) for k, v in num.items()}, "fpr.r2": f"{fpr['R2']:.0f}", "fpr.max": f"{max(fpr.values()):.0f}"},
            "main_keys": set(F["res"]) | set(CPN.KEYS)}


def check(f, F, final=False):
    out, K = [], F["K"]
    if [x for x in f["table"].splitlines() if re.match(r"[CRS][12] &", x)] != F["rows"]:
        out.append("table.tex: a row differs from the recomputed values")
    if " & Model & Augm. & ROC-AUC & Sensitivity & Specificity & NLL & ECE \\\\" not in f["table"].splitlines():
        out.append("table.tex: header differs")
    defs = dict(re.findall(r"\\@namedef\{pn@([a-z0-9_.]+)\}\{(.*)\}", f["numbers"]))
    if defs != F["num"]:
        out.append(f"numbers.tex: {defs}, recomputed {F['num']}")
    J = json.loads(f["record"])
    want = sorted(K["flags"], key=lambda i: (K["flags"][i], i))
    if J["wall"]["order"] != want or J["wall"]["flagged"] != [K["flags"][i] for i in want]:
        out.append("wall: order or counts differ")

    def close(a, b):
        if isinstance(b, dict):
            return sorted(a) == sorted(b) and all(close(a[k], b[k]) for k in b)
        if isinstance(b, list):
            return len(a) == len(b) and all(close(p, q) for p, q in zip(a, b))
        return a == b if b is None or isinstance(b, (str, bool)) else a is not None and abs(a - b) <= 1e-6
    for name, got, exp in (("scores", J["scores"], F["scores"]), ("melt", J["melt"], F["melt"]),
                           ("roc", J["roc"], F["roc"])):
        for k, v in exp.items():
            for c, w in (v.items() if isinstance(v, dict) else [("", v)]):
                q = got[k][c] if c else got[k]
                if not close(q, w):
                    out.append(f"{name}: {k} {c} drawn {str(q)[:60]}, recomputed {str(w)[:60]}")
    if J["scores"]["order"] != K["auc_order"][::-1]:
        out.append("scores: row order")
    if not close(J["overlap"], F["overlap"]):
        out.append(f"overlap: drawn {J['overlap']}, recomputed {F['overlap']}")
    if len(J["xrays"]) != 20:
        out.append("xrays: number of panels")
    for a, b in zip(J["xrays"], K["xr"]):
        text = ("pneumonia" if b["pred"] else "normal") + (" ✓" if b["ok"] else " ✗")
        if (a["image"], a["r2_cell"], a["label"], a["run"], a["text"]) != (b["image"], b["cell"], b["label"], b["run"], text) \
                or abs(a["z"] - b["z"]) > 1e-4 or a["blank"]:
            out.append(f"xrays: panel {a} differs from {b}")
    text = CPN.strip_comments(f["short"])
    used = set(re.findall(r"\\pn\{([^}]*)\}", text))
    if used - F["main_keys"] - set(F["num"]):
        out.append(f"short.tex: unknown keys {used - F['main_keys'] - set(F['num'])}")
    flat = " ".join(text.split())
    for phrase, test in CLAIMS:
        if flat.count(" ".join(phrase.split())) != 1:
            out.append(f"short.tex: claim text not found once: {phrase[:70]!r}")
        elif not test(K):
            out.append(f"short.tex: claim not supported: {phrase[:70]!r}")
    if final and "\\TODO" in text:
        out.append("short.tex: \\TODO markers remain")
    rest = re.sub(r"\\newcommand\{\\TODO\}\[1\]\{.*\}", " ", text)
    rest = re.sub(r"\\TODO\{[^{}]*\}", " ", rest)
    rest = re.sub(r"\\(pn|input|label|ref|citep|citet|url)\{[^}]*\}", " ", rest)
    rest = re.sub(r"\\includegraphics(\[[^\]]*\])?\{[^}]*\}", " ", rest)
    for pat, times, _ in ALLOWED:
        pat = r"(?<![\d.])" + pat + r"(?!\d)"
        n = len(re.findall(pat, rest))
        if times is not None and n != times:
            out.append(f"short.tex: allowed context {pat!r} found {n} times, expected {times}")
        rest = re.sub(pat, " ", rest)
    m = re.search(r"\d", rest)
    if m:
        out.append(f"short.tex: number typed by hand: ...{rest[max(0, m.start() - 40):m.end() + 20]!r}...")
    return out


def rec_plant(fn):
    def go(f, F):
        J = json.loads(f["record"])
        fn(J)
        f["record"] = json.dumps(J)
    return go


def text_plant(which, old, new):
    def go(f, F):
        if old not in f[which]:
            raise SystemExit(f"plant text not found: {old!r}")
        f[which] = f[which].replace(old, new, 1)
    return go


PLANTS = [
    ("table value", text_plant("table", "0.9567", "0.9576")), ("table SD", text_plant("table", "(0.0048)", "(0.0084)")),
    ("table header swapped", text_plant("table", "Sensitivity & Specificity", "Specificity & Sensitivity")),
    ("false-alarm share", text_plant("numbers", "{pn@fpr.r2}{15}", "{pn@fpr.r2}{14}")),
    ("wall count", rec_plant(lambda J: J["wall"]["flagged"].__setitem__(111, 0))),
    ("wall order", rec_plant(lambda J: J["wall"]["order"].reverse())),
    ("wall number", text_plant("numbers", "{pn@wall.any}{123}", "{pn@wall.any}{132}")),
    ("false-alarm share drawn", rec_plant(lambda J: J["scores"]["share"].__setitem__("R2", 0.16))),
    ("test share printed without a decimal", rec_plant(lambda J: J["scores"]["printed"]["R2"].__setitem__(1, "15 %"))),
    ("validation and test shares printed swapped", rec_plant(lambda J: J["scores"]["printed"]["C1"].reverse())),
    ("density of another class", rec_plant(lambda J: J["scores"]["normal"].__setitem__("C1", J["scores"]["pneumonia"]["C1"]))),
    ("NLL line colour", rec_plant(lambda J: J["scores"]["nll"]["C2_seed0"].__setitem__(2, "down"))),
    ("validation share", rec_plant(lambda J: J["scores"]["view"]["C1"].__setitem__("fpr_val", 0.049))),
    ("validation number", text_plant("numbers", "{pn@val.fpr.max}{1.7}", "{pn@val.fpr.max}{1.0}")),
    ("single-model count", text_plant("numbers", "{pn@test.fp.max}{76}", "{pn@test.fp.max}{67}")),
    ("fact: validation as bad as test", lambda f, F: F["K"]["view"]["R2"].__setitem__("fpr_val", 0.15)),
    ("runs improved miscounted", rec_plant(lambda J: J["scores"]["runs_better"].__setitem__("S1", 2))),
    ("rows not in AUC order", rec_plant(lambda J: J["scores"]["order"].reverse())),
    ("ROC curve of another run", rec_plant(lambda J: J["roc"]["C1_seed0"].__setitem__("tpr_every_20", J["roc"]["C1_seed1"]["tpr_every_20"]))),
    ("ROC point at specificity", rec_plant(lambda J: J["roc"]["R2_seed0"]["point"].__setitem__(0, 0.852))),
    ("fact: one run favours specificity", lambda f, F: F["K"]["runs"]["R2_seed1"].__setitem__("specificity_b", 0.999)),
    ("melt: rho of the other model", rec_plant(lambda J: J["melt"]["rho"].__setitem__("R2", J["melt"]["rho"]["C1"][:7]))),
    ("melt: other image", rec_plant(lambda J: J["melt"].__setitem__("image", 1))),
    ("overlap: another map", rec_plant(lambda J: J["overlap"][1].__setitem__("image", 189))),
    ("overlap: marker and device swapped", rec_plant(lambda J: J["overlap"].reverse())),
    ("overlap: other region", rec_plant(lambda J: J["overlap"][3].__setitem__("area", 0.21))),
    ("other X-ray chosen", rec_plant(lambda J: J["xrays"][0].__setitem__("image", 5))),
    ("wrong mark", rec_plant(lambda J: J["xrays"][5].__setitem__("text", "pneumonia ✓"))),
    ("number typed in prose", text_plant("short", "\\pn{sens.min}", "0.9889")),
    ("unknown key", text_plant("short", "\\pn{auc.r2}", "\\pn{auc.r9}")),
    ("claim text changed", text_plant("short", "of only one configuration", "of only two configurations")),
    ("fact: C1 minus R1", lambda f, F: F["K"]["auc"]["C1-R1"].__setitem__("det", False)),
    ("fact: a pneumonia X-ray missed by all", lambda f, F: F["K"]["hits"].__setitem__(next(iter(F["K"]["hits"])), 0)),
    ("fact: seeds agree for R2", lambda f, F: F["K"]["te"][("R2", "nll")].__setitem__("ps", [-1, -1, -1])),
    ("fact: second step similar", lambda f, F: F["K"]["sim"]["C1"][1]["all"].__setitem__("median", 0.4)),
    ("fact: marker on a pneumonia X-ray", lambda f, F: F["K"]["both_marker"].append({"cell": "TP"})),
    ("fact: specificity order", lambda f, F: F["K"]["spec"].__setitem__("C1", 0.9)),
]


def main():
    ap = argparse.ArgumentParser()
    for a in ("--planted", "--allow-dirty", "--final"):
        ap.add_argument(a, action="store_true")
    args = ap.parse_args()
    files = {"short": P / "short.tex", "table": P / "short/table.tex", "numbers": P / "short/numbers.tex",
             "record": P / "short/record.json"}
    f, F = {k: p.read_text() for k, p in files.items()}, facts()
    problems = check(f, F, args.final)
    J = json.loads(f["record"])
    if not args.allow_dirty:
        shown = subprocess.run(["git", "show", f"{J['code_commit']}:scripts/short_paper.py"], cwd=ROOT, capture_output=True)
        if shown.returncode or shown.stdout != (ROOT / "scripts/short_paper.py").read_bytes():
            problems.append("record.json: not generated by the committed script")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(ROOT / "scripts/short_paper.py"), "--out", tmp, "--allow-dirty"], check=True,
                       capture_output=True)
        for n in ("short_xrays.png", "short_wall.png", "short_scores.pdf", "short_melt.png", "short_roc.pdf", "short_overlap.png",
                  "table.tex", "numbers.tex"):
            if (Path(tmp) / n).read_bytes() != (P / "short" / n).read_bytes():
                problems.append(f"{n}: a rerun gives another file")
    if problems:
        sys.exit("\n".join(problems))
    print(f"short paper OK: table, figures and {len(CLAIMS)} claims agree with the recomputation; reruns are identical")
    if args.planted:
        for name, plant in PLANTS:
            g, G = dict(f), copy.deepcopy(F)
            plant(g, G)
            found = check(g, G)
            if not found:
                sys.exit(f"planted: {name}: MISSED")
            print(f"planted: {name}: detected: {found[0][:100]}")
        print(f"all {len(PLANTS)} planted mistakes detected")


if __name__ == "__main__":
    main()
