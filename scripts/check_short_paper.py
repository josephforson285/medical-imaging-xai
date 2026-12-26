"""Check of the short paper (paper/short.tex, paper/short/) against values recomputed from the logits, maps and
rating forms by scripts/check_paper_numbers.py and scripts/check_paper_tables.py (scikit-learn, separate code).

- table.tex and numbers.tex: every value; short_glance.pdf: every drawn value (record.json, read back from the plot);
- short_xrays.png: the selection rule, labels, predictions and marks, from the logits and summary.json;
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

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "paper"
spec = importlib.util.spec_from_file_location("_cpn", ROOT / "scripts/check_paper_numbers.py")
CPN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CPN)
C = ["C1", "C2", "R1", "R2", "S1"]
ALLOWED = [   # (pattern, times or None, reason)
    (r"\\documentclass\[10pt,twocolumn\]", 1, "layout"), (r"\\usepackage\[T1\]", 1, "layout"),
    (r"a4paper,margin=0\.75in,columnsep=0\.28in", 1, "layout"), (r"blue!55!black", 1, "layout"),
    (r"\\makebox\(0,0\)\{\\rotatebox\{52\}\{\\textcolor\[gray\]\{0\.93\}", 1, "watermark"),
    (r"\\resizebox\{0\.8\\paperwidth\}", 2, "watermark"), (r"\\\\\[3ex\]", 1, "watermark"),
    (r"\\renewcommand\{\\dbltopfraction\}\{0\.9\}\s*\\renewcommand\{\\textfraction\}\{0\.08\}\s*"
     r"\\renewcommand\{\\dblfloatpagefraction\}\{0\.8\}", 1, "layout"),
    (r"\\newcommand\{\\finding\}\[1\]\{\\paragraph\{#1\}\}", 1, "macro"), (r"\\setlength\\itemsep\{0pt\}", 1, "layout"),
    (r"224\\times224", 1, "image size"), (r"CC BY 4\.0", 1, "licence"), (r"95\\,\\%", 3, "interval level"),
    (r"ResNet18", None, "model"), (r"\b[CRS][12]\b", None, "configurations"), (r"seed-0", 1, "A8"),
    (r"\(seed 0\)", 1, "A8"), (r"T4 GPU in batches of 64", 1, "timing, A7"),
    (r"at 0 blocks it is 1 by definition", 1, "rho of a map with itself"),
]
neg, mixed = CPN.neg_all, CPN.mixed
CLAIMS = [
    ("The best configuration, a pretrained ResNet18 with augmentation", lambda K: K["auc_order"][-1] == "R2"),
    ("it still labelled \\pn{fpr.r2}\\,\\% of normal X-rays as pneumonia, and other configurations up to",
     lambda K: K["spec"]["R2"] == max(K["spec"].values())),
    ("Temperature scaling improved the predicted probabilities consistently for only one configuration of five",
     lambda K: {c for (c, m), d in K["te"].items() if d["det"] and d["est"] < 0} == {"C1"}),
    ("We found no copy of a test image", lambda K: K["test_copies"] == 0 and K["near_max"] < 0.98),
    ("by a detectable margin", lambda K: K["auc"]["C1-R1"]["det"] and K["auc"]["C1-R1"]["est"] < 0),
    ("with all three seeds in agreement", lambda K: neg(K["auc"]["C1-R1"]["ps"])),
    ("showed no detectable difference from the custom CNN", lambda K: not K["auc"]["C1-S1"]["det"]),
    ("Augmentation was associated with a higher ROC-AUC for both architectures, less certainly for ResNet18 once the six "
     "comparisons are adjusted for", lambda K: all(K["auc"][p]["det"] and K["auc"][p]["est"] < 0 for p in ("C1-C2", "R1-R2"))
     and K["auc"]["R1-R2"]["hi99"] > 0),
    ("shows one that all five models got wrong", lambda K: [x["ok"] for x in K["xr"][10:15]] == [False] * 5
     and K["xr"][10]["label"] == 0),
    ("the primary difference was no longer detectable, because one seed disagreed",
     lambda K: not K["ba"]["C1-R1"]["det"] and CPN.excl0(K["ba"]["C1-R1"]) and sum(x > 0 for x in K["ba"]["C1-R1"]["ps"]) == 1),
    ("improved the probabilities only for C1, whose NLL fell by a detectable amount",
     lambda K: K["te"][("C1", "nll")]["det"] and K["te"][("C1", "nll")]["est"] < 0),
    ("For the other four, the seeds disagreed on the direction",
     lambda K: all(mixed(K["te"][(c, m)]["ps"]) for c in C[1:] for m in ("nll", "brier"))),
    ("Temperature scaling lowers the NLL for all seeds only in C1",
     lambda K: [c for c in C if neg(K["te"][(c, "nll")]["ps"])] == ["C1"]),
    ("Ranking is strong everywhere", lambda K: min(K["aucs"].values()) > 0.95),
    ("sensitivity is high but specificity is not", lambda K: min(K["sens"].values()) > 0.98 and max(K["spec"].values()) < 0.86),
    ("after the next block it was near zero for all", lambda K: all(abs(K["sim"][c][1]["all"]["median"]) < 0.11 for c in C)),
    ("for four models and \\pn{rnd.r2.step1} for R2",
     lambda K: max(C, key=lambda c: K["sim"][c][0]["all"]["median"]) == "R2"),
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
    g = {}
    for c in C:
        R = [T["run"][f"{c}_seed{s}"] for s in range(3)]
        for key, k in (("auc", "roc_auc"), ("sens", "sensitivity_b"), ("spec", "specificity_b"), ("nll", "nll"), ("nll_ts", "nll_ts")):
            v = [r[k] for r in R]
            g[f"{key}:{c}:seeds"], g[f"{key}:{c}:mean"] = v, [statistics.mean(v)] * 2
        g[f"rho:{c}"] = [1.0] + [st["all"]["median"] for st in K["sim"][c]]
    fpr = {c: 100 * (1 - v) for c, v in K["spec"].items()}
    names = {"C1": "Custom CNN & no", "C2": "Custom CNN & yes", "R1": "ResNet18, ImageNet & no",
             "R2": "ResNet18, ImageNet & yes", "S1": "ResNet18, scratch & no"}
    rows = [f"{c} & {names[c]} & " + " & ".join(f"{m[k][c][0]:.4f} ({m[k][c][1]:.4f})" for k in
            ("roc_auc", "sensitivity_b", "specificity_b", "nll", "ece")) + " \\\\" for c in C]
    return {"K": K, "glance": g, "rows": rows, "num": {"fpr.r2": f"{fpr['R2']:.0f}", "fpr.max": f"{max(fpr.values()):.0f}"},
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
    if sorted(J["glance"]) != sorted(F["glance"]):
        out.append("glance: set of drawn series differs")
    for k, v in F["glance"].items():
        d = J["glance"].get(k, [])
        if len(d) != len(v) or max(abs(a - b) for a, b in zip(d, v)) > 1e-6:
            out.append(f"glance: {k} drawn {d}, recomputed {v}")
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
    if not set(F["num"]) <= used:
        out.append("short.tex: a key of numbers.tex is unused")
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
    ("false-alarm share", text_plant("numbers", "{15}", "{14}")),
    ("drawn mean", rec_plant(lambda J: J["glance"]["spec:R2:mean"].__setitem__(0, 0.86))),
    ("before and after swapped", rec_plant(lambda J: J["glance"].__setitem__("nll:C1:seeds", J["glance"]["nll_ts:C1:seeds"]))),
    ("rho of another model", rec_plant(lambda J: J["glance"].__setitem__("rho:R2", J["glance"]["rho:R1"]))),
    ("other X-ray chosen", rec_plant(lambda J: J["xrays"][0].__setitem__("image", 5))),
    ("wrong mark", rec_plant(lambda J: J["xrays"][5].__setitem__("text", "pneumonia ✓"))),
    ("number typed in prose", text_plant("short", "\\pn{sens.min}", "0.9889")),
    ("number typed in the watermark", text_plant("short", "DRAFT}", "DRAFT 95}")),
    ("unknown key", text_plant("short", "\\pn{auc.r2}", "\\pn{auc.r9}")),
    ("claim text changed", text_plant("short", "consistently for only one configuration", "consistently for only two configurations")),
    ("fact: C1 minus R1", lambda f, F: F["K"]["auc"]["C1-R1"].__setitem__("det", False)),
    ("fact: one model right on the third X-ray", lambda f, F: F["K"]["xr"][12].__setitem__("ok", True)),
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
        for n in ("short_xrays.png", "short_glance.pdf", "table.tex", "numbers.tex"):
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
