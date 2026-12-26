"""Check the paper's LaTeX tables (paper/tables/, from scripts/paper_tables.py) independently.

Recomputed here, without src/ or scripts/paper_tables.py:
- test metrics of every run from results/evaluation/logits.npz (scikit-learn for ROC-AUC, AP, Brier,
  balanced accuracy and confusion matrices; NLL and ECE written here), with threshold (b) refitted by
  brute force over A7's candidates and the temperature refitted with scipy.optimize; means and SDs by
  the statistics module; comparison estimates, per-seed differences and the reading rule;
- validation against test at threshold (b) (A11) from the validation and test logits, with scikit-learn;
- the learning-rate table from the nine run logs; split counts from the published data file;
- parameters by formula (custom CNN, protocol A3) and torchvision (ResNet18); the architecture table
  (shapes, parameters, multiply-adds per stage) by formula, ResNet18's multiply-adds by formula and
  against torchvision's published 1.814 G; training seconds from the
  fifteen run logs; inference times from the raw repeat times;
- the visual-check tables from the two forms and the key (scikit-learn), R's measures from per_map.csv.
Compared with the committed result files, as no independent copy exists: bootstrap intervals
(analysis.json, agreement.json) and the Grad-CAM summaries (summary.json, recomputed by
scripts/check_gradcam_summary.py); the Grad-CAM map counts are cross-checked against the logits.
Cells: the stated number of decimals, tolerance half a unit in the last decimal; rows complete, in order;
headers as written here; interval levels; no font-size change (MIDL rule); the two wide tables landscape.

Usage: python scripts/check_paper_tables.py [--tables paper/tables] [--planted] [--allow-dirty]
Exit code 1 on any problem.
"""

import argparse
import csv
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, cohen_kappa_score,
                             accuracy_score, confusion_matrix, f1_score, precision_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
CONFIGS = ["C1", "C2", "R1", "R2", "S1"]
SEEDS = [0, 1, 2]
COMPS = ["C1-R1", "C2-R2", "C1-C2", "R1-R2", "S1-R1", "C1-S1"]
NAMES = ["data", "test", "valtest", "comp_auc", "comp_ba", "temperature", "sens_comp", "sens_temp", "cost", "lr", "per_run", "secondary", "confusion",
         "border", "randomisation",
         "randomisation_displayed", "a9", "a9_full", "a9_cells", "arch"]
SOURCES = {"split_counts": "data_checks/split_counts.json", "lr_choice": "lr_runs/lr_choice.json",
           "analysis": "evaluation/analysis.json", "gradcam_summary": "gradcam/summary.json",
           "agreement": "a9/agreement.json", "sensitivity": "evaluation/sensitivity.json",
           "logits": "evaluation/logits.npz"}
CATS = ["yes", "no", "unclear"]
P95, P99 = "95\\,\\%", "99.17\\,\\%"
HEADERS = {   # written out here, not taken from the generator
    "data": ["Split", "Images", "Normal", "Pneumonia", "Pneumonia share"],
    "test": ["Metric"] + CONFIGS,
    "valtest": ["Config.", "FPR, val.", "FPR, test", "FP, val.", "FP, test", "Sens., val.", "Sens., test", "AUC, val."],
    "comp_auc": ["Comparison", "Estimate", P95, P99, "Detectable"],
    "comp_ba": ["Comparison", "Estimate", P95, P99, "Detectable"],
    "temperature": ["Config.", "Metric", "Estimate", P95, P99, "Detectable"],
    "sens_comp": ["", "Comparison", "621 images, " + P95, "621 images, " + P99, "10,000 res., " + P95,
                  "10,000 res., " + P99],
    "sens_temp": ["Config.", "Metric", "621 images, " + P95, "621 images, 99.5\\,\\%", "10,000 res., " + P95,
                  "10,000 res., 99.5\\,\\%"],
    "cost": ["Config.", "Parameters", "Training s/epoch", "GPU ms/image", "CPU ms/image"],
    "lr": ["Model", "$10^{-4}$", "$3\\times10^{-4}$", "$10^{-3}$", "Chosen"],
    "per_run": ["Run", "ROC-AUC [" + P95 + "]", "AP", "Bal. acc. (b)", "Sens. (b)", "Spec. (b)", "NLL", "$T$", "$t_b$"],
    "secondary": ["Metric"] + CONFIGS,
    "confusion": ["Run", "TP (a)", "FN (a)", "FP (a)", "TN (a)", "TP (b)", "FN (b)", "FP (b)", "TN (b)"],
    "border": ["Model", "Predicted", "Maps", "Mean", "Median", "Min", "Max"],
    "randomisation": ["Model", "Step", "Block added", "Undefined", "Median", "Min", "Max"],
    "randomisation_displayed": ["Model", "Step", "Block added", "Images", "Undefined", "Median", "Min", "Max"],
    "a9": ["Part", "Question", "Items", "$\\kappa$", P95, "Undef.", "$p_o$", P95, "$p_e$"],
    "a9_full": ["Part", "Question", "Rater 1", "Yes", "No", "Unclear", "Total"],
    "a9_cells": ["Model", "Cell", "Maps", "Marker yes", "Device yes", "$R$ area", "$R$ border share", "Touches"],
    "arch": ["Stage", "Layers", "Output", "Parameters", "Multiply-adds"],
}
LR_ROWS = ["Custom CNN", "ResNet18, pretrained", "ResNet18, scratch"]


# ----------------------------------------------------------------------------- independent recomputation
def nll(y, z):
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def ece15(y, p):
    b = np.minimum((p * 15).astype(int), 14)          # [k/15, (k+1)/15), last bin closed at 1
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).sum() for k in range(15) if (b == k).any())
                 / len(y))


def youden(y, z):
    u = np.unique(z)
    cands = np.concatenate([(u[:-1] + u[1:]) / 2, [0.0]])
    best = None
    for t in cands:
        pred = z >= t
        j = pred[y == 1].mean() + (~pred[y == 0]).mean() - 1
        key = (-j, abs(t), t)
        if best is None or key < best[0]:
            best = (key, t)
    return float(best[1])


def temperature(y, z):
    res = minimize_scalar(lambda b: nll(y, b * z), bounds=(1e-6, 50.0), method="bounded",
                          options={"xatol": 1e-12, "maxiter": 2000})
    return 1.0 / res.x


def at_threshold(y, z, t):
    pred = (z >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
            "balanced_accuracy": balanced_accuracy_score(y, pred)}


def facts():
    L = np.load(R / "evaluation/logits.npz")
    yv, yt = L["val_labels"].astype(int), L["test_labels"].astype(int)
    AN = json.loads((R / "evaluation/analysis.json").read_text())
    run, cells0 = {}, {}
    for c in CONFIGS:
        for s in SEEDS:
            n = f"{c}_seed{s}"
            zv, zt = L[f"{n}_val"].astype(np.float64), L[f"{n}_test"].astype(np.float64)
            tb, T = youden(yv, zv), temperature(yv, zv)
            pa, pb = at_threshold(yt, zt, 0.0), at_threshold(yt, zt, tb)
            extra = {}
            for th, t in (("a", 0.0), ("b", tb)):
                pr = (zt >= t).astype(int)
                tn_, fp_, fn_, tp_ = confusion_matrix(yt, pr, labels=[0, 1]).ravel()
                extra.update({f"accuracy_{th}": accuracy_score(yt, pr), f"precision_{th}": precision_score(yt, pr),
                              f"f1_{th}": f1_score(yt, pr), f"sensitivity_{th}": tp_ / (tp_ + fn_),
                              f"specificity_{th}": tn_ / (tn_ + fp_),
                              f"cm_{th}": [int(tp_), int(fn_), int(fp_), int(tn_)]})
            run[n] = {"roc_auc": roc_auc_score(yt, zt), "average_precision": average_precision_score(yt, zt),
                      "balanced_accuracy_a": pa["balanced_accuracy"], "balanced_accuracy_b": pb["balanced_accuracy"],
                      "sensitivity_b": pb["sensitivity"], "specificity_b": pb["specificity"],
                      "nll": nll(yt, zt), "nll_ts": nll(yt, zt / T),
                      "brier": brier_score_loss(yt, expit(zt)), "brier_ts": brier_score_loss(yt, expit(zt / T)),
                      "ece": ece15(yt, expit(zt)), "ece_ts": ece15(yt, expit(zt / T)),
                      "temperature": T, "threshold_b": tb, "n_pos_pred_b": int((zt >= tb).sum()), **extra}
            tn_, fp_, fn_, tp_ = confusion_matrix(yv, (zv >= tb).astype(int), labels=[0, 1]).ravel()
            run[n].update({"fpr_val": fp_ / (fp_ + tn_), "sens_val": tp_ / (tp_ + fn_), "auc_val": roc_auc_score(yv, zv),
                           "fpr_test": 1 - pb["specificity"], "cm_val": [int(tp_), int(fn_), int(fp_), int(tn_)]})
            if s == 0:
                pr = zt >= tb
                cells0[c] = [int((pr & (yt == 1)).sum()), int((~pr & (yt == 0)).sum()),
                             int((pr & (yt == 0)).sum()), int((~pr & (yt == 1)).sum())]   # TP, TN, FP, FN
    summ = {c: {k: (statistics.mean(run[f"{c}_seed{s}"][k] for s in SEEDS),
                    statistics.stdev(run[f"{c}_seed{s}"][k] for s in SEEDS))
                for k in run["C1_seed0"] if not k.startswith("cm_")}
            for c in CONFIGS}

    # learning-rate runs
    lr = {}
    for m in ("custom", "resnet_pretrained", "resnet_scratch"):
        lr[m] = {}
        for v in ("0.0001", "0.0003", "0.001"):
            log = json.loads((R / f"lr_runs/runs/{m}_lr{v}.json").read_text())["log"]
            vl = [e["val_loss"] for e in log]
            k = vl.index(min(vl))
            lr[m][v] = (min(vl), log[k]["epoch"], len(log))
        lr[m]["chosen"] = min(lr[m], key=lambda v: (lr[m][v][0], float(v)))

    # data
    with np.load(ROOT / "data/pneumoniamnist_224.npz") as D:
        data = {s: np.bincount(D[f"{s}_labels"].ravel(), minlength=2) for s in ("train", "val", "test")}

    # cost
    def conv(ci, co):
        return 9 * ci * co + 2 * co                    # 3x3 conv without bias, then BatchNorm (weight, bias)
    widths, ch, p = [16, 32, 64, 128, 256, 256], 1, 0
    for w in widths:
        p += conv(ch, w) + conv(w, w)
        ch = w
    p += 256 + 1                                       # linear 256 -> 1
    m = torchvision.models.resnet18(weights=None)
    m.fc = torch.nn.Linear(512, 1)
    params = {"custom": p, "resnet18": sum(t.numel() for t in m.parameters())}
    train_s, train_gpus = {}, set()
    for c in CONFIGS:
        recs = [json.loads((R / f"confirmatory/runs/{c}_seed{s}.json").read_text()) for s in SEEDS]
        per = [statistics.mean(e["train_seconds"] for e in r["log"]) for r in recs]
        train_s[c] = (statistics.mean(per), statistics.stdev(per))
        train_gpus |= {ses["gpu"] for r in recs for ses in r["sessions"]}
    inf = {}
    for dev, fn in (("gpu", "gpu_timing.json"), ("cpu", "cpu_timing.json")):
        t = json.loads((R / f"evaluation/{fn}").read_text())
        n_img = t["batch_size"] * t["batches_per_repeat"]
        inf[dev] = {k: 1000 * statistics.median(v) / n_img for k, v in t["models"].items()}
        inf[dev + "_env"] = t["environment"]

    # visual check
    key = json.loads((R / "a9/key.json").read_text())
    forms = {}
    for n in ("joseph", "claude"):
        rows = list(csv.reader((R / f"a9/forms/form_{n}.csv").read_text(encoding="utf-8").splitlines()))
        forms[n] = {(int(a), int(b), q): ans for a, b, q, ans in rows[1:]}
    a9 = {}
    for part, n_items in ((1, len(key["part1"])), (2, len(key["part2"]))):
        for q in ("marker", "device"):
            a = [forms["joseph"][(part, k, q)] for k in range(1, n_items + 1)]
            b = [forms["claude"][(part, k, q)] for k in range(1, n_items + 1)]
            N = len(a)
            a9[(part, q)] = {"n": N, "kappa": cohen_kappa_score(a, b, labels=CATS),
                             "T": confusion_matrix(a, b, labels=CATS),
                             "po": sum(x == y for x, y in zip(a, b)) / N,
                             "pe": sum(a.count(k) * b.count(k) for k in CATS) / N ** 2}
    per_map = list(csv.DictReader((R / "a9/per_map.csv").read_text().splitlines()))

    return {"own_boot": own_bootstrap(run), "AN": AN, "run": run, "summ": summ, "lr": lr, "data": data, "params": params, "train_s": train_s,
            "train_gpus": train_gpus, "cells0": cells0, "inf": inf, "key": key, "forms": forms, "a9": a9, "per_map": per_map,
            "AG": json.loads((R / "a9/agreement.json").read_text()),
            "GS": json.loads((R / "gradcam/summary.json").read_text()),
            "SN": json.loads((R / "evaluation/sensitivity.json").read_text()),
            "sha": {k: hashlib.sha256((R / v).read_bytes()).hexdigest() for k, v in SOURCES.items()}}


def own_bootstrap(run, n_boot=4000, seed=11):
    """A10's intervals by separate code: class-stratified resampling as per-image counts (multinomial), and every
    metric as a weighted mean or a weighted pair count; another seed, so equal to Monte Carlo error only."""
    with np.load(R / "evaluation/logits.npz") as D:
        y = D["test_labels"].astype(int).ravel()
        Z = {n: D[f"{n}_test"].astype(float).ravel() for n in run}
    out = {}
    for part, drop in (("distinct_images", [311, 401, 538]), ("more_resamples", [])):
        keep = np.setdiff1d(np.arange(len(y)), drop)
        neg, pos = keep[y[keep] == 0], keep[y[keep] == 1]
        rng = np.random.default_rng(seed)
        W = np.zeros((n_boot, len(y)))
        W[:, neg] = rng.multinomial(len(neg), np.full(len(neg), 1 / len(neg)), n_boot)
        W[:, pos] = rng.multinomial(len(pos), np.full(len(pos), 1 / len(pos)), n_boot)
        B = {}
        for n, z in Z.items():
            tb, T = run[n]["threshold_b"], run[n]["temperature"]
            win = (z[pos][:, None] > z[neg]) + 0.5 * (z[pos][:, None] == z[neg])
            B[n, "roc_auc"] = ((W[:, pos] @ win) * W[:, neg]).sum(1) / (len(pos) * len(neg))
            B[n, "balanced_accuracy_b"] = (W[:, pos] @ (z[pos] >= tb) / len(pos) + W[:, neg] @ (z[neg] < tb) / len(neg)) / 2
            for t, suf in ((1.0, ""), (T, "_ts")):
                s = np.where(y == 1, 1, -1) * z / t
                B[n, "nll" + suf] = W @ np.logaddexp(0, -s) / len(keep)
                B[n, "brier" + suf] = W @ (1 / (1 + np.exp(s))) ** 2 / len(keep)
        mean = lambda c, k: sum(B[f"{c}_seed{s}", k] for s in SEEDS) / 3
        diffs = {(k, c): mean(c[:2], k) - mean(c[3:], k) for k in ("roc_auc", "balanced_accuracy_b") for c in COMPS}
        diffs |= {(c, m): mean(c, m + "_ts") - mean(c, m) for c in CONFIGS for m in ("nll", "brier")}
        diffs |= {(n, "roc_auc"): B[n, "roc_auc"] for n in run}
        for k, x in diffs.items():
            out[(part,) + k] = {str(v): np.percentile(x, [50 * (1 - v), 50 * (1 + v)]).tolist()
                                for v in (0.95, 1 - 0.05 / 6, 0.995)}
    return out


def custom_stages():
    """(layers text, (C, H, W), parameters, multiply-adds) per stage of A3, by formula."""
    out, c_in, h = [], 1, 224
    for i, c in enumerate([16, 32, 64, 128, 256, 256]):
        if i:
            h //= 2
        params = (9 * c_in * c + 2 * c) + (9 * c * c + 2 * c)    # conv (no bias) + BN weight, bias; twice
        macs = 9 * c_in * c * h * h + 9 * c * c * h * h
        out.append((("max-pool, " if i else "") + "2 $\\times$ (conv, BN, ReLU)", (c, h, h), params, macs))
        c_in = c
    return out


def resnet18_macs():
    """Multiply-adds of ResNet18 with one output, by formula (conv and linear only)."""
    m = 7 * 7 * 3 * 64 * 112 * 112                             # conv1, stride 2
    c_in, h = 64, 56                                           # after the stride-2 max-pool
    for c in (64, 128, 256, 512):
        if c != 64:
            h //= 2
            m += 9 * c_in * c * h * h + c_in * c * h * h       # first conv (stride 2) + 1x1 downsample
            m += 3 * 9 * c * c * h * h
        else:
            m += 4 * 9 * c * c * h * h
        c_in = c
    return m + 512


# ----------------------------------------------------------------------------- parsing and checking
def rows_of(text):
    lines = text.splitlines()
    i, j = lines.index("\\midrule"), lines.index("\\bottomrule")
    out = []
    for l in lines[i + 1:j]:
        assert l.endswith(" \\\\"), l
        out.append([c.strip() for c in l[:-3].split(" & ")])
    return out


def header_of(text):
    lines = text.splitlines()
    return [c.strip() for c in lines[lines.index("\\toprule") + 1][:-3].split(" & ")]


def per_seed_of(row, ncols, where, bad):
    """The three per-seed values of a continuation line, or None."""
    m = re.fullmatch(r"\\multicolumn\{" + str(ncols) + r"\}\{l\}\{per seed \(0, 1, 2\): (.*)\}", row[1]) \
        if len(row) == 2 and row[0] == "" else None
    if not m or len(m.group(1).split(", ")) != 3:
        bad(f"{where}: per-seed line {row!r}")
        return None
    return m.group(1).split(", ")


def caption_of(text):
    return re.search(r"\\caption\{(.*)\}\n\\label", text, re.S).group(1)


def check(texts, F, manifest, allow_dirty=False):
    problems = []
    bad = problems.append
    AN, GS, AG = F["AN"], F["GS"], F["AG"]

    def number(tok, truth, d, where, sign=False):
        tok = tok.strip()
        m = re.fullmatch(r"\$?([+-]?)(\d+)\.(\d+)\$?", tok)
        if not m or len(m.group(3)) != d:
            bad(f"{where}: {tok!r} is not a number with {d} decimals")
            return
        if tok.startswith("$") != tok.endswith("$") or (m.group(1) and not tok.startswith("$")):
            bad(f"{where}: {tok!r} sign not in math mode")
        if sign and float(f"{truth:.{d}f}") > 0 and m.group(1) != "+":
            bad(f"{where}: {tok!r} lacks its plus sign")
        val = float(m.group(1) + m.group(2) + "." + m.group(3))
        if val == 0 and m.group(1):
            bad(f"{where}: {tok!r} is a signed zero")
        if abs(val - truth) > 0.5 * 10 ** -d + 1e-12:
            bad(f"{where}: {tok} vs true {truth}")

    def pm(cell, mean_sd, d, where):
        parts = cell.split(" $\\pm$ ")
        if len(parts) != 2:
            bad(f"{where}: {cell!r} not 'mean $\\pm$ sd'")
            return
        number(parts[0], mean_sd[0], d, where + " mean")
        number(parts[1], mean_sd[1], d, where + " sd")

    def interval(cell, v, d, where, sign=False):
        m = re.fullmatch(r"\[(\S+), (\S+)\]", cell.strip())
        if not m:
            bad(f"{where}: {cell!r} not an interval")
            return
        number(m.group(1), v[0], d, where + " low", sign)
        number(m.group(2), v[1], d, where + " high", sign)

    def integer(cell, truth, where):
        if cell.replace("\\,", "") != str(truth):
            bad(f"{where}: {cell!r} vs {truth}")

    def first(rows, want, where):
        if [r[0] if isinstance(want[0], str) else tuple(r[:len(want[0])]) for r in rows] != want:
            bad(f"{where}: rows incomplete or out of order")
            return False
        return True

    # files and manifest
    if sorted(texts) != sorted(NAMES) or manifest["tables"] != NAMES:
        bad(f"table files {sorted(texts)} or manifest list differ from {NAMES}")
        return problems
    for k, v in manifest["sources"].items():
        if v["sha256"] != F["sha"][k]:
            bad(f"manifest: {k} SHA-256 differs from the file")
    if manifest.get("dirty") and not allow_dirty:
        bad("manifest: generated from a dirty tree")
    for n, t in texts.items():
        if header_of(t) != HEADERS[n]:
            bad(f"{n}: header {header_of(t)}")
        if re.search(r"\\(tiny|scriptsize|footnotesize|small|large|Large|resizebox|scalebox)\b", t):
            bad(f"{n}: changes the font size (MIDL: not allowed in tables)")
        env = "sidewaystable" if n in ("per_run", "a9_cells", "sens_comp", "sens_temp") else "table"
        if f"\\begin{{{env}}}[htbp]" not in t or f"\\end{{{env}}}" not in t:
            bad(f"{n}: environment is not {env}")
        if not t.startswith("% generated by scripts/paper_tables.py") or f"\\label{{tab:{n}}}" not in t:
            bad(f"{n}: header or label")

    # data
    rows = rows_of(texts["data"])
    if first(rows, ["Training", "Validation", "Test"], "data"):
        for row, s in zip(rows, ("train", "val", "test")):
            nn, pp = F["data"][s]
            integer(row[1], nn + pp, f"data {s} n")
            integer(row[2], nn, f"data {s} normal")
            integer(row[3], pp, f"data {s} pneumonia")
            number(row[4], pp / (nn + pp), 3, f"data {s} share")

    # test metrics
    spec = [("ROC-AUC", "roc_auc", 4), ("Average precision", "average_precision", 4),
            ("Balanced accuracy (a)", "balanced_accuracy_a", 4), ("Balanced accuracy (b)", "balanced_accuracy_b", 4),
            ("Sensitivity (b)", "sensitivity_b", 4), ("Specificity (b)", "specificity_b", 4), ("NLL", "nll", 4),
            ("NLL after temperature", "nll_ts", 4), ("Brier", "brier", 4), ("Brier after temperature", "brier_ts", 4),
            ("ECE", "ece", 4), ("ECE after temperature", "ece_ts", 4), ("Temperature $T$ (validation)", "temperature", 3),
            ("Threshold (b), logit (validation)", "threshold_b", 3)]
    rows = rows_of(texts["test"])
    means, sds = rows[0::2], rows[1::2]
    if len(rows) % 2 or any(r[0] != "" for r in sds):
        bad("test: each metric needs a mean line and an SD line")
    elif first(means, [s[0] for s in spec], "test"):
        for mrow, srow, (lab, k, d) in zip(means, sds, spec):
            for j, c in enumerate(CONFIGS):
                number(mrow[1 + j], F["summ"][c][k][0], d, f"test {lab} {c} mean")
                m = re.fullmatch(r"\((.*)\)", srow[1 + j])
                if not m:
                    bad(f"test {lab} {c}: SD {srow[1 + j]!r} not in parentheses")
                else:
                    number(m.group(1), F["summ"][c][k][1], d, f"test {lab} {c} sd")
    for n in F["run"]:   # the refitted quantities equal the stored ones
        fo = AN["runs"][n]["fitted_on_validation"]
        if abs(F["run"][n]["threshold_b"] - fo["threshold_b"]) > 1e-12 or \
                abs(F["run"][n]["temperature"] / fo["temperature"] - 1) > 1e-6:
            bad(f"{n}: refitted t_b or T differs from analysis.json")

    # validation against test at threshold (b) (A11)
    rows = rows_of(texts["valtest"])
    if first(rows, CONFIGS, "valtest"):
        for row, c in zip(rows, CONFIGS):
            for col, k, f, d in ((1, "fpr_val", 100, 1), (2, "fpr_test", 100, 1), (5, "sens_val", 100, 1),
                                 (6, "sensitivity_b", 100, 1), (7, "auc_val", 1, 4)):
                number(row[col], f * F["summ"][c][k][0], d, f"valtest {c} {k}")
            for col, k in ((3, "cm_val"), (4, "cm_b")):
                want = ", ".join(str(F["run"][f"{c}_seed{s}"][k][2]) for s in SEEDS)
                if row[col] != want:
                    bad(f"valtest {c}: false positives {row[col]!r} vs {want!r}")
    cap = caption_of(texts["valtest"])
    if f"of {F['data']['val'][0]} on validation and {F['data']['test'][0]} on test" not in cap:
        bad("valtest caption: numbers of normal images")
    if "added after the test results were known (A11)" not in cap or "validation values are optimistic" not in cap:
        bad("valtest caption: status of the comparison not stated")

    # comparisons
    lv = [str(x) for x in AN["settings"]["levels"]]
    if AN["settings"]["levels"] != [0.95, 1 - 0.05 / 6] or AG["settings"]["level"] != 0.95:
        bad("interval levels differ from the headers (95 %, 99.17 % = 1 - 0.05/6)")
    for name, k in (("comp_auc", "roc_auc"), ("comp_ba", "balanced_accuracy_b")):
        rows = rows_of(texts[name])
        main_rows, seed_rows = rows[0::2], rows[1::2]
        if len(rows) % 2:
            bad(f"{name}: each comparison needs a per-seed line")
            continue
        if not first(main_rows, [f"{c.split('-')[0]} $-$ {c.split('-')[1]}" for c in COMPS], name):
            continue
        for row, srow, comp in zip(main_rows, seed_rows, COMPS):
            a, b = comp.split("-")
            per = [F["run"][f"{a}_seed{s}"][k] - F["run"][f"{b}_seed{s}"][k] for s in SEEDS]
            iv = AN["comparisons"][k][comp]["intervals"]
            number(row[1], statistics.mean(per), 4, f"{name} {comp} estimate", sign=True)
            interval(row[2], iv[lv[0]], 4, f"{name} {comp} 95", sign=True)
            interval(row[3], iv[lv[1]], 4, f"{name} {comp} 99", sign=True)
            toks = per_seed_of(srow, 4, f"{name} {comp}", bad)
            for s, tk in zip(SEEDS, toks or []):
                number(tk, per[s], 4, f"{name} {comp} seed {s}", sign=True)
            det = (iv[lv[0]][0] > 0 or iv[lv[0]][1] < 0) and (all(x > 0 for x in per) or all(x < 0 for x in per))
            if row[4] != ("yes" if det else "no"):
                bad(f"{name} {comp}: detectable {row[4]!r}")

    # temperature effect
    rows = rows_of(texts["temperature"])
    want = [(c, lab) for c in CONFIGS for lab in ("NLL", "Brier")]
    main_rows, seed_rows = rows[0::2], rows[1::2]
    if len(rows) % 2:
        bad("temperature: rows")
    elif first(main_rows, want, "temperature"):
        for row, srow, (c, lab) in zip(main_rows, seed_rows, want):
            m = lab.lower()
            per = [F["run"][f"{c}_seed{s}"][m + "_ts"] - F["run"][f"{c}_seed{s}"][m] for s in SEEDS]
            iv = AN["temperature_effect"][c][m]["intervals"]
            number(row[2], statistics.mean(per), 4, f"temperature {c} {lab}", sign=True)
            interval(row[3], iv[lv[0]], 4, f"temperature {c} {lab} 95", sign=True)
            interval(row[4], iv[lv[1]], 4, f"temperature {c} {lab} 99", sign=True)
            for s, tk in zip(SEEDS, per_seed_of(srow, 5, f"temperature {c} {lab}", bad) or []):
                number(tk, per[s], 4, f"temperature {c} {lab} seed {s}", sign=True)
            det = (iv[lv[0]][0] > 0 or iv[lv[0]][1] < 0) and (all(x > 0 for x in per) or all(x < 0 for x in per))
            if row[5] != ("yes" if det else "no"):
                bad(f"temperature {c} {lab}: detectable {row[5]!r}")

    # exploratory checks (A10): the intervals are bootstrapped here again with another seed and other code
    # (own_bootstrap), so each printed bound must be both the stored value and close to an independent one
    SN = F["SN"]
    if [SN[p]["n_test"] for p in ("distinct_images", "more_resamples")] != [621, 624] or \
            [SN[p]["n_boot"] for p in ("distinct_images", "more_resamples")] != [2000, 10000]:
        bad("sensitivity.json: sizes differ from the headers")
    for name, want, group, levels in (
            ("sens_comp", [(lab, c.replace("-", " $-$ ")) for lab in ("AUC", "BA") for c in COMPS], "comparisons",
             ("0.95", str(1 - 0.05 / 6))),
            ("sens_temp", [(c, lab) for c in CONFIGS for lab in ("NLL", "Brier")], "temperature_effect",
             ("0.95", "0.995"))):
        rows = rows_of(texts[name])
        if not first(rows, want, name):
            continue
        for row, (a, b) in zip(rows, want):
            k = (({"AUC": "roc_auc", "BA": "balanced_accuracy_b"}[a], b.replace(" $-$ ", "-"))
                 if group == "comparisons" else (a, b.lower()))
            for cell, (part, lv_) in zip(row[2:], [(p, v) for p in ("distinct_images", "more_resamples")
                                                   for v in levels]):
                iv_ = SN[part][group][k[0]][k[1]]["intervals"][lv_]
                interval(cell, iv_, 4, f"{name} {a} {b} {part} {lv_}", sign=True)
                own, width = F["own_boot"][(part,) + k][lv_], iv_[1] - iv_[0]
                if max(abs(x - y) for x, y in zip(own, iv_)) > 0.15 * width:
                    bad(f"{name} {a} {b} {part} {lv_}: own bootstrap {own} vs {iv_}")
        cap = caption_of(texts[name])
        if "621 distinct test images (2,000 resamples) and on all 624 images with 10,000 resamples" not in cap:
            bad(f"{name} caption: sizes")

    # the main intervals (A7: 2,000 resamples) against the same separate bootstrap
    stored = [((k, c), AN["comparisons"][k][c]["intervals"]) for k in ("roc_auc", "balanced_accuracy_b") for c in COMPS]
    stored += [((c, m), AN["temperature_effect"][c][m]["intervals"]) for c in CONFIGS for m in ("nll", "brier")]
    stored += [((n, "roc_auc"), {"0.95": AN["runs"][n]["interval95"]["roc_auc"]}) for n in F["run"]]
    for k, ivs in stored:
        for lv_, iv_ in ivs.items():
            own = F["own_boot"][("more_resamples",) + k][lv_]
            if max(abs(x - y) for x, y in zip(own, iv_)) > 0.15 * (iv_[1] - iv_[0]):
                bad(f"{k} {lv_}: own bootstrap {own} vs analysis.json {iv_}")

    if "does not adjust for these ten effects" not in caption_of(texts["temperature"]):
        bad("temperature caption: level not explained")

    # cost
    arch = {"C1": "custom", "C2": "custom", "R1": "resnet18", "R2": "resnet18", "S1": "resnet18"}
    rows = rows_of(texts["cost"])
    if first(rows, CONFIGS, "cost"):
        for row, c in zip(rows, CONFIGS):
            integer(row[1], F["params"][arch[c]], f"cost {c} parameters")
            pm(row[2], F["train_s"][c], 2, f"cost {c} training")
            number(row[3], F["inf"]["gpu"][arch[c]], 3, f"cost {c} gpu")
            number(row[4], F["inf"]["cpu"][arch[c]], 1, f"cost {c} cpu")
    cap = caption_of(texts["cost"])
    if F["train_gpus"] != {F["inf"]["gpu_env"]["gpu"]}:
        bad(f"cost caption: training ran on {sorted(F['train_gpus'])}, timing on {F['inf']['gpu_env']['gpu']!r}")
    if F["inf"]["gpu_env"]["gpu"] not in cap or F["inf"]["cpu_env"]["cpu_model"] not in cap or \
            f"with {F['inf']['cpu_env']['threads']} threads" not in cap:
        bad("cost caption: GPU, CPU model or threads")

    # learning-rate runs
    rows = rows_of(texts["lr"])
    lab = {"0.0001": "$10^{-4}$", "0.0003": "$3\\times10^{-4}$", "0.001": "$10^{-3}$"}
    models = ["custom", "resnet_pretrained", "resnet_scratch"]
    if [r[0] for r in rows] != LR_ROWS:
        bad("lr: rows incomplete or out of order")
    for row, m in zip(rows, models):
        for j, v in enumerate(("0.0001", "0.0003", "0.001")):
            mm = re.fullmatch(r"(\S+) \((\d+), (\d+)\)", row[1 + j])
            if not mm:
                bad(f"lr {m} {v}: {row[1 + j]!r}")
                continue
            number(mm.group(1), F["lr"][m][v][0], 6, f"lr {m} {v} loss")
            integer(mm.group(2), F["lr"][m][v][1], f"lr {m} {v} best epoch")
            integer(mm.group(3), F["lr"][m][v][2], f"lr {m} {v} epochs")
        if row[4] != lab[F["lr"][m]["chosen"]]:
            bad(f"lr {m}: chosen {row[4]!r}")

    # per run
    rows = rows_of(texts["per_run"])
    order = [f"{c} seed {s}" for c in CONFIGS for s in SEEDS]
    if first(rows, order, "per_run"):
        for row, n in zip(rows, [f"{c}_seed{s}" for c in CONFIGS for s in SEEDS]):
            r = F["run"][n]
            mm = re.fullmatch(r"(\S+) (\[.*\])", row[1])
            if not mm:
                bad(f"per_run {n}: {row[1]!r}")
                continue
            number(mm.group(1), r["roc_auc"], 4, f"per_run {n} auc")
            interval(mm.group(2), AN["runs"][n]["interval95"]["roc_auc"], 4, f"per_run {n} auc interval")
            for col, k, d in ((2, "average_precision", 4), (3, "balanced_accuracy_b", 4), (4, "sensitivity_b", 4),
                              (5, "specificity_b", 4), (6, "nll", 4), (7, "temperature", 3), (8, "threshold_b", 3)):
                number(row[col], r[k], d, f"per_run {n} {k}")

    # other threshold metrics and confusion matrices (recomputed from the logits with scikit-learn)
    spec2 = [(f"{lab} ({t})", f"{k}_{t}") for lab, k in (("Accuracy", "accuracy"), ("Sensitivity", "sensitivity"),
                                                        ("Specificity", "specificity"), ("Precision", "precision"),
                                                        ("F1", "f1")) for t in ("a", "b")]
    rows = rows_of(texts["secondary"])
    means, sds = rows[0::2], rows[1::2]
    if len(rows) % 2 or any(r[0] != "" for r in sds):
        bad("secondary: each metric needs a mean line and an SD line")
    elif first(means, [s_[0] for s_ in spec2], "secondary"):
        for mrow, srow, (lab, k) in zip(means, sds, spec2):
            for j, c in enumerate(CONFIGS):
                vals = [F["run"][f"{c}_seed{s_}"][k] for s_ in SEEDS]
                number(mrow[1 + j], statistics.mean(vals), 4, f"secondary {lab} {c} mean")
                m = re.fullmatch(r"\((.*)\)", srow[1 + j])
                if not m:
                    bad(f"secondary {lab} {c}: SD {srow[1 + j]!r} not in parentheses")
                else:
                    number(m.group(1), statistics.stdev(vals), 4, f"secondary {lab} {c} sd")
    rows = rows_of(texts["confusion"])
    if first(rows, [f"{c} seed {s_}" for c in CONFIGS for s_ in SEEDS], "confusion"):
        for row in rows:
            r = F["run"][row[0].replace(" seed ", "_seed")]
            want = r["cm_a"] + r["cm_b"]
            for col, w in enumerate(want, start=1):
                integer(row[col], w, f"confusion {row[0]} col {col}")
            if sum(want[:4]) != 624 or want[0] + want[1] != 390:
                bad(f"confusion {row[0]}: totals")
    if "390 pneumonia, 234 normal" not in caption_of(texts["confusion"]) or \
            [int(x) for x in F["data"]["test"]] != [234, 390]:
        bad("confusion caption: test counts")

    # Grad-CAM border share and randomisation (summary.json; map counts cross-checked against the logits)
    runs0 = [f"{c}_seed0" for c in CONFIGS]
    if GS["settings"]["runs"] != runs0:
        bad("summary.json run order")
    rows = rows_of(texts["border"])
    want = [(r[:2], cls) for r in runs0 for cls in ("pneumonia", "normal")]
    if first(rows, want, "border"):
        for row, (m, cls) in zip(rows, want):
            b = GS["runs"][f"{m}_seed0"]["border_share"][cls]
            npos = F["run"][f"{m}_seed0"]["n_pos_pred_b"]
            integer(row[2], npos if cls == "pneumonia" else 624 - npos, f"border {m} {cls} maps")
            for col, k in ((3, "mean"), (4, "median"), (5, "min"), (6, "max")):
                number(row[col], b[k], 4, f"border {m} {cls} {k}")
    u = 1 - (180 / 224) ** 2
    if f"gives {u:.4f}." not in caption_of(texts["border"]):
        bad("border caption: uniform reference")
    rows = rows_of(texts["randomisation"])
    want = [(r[:2], str(st["step"])) for r in runs0 for st in GS["runs"][r]["similarity"]]
    if first(rows, want, "randomisation"):
        for row, (m, step) in zip(rows, want):
            st = GS["runs"][f"{m}_seed0"]["similarity"][int(step) - 1]
            if row[2] != f"\\texttt{{{st['block']}}}".replace("_", "\\_"):
                bad(f"randomisation {m} {step}: block {row[2]!r}")
            integer(row[3], st["all"]["n_undefined"], f"randomisation {m} {step} undefined")
            for col, k in ((4, "median"), (5, "min"), (6, "max")):
                number(row[col], st["all"][k], 3, f"randomisation {m} {step} {k}")

    rows = rows_of(texts["randomisation_displayed"])
    if first(rows, want, "randomisation_displayed"):
        for row, (m, step) in zip(rows, want):
            st = GS["runs"][f"{m}_seed0"]["similarity"][int(step) - 1]
            if row[2] != f"\\texttt{{{st['block']}}}".replace("_", "\\_"):
                bad(f"randomisation_displayed {m} {step}: block {row[2]!r}")
            n_shown = sum(min(8, c) for c in F["cells0"][m])      # A8: min(8, n) per cell, cells from the logits
            integer(row[3], n_shown, f"randomisation_displayed {m} {step} images")
            d = st["displayed"]
            if d["n_defined"] + d["n_undefined"] != n_shown:
                bad(f"randomisation_displayed {m} {step}: summary counts differ from the cells")
            integer(row[4], d["n_undefined"], f"randomisation_displayed {m} {step} undefined")
            for col, k in ((5, "median"), (6, "min"), (7, "max")):
                number(row[col], d[k], 3, f"randomisation_displayed {m} {step} {k}")

    # visual check
    P = AG["pairs"]["joseph|claude"]
    rows = rows_of(texts["a9"])
    want = [(str(p), q) for p in (1, 2) for q in ("marker", "device")]
    if first(rows, want, "a9"):
        for row, (p, q) in zip(rows, want):
            s, d = F["a9"][(int(p), q)], P[f"part{p}"][q]
            integer(row[2], s["n"], f"a9 {p} {q} n")
            number(row[3], s["kappa"], 3, f"a9 {p} {q} kappa")
            interval(row[4], d["kappa_interval"], 3, f"a9 {p} {q} kappa interval")
            integer(row[5], d["boot_kappa_undefined"], f"a9 {p} {q} undefined")
            number(row[6], s["po"], 3, f"a9 {p} {q} p_o")
            interval(row[7], d["p_o_interval"], 3, f"a9 {p} {q} p_o interval")
            number(row[8], s["pe"], 3, f"a9 {p} {q} p_e")
    if f"of the {len(F['key']['part1'])} X-rays" not in caption_of(texts["a9"]) or \
            f"({AG['settings']['n_boot']:,} resamples" not in caption_of(texts["a9"]):
        bad("a9 caption: X-rays or resamples")
    rows = rows_of(texts["a9_full"])
    want = [(str(p), q, c) for p in (1, 2) for q in ("marker", "device") for c in CATS]
    if first(rows, want, "a9_full"):
        for row, (p, q, c) in zip(rows, want):
            T = F["a9"][(int(p), q)]["T"]
            i = CATS.index(c)
            for j in range(3):
                integer(row[3 + j], int(T[i][j]), f"a9_full {p} {q} {c} col {j}")
            integer(row[6], int(T[i].sum()), f"a9_full {p} {q} {c} total")
    rows = rows_of(texts["a9_cells"])
    want = [(r[:2], cell) for r in runs0 for cell in ("TP", "TN", "FP", "FN")]
    if first(rows, want, "a9_cells"):
        fj, fc = F["forms"]["joseph"], F["forms"]["claude"]
        for row, (m, cell) in zip(rows, want):
            items = [e["item"] for e in F["key"]["part2"] if e["run"] == f"{m}_seed0" and e["cell"] == cell]
            integer(row[2], len(items), f"a9_cells {m} {cell} maps")
            for col, q in ((3, "marker"), (4, "device")):
                y = (sum(fj[(2, k, q)] == "yes" for k in items), sum(fc[(2, k, q)] == "yes" for k in items),
                     sum(fj[(2, k, q)] == fc[(2, k, q)] == "yes" for k in items))
                if row[col] != f"{y[0]} / {y[1]} / {y[2]}":
                    bad(f"a9_cells {m} {cell} {q}: {row[col]!r} vs {y}")
            maps = [r for r in F["per_map"] if r["run"] == f"{m}_seed0" and r["cell"] == cell]
            if sorted(int(r["item"]) for r in maps) != sorted(items):
                bad(f"a9_cells {m} {cell}: per_map items differ from the key")
            for col, fld in ((5, "r_area"), (6, "r_border_share")):
                v = [float(r[fld]) for r in maps]
                mm = re.fullmatch(r"(\S+) \[(\S+), (\S+)\]", row[col])
                if not mm:
                    bad(f"a9_cells {m} {cell} {fld}: {row[col]!r}")
                    continue
                for g, t, k in zip(mm.groups(), (statistics.median(v), min(v), max(v)), ("median", "min", "max")):
                    number(g, t, 3, f"a9_cells {m} {cell} {fld} {k}")
            integer(row[7], sum(int(r["r_touches_border"]) for r in maps), f"a9_cells {m} {cell} touches")

    # custom CNN architecture
    rows = rows_of(texts["arch"])
    st = custom_stages()
    if [r[0] for r in rows] != [str(i) for i in range(1, 7)] + ["Head", "Total"]:
        bad("arch: rows incomplete or out of order")
    else:
        for row, (lay, (c, h, w), pa, ma) in zip(rows, st):
            if row[1] != lay or row[2] != f"{c} $\\times$ {h} $\\times$ {w}":
                bad(f"arch stage {row[0]}: {row[1]!r}, {row[2]!r}")
            integer(row[3], pa, f"arch stage {row[0]} parameters")
            integer(row[4], ma, f"arch stage {row[0]} multiply-adds")
        head = rows[6]
        if head[1:3] != ["GAP, linear 256 $\\to$ 1", "1"]:
            bad(f"arch head: {head[1:3]}")
        integer(head[3], 257, "arch head parameters")
        integer(head[4], 256, "arch head multiply-adds")
        tot_p = sum(x[2] for x in st) + 257
        if tot_p != F["params"]["custom"]:
            bad("arch: the two parameter formulas disagree")
        integer(rows[7][3], tot_p, "arch total parameters")
        integer(rows[7][4], sum(x[3] for x in st) + 256, "arch total multiply-adds")
    rm = resnet18_macs()
    if round((rm + 512 * 999) / 1e9, 3) != torchvision.models.ResNet18_Weights.IMAGENET1K_V1.meta["_ops"]:
        bad("arch: ResNet18 multiply-adds formula does not give torchvision's published figure")
    rp = f"{F['params']['resnet18']:,}".replace(",", "\\,")
    rmt = f"{rm:,}".replace(",", "\\,")
    if f"(R1, R2, S1): {rp} parameters, {rmt} multiply-adds." not in caption_of(texts["arch"]):
        bad("arch caption: ResNet18 size")

    # captions with counts
    nb = f"{AN['settings']['n_boot']:,} resamples"
    for n in ("comp_auc", "comp_ba"):
        if nb not in caption_of(texts[n]):
            bad(f"{n} caption: resamples")
    return problems


PLANTS = [
    ("data count", "data", "Test & 624 & 234 & 390", "Test & 624 & 243 & 390"),
    ("test rounding", "test", "ROC-AUC & 0.9567 &", "ROC-AUC & 0.9568 &"),
    ("test sd", "test", "(2.236)", "(2.263)"),
    ("test configs swapped", "test", "ROC-AUC & 0.9567 & 0.9806 & 0.9824 & 0.9898 &",
     "ROC-AUC & 0.9567 & 0.9806 & 0.9898 & 0.9824 &"),
    ("test sd without parentheses", "test", "(0.0048)", "0.0048"),
    ("font size added", "test", "\\centering\n", "\\centering\n\\small\n"),
    ("test row dropped", "test", "ECE after temperature & 0.1263", None),
    ("validation rate", "valtest", "C1 & 0.5 & 25.5", "C1 & 0.4 & 25.5"),
    ("validation and test swapped", "valtest", "C1 & 0.5 & 25.5", "C1 & 25.5 & 0.5"),
    ("validation false positives of another seed", "valtest", "4, 3, 0", "4, 0, 3"),
    ("test false positives", "valtest", "74, 76, 56", "74, 67, 56"),
    ("validation sensitivity", "valtest", "& 97.7 & 98.9", "& 98.9 & 97.7"),
    ("validation AUC", "valtest", "0.9964", "0.9946"),
    ("validation caption count", "valtest", "of 135 on", "of 389 on"),
    ("validation caption without its status", "valtest", " added after the test results were known (A11)", ""),
    ("comparison sign", "comp_auc", "C1 $-$ S1 & $-0.0053$", "C1 $-$ S1 & 0.0053"),
    ("comparison detectable", "comp_ba", "[$-0.0500$, $-0.0052$] & no", "[$-0.0500$, $-0.0052$] & yes"),
    ("comparison per seed", "comp_auc", "$-0.0203$, $-0.0335$, $-0.0232$", "$-0.0203$, $-0.0353$, $-0.0232$"),
    ("interval bound sign", "comp_auc", "[$-0.0172$, $+0.0002$]", "[$-0.0172$, $-0.0002$]"),
    ("interval bound value", "comp_auc", "[$-0.0172$, $+0.0002$]", "[$-0.0172$, $+0.0020$]"),
    ("temperature per seed sign", "temperature", "$+0.1129$, $+0.0037$, $-0.0158$", "$+0.1129$, $-0.0037$, $-0.0158$"),
    ("temperature per seed value", "temperature", "$+0.1129$, $+0.0037$, $-0.0158$", "$+0.1129$, $+0.0073$, $-0.0158$"),
    ("signed zero", "temperature", "R2 & Brier & 0.0000 &", "R2 & Brier & $-0.0000$ &"),
    ("A10 bound", "sens_comp", "$+0.0001$]", "$+0.0010$]"),
    ("A10 bound sign", "sens_comp", "$+0.0001$]", "$-0.0001$]"),
    ("A10 level", "sens_temp", "10,000 res., 99.5", "10,000 res., 99.17"),
    ("A10 caption size", "sens_temp", "621 distinct", "624 distinct"),
    ("cost parameters", "cost", "C1 & 2\\,360\\,401", "C1 & 2\\,360\\,410"),
    ("cost gpu", "cost", "C2 & 2\\,360\\,401 & 15.42 $\\pm$ 0.02 & 0.876", "C2 & 2\\,360\\,401 & 15.42 $\\pm$ 0.02 & 0.867"),
    ("header columns swapped", "per_run", "Sens. (b) & Spec. (b)", "Spec. (b) & Sens. (b)"),
    ("header level", "comp_ba", "Estimate & 95\\,\\% & 99.17\\,\\%", "Estimate & 95\\,\\% & 99\\,\\%"),
    ("lr row labels swapped", "lr", "ResNet18, scratch & 0.072497", "ResNet18, pretrained & 0.072497"),
    ("arch shape", "arch", "64 $\\times$ 56 $\\times$ 56", "64 $\\times$ 28 $\\times$ 28"),
    ("arch stage multiply-adds", "arch", "& 57\\,802\\,752 \\\\", "& 57\\,802\\,753 \\\\"),
    ("arch total parameters", "arch", "& 2\\,360\\,401 &", "& 2\\,360\\,410 &"),
    ("arch pool missing", "arch", "4 & max-pool, 2", "4 & 2"),
    ("arch resnet macs", "arch", "1\\,813\\,561\\,856", "1\\,814\\,073\\,344"),
    ("landscape dropped", "per_run", "\\begin{sidewaystable}", "\\begin{table}"),
    ("cost training sd", "cost", "15.42 $\\pm$ 0.02", "15.42 $\\pm$ 0.03"),
    ("lr epoch", "lr", "0.035482 (27, 38)", "0.035482 (28, 38)"),
    ("lr chosen", "lr", "(19, 30) & $10^{-3}$", "(19, 30) & $3\\times10^{-4}$"),
    ("per-run threshold", "per_run", "& 0.524 \\\\", "& 0.542 \\\\"),
    ("border maps", "border", "R2 & pneumonia & 427", "R2 & pneumonia & 428"),
    ("border uniform", "border", "gives 0.3543.", "gives 0.3600."),
    ("randomisation median", "randomisation", "& 0.531 &", "& 0.513 &"),
    ("displayed median", "randomisation_displayed", "& 0.619 &", "& 0.531 &"),
    ("secondary F1", "secondary", "F1 (a) & 0.9057", "F1 (a) & 0.9075"),
    ("secondary sd", "secondary", "(0.0042)", "(0.0024)"),
    ("confusion TP/FN swap", "confusion", "C1 seed 0 & 389 & 1", "C1 seed 0 & 1 & 389"),
    ("displayed images", "randomisation_displayed", "C1 & 1 & \\texttt{fc} & 25 & 8", "C1 & 1 & \\texttt{fc} & 32 & 8"),
    ("a9 kappa", "a9", "& 0.554 &", "& 0.545 &"),
    ("a9 full table", "a9_full", "1 & marker & no & 1 & 57 & 7 & 65", "1 & marker & no & 1 & 58 & 6 & 65"),
    ("a9 cell both-yes", "a9_cells", "C2 & TP & 8 & 1 / 0 / 0 & 2 / 3 / 2", "C2 & TP & 8 & 1 / 0 / 0 & 2 / 3 / 3"),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=str(ROOT / "paper/tables"))
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true", help="drafts only: tables made from an uncommitted script")
    args = ap.parse_args(argv)
    d = Path(args.tables)
    texts = {p.stem: p.read_text() for p in d.glob("*.tex")}
    manifest = json.loads((d / "manifest.json").read_text())
    F = facts()
    problems = check(texts, F, manifest, args.allow_dirty)
    print("\n".join(problems) if problems else "tables OK: every value agrees with the independent recomputation")
    if problems:
        sys.exit(1)
    if args.planted:
        missed = []
        for name, table_name, old, new in PLANTS:
            t = dict(texts)
            if new is None:                             # drop the whole row starting with old
                lines = t[table_name].splitlines()
                hit = [l for l in lines if l.startswith(old)]
                if len(hit) != 1:
                    sys.exit(f"plant {name!r}: row found {len(hit)} times")
                t[table_name] = "\n".join(l for l in lines if l != hit[0]) + "\n"
            else:
                if t[table_name].count(old) != 1:
                    sys.exit(f"plant {name!r}: text found {t[table_name].count(old)} times")
                t[table_name] = t[table_name].replace(old, new)
            found = check(t, F, manifest, args.allow_dirty)
            print(f"planted: {name}: {'detected: ' + found[0][:80] if found else 'MISSED'}")
            if not found:
                missed.append(name)
        if missed:
            sys.exit(f"{len(missed)} planted mistakes missed")
        print(f"all {len(PLANTS)} planted mistakes detected")


if __name__ == "__main__":
    main()
