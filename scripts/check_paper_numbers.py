"""Check paper/numbers.tex and the numbers typed in paper/main.tex, independently of scripts/paper_numbers.py.

Every value is recomputed from primary inputs where one exists, with code that shares nothing with the
generator or with the scripts that wrote the result files:
- class shares and test size: label counts in data/pneumoniamnist_224.npz;
- duplicates: exact copies by np.unique over the raw pixel rows (not SHA-256); near-duplicate maxima by
  a hand implementation of Pillow's BOX resize (rule read in Pillow's Resample.c: equal weights for the
  pixels whose centres fall in the window, 22-bit fixed point, horizontal pass then vertical, 8-bit
  between passes; checked here against Pillow on the first images) and Pearson correlation of z-scores;
- learning rates: lowest validation loss in the nine run logs, ties to the smaller rate; TeX by formula;
- parameters and multiply-adds: by formula (check_paper_tables.py) and from torchvision's ResNet18;
- uniform border share: 1 - (180/224)^2 (22-pixel border on each side);
- visual-check counts: the committed A9 key (distinct X-rays of part 1; maps of part 2);
- validation against test (A11): from both sets of logits by check_paper_tables.facts();
- Results: metrics, temperatures, thresholds and timing recomputed by check_paper_tables.facts() (scikit-learn,
  SciPy, the logits and timing files); bootstrap intervals compared with analysis.json (no independent copy
  exists), with "detectable" re-derived from the interval and the per-seed signs; Grad-CAM values from
  summary.json (recomputed independently by check_gradcam_summary.py); kappa, p_o, p_e and answer counts from
  the two forms and the key (scikit-learn); R's measures from per_map.csv (checked by check_a9_analysis.py).
Every verbal claim of the Results next to these numbers (lowest, detectable, sign, ...) is listed in CLAIMS
with the exact text it must match in main.tex and a test on the recomputed values.
The text of main.tex is checked too: the keys it uses equal the keys defined, and every number typed by
hand outside a \\pn macro must match an allowed context below (design settings, names), each the stated
number of times.

Usage: python scripts/check_paper_numbers.py [--paper paper] [--planted] [--allow-dirty] [--final]
--final also refuses remaining \\TODO markers.
"""

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SOURCES = {"split_counts": "data_checks/split_counts.json", "duplicates": "data_checks/duplicates.json",
           "lr_choice": "lr_runs/lr_choice.json", "analysis": "evaluation/analysis.json",
           "gradcam_summary": "gradcam/summary.json", "agreement": "a9/agreement.json", "a9_key": "a9/key.json",
           "a9_per_map": "a9/per_map.csv", "lr_job": "lr_runs/lr_runs.json",
           "confirmatory_job": "confirmatory/confirmatory.json", "evaluation_job": "evaluation/evaluation.json",
           "gradcam_job": "gradcam/gradcam.json",
           "logits": "evaluation/logits.npz"}
PN_DEF = ("\\newcommand{\\pn}[1]{\\@ifundefined{pn@#1}{\\PackageError{numbers}{undefined number key #1}{}"
          "\\textbf{??}}{\\@nameuse{pn@#1}}}")

# Numbers typed by hand in main.tex: (pattern, times or None for any, reason). Patterns are regexes.
ALLOWED = [
    (r"\\jmlryear\{2026\}", 1, "template field: year"),
    (r"\\renewcommand\{\\topfraction\}\{0\.9\}\s*\\renewcommand\{\\bottomfraction\}\{0\.8\}\s*"
     r"\\renewcommand\{\\textfraction\}\{0\.08\}\s*\\renewcommand\{\\floatpagefraction\}\{0\.8\}\s*"
     r"\\setcounter\{topnumber\}\{3\}\s*\\setcounter\{totalnumber\}\{5\}", 1, "float placement settings"),
    (r"224\\times224", 3, "image size of the data set"),
    (r"CC BY 4\.0", None, "licence name"),
    (r"9:1", 1, "MedMNIST's split ratio, cited"),
    (r"64\\times64", 1, "duplicate-check resolution (A1)"),
    (r"\\rho\\ge 0\.98", 1, "duplicate threshold (A1); also asserted against duplicates.json"),
    (r"seeds 0, 1 and 2 \(15 runs\)", 1, "design: seeds and run count"),
    (r"IMAGENET1K\\_V1", None, "weights name"),
    (r"ResNet18", None, "model name"),
    (r"\b[CRS][12]\b", None, "configuration names"),
    (r"A1--A11", 1, "amendment range"),
    (r"3\\times3", 1, "kernel size (A3)"),
    (r"2\\times2", 1, "pool size (A3)"),
    (r"stages 2--6", 1, "architecture (A3)"),
    (r"widths 16 to 256", 1, "architecture (A3)"),
    (r"7\\times7", 3, "feature-map size (A3; torchvision)"),
    (r"MedMNIST v2", None, "name of the benchmark"),
    (r"\[0,1\]", 1, "pixel scaling"),
    (r"batch size 64, a\s+limit of 100 epochs", 1, "training settings (Doerrich et al.)"),
    (r"batch size of 64, inference", 1, "timing batch size (A7)"),
    (r"weight decay 0\.01", 1, "training setting (A6)"),
    (r"over 100\s+epochs", 1, "cosine T_max (A6)"),
    (r"for 10 epochs", 1, "patience (A6)"),
    (r"\\\{10\^\{-4\}, 3\\times10\^\{-4\},\s*10\^\{-3\}\\\}", 1, "learning-rate grid"),
    (r"seed 100", 1, "learning-rate run seed"),
    (r"\\pm10\^\\circ", 1, "augmentation (A2)"),
    (r"5\\,\\%", 1, "augmentation (A2)"),
    (r"0\.95--1\.05", 1, "augmentation (A2)"),
    (r"\\pm10\$\\,\\%", 1, "augmentation (A2)"),
    (r"\bT4\b", None, "GPU name"),
    (r"\$t=0\$", 1, "threshold (a)"),
    (r"probability 0\.5", 1, "sigmoid(0)"),
    (r"\$-1\$", 1, "Youden's J"),
    (r"closest to 0\.", 1, "tie rule (A7)"),
    (r"2,000 resamples", 1, "bootstrap size (A7)"),
    (r"2,000 bootstrap", 1, "bootstrap size (A9)"),
    (r"95\\,\\%", None, "interval level"),
    (r"99\.17\\,\\%", 2, "100(1 - 0.05/6), checked below"),
    (r"99\.5\\,\\%", 2, "100(1 - 0.05/10), A10"),
    (r"621\s+distinct", 1, "A10; checked against sensitivity.json"),
    (r"10,000 resamples", 1, "A10; checked against sensitivity.json"),
    (r"ResNet-50", 1, "model of Ridwan 2025"),
    (r"15 equal-width", 2, "ECE bins (A7)"),
    (r"for seed 1, against", 1, "seed label"),
    (r"for seeds 0 and 2", 1, "seed labels"),
    (r"all 15 runs", 1, "design: 5 configurations x 3 seeds"),
    (r"\$T>1\$ moves probabilities towards 0\.5", 1, "sigmoid(z/T) is closer to 0.5 than sigmoid(z) when T > 1"),
    (r"normalised to sum 1", 1, "A8 normalisation"),
    (r"\$224\^2\$, so 1 is uniform", 1, "mean x 224^2 = 1 for a uniform map"),
    (r"50\\,\\% opacity", 1, "figure presentation (record: Grad-CAM, Figures)"),
    (r"\(seed 0\)", 5, "A8 model choice, figure captions"),
    (r"[Rr]ater~[12]", None, "rater names"),
    (r"\bA(?:1[01]|[1-9])\b", None, "amendment names"),
    (r"Part~2, item 89", 1, "A9 record, disclosure 4"),
    (r"36\\,\\%\s+\(\$1-0\.8\^2\$\)", 1, "the protocol's original value, Section 8"),
    (r"a 22-pixel border", 1, "border width (A8)"),
    (r"\$1\\times1\$", 2, "global pooling output size; 1x1 shortcut convolutions"),
    (r"seed-0", None, "A8 model choice"),
    (r"stage 6", 1, "architecture (A3)"),
    (r"layer4", None, "torchvision module name"),
    (r"outer 22 pixels", 1, "border width (A8)"),
    (r"about 10\\,\\%", 1, "22/224, checked below"),
    (r"up to 8 images", 1, "display count (A8)"),
    (r"49 map cells", 1, "7 x 7"),
    (r"Part~[12]", None, "sheet part names"),
    (r"claude-opus-5-5", 1, "model ID"),
]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CPT = load("_cpt", ROOT / "scripts/check_paper_tables.py")


def fmt(x, d, plus=False):
    """Rounded to d decimals; negative in math mode; plus=True writes + for positive values (differences)."""
    t = f"{abs(x):.{d}f}"
    if float(t) == 0:
        return t
    if x < 0:
        return f"$-{t}$"
    return f"$+{t}$" if plus else t


# ---------- Pillow BOX resize, by hand ----------
def box_coeffs(n_in=224, n_out=64, bits=22):
    scale, out = n_in / n_out, []
    for xx in range(n_out):
        c = (xx + 0.5) * scale
        lo, hi = max(int(c - scale / 2 + 0.5), 0), min(int(c + scale / 2 + 0.5), n_in)
        w = [1.0 if -0.5 < (x + 0.5 - c) / scale <= 0.5 else 0.0 for x in range(lo, hi)]
        out.append((lo, np.array([int(0.5 + v / sum(w) * (1 << bits)) for v in w], dtype=np.int64)))
    return out


BOX = box_coeffs()


def box_pass(a):
    """Resample the last axis 224 -> 64 as Pillow's 8-bit horizontal pass."""
    out = np.empty(a.shape[:-1] + (64,), dtype=np.int64)
    for i, (lo, k) in enumerate(BOX):
        out[..., i] = np.clip(((1 << 21) + (a[..., lo:lo + len(k)].astype(np.int64) * k).sum(-1)) >> 22, 0, 255)
    return out


def box64(images):
    """(N, 224, 224) uint8 -> (N, 64, 64): columns first, then rows (Pillow's order for a square image)."""
    return np.swapaxes(box_pass(np.swapaxes(box_pass(images), 1, 2)), 1, 2)


def zscores(images, chunk=500):
    rows = []
    for i in range(0, len(images), chunk):
        x = box64(images[i:i + chunk]).reshape(-1, 64 * 64).astype(np.float64)
        x -= x.mean(1, keepdims=True)
        sd = x.std(1, keepdims=True)
        rows.append(np.divide(x, sd, out=np.zeros_like(x), where=sd > 0))
    return np.concatenate(rows)


def facts(check_pillow=True):
    F = {}
    with np.load(ROOT / "data/pneumoniamnist_224.npz") as D:
        img = {s: D[f"{s}_images"] for s in ("train", "val", "test")}
        lab = {s: D[f"{s}_labels"].ravel() for s in ("train", "val", "test")}
    for s in ("val", "test"):
        F[f"data.{s}.share"] = f"{np.bincount(lab[s], minlength=2)[1] / len(lab[s]):.3f}"
    F["data.test.n"] = str(len(lab["test"]))

    if check_pillow:
        from PIL import Image
        for im in img["val"][:50]:
            ref = np.asarray(Image.fromarray(im).resize((64, 64), Image.Resampling.BOX))
            assert (box64(im[None])[0] == ref).all(), "hand BOX resize differs from Pillow"

    # exact duplicates: identical pixel rows
    flat = {s: img[s].reshape(len(img[s]), -1) for s in img}
    allrows = np.concatenate([flat["train"], flat["val"], flat["test"]])
    _, inv = np.unique(allrows, axis=0, return_inverse=True)
    inv = inv.ravel()
    n_tr, n_va = len(flat["train"]), len(flat["val"])
    g = {"train": inv[:n_tr], "val": inv[n_tr:n_tr + n_va], "test": inv[n_tr + n_va:]}
    F["exact.test_in_train_or_val"] = int(np.isin(g["test"], np.concatenate([g["train"], g["val"]])).sum())
    F["dup.val_in_train"] = str(int(np.isin(g["val"], g["train"]).sum()))
    _, counts = np.unique(g["test"], return_counts=True)
    F["test_group_sizes"] = sorted(int(c) for c in counts if c > 1)
    F["dup.within_test"] = str(len(F["test_group_sizes"]))

    # near duplicates: Pearson correlation at 64 x 64
    Z = {s: zscores(img[s]) for s in img}
    for s, key in (("train", "dup.test_train_max"), ("val", "dup.test_val_max")):
        rho = (Z["test"] @ Z[s].T) / (64 * 64)
        F[key + ".raw"] = float(rho.max())
        F[key] = f"{rho.max():.3f}"

    # learning rates
    def tex(v):
        e = int(np.floor(np.log10(v) + 1e-9))
        m = round(v / 10 ** e)
        return f"${'' if m == 1 else f'{m}\\times'}10^{{{e}}}$"
    for m, key in (("custom", "lr.custom"), ("resnet_pretrained", "lr.pretrained"), ("resnet_scratch", "lr.scratch")):
        best = {}
        for v in ("0.0001", "0.0003", "0.001"):
            log = json.loads((R / f"lr_runs/runs/{m}_lr{v}.json").read_text())["log"]
            best[float(v)] = min(e["val_loss"] for e in log)
        F[key] = tex(min(best, key=lambda v: (best[v], v)))

    # parameters and multiply-adds
    stages = CPT.custom_stages()
    F["params.custom"] = f"{sum(s[2] for s in stages) + 257:,}".replace(",", "\\,")
    res = torchvision.models.resnet18(weights=None)
    res.fc = torch.nn.Linear(512, 1)
    F["params.resnet"] = f"{sum(p.numel() for p in res.parameters()):,}".replace(",", "\\,")
    F["macs.custom"] = f"{(sum(s[3] for s in stages) + 256) / 1e9:.3f}"
    F["macs.resnet"] = f"{CPT.resnet18_macs() / 1e9:.3f}"

    F["save.params"] = f"{100 - 100 * (sum(s[2] for s in stages) + 257) / sum(p.numel() for p in res.parameters()):.0f}"
    F["save.macs"] = f"{100 - 100 * (sum(s[3] for s in stages) + 256) / CPT.resnet18_macs():.0f}"

    F["gc.uniform"] = f"{1 - (180 / 224) ** 2:.4f}"

    key = json.loads((R / "a9/key.json").read_text())
    F["a9.n_xrays"] = str(len({e["test_index"] for e in key["part1"]}))
    F["a9.n_maps"] = str(len(key["part2"]))
    F["a9.part2_xrays_in_part1"] = {e["test_index"] for e in key["part2"]} <= {e["test_index"] for e in key["part1"]}
    F["a9.part1_distinct"] = len(key["part1"]) == len({e["test_index"] for e in key["part1"]})

    F["dup_json"] = json.loads((R / "data_checks/duplicates.json").read_text())
    F["res"], F["claims"] = results_facts()
    F["claims"]["lr"] = {k: F[f"lr.{k}"] for k in ("custom", "pretrained", "scratch")}
    return F


def results_facts():
    T = CPT.facts()
    run, summ, AN = T["run"], T["summ"], T["AN"]
    GS = json.loads((R / "gradcam/summary.json").read_text())
    AG = json.loads((R / "a9/agreement.json").read_text())
    C = ["C1", "C2", "R1", "R2", "S1"]
    V, K = {}, {}                                       # values as typeset; facts for the claims
    m = {k: {c: summ[c][k][0] for c in C} for k in summ["C1"]}
    V["auc.c1"], V["auc.r2"] = fmt(m["roc_auc"]["C1"], 4), fmt(m["roc_auc"]["R2"], 4)
    K["auc_order"] = sorted(C, key=lambda c: m["roc_auc"][c])
    lv95, lv99 = "0.95", str(1 - 0.05 / 6)

    def comp(metric, a, b):
        """Estimate and per-seed differences recomputed; intervals from analysis.json."""
        ps = [run[f"{a}_seed{s}"][metric] - run[f"{b}_seed{s}"][metric] for s in range(3)]
        js = AN["comparisons"]["roc_auc" if metric == "roc_auc" else "balanced_accuracy_b"][f"{a}-{b}"]
        if max(abs(x - y) for x, y in zip(ps, js["per_seed"])) > 1e-12:
            raise SystemExit(f"per-seed differences {a}-{b} differ from analysis.json")
        lo, hi = js["intervals"][lv95]
        det = (lo > 0 or hi < 0) and (all(x > 0 for x in ps) or all(x < 0 for x in ps))
        if det != js["detectable"]:
            raise SystemExit(f"detectable flag {a}-{b} differs from the rule")
        return {"est": sum(ps) / 3, "ps": ps, "lo": lo, "hi": hi, "hi99": js["intervals"][lv99][1], "det": det}
    pairs = [("C1", "R1"), ("C2", "R2"), ("C1", "C2"), ("R1", "R2"), ("S1", "R1"), ("C1", "S1")]
    A = {f"{a}-{b}": comp("roc_auc", a, b) for a, b in pairs}
    B = {f"{a}-{b}": comp("balanced_accuracy_b", a, b) for a, b in pairs}
    K["auc"], K["ba"] = A, B
    for pr, key in (("C1-R1", "c1_r1"), ("C1-S1", "c1_s1")):
        for f in ("est", "lo", "hi"):
            V[f"cmp.auc.{key}.{f}"] = fmt(A[pr][f], 4, plus=True)
    V["cmp.auc.r1_r2.hi99"] = fmt(A["R1-R2"]["hi99"], 4, plus=True)
    for k, key in (("sensitivity_b", "sens"), ("specificity_b", "spec")):
        V[f"{key}.min"], V[f"{key}.max"] = fmt(min(m[k].values()), 4), fmt(max(m[k].values()), 4)
    sd = {c: summ[c]["threshold_b"][1] for c in C}
    K["tb_sd_max"] = max(sd, key=sd.get)
    V["tb.r1.sd"] = fmt(sd["R1"], 3)
    for s_ in range(3):
        V[f"tb.r1_seed{s_}"] = fmt(run[f"R1_seed{s_}"]["threshold_b"], 3)
    for sp, cm, n0 in (("val", "cm_val", T["data"]["val"][0]), ("test", "cm_b", T["data"]["test"][0])):
        rates, fps = [100 * m[f"fpr_{sp}"][c] for c in C], [r[cm][2] for r in run.values()]
        V[f"vt.fpr.{sp}.min"], V[f"vt.fpr.{sp}.max"] = fmt(min(rates), 1), fmt(max(rates), 1)
        V[f"vt.fp.{sp}.min"], V[f"vt.fp.{sp}.max"], V[f"vt.n0.{sp}"] = str(min(fps)), str(max(fps)), str(n0)
    with np.load(ROOT / "results/evaluation/logits.npz") as Z:
        normal = [i for i, lab in enumerate(Z["test_labels"]) if lab == 0]
        votes = [sum(float(Z[f"{r}_test"][i]) >= run[r]["threshold_b"] for r in run) for i in normal]
    V["vt.wall.runs"], V["vt.wall.any"], V["vt.wall.all"] = str(len(run)), str(sum(v > 0 for v in votes)), str(votes.count(len(run)))
    V["vt.auc.val.min"] = fmt(min(m["auc_val"].values()), 4)
    K["vt"] = {c: {k: m[k][c] for k in ("fpr_val", "fpr_test", "sens_val", "sensitivity_b", "auc_val", "roc_auc")} for c in C}
    K["nll_order"] = sorted(C, key=lambda c: m["nll"][c])
    V["nll.r2"], V["nll.c1"] = fmt(m["nll"]["R2"], 4), fmt(m["nll"]["C1"], 4)
    K["T_order"] = sorted(C, key=lambda c: m["temperature"][c])
    V["temp.min"], V["temp.max"] = fmt(min(m["temperature"].values()), 3), fmt(max(m["temperature"].values()), 3)
    TE = {}
    for c in C:
        for met in ("nll", "brier"):
            ps = [run[f"{c}_seed{s_}"][met + "_ts"] - run[f"{c}_seed{s_}"][met] for s_ in range(3)]
            js = AN["temperature_effect"][c][met]
            # two independent fits of T agree to about 1e-8 (measured 6.5e-9 here); displayed to 4 decimals
            if max(abs(x - y) for x, y in zip(ps, js["per_seed"])) > 1e-6:
                raise SystemExit(f"temperature effect {c} {met} differs from analysis.json")
            lo, hi = js["intervals"][lv95]
            det = (lo > 0 or hi < 0) and (all(x > 0 for x in ps) or all(x < 0 for x in ps))
            if det != js["detectable"]:
                raise SystemExit(f"temperature detectable flag {c} {met} differs from the rule")
            TE[(c, met)] = {"est": sum(ps) / 3, "ps": ps, "lo": lo, "hi": hi, "det": det}
    K["te"] = TE
    for met in ("nll", "brier"):
        for f in ("est", "lo", "hi"):
            V[f"ts.c1.{met}.{f}"] = fmt(TE[("C1", met)][f], 4, plus=True)
    V["ece.ts.maxabs"] = fmt(max(abs(m["ece_ts"][c] - m["ece"][c]) for c in C), 4)
    inf = T["inf"]
    V["gpu.custom"], V["gpu.resnet"] = fmt(inf["gpu"]["custom"], 3), fmt(inf["gpu"]["resnet18"], 3)
    V["cpu.custom"], V["cpu.resnet"] = fmt(inf["cpu"]["custom"], 1), fmt(inf["cpu"]["resnet18"], 1)
    for d in ("gpu", "cpu"):
        V[f"save.{d}"] = f"{100 - 100 * inf[d]['custom'] / inf[d]['resnet18']:.0f}"
    K["inf_ratio"] = {d: inf[d]["custom"] / inf[d]["resnet18"] for d in ("gpu", "cpu")}
    K["T"] = dict(m["temperature"])
    K["sens_min"], K["spec_max"] = min(m["sensitivity_b"].values()), max(m["specificity_b"].values())
    tr = {c: T["train_s"][c][0] for c in C}
    K["train"] = tr
    V["train.min"], V["train.max"] = fmt(min(tr.values()), 2), fmt(max(tr.values()), 2)

    # Grad-CAM (summary.json)
    U = 1 - (180 / 224) ** 2
    bs = {(c, cl): GS["runs"][f"{c}_seed0"]["border_share"][cl]["mean"] for c in C for cl in ("pneumonia", "normal")}
    K["bs"], K["U"] = bs, U
    rest = [v for v in bs.values() if v <= U]
    V["gc.border.s1_pneumonia"] = fmt(bs[("S1", "pneumonia")], 4)
    V["gc.border.min"], V["gc.border.max_other"] = fmt(min(rest), 4), fmt(max(rest), 4)
    sim = {c: GS["runs"][f"{c}_seed0"]["similarity"] for c in C}
    K["sim"] = sim
    for sub, pre in (("all", "rnd"),):
        first = {c: sim[c][0][sub]["median"] for c in C}
        oth = [first[c] for c in C if c != "R2"]
        later = [st[sub]["median"] for c in C for st in sim[c][1:]]
        V[f"{pre}.r2.step1"] = fmt(first["R2"], 3)
        V[f"{pre}.step1.min_other"], V[f"{pre}.step1.max_other"] = fmt(min(oth), 3), fmt(max(oth), 3)
        V[f"{pre}.later.min"], V[f"{pre}.later.max"] = fmt(min(later), 3), fmt(max(later), 3)
    V["rnd.c1.undef1"] = str(sim["C1"][0]["all"]["n_undefined"])
    V["rnd.undef.other"] = str(sum(st["all"]["n_undefined"] for c in C for st in sim[c]) - sim["C1"][0]["all"]["n_undefined"])

    # visual check: from the forms and the key
    P = AG["pairs"]["joseph|claude"]
    for (part, q), d in T["a9"].items():
        k = f"a9.p{part}.{q}"
        V[f"{k}.kappa"], V[f"{k}.po"] = fmt(d["kappa"], 3), fmt(d["po"], 3)
        V[f"{k}.kappa_lo"], V[f"{k}.kappa_hi"] = (fmt(x, 3) for x in P[f"part{part}"][q]["kappa_interval"])
        K[f"a9_T_{part}_{q}"] = d["T"]
        K.setdefault("a9_kappa", {})[(part, q)] = d["kappa"]
    V["a9.p2.marker.pe"] = fmt(T["a9"][(2, "marker")]["pe"], 3)
    V["a9.p2.device.boot_undef"] = str(P["part2"]["device"]["boot_kappa_undefined"])
    forms, key = T["forms"], T["key"]
    n2 = len(key["part2"])
    V["a9.p2.marker.yes_r1"] = str(sum(forms["joseph"][(2, i, "marker")] == "yes" for i in range(1, n2 + 1)))
    V["a9.p2.marker.yes_r2"] = str(sum(forms["claude"][(2, i, "marker")] == "yes" for i in range(1, n2 + 1)))
    V["a9.unclear.r1"] = str(sum(v == "unclear" for v in forms["joseph"].values()))
    K["unclear_r1"] = int(V["a9.unclear.r1"])
    K["unclear_r2"] = sum(v == "unclear" for v in forms["claude"].values())
    V["a9.unclear.r2"] = str(sum(v == "unclear" for v in forms["claude"].values()))
    Tm = T["a9"][(1, "marker")]["T"]                    # rows rater 1, columns rater 2, order yes, no, unclear
    V["a9.p1.marker.disagree"] = str(int(Tm.sum() - Tm.trace()))
    V["a9.p1.marker.no_unclear"] = str(int(Tm[1, 2]))
    items = {e["item"]: e for e in key["part2"]}
    for q in ("device", "marker"):
        both = [items[i] for i in range(1, n2 + 1)
                if forms["joseph"][(2, i, q)] == "yes" and forms["claude"][(2, i, q)] == "yes"]
        K[f"both_{q}"] = both
        V[f"a9.both.{q}"] = str(len(both))
        V[f"a9.both.{q}.xrays"] = str(len({e["test_index"] for e in both}))
    for q, cl in (("device", "TP"), ("device", "FN"), ("marker", "TN"), ("marker", "FP")):
        V[f"a9.both.{q}.{cl.lower()}"] = str(sum(e["cell"] == cl for e in K[f"both_{q}"]))
    # reproducibility: protocol commit (git), the four study jobs' records
    first = subprocess.run(["git", "rev-list", "--reverse", "HEAD", "--", "docs/protocol.md"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.split()[0]
    names = subprocess.run(["git", "show", "--name-status", "--format=", first], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout
    if "A\tdocs/protocol.md" not in names:
        raise SystemExit("the first commit touching docs/protocol.md does not add it")
    stamp = subprocess.run(["git", "show", "-s", "--format=%at %ad", "--date=short", first], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.split()
    V["repro.protocol.commit"] = subprocess.run(["git", "rev-parse", "--short", first], cwd=ROOT, capture_output=True,
                                                text=True, check=True).stdout.strip()
    V["repro.protocol.date"] = stamp[1]
    from datetime import datetime, timezone
    jobs = {k: json.loads((R / v).read_text()) for k, v in SOURCES.items() if k.endswith("_job")}
    starts = {k: datetime.strptime(j["started"], "%Y-%m-%dT%H:%M:%S%z") for k, j in jobs.items()}
    SN = json.loads((R / "evaluation/sensitivity.json").read_text())
    K["a10"] = {(p, g, a, b): (AN[g][a][b]["detectable"], SN[p][g][a][b]) for p in ("distinct_images", "more_resamples")
                for g in ("comparisons", "temperature_effect") for a in AN[g] for b in AN[g][a]}
    K["a10_n"] = (SN["distinct_images"]["n_test"], SN["more_resamples"]["n_boot"])
    K["protocol_before_jobs"] = datetime.fromtimestamp(int(stamp[0]), timezone.utc) < min(starts.values())
    V["repro.first_job.date"] = min(starts.values()).date().isoformat()
    env = set()
    for k, j in jobs.items():
        e = j if "python" in j else j["environment"]
        env.add((e["python"], e["torch"], e["torchvision"], e["cuda"], e["gpu"]))
    if len(env) != 1:
        raise SystemExit(f"the four jobs differ in environment: {env}")
    (py, tv_torch, tv, cuda, gpu), = env
    if gpu != "Tesla T4":
        raise SystemExit("GPU is not a Tesla T4")
    V["env.python"], V["env.torch"], V["env.torchvision"], V["env.cuda"] = \
        py, tv_torch.partition("+")[0], tv.partition("+")[0], cuda
    secs = 0.0
    for k, j in jobs.items():
        if "elapsed_seconds" in j:
            secs += j["elapsed_seconds"]
        else:
            secs += (datetime.strptime(j["finished"], "%Y-%m-%dT%H:%M:%S%z") - starts[k]).total_seconds()
    V["repro.gpu.hours"] = f"{secs / 3600:.1f}"

    area = [float(r["r_area"]) for r in T["per_map"]]
    if len(area) != n2:
        raise SystemExit("per_map.csv: wrong number of maps")
    V["a9.r_area.median"] = fmt(float(np.median(area)), 3)
    V["a9.r_area.min"], V["a9.r_area.max"] = fmt(min(area), 3), fmt(max(area), 3)
    V["a9.r_touch"] = str(sum(r["r_touches_border"] == "1" for r in T["per_map"]))
    return V, K


def neg_all(xs):
    return all(x < 0 for x in xs)


def mixed(xs):
    return min(xs) < 0 < max(xs)


def excl0(d):
    return d["lo"] > 0 or d["hi"] < 0


# (exact text in main.tex, test on the recomputed facts K). Runs of whitespace count as one space.
CLAIMS = [
    ("Mean test ROC-AUC was lowest for C1 (\\pn{auc.c1}) and highest for R2 (\\pn{auc.r2})",
     lambda K: K["auc_order"][0] == "C1" and K["auc_order"][-1] == "R2"),
    ("all three per-seed differences were negative, so the difference is detectable",
     lambda K: neg_all(K["auc"]["C1-R1"]["ps"]) and K["auc"]["C1-R1"]["det"]),
    ("four were detectable, each with the first configuration lower: C2$-$R2, C1$-$C2, R1$-$R2 and S1$-$R1",
     lambda K: [p for p in K["auc"] if p != "C1-R1" and K["auc"][p]["det"]] == ["C2-R2", "C1-C2", "R1-R2", "S1-R1"]
     and all(K["auc"][p]["est"] < 0 for p in ("C2-R2", "C1-C2", "R1-R2", "S1-R1"))),
    ("C1$-$S1 was not detectable", lambda K: not K["auc"]["C1-S1"]["det"]),
    ("per-seed differences of both signs", lambda K: mixed(K["auc"]["C1-S1"]["ps"])),
    ("C2$-$R2, C1$-$C2 and S1$-$R1 were detectable, again with the first configuration lower",
     lambda K: [p for p in K["ba"] if K["ba"][p]["det"]] == ["C2-R2", "C1-C2", "S1-R1"]
     and all(K["ba"][p]["est"] < 0 for p in ("C2-R2", "C1-C2", "S1-R1"))),
    ("C1$-$R1, R1$-$R2 and C1$-$S1 were not: their 95\\,\\% intervals exclude zero, but in each one seed's "
     "difference has the other sign",
     lambda K: all(excl0(K["ba"][p]) and mixed(K["ba"][p]["ps"]) for p in ("C1-R1", "R1-R2", "C1-S1"))),
    ("Threshold (b) varied most between seeds for R1", lambda K: K["tb_sd_max"] == "R1"),
    ("mean test NLL was lowest for R2 (\\pn{nll.r2}) and highest for C1", lambda K: K["nll_order"][0] == "R2"
     and K["nll_order"][-1] == "C1"),
    ("ranged from \\pn{temp.min} (C2) to \\pn{temp.max} (C1)",
     lambda K: K["T_order"][0] == "C2" and K["T_order"][-1] == "C1"),
    ("changed test NLL and Brier score detectably only for C1, where both fell",
     lambda K: {k for k, d in K["te"].items() if d["det"]} == {("C1", "nll"), ("C1", "brier")}
     and K["te"][("C1", "nll")]["est"] < 0 and K["te"][("C1", "brier")]["est"] < 0),
    ("For C2 both rose, with 95\\,\\% intervals above zero, but the per-seed changes differ in sign",
     lambda K: all(K["te"][("C2", m)]["est"] > 0 and K["te"][("C2", m)]["lo"] > 0 and mixed(K["te"][("C2", m)]["ps"])
                   for m in ("nll", "brier"))),
    ("for R1 both fell, with intervals below zero, but one seed's change has the other sign",
     lambda K: all(K["te"][("R1", m)]["est"] < 0 and K["te"][("R1", m)]["hi"] < 0
                   and sum(x > 0 for x in K["te"][("R1", m)]["ps"]) == 1 for m in ("nll", "brier"))),
    ("for R2 and S1 the intervals include zero",
     lambda K: all(K["te"][(c, m)]["lo"] <= 0 <= K["te"][(c, m)]["hi"] for c in ("R2", "S1") for m in ("nll", "brier"))),
    ("less for the custom CNN configurations than for the ResNet18 ones",
     lambda K: max(K["train"]["C1"], K["train"]["C2"]) < min(K["train"][c] for c in ("R1", "R2", "S1"))),
    ("Of the ten mean border shares, one lies above the uniform reference",
     lambda K: [k for k, v in K["bs"].items() if v > K["U"]] == [("S1", "pneumonia")]),
    ("For C1 and the three ResNet18 models the mean border share was higher for predicted pneumonia than for "
     "predicted normal; for C2 it was lower",
     lambda K: all(K["bs"][(c, "pneumonia")] > K["bs"][(c, "normal")] for c in ("C1", "R1", "R2", "S1"))
     and K["bs"][("C2", "pneumonia")] < K["bs"][("C2", "normal")]),
    ("left a median $\\rho$ of \\pn{rnd.r2.step1} for R2 and between",
     lambda K: all(K["sim"][c][0][s]["median"] < K["sim"]["R2"][0][s]["median"]
                   for c in ("C1", "C2", "R1", "S1") for s in ("all", "displayed"))),
    ("and none for the ResNet18 models",
     lambda K: all(st["all"]["n_undefined"] == 0 for c in ("R1", "R2", "S1") for st in K["sim"][c])),
    ("the device maps are all of X-rays labelled pneumonia",
     lambda K: {e["cell"] for e in K["both_device"]} <= {"TP", "FN"}),
    ("true positives of C1, C2, R1 and R2", lambda K: sorted({e["run"][:2] for e in K["both_device"]
                                                             if e["cell"] == "TP"}) == ["C1", "C2", "R1", "R2"]),
    ("false negatives of S1", lambda K: {e["run"][:2] for e in K["both_device"] if e["cell"] == "FN"} == {"S1"}),
    ("The marker maps are all of X-rays labelled normal",
     lambda K: {e["cell"] for e in K["both_marker"]} <= {"TN", "FP"}),
    ("true negatives of C1, R1 and R2", lambda K: sorted({e["run"][:2] for e in K["both_marker"]
                                                         if e["cell"] == "TN"}) == ["C1", "R1", "R2"]),
    ("rater~1 gave \\pn{a9.unclear.r1} `unclear' answer and", lambda K: K["unclear_r1"] == 1),
    ("before the first training job", lambda K: K["protocol_before_jobs"]),
    # validation against test (A11, added after the results were known)
    ("Mean sensitivity was no higher on validation than on test in any configuration",
     lambda K: all(v["sens_val"] <= v["sensitivity_b"] for v in K["vt"].values())),
    ("mean validation ROC-AUC, which needs no threshold, was at least \\pn{vt.auc.val.min} and above the test value "
     "in every configuration", lambda K: all(v["auc_val"] > v["roc_auc"] for v in K["vt"].values())),
    ("gave few false positives on validation and many more on test",
     lambda K: all(v["fpr_val"] < 0.02 and v["fpr_test"] > 8 * v["fpr_val"] for v in K["vt"].values())),
    ("the higher false-positive rate on test than on validation",
     lambda K: all(v["fpr_test"] > v["fpr_val"] for v in K["vt"].values())),
    ("These thresholds did not carry over from validation, where they had given few false positives",
     lambda K: all(v["fpr_val"] < 0.02 and v["fpr_test"] > 8 * v["fpr_val"] for v in K["vt"].values())),
    # Abstract
    ("ranged from \\pn{auc.c1} (custom CNN without augmentation) to \\pn{auc.r2} (pretrained ResNet18 with augmentation)",
     lambda K: K["auc_order"][0] == "C1" and K["auc_order"][-1] == "R2"),
    ("the classification of every comparison and temperature-scaling effect as detectable or not was unchanged",
     lambda K: len(K["a10"]) == 44 and all(d == s["detectable"] for d, s in K["a10"].values())
     and K["a10_n"] == (621, 10000)),
    ("the two detectable temperature-scaling effects also had 99.5\\,\\% intervals below zero",
     lambda K: [s["intervals"]["0.995"][1] < 0 for (p, g, _, _), (d, s) in K["a10"].items()
                if p == "more_resamples" and g == "temperature_effect" and d] == [True, True]),
    ("temperature scaling improved the probabilities consistently for one configuration only. Grad-CAM",
     lambda K: {k[0] for k, d in K["te"].items() if d["det"] and d["est"] < 0} == {"C1"}),
    ("differences in balanced accuracy were less consistent across seeds than those in ROC-AUC",
     lambda K: sum(mixed(d["ps"]) for d in K["ba"].values()) > sum(mixed(d["ps"]) for d in K["auc"].values())),
    ("Temperature scaling improved the probabilities consistently for one configuration only, and the Grad-CAM",
     lambda K: {k[0] for k, d in K["te"].items() if neg_all(d["ps"])} == {"C1"}),
    ("Over the displayed images only, the first-step median was again highest for R2",
     lambda K: max(K["sim"], key=lambda c: K["sim"][c][0]["displayed"]["median"]) == "R2"),
    ("with a wide range over the images",
     lambda K: all(st["all"]["max"] - st["all"]["min"] > 0.8 for v in K["sim"].values() for st in v)),
    ("negative for all three seeds", lambda K: neg_all(K["auc"]["C1-R1"]["ps"])),
    ("further gain for both, less certain for ResNet18 once the comparisons are adjusted for multiplicity",
     lambda K: K["auc"]["R1-R2"]["hi99"] > 0 and all(K["auc"][p]["est"] < 0 for p in ("C1-C2", "R1-R2"))),
    ("Differences in balanced accuracy were less consistent across seeds, and temperature",
     lambda K: sum(mixed(d["ps"]) for d in K["ba"].values()) > sum(mixed(d["ps"]) for d in K["auc"].values())),
    ("Temperature scaling improved test negative log-likelihood and Brier score consistently only for the custom CNN "
     "without augmentation",
     lambda K: {k for k, d in K["te"].items() if d["det"]} == {("C1", "nll"), ("C1", "brier")}
     and all(K["te"][("C1", m)]["est"] < 0 for m in ("nll", "brier"))),
    # Discussion
    ("reached a higher test ROC-AUC than the custom CNN (C1), the primary comparison, and than ResNet18 trained "
     "from scratch (S1), while the difference between C1 and S1 was not detectable",
     lambda K: all(K["auc"][p]["det"] and K["auc"][p]["est"] < 0 for p in ("C1-R1", "S1-R1"))
     and not K["auc"]["C1-S1"]["det"]),
    ("On balanced accuracy at threshold (b), the primary difference was not detectable, because one seed's "
     "difference had the other sign",
     lambda K: not K["ba"]["C1-R1"]["det"] and excl0(K["ba"]["C1-R1"])
     and sum((x > 0) != (K["ba"]["C1-R1"]["est"] > 0) for x in K["ba"]["C1-R1"]["ps"]) == 1),
    ("but its inference time per image was only \\pn{save.gpu}\\,\\% lower on the GPU and about \\pn{save.cpu}\\,\\%",
     lambda K: all(0.8 < r < 1 for r in K["inf_ratio"].values())),
    ("Augmentation was associated with a higher ROC-AUC for both architectures",
     lambda K: all(K["auc"][p]["det"] and K["auc"][p]["est"] < 0 for p in ("C1-C2", "R1-R2"))),
    ("so it includes zero once all six comparisons are taken into account",
     lambda K: K["auc"]["R1-R2"]["hi99"] > 0),
    ("sensitivity was high in every configuration (mean at least \\pn{sens.min}) and specificity lower",
     lambda K: K["spec_max"] < K["sens_min"]),
    ("only for C1, which before scaling had the highest NLL and received the largest temperature",
     lambda K: K["nll_order"][-1] == "C1" and max(K["T"], key=K["T"].get) == "C1"),
    ("For C2 the fitted temperature was below one, which sharpens the probabilities, and its NLL and Brier "
     "score rose, though not detectably",
     lambda K: K["T"]["C2"] < 1 and all(K["te"][("C2", m)]["est"] > 0 and not K["te"][("C2", m)]["det"]
                                         for m in ("nll", "brier"))),
    ("After that first step, the maps of C1, C2, R1 and S1 were already nearly unrelated",
     lambda K: max(K["sim"][c][0]["all"]["median"] for c in ("C1", "C2", "R1", "S1")) < 0.2),
    ("$\\kappa$ was higher for devices than for markers in both parts",
     lambda K: all(K["a9_kappa"][(p, "device")] > K["a9_kappa"][(p, "marker")] for p in (1, 2))),
    ("All overlaps reported by both raters were on X-rays labelled pneumonia for devices and on X-rays labelled "
     "normal for markers",
     lambda K: {e["cell"] for e in K["both_device"]} <= {"TP", "FN"} and {e["cell"] for e in K["both_marker"]} <= {"TN", "FP"}),
    ("rater~2 answered `unclear' more often than rater~1", lambda K: K["unclear_r2"] > K["unclear_r1"]),
    ("C1 and S1 in input normalisation and learning rate, S1 and R1 in learning rate",
     lambda K: K["lr"]["custom"] != K["lr"]["scratch"] != K["lr"]["pretrained"]),
    ("\\pn{a9.both.marker.fp} false positive of S1",
     lambda K: [e["run"][:2] for e in K["both_marker"] if e["cell"] == "FP"] == ["S1"]),
]


KEYS = ["a9.n_maps", "a9.n_xrays", "data.test.n", "data.test.share", "data.val.share", "dup.test_train_max",
        "dup.test_val_max", "dup.val_in_train", "dup.within_test", "gc.uniform", "lr.custom", "lr.pretrained",
        "lr.scratch", "macs.custom", "macs.resnet", "params.custom", "params.resnet",
        "save.macs", "save.params"]


def strip_comments(t):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in t.splitlines())


def check(numbers_tex, main_tex, record, F, allow_dirty=False, final=False):
    problems = []
    bad = problems.append

    # facts the text relies on
    if F["exact.test_in_train_or_val"] != 0:
        bad("data: a test image has an exact copy in training or validation")
    if F["dup_json"]["method"]["threshold"] != 0.98:
        bad("duplicates.json: threshold is not 0.98")
    for k in ("dup.test_train_max", "dup.test_val_max"):
        if F[k + ".raw"] >= 0.98:
            bad(f"{k}: reaches the threshold, but the text says no near duplicate")
    if F["test_group_sizes"] != [2] * len(F["test_group_sizes"]):
        bad("data: a test duplicate group is not a pair")
    if not (F["a9.part2_xrays_in_part1"] and F["a9.part1_distinct"]):
        bad("A9 key: part 1 is not the distinct X-rays of part 2")
    if f"{100 * (1 - 0.05 / 6):.2f}" != "99.17" or 2 * 0.5 ** 3 != 0.25 or abs(22 / 224 - 0.1) > 0.005:
        bad("arithmetic behind an allowed context is wrong")

    # numbers.tex structure and values
    lines = numbers_tex.splitlines()
    head = ["% generated by scripts/paper_numbers.py; do not edit by hand", "\\makeatletter", PN_DEF]
    if lines[:3] != head or lines[-1:] != ["\\makeatother"]:
        bad("numbers.tex: header or footer differs")
    defs = {}
    for line in lines[3:-1]:
        m = re.fullmatch(r"\\@namedef\{pn@([a-z0-9_.]+)\}\{(.*)\}", line)
        if not m:
            bad(f"numbers.tex: unexpected line {line!r}")
            continue
        if m.group(1) in defs:
            bad(f"numbers.tex: {m.group(1)} defined twice")
        defs[m.group(1)] = m.group(2)
    want = {**{k: F[k] for k in KEYS}, **F["res"]}
    if sorted(defs) != sorted(want):
        bad(f"numbers.tex: keys differ; missing {sorted(set(want) - set(defs))}, extra {sorted(set(defs) - set(want))}")
    for k in sorted(want):
        if k in defs and defs[k] != want[k]:
            bad(f"numbers.tex: {k} = {defs[k]!r}, recomputed {want[k]!r}")

    # numbers.json
    if record.get("numbers") != defs:
        bad("numbers.json: numbers differ from numbers.tex")
    if sorted(record.get("sources", {})) != sorted(SOURCES):
        bad("numbers.json: source list differs")
    import hashlib
    for k, v in record.get("sources", {}).items():
        if k in SOURCES and (v["path"] != f"results/{SOURCES[k]}" or
                             v["sha256"] != hashlib.sha256((R / SOURCES[k]).read_bytes()).hexdigest()):
            bad(f"numbers.json: {k} path or SHA-256 differs from the file")
    if not allow_dirty:
        if record.get("dirty") is not False:
            bad("numbers.json: generated from a dirty tree")
        for script in ("scripts/paper_numbers.py", "scripts/short_paper.py"):     # the second: A11, item 5
            shown = subprocess.run(["git", "show", f"{record.get('code_commit')}:{script}"], cwd=ROOT, capture_output=True)
            if shown.returncode or shown.stdout != (ROOT / script).read_bytes():
                bad(f"numbers.json: {script} at code_commit differs from the current one")

    # main.tex: keys used, hand-typed numbers, TODOs
    text = strip_comments(main_tex)
    used = set(re.findall(r"\\pn\{([^}]*)\}", text))
    if used != set(defs):
        bad(f"main.tex: keys used {sorted(used)} differ from keys defined {sorted(defs)}")
    for phrase, test in CLAIMS:
        n = " ".join(text.split()).count(" ".join(phrase.split()))
        if n != 1:
            bad(f"main.tex: claim text found {n} times: {phrase[:70]!r}")
        elif not test(F["claims"]):
            bad(f"main.tex: claim not supported by the recomputed values: {phrase[:70]!r}")
    if final and "\\TODO" in text:
        bad("main.tex: \\TODO markers remain")
    rest = re.sub(r"\\TODO\{[^{}]*(\{[^{}]*\}[^{}]*)*\}", " ", text)
    rest = re.sub(r"\\newcommand\{\\TODO\}\[1\]\{.*\}", " ", rest)
    rest = re.sub(r"\\(pn|input|label|ref|citep|citet|citealp|cite|url|floatconts)(\[[^\]]*\])?\{[^}]*\}", " ", rest)
    rest = re.sub(r"\\includegraphics(\[[^\]]*\])?\{[^}]*\}", " ", rest)
    for pat, times, _ in ALLOWED:
        pat = r"(?<![\d.])" + pat + r"(?![\d])"    # a pattern never matches part of a longer number
        n = len(re.findall(pat, rest))
        if times is not None and n != times:
            bad(f"main.tex: allowed context {pat!r} found {n} times, expected {times}")
        rest = re.sub(pat, " ", rest)
    for m in re.finditer(r"\d", rest):
        bad(f"main.tex: number typed by hand: ...{rest[max(0, m.start() - 40):m.end() + 20]!r}...")
        break
    return problems


PLANTS = [  # (name, file, old, new)
    ("share changed", "numbers", "{pn@data.test.share}{0.625}", "{pn@data.test.share}{0.626}"),
    ("test size changed", "numbers", "{pn@data.test.n}{624}", "{pn@data.test.n}{625}"),
    ("near max rounded wrongly", "numbers", "{pn@dup.test_train_max}{0.927}", "{pn@dup.test_train_max}{0.928}"),
    ("val max swapped with train max", "numbers", "{pn@dup.test_val_max}{0.911}", "{pn@dup.test_val_max}{0.927}"),
    ("val copies", "numbers", "{pn@dup.val_in_train}{8}", "{pn@dup.val_in_train}{16}"),
    ("test pairs counted as images", "numbers", "{pn@dup.within_test}{3}", "{pn@dup.within_test}{6}"),
    ("lr scratch", "numbers", "{pn@lr.scratch}{$10^{-3}$}", "{pn@lr.scratch}{$3\\times10^{-4}$}"),
    ("params", "numbers", "{pn@params.custom}{2\\,360\\,401}", "{pn@params.custom}{2\\,360\\,144}"),
    ("macs", "numbers", "{pn@macs.resnet}{1.814}", "{pn@macs.resnet}{1.819}"),
    ("uniform share", "numbers", "{pn@gc.uniform}{0.3543}", "{pn@gc.uniform}{0.3600}"),
    ("A9 maps", "numbers", "{pn@a9.n_maps}{131}", "{pn@a9.n_maps}{128}"),
    ("pn definition changed", "numbers", "\\textbf{??}", ""),
    ("key dropped", "numbers", "\\@namedef{pn@a9.n_xrays}{80}\n", ""),
    ("key unused", "numbers", "\\@namedef{pn@a9.n_xrays}{80}\n",
     "\\@namedef{pn@a9.n_xrays}{80}\n\\@namedef{pn@a9.extra}{1}\n"),
    ("number typed in prose", "main", "over all\n\\pn{data.test.n} test images", "over all\n624 test images"),
    ("result typed beside a macro", "main", "\\pn{dup.test_val_max}. ", "\\pn{dup.test_val_max} (0.911). "),
    ("unknown key in text", "main", "\\pn{lr.scratch}", "\\pn{lr.scrach}"),
    ("design setting changed", "main", "weight decay 0.01", "weight decay 0.05"),
    ("allowed context used twice", "main", "for 10 epochs", "for 10 epochs (10 epochs)"),
    ("number in a commented line is ignored, but not after an escaped percent", "main",
     "of $\\pm10$\\,\\%.", "of $\\pm10$\\,\\%. 12 more"),
    ("json numbers differ", "json", '"lr.custom": "$3\\\\times10^{-4}$"', '"lr.custom": "$10^{-3}$"'),
    ("json dirty", "json", '"dirty": false', '"dirty": true'),
    ("json source hash", "json", '"sha256": "', '"sha256": "0'),
    ("json commit", "json", '"code_commit": "', '"code_commit": "0'),
]
CLEAN_ONLY = {"json dirty", "json commit"}
PLANTS += [
    ("float setting changed", "main", r"\setcounter{topnumber}{3}", r"\setcounter{topnumber}{4}"),
    ("result value", "numbers", "{pn@auc.c1}{0.9567}", "{pn@auc.c1}{0.9576}"),
    ("sign lost", "numbers", "{pn@ts.c1.nll.lo}{$-0.1324$}", "{pn@ts.c1.nll.lo}{0.1324}"),
    ("plus sign lost", "numbers", "{pn@cmp.auc.r1_r2.hi99}{$+0.0002$}", "{pn@cmp.auc.r1_r2.hi99}{0.0002}"),
    ("A9 count", "numbers", "{pn@a9.r_touch}{128}", "{pn@a9.r_touch}{123}"),
    ("rho range", "numbers", "{pn@rnd.later.min}{$-0.220$}", "{pn@rnd.later.min}{$-0.198$}"),
    ("X-rays flagged by any run", "numbers", "{pn@vt.wall.any}{123}", "{pn@vt.wall.any}{132}"),
    ("validation rate", "numbers", "{pn@vt.fpr.val.max}{1.7}", "{pn@vt.fpr.val.max}{1.0}"),
    ("test rate", "numbers", "{pn@vt.fpr.test.min}{14.8}", "{pn@vt.fpr.test.min}{18.4}"),
    ("false positives of one run", "numbers", "{pn@vt.fp.test.max}{76}", "{pn@vt.fp.test.max}{67}"),
    ("normal validation images", "numbers", "{pn@vt.n0.val}{135}", "{pn@vt.n0.val}{389}"),
    ("claim text changed", "main", "highest for R2 (\\pn{auc.r2})", "highest for R1 (\\pn{auc.r2})"),
    ("claim text duplicated", "main", "C1$-$S1 was not detectable", "C1$-$S1 was not detectable; C1$-$S1 was not detectable"),
]
# Mistakes in the recomputed facts: each must make the claim it supports fail.
FACT_PLANTS = [
    ("AUC order", lambda K: K.__setitem__("auc_order", K["auc_order"][::-1])),
    ("BA detectable", lambda K: K["ba"]["C1-R1"].__setitem__("det", True)),
    ("BA seeds agree", lambda K: K["ba"]["R1-R2"].__setitem__("ps", [-1, -1, -1])),
    ("temperature C2 seeds agree", lambda K: K["te"][("C2", "nll")].__setitem__("ps", [1, 1, 1])),
    ("temperature R2 interval", lambda K: K["te"][("R2", "brier")].__setitem__("lo", 0.001)),
    ("training order", lambda K: K["train"].__setitem__("C1", 99.0)),
    ("border C2", lambda K: K["bs"].__setitem__(("C2", "pneumonia"), 0.3)),
    ("border above uniform", lambda K: K["bs"].__setitem__(("R1", "pneumonia"), 0.36)),
    ("undefined in ResNet18", lambda K: K["sim"]["R1"][2]["all"].__setitem__("n_undefined", 1)),
    ("marker FP of R1", lambda K: K["both_marker"].append({"run": "R1_seed0", "cell": "FP", "test_index": 0})),
    ("device TN", lambda K: K["both_device"].append({"run": "C1_seed0", "cell": "TN", "test_index": 0})),
    ("tb SD order", lambda K: K.__setitem__("tb_sd_max", "C1")),
    ("singular unclear", lambda K: K.__setitem__("unclear_r1", 2)),
    ("A10 reading changed", lambda K: K["a10"][("distinct_images", "comparisons", "roc_auc", "R1-R2")][1].__setitem__("detectable", False)),
    ("A10 99.5 % interval crosses zero", lambda K: K["a10"][("more_resamples", "temperature_effect", "C1", "brier")][1]["intervals"].__setitem__("0.995", [-1, 0.1])),
    ("protocol after the first job", lambda K: K.__setitem__("protocol_before_jobs", False)),
    ("S1-R1 not detectable", lambda K: K["auc"]["S1-R1"].__setitem__("det", False)),
    ("BA two seeds other sign", lambda K: K["ba"]["C1-R1"].__setitem__("ps", [-0.05, 0.01, 0.01])),
    ("custom CNN as fast", lambda K: K["inf_ratio"].__setitem__("cpu", 0.6)),
    ("R1-R2 99 % clear", lambda K: K["auc"]["R1-R2"].__setitem__("hi99", -0.001)),
    ("specificity above sensitivity", lambda K: K.__setitem__("spec_max", 0.999)),
    ("largest T for R2", lambda K: K["T"].__setitem__("R2", 2.0)),
    ("C2 temperature above one", lambda K: K["T"].__setitem__("C2", 1.01)),
    ("C2 step-1 similar", lambda K: K["sim"]["C2"][0]["all"].__setitem__("median", 0.4)),
    ("marker kappa higher", lambda K: K["a9_kappa"].__setitem__((2, "marker"), 0.9)),
    ("marker overlap on a pneumonia X-ray", lambda K: K["both_marker"].append({"run": "C1_seed0", "cell": "TP", "test_index": 0})),
    ("rater 2 fewer unclear", lambda K: K.__setitem__("unclear_r2", 0)),
    ("S1-R1 positive", lambda K: K["auc"]["S1-R1"].__setitem__("est", 0.01)),
    ("C1 temperature effect worsens", lambda K: K["te"][("C1", "brier")].__setitem__("est", 0.001)),
    ("sensitivity higher on validation", lambda K: K["vt"]["S1"].__setitem__("sens_val", 0.999)),
    ("validation AUC below test", lambda K: K["vt"]["R2"].__setitem__("auc_val", 0.98)),
    ("validation as bad as test", lambda K: K["vt"]["C2"].__setitem__("fpr_val", 0.19)),
    ("same rate scratch and pretrained", lambda K: K["lr"].__setitem__("scratch", K["lr"]["pretrained"])),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default=str(ROOT / "paper"))
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true", help="drafts only: numbers from an uncommitted generator")
    ap.add_argument("--final", action="store_true", help="also refuse \\TODO markers")
    args = ap.parse_args(argv)
    d = Path(args.paper)
    files = {"numbers": (d / "numbers.tex").read_text(), "main": (d / "main.tex").read_text(),
             "json": (d / "numbers.json").read_text()}
    F = facts()

    def run(f):
        return check(f["numbers"], f["main"], json.loads(f["json"]), F, args.allow_dirty, args.final)

    problems = run(files)
    print("\n".join(problems) if problems else
          f"numbers OK: {len(KEYS) + len(F['res'])} values and {len(CLAIMS)} claims agree with the independent recomputation; no number typed by hand "
          f"outside the {len(ALLOWED)} allowed contexts")
    if problems:
        sys.exit(1)
    if args.planted:
        missed = []
        skipped = 0
        for name, which, old, new in PLANTS:
            f = dict(files)
            if name in CLEAN_ONLY and args.allow_dirty:
                print(f"planted: {name}: SKIPPED (draft run; needs a clean generation without --allow-dirty)")
                skipped += 1
                continue
            if f[which].count(old) < 1:
                sys.exit(f"plant {name!r}: text not found")
            f[which] = f[which].replace(old, new, 1)
            found = run(f)
            print(f"planted: {name}: {'detected: ' + found[0][:90] if found else 'MISSED'}")
            if not found:
                missed.append(name)
        if missed:
            sys.exit(f"{len(missed)} planted mistakes missed")
        import copy
        for name, plant in FACT_PLANTS:
            G = dict(F)
            G["claims"] = copy.deepcopy(F["claims"])
            plant(G["claims"])
            found = check(files["numbers"], files["main"], json.loads(files["json"]), G, args.allow_dirty, args.final)
            print(f"planted (facts): {name}: {'detected: ' + found[0][:90] if found else 'MISSED'}")
            if not found:
                missed.append(name)
        if missed:
            sys.exit(f"{len(missed)} planted mistakes missed")
        print(f"all {len(PLANTS) - skipped + len(FACT_PLANTS)} planted mistakes run were detected ({skipped} skipped)")


if __name__ == "__main__":
    main()
