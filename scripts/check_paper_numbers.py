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
- visual-check counts: the committed A9 key (distinct X-rays of part 1; maps of part 2).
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
           "gradcam_summary": "gradcam/summary.json", "agreement": "a9/agreement.json", "a9_key": "a9/key.json"}
PN_DEF = ("\\newcommand{\\pn}[1]{\\@ifundefined{pn@#1}{\\PackageError{numbers}{undefined number key #1}{}"
          "\\textbf{??}}{\\@nameuse{pn@#1}}}")

# Numbers typed by hand in main.tex: (pattern, times or None for any, reason). Patterns are regexes.
ALLOWED = [
    (r"\\jmlryear\{2026\}", 1, "template field: year"),
    (r"224\\times224", 3, "image size of the data set"),
    (r"CC BY 4\.0", 1, "licence name"),
    (r"9:1", 1, "MedMNIST's split ratio, cited"),
    (r"64\\times64", 1, "duplicate-check resolution (A1)"),
    (r"averages 3 or 4 pixels", 1, "Pillow BOX at scale 3.5 (checked in this script)"),
    (r"\\rho\\ge 0\.98", 1, "duplicate threshold (A1); also asserted against duplicates.json"),
    (r"seeds 0, 1 and 2 \(15 runs\)", 1, "design: seeds and run count"),
    (r"IMAGENET1K\\_V1", None, "weights name"),
    (r"ResNet18", None, "model name"),
    (r"\b[CRS][12]\b", None, "configuration names"),
    (r"A1--A9", 1, "amendment range"),
    (r"3\\times3", 1, "kernel size (A3)"),
    (r"2\\times2", 1, "pool size (A3)"),
    (r"stages 2--6", 1, "architecture (A3)"),
    (r"widths 16 to 256", 1, "architecture (A3)"),
    (r"7\\times7", 2, "feature-map size (A3; torchvision)"),
    (r"\[0,1\]", 1, "pixel scaling"),
    (r"batch size 64, a\s+limit of 100 epochs", 1, "training settings (Doerrich et al.)"),
    (r"weight decay 0\.01", 1, "training setting (A6)"),
    (r"over 100\s+epochs", 1, "cosine T_max (A6)"),
    (r"for 10 epochs", 1, "patience (A6)"),
    (r"\\\{10\^\{-4\}, 3\\times10\^\{-4\},\s*10\^\{-3\}\\\}", 1, "learning-rate grid"),
    (r"seed 100", 1, "learning-rate run seed"),
    (r"\\pm10\^\\circ", 1, "augmentation (A2)"),
    (r"5\\,\\%", 1, "augmentation (A2)"),
    (r"0\.95--1\.05", 1, "augmentation (A2)"),
    (r"\\pm10\$\\,\\%", 1, "augmentation (A2)"),
    (r"NVIDIA T4", 1, "GPU name"),
    (r"\$t=0\$", 1, "threshold (a)"),
    (r"probability 0\.5", 1, "sigmoid(0)"),
    (r"\$-1\$", 1, "Youden's J"),
    (r"closest to 0\.", 1, "tie rule (A7)"),
    (r"2,000 resamples", 1, "bootstrap size (A7)"),
    (r"2,000 bootstrap", 1, "bootstrap size (A9)"),
    (r"95\\,\\%", None, "interval level"),
    (r"99\.17\\,\\%", 1, "100(1 - 0.05/6), checked below"),
    (r"2\\times0\.5\^3=0\.25", 1, "arithmetic, checked below"),
    (r"15 equal-width", 1, "ECE bins (A7)"),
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

    F["gc.uniform"] = f"{1 - (180 / 224) ** 2:.4f}"

    key = json.loads((R / "a9/key.json").read_text())
    F["a9.n_xrays"] = str(len({e["test_index"] for e in key["part1"]}))
    F["a9.n_maps"] = str(len(key["part2"]))
    F["a9.part2_xrays_in_part1"] = {e["test_index"] for e in key["part2"]} <= {e["test_index"] for e in key["part1"]}
    F["a9.part1_distinct"] = len(key["part1"]) == len({e["test_index"] for e in key["part1"]})

    F["dup_json"] = json.loads((R / "data_checks/duplicates.json").read_text())
    return F


KEYS = ["a9.n_maps", "a9.n_xrays", "data.test.n", "data.test.share", "data.val.share", "dup.test_train_max",
        "dup.test_val_max", "dup.val_in_train", "dup.within_test", "gc.uniform", "lr.custom", "lr.pretrained",
        "lr.scratch", "macs.custom", "macs.resnet", "params.custom", "params.resnet"]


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
    if sorted(defs) != KEYS:
        bad(f"numbers.tex: keys {sorted(defs)} differ from {KEYS}")
    for k in KEYS:
        if k in defs and defs[k] != F[k]:
            bad(f"numbers.tex: {k} = {defs[k]!r}, recomputed {F[k]!r}")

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
        shown = subprocess.run(["git", "show", f"{record.get('code_commit')}:scripts/paper_numbers.py"], cwd=ROOT,
                               capture_output=True)
        if shown.returncode or shown.stdout != (ROOT / "scripts/paper_numbers.py").read_bytes():
            bad("numbers.json: the generator at code_commit differs from the current one")

    # main.tex: keys used, hand-typed numbers, TODOs
    text = strip_comments(main_tex)
    used = set(re.findall(r"\\pn\{([^}]*)\}", text))
    if used != set(defs):
        bad(f"main.tex: keys used {sorted(used)} differ from keys defined {sorted(defs)}")
    if final and "\\TODO" in text:
        bad("main.tex: \\TODO markers remain")
    rest = re.sub(r"\\TODO\{[^{}]*(\{[^{}]*\}[^{}]*)*\}", " ", text)
    rest = re.sub(r"\\newcommand\{\\TODO\}\[1\]\{.*\}", " ", rest)
    rest = re.sub(r"\\(pn|input|label|ref|citep|citet|cite)\{[^}]*\}", " ", rest)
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
    ("result typed beside a macro", "main", "\\pn{dup.test_val_max} (to validation)",
     "\\pn{dup.test_val_max} (to validation; 0.911)"),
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
          f"numbers OK: {len(KEYS)} values agree with the independent recomputation; no number typed by hand "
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
        print(f"all {len(PLANTS) - skipped} planted mistakes run were detected ({skipped} skipped)")


if __name__ == "__main__":
    main()
