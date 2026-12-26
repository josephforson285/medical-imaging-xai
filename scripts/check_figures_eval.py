"""Check the ROC and reliability figures (scripts/figures_eval.py) independently.

Recomputed here, without src/ or scripts/figures_eval.py: every ROC vertex (scikit-learn roc_curve,
all thresholds kept) and ROC-AUC (roc_auc_score); threshold (b) by brute force over A7's candidates
and the temperature by scipy.optimize (both from scripts/check_paper_tables.py, loaded by file path);
the operating points (confusion_matrix); the 15 bins (floor(15 p), the last bin closed) with their
counts, mean predicted probability and observed share of pneumonia, before and after temperature
scaling. Also checked: the inputs are the committed logits.npz and analysis.json; the run order; the
SHA-256 of every figure file; the PNG size (6.0 in at 300 dpi); the PDFs carry no creation date.
What is drawn (the generator reads it back from the figures' artists): every line and bar set in the
panel of its configuration, in its seed's colour, line style and marker, with the recomputed data;
threshold (a) open, (b) filled; count bars under their diagram; the legend's seed entries.
--rerun also regenerates the figures in a temporary folder and compares their SHA-256 and drawn data.
--logits/--analysis with --allow-dry-run check a dry run on fake logits.

Usage: python scripts/check_figures_eval.py [--figures results/figures] [--rerun] [--planted]
       [--allow-dry-run --logits F --analysis F]
Exit code 1 on any problem.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import expit
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ["C1", "C2", "R1", "R2", "S1"]
RUNS = [f"{c}_seed{s}" for c in CONFIGS for s in (0, 1, 2)]
FIGS = [f"{n}.{e}" for n in ("eval_roc", "eval_reliability", "eval_reliability_ts") for e in ("pdf", "png")]
PALETTE = ["#257de0", "#f47230", "#00b894"]    # seeds 0, 1, 2: written out here, not read from the generator
LINESTYLES = ["-", "--", ":"]
MARKERS = ["o", "s", "^"]
BAR_W = 1 / 15 / 3.4
LOGITS = ROOT / "results/evaluation/logits.npz"
ANALYSIS = ROOT / "results/evaluation/analysis.json"


def load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bins15(y, p):
    b = np.minimum((p * 15).astype(int), 14)
    count = [int((b == k).sum()) for k in range(15)]
    mean_p = [float(p[b == k].mean()) if count[k] else None for k in range(15)]
    share = [float(y[b == k].mean()) if count[k] else None for k in range(15)]
    return count, mean_p, share


def facts(LOGITS=LOGITS, ANALYSIS=ANALYSIS):
    cpt = load_by_path("check_paper_tables", ROOT / "scripts/check_paper_tables.py")
    L = np.load(LOGITS)
    yv, yt = L["val_labels"].astype(int), L["test_labels"].astype(int)
    A = json.loads(ANALYSIS.read_text())
    F = {"sha": {"logits": sha256(LOGITS), "analysis": sha256(ANALYSIS)},
         "analysis_logits": A["inputs"]["logits"]["sha256"], "runs": {}}
    for run in RUNS:
        zv, zt = L[f"{run}_val"].astype(np.float64), L[f"{run}_test"].astype(np.float64)
        fpr, tpr, _ = roc_curve(yt, zt, drop_intermediate=False)
        tb, T = cpt.youden(yv, zv), cpt.temperature(yv, zv)
        ops = {}
        for key, t in (("a", 0.0), ("b", tb)):
            tn, fp, fn, tp = confusion_matrix(yt, (zt >= t).astype(int), labels=[0, 1]).ravel()
            ops[key] = {"threshold": t, "fpr": fp / (fp + tn), "tpr": tp / (tp + fn)}
        F["runs"][run] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": roc_auc_score(yt, zt), "ops": ops,
                          "T_refit": T, "T_stored": A["runs"][run]["fitted_on_validation"]["temperature"],
                          "reliability": bins15(yt, expit(zt))}
        F["runs"][run]["T_bins"] = (lambda T_, z=zt: bins15(yt, expit(z / T_)))
    return F


def check(rec, F, figdir, allow_dry_run=False):
    problems = []
    bad = problems.append

    def close(a, b, tol, where):
        if a is None or b is None:
            if a is not b:
                bad(f"{where}: {a} vs {b}")
        elif abs(a - b) > tol:
            bad(f"{where}: {a} vs {b}")

    if rec["inputs"]["logits"]["sha256"] != F["sha"]["logits"] or \
            rec["inputs"]["analysis"]["sha256"] != F["sha"]["analysis"]:
        bad("inputs: not the logits.npz and analysis.json checked against")
    if F["analysis_logits"] != F["sha"]["logits"]:
        bad("analysis.json was not computed from that logits.npz")
    if (rec["dry_run"] or str(rec["code_commit"]).endswith("+dirty")) and not allow_dry_run:
        bad(f"made by a dry run or from a dirty tree ({rec['code_commit']})")
    if list(rec["runs"]) != RUNS:
        bad("runs missing or out of order")
        return problems
    if sorted(rec["figures"]) != sorted(FIGS):
        bad(f"figure list {sorted(rec['figures'])}")
    for n in FIGS:
        p = figdir / n
        if not p.exists() or sha256(p) != rec["figures"].get(n):
            bad(f"{n}: missing or SHA-256 differs from the record")
            continue
        if n.endswith(".png"):
            w, h = Image.open(p).size
            if w != 1800:
                bad(f"{n}: width {w} px, not 6.0 in at 300 dpi")
        elif b"CreationDate" in p.read_bytes():
            bad(f"{n}: carries a creation date")

    for run in RUNS:
        r, f = rec["runs"][run], F["runs"][run]
        if r["roc"]["fpr"] != f["fpr"] or r["roc"]["tpr"] != f["tpr"]:
            bad(f"{run}: ROC vertices differ from roc_curve")
        close(r["roc_auc"], f["auc"], 1e-12, f"{run} ROC-AUC")
        for key in ("a", "b"):
            for k in ("threshold", "fpr", "tpr"):
                close(r["operating_points"][key][k], f["ops"][key][k], 1e-12, f"{run} operating point {key} {k}")
        if r["temperature"] != f["T_stored"] or abs(r["temperature"] / f["T_refit"] - 1) > 1e-6:
            bad(f"{run}: temperature {r['temperature']} (stored {f['T_stored']}, refitted {f['T_refit']})")
        for key, ref in (("reliability", f["reliability"]), ("reliability_ts", f["T_bins"](r["temperature"]))):
            count, mean_p, share = ref
            if r[key]["count"] != count:
                bad(f"{run} {key}: counts {r[key]['count']} vs {count}")
                continue
            for i in range(15):
                close(r[key]["mean_p"][i], mean_p[i], 1e-12, f"{run} {key} bin {i} mean p")
                close(r[key]["share_pos"][i], share[i], 1e-12, f"{run} {key} bin {i} share")
    return problems


def check_drawn(rec, F):
    """The figures' artists, as recorded by the generator: panel, colour, style and data of every line
    and bar set, against the recomputation; the legend's seed entries."""
    problems = []
    bad = problems.append
    D = rec.get("drawn", {})
    if sorted(D) != ["eval_reliability", "eval_reliability_ts", "eval_roc"]:
        return [f"drawn: figures {sorted(D)}"]

    def same(a, b, tol=1e-12):
        return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b))

    for fig, d in D.items():
        lines = {}
        for ln in d["lines"]:
            if ln["gid"] in lines:
                bad(f"{fig}: {ln['gid']} drawn twice")
            lines[ln["gid"]] = ln
        bars = {b["gid"]: b for b in d["bars"]}
        kinds = ["roc", "op_a", "op_b"] if fig == "eval_roc" else ["bins"]
        if sorted(lines) != sorted(f"{r}:{k}" for r in RUNS for k in kinds):
            bad(f"{fig}: tagged lines {len(lines)}, not every run and element once")
            continue
        if fig != "eval_roc" and sorted(bars) != sorted(f"{r}:count" for r in RUNS):
            bad(f"{fig}: bar sets")
            continue
        panels = {}
        for run in RUNS:
            c, s = run[:2], int(run[-1])
            f = F["runs"][run]
            for k in kinds:
                ln = lines[f"{run}:{k}"]
                panels.setdefault(c, set()).add(ln["axes"])
                if not ln["title"].startswith(f"{c}:"):
                    bad(f"{fig} {run} {k}: drawn in panel {ln['title']!r}")
                col = ln["edgecolour"] if k.startswith("op_") else ln["colour"]
                if col != PALETTE[s]:
                    bad(f"{fig} {run} {k}: colour {col}")
                if k in ("roc", "bins") and ln["linestyle"] != LINESTYLES[s]:
                    bad(f"{fig} {run} {k}: line style {ln['linestyle']!r}")
                if k != "roc" and ln["marker"] != MARKERS[s]:
                    bad(f"{fig} {run} {k}: marker {ln['marker']!r}")
                if k == "roc" and not (ln["x"] == f["fpr"] and ln["y"] == f["tpr"]):
                    bad(f"{fig} {run}: drawn ROC curve differs from roc_curve")
                if k.startswith("op_"):
                    op = f["ops"][k[-1]]
                    if not (same(ln["x"], [op["fpr"]]) and same(ln["y"], [op["tpr"]])):
                        bad(f"{fig} {run}: drawn operating point {k[-1]} at {ln['x']}, {ln['y']}")
                    face = "#ffffff" if k == "op_a" else PALETTE[s]
                    if ln["facecolour"] != face:
                        bad(f"{fig} {run} {k}: fill {ln['facecolour']}")
                if k == "bins":
                    count, mean_p, share = f["reliability"] if fig == "eval_reliability" else f["T_bins"](f["T_stored"])
                    keep = [i for i in range(15) if count[i]]
                    if not (same(ln["x"], [mean_p[i] for i in keep]) and same(ln["y"], [share[i] for i in keep])):
                        bad(f"{fig} {run}: drawn reliability points differ")
                    b = bars[f"{run}:count"]
                    if b["axes"] != ln["axes"] + 1 or b["colour"] != PALETTE[s]:
                        bad(f"{fig} {run}: count bars in axes {b['axes']} or colour {b['colour']}")
                    if not (b["height"] == [float(count[i]) for i in keep]
                            and same(b["x"], [(i + 0.5) / 15 + (s - 1) * BAR_W for i in keep])):
                        bad(f"{fig} {run}: drawn bin counts differ")
        if any(len(v) != 1 for v in panels.values()) or len({min(v) for v in panels.values()}) != 5:
            bad(f"{fig}: a configuration spread over panels, or two in one panel")
        lg = d["legend"][:3]
        if [(e["label"], e["colour"], e["marker"], e["linestyle"]) for e in lg] != \
                [(f"seed {s}", PALETTE[s], MARKERS[s], LINESTYLES[s]) for s in (0, 1, 2)]:
            bad(f"{fig}: legend seed entries {lg}")
    return problems


def plants(rec):
    out = []

    def plant(name, fn):
        r = copy.deepcopy(rec)
        fn(r)
        out.append((name, r))

    plant("seed curves swapped", lambda r: r["runs"]["R1_seed0"].update(roc=r["runs"]["R1_seed1"]["roc"]))
    plant("vertex dropped", lambda r: [r["runs"]["C1_seed2"]["roc"][k].pop(5) for k in ("fpr", "tpr")])
    plant("AUC of another run", lambda r: r["runs"]["S1_seed0"].update(roc_auc=r["runs"]["S1_seed1"]["roc_auc"]))
    plant("threshold (b) drawn at (a)",
          lambda r: r["runs"]["C2_seed1"]["operating_points"].update(b=r["runs"]["C2_seed1"]["operating_points"]["a"]))
    plant("operating point axes swapped", lambda r: r["runs"]["R2_seed2"]["operating_points"]["b"].update(
        fpr=r["runs"]["R2_seed2"]["operating_points"]["b"]["tpr"], tpr=r["runs"]["R2_seed2"]["operating_points"]["b"]["fpr"]))
    plant("temperature inverted", lambda r: r["runs"]["C1_seed0"].update(temperature=1 / r["runs"]["C1_seed0"]["temperature"]))
    plant("bin count moved", lambda r: r["runs"]["C1_seed1"]["reliability"]["count"].__setitem__(
        0, r["runs"]["C1_seed1"]["reliability"]["count"][0] - 1) or r["runs"]["C1_seed1"]["reliability"]["count"].__setitem__(
        1, r["runs"]["C1_seed1"]["reliability"]["count"][1] + 1))
    plant("before and after scaling swapped", lambda r: r["runs"]["R1_seed2"].update(
        reliability=r["runs"]["R1_seed2"]["reliability_ts"], reliability_ts=r["runs"]["R1_seed2"]["reliability"]))
    plant("share of the wrong class", lambda r: r["runs"]["S1_seed2"]["reliability"].update(
        share_pos=[None if v is None else 1 - v for v in r["runs"]["S1_seed2"]["reliability"]["share_pos"]]))
    plant("mean p shifted", lambda r: r["runs"]["R2_seed0"]["reliability_ts"]["mean_p"].__setitem__(
        14, r["runs"]["R2_seed0"]["reliability_ts"]["mean_p"][14] + 1e-6))
    plant("figure hash", lambda r: r["figures"].update({"eval_roc.png": "0" * 64}))
    plant("dry run", lambda r: r.update(dry_run=True))
    plant("input hash", lambda r: r["inputs"]["logits"].update(sha256="1" * 64))
    plant("run dropped", lambda r: r["runs"].pop("C2_seed2"))

    def line(r, fig, gid):
        return next(x for x in r["drawn"][fig]["lines"] if x["gid"] == gid)
    plant("drawn colour of another seed", lambda r: line(r, "eval_roc", "R1_seed1:roc").update(colour=PALETTE[2]))
    plant("drawn in the wrong panel", lambda r: line(r, "eval_reliability", "C2_seed0:bins").update(
        axes=line(r, "eval_reliability", "C1_seed0:bins")["axes"], title=line(r, "eval_reliability", "C1_seed0:bins")["title"]))
    plant("drawn curve of another seed", lambda r: line(r, "eval_roc", "S1_seed2:roc").update(
        x=line(r, "eval_roc", "S1_seed1:roc")["x"], y=line(r, "eval_roc", "S1_seed1:roc")["y"]))
    plant("drawn threshold (a) filled", lambda r: line(r, "eval_roc", "C1_seed0:op_a").update(facecolour=PALETTE[0]))
    plant("drawn before-scaling points after scaling", lambda r: line(r, "eval_reliability_ts", "R2_seed1:bins").update(
        x=line(r, "eval_reliability", "R2_seed1:bins")["x"], y=line(r, "eval_reliability", "R2_seed1:bins")["y"]))
    plant("drawn count bars of another seed", lambda r: next(b for b in r["drawn"]["eval_reliability"]["bars"]
                                                             if b["gid"] == "C2_seed0:count").update(
        height=next(b for b in r["drawn"]["eval_reliability"]["bars"] if b["gid"] == "C2_seed1:count")["height"]))
    plant("legend seeds swapped", lambda r: r["drawn"]["eval_roc"]["legend"].__setitem__(
        slice(0, 2), r["drawn"]["eval_roc"]["legend"][1::-1]))
    plant("drawn line style", lambda r: line(r, "eval_reliability", "S1_seed2:bins").update(linestyle="-"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", default=str(ROOT / "results/figures"))
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--allow-dry-run", action="store_true")
    ap.add_argument("--logits", default=str(LOGITS), help="dry runs only: fake logits")
    ap.add_argument("--analysis", default=str(ANALYSIS), help="dry runs only: its analysis.json")
    args = ap.parse_args(argv)
    figdir = Path(args.figures)
    rec = json.loads((figdir / "eval_figures.json").read_text())
    if (Path(args.logits).resolve(), Path(args.analysis).resolve()) != (LOGITS, ANALYSIS) and not args.allow_dry_run:
        sys.exit("other inputs than the committed ones need --allow-dry-run")
    F = facts(Path(args.logits), Path(args.analysis))
    problems = check(rec, F, figdir, args.allow_dry_run) + check_drawn(rec, F)
    if args.rerun and not problems:
        with tempfile.TemporaryDirectory() as d:
            res = subprocess.run([sys.executable, str(ROOT / "scripts/figures_eval.py"), "--out", d, "--dry-run",
                                  "--logits", args.logits, "--analysis", args.analysis],
                                 cwd=ROOT, capture_output=True, text=True)
            if res.returncode:
                problems.append(f"rerun failed: {res.stderr.strip()[-200:]}")
            else:
                again = json.loads((Path(d) / "eval_figures.json").read_text())
                for n in FIGS:
                    if again["figures"][n] != rec["figures"][n]:
                        problems.append(f"rerun: {n} differs from the recorded file")
                if again["runs"] != rec["runs"] or again["drawn"] != rec["drawn"]:
                    problems.append("rerun: plotted values differ")
    print("\n".join(problems) if problems else
          "figures OK: every plotted value agrees with the independent recomputation"
          + (", and a rerun reproduces every file" if args.rerun else ""))
    if problems:
        sys.exit(1)
    if args.planted:
        missed = []
        for name, r in plants(rec):
            found = check(r, F, figdir, args.allow_dry_run) + check_drawn(r, F)
            print(f"planted: {name}: {'detected: ' + found[0][:80] if found else 'MISSED'}")
            if not found:
                missed.append(name)
        if missed:
            sys.exit(f"{len(missed)} planted mistakes missed")
        print(f"all {len(plants(rec))} planted mistakes detected")


if __name__ == "__main__":
    main()
