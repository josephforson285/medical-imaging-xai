"""Write paper/numbers.tex: every result-dependent number in the paper's text as a macro (D2).

The text writes \\pn{key}; numbers.tex defines each key, and \\pn stops the LaTeX build with an error for
an undefined key. Values come from the committed result files (and, for the multiply-adds, from
src/models.py on a zero input, as the architecture table); scripts/check_paper_numbers.py recomputes
each one independently. Also written: paper/numbers.json (key -> value as typeset, the sources' SHA-256,
the code commit).

Usage: python scripts/paper_numbers.py [--out paper] [--force]
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models import CustomCNN, count_macs, count_params, resnet18  # noqa: E402

R = ROOT / "results"
SOURCES = {"split_counts": "data_checks/split_counts.json", "duplicates": "data_checks/duplicates.json",
           "lr_choice": "lr_runs/lr_choice.json", "analysis": "evaluation/analysis.json",
           "gradcam_summary": "gradcam/summary.json", "agreement": "a9/agreement.json", "a9_key": "a9/key.json",
           "a9_per_map": "a9/per_map.csv", "lr_job": "lr_runs/lr_runs.json",
           "confirmatory_job": "confirmatory/confirmatory.json", "evaluation_job": "evaluation/evaluation.json",
           "gradcam_job": "gradcam/gradcam.json",
           "logits": "evaluation/logits.npz"}
LR_TEX = {0.0001: "$10^{-4}$", 0.0003: "$3\\times10^{-4}$", 0.001: "$10^{-3}$"}


def short_paper():
    """Protocol A11 as the short paper computes it (scripts/short_paper.py, from the stored logits)."""
    spec = importlib.util.spec_from_file_location("_short_paper", ROOT / "scripts/short_paper.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def num(x, d):
    """As the tables: x rounded to d decimals, minus sign in math mode, -0.0 written as 0.0."""
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return f"${s}$" if s.startswith("-") else s


def signed(x, d):
    """As the tables, for differences: an explicit + for positive values."""
    s = f"{x:.{d}f}"
    if float(s) == 0:
        return "0." + "0" * d
    return f"${'+' if x > 0 else ''}{s}$"


def thin(n):
    return f"{n:,}".replace(",", "\\,")


def numbers():
    J = {k: json.loads((R / v).read_text()) for k, v in SOURCES.items() if v.endswith(".json")}
    sc, dup, lr, an, gs, ag, key = (J[k] for k in list(SOURCES)[:7])
    per_map = list(csv.DictReader((R / SOURCES["a9_per_map"]).read_text().splitlines()))
    N = {}
    for split in ("val", "test"):
        c = sc["splits"][split]["size_224"]
        N[f"data.{split}.share"] = f"{c['counts']['pneumonia'] / c['n']:.3f}"
    N["data.test.n"] = str(sc["splits"]["test"]["size_224"]["n"])
    ex, near = dup["exact_duplicates"], dup["near_duplicates"]
    assert ex["test_in_train"] == 0 and ex["test_in_val"] == 0, "the text says no test image has an exact duplicate"
    assert not near["test_vs_train"]["flagged_pairs"] and not near["test_vs_val"]["flagged_pairs"], \
        "the text says no test image has a near duplicate"
    assert dup["method"]["threshold"] == 0.98
    assert dup["exact_group_sizes"]["test"] == [2] * ex["within_test"], "the text calls the test copies pairs"
    N["dup.test_train_max"] = f"{near['test_vs_train']['best_rho_max']:.3f}"
    N["dup.test_val_max"] = f"{near['test_vs_val']['best_rho_max']:.3f}"
    N["dup.val_in_train"] = str(ex["val_in_train"])
    N["dup.within_test"] = str(ex["within_test"])
    N["lr.custom"] = LR_TEX[lr["models"]["custom"]["chosen_lr"]]
    N["lr.pretrained"] = LR_TEX[lr["models"]["resnet_pretrained"]["chosen_lr"]]
    N["lr.scratch"] = LR_TEX[lr["models"]["resnet_scratch"]["chosen_lr"]]
    cnn, res = CustomCNN(), resnet18(pretrained=False)
    assert an["cost"]["parameters"] == {"custom": count_params(cnn), "resnet18": count_params(res)}
    N["params.custom"] = thin(an["cost"]["parameters"]["custom"])
    N["params.resnet"] = thin(an["cost"]["parameters"]["resnet18"])
    N["macs.custom"] = f"{count_macs(cnn, (1, 224, 224)) / 1e9:.3f}"
    N["macs.resnet"] = f"{count_macs(res, (3, 224, 224)) / 1e9:.3f}"
    N["save.params"] = f"{100 * (1 - count_params(cnn) / count_params(res)):.0f}"
    N["save.macs"] = f"{100 * (1 - count_macs(cnn, (1, 224, 224)) / count_macs(res, (3, 224, 224))):.0f}"
    N["gc.uniform"] = f"{gs['settings']['uniform_border_share']:.4f}"
    N["a9.n_xrays"] = str(ag["n_xrays"])
    N["a9.n_maps"] = str(len(key["part2"]))
    N.update(results_numbers(an, gs, ag, per_map))
    N.update(valtest_numbers(an, sc))
    N.update(repro_numbers([J[k] for k in ("lr_job", "confirmatory_job", "evaluation_job", "gradcam_job")]))
    return N


def valtest_numbers(an, sc):
    """Validation against test at threshold (b) (protocol A11, item 5; rates in %)."""
    mod = short_paper()
    V, N = mod.validation_view(an), {}
    y, n = mod.wall_counts(an)
    N["vt.wall.any"], N["vt.wall.all"] = str(int((n[y == 0] > 0).sum())), str(int((n[y == 0] == len(an["runs"])).sum()))
    N["vt.wall.runs"] = str(len(an["runs"]))
    for split in ("val", "test"):
        r = [100 * q[f"fpr_{split}"] for q in V.values()]
        k = [p[split == "test"] for q in V.values() for p in q["flagged"]]
        N[f"vt.fpr.{split}.min"], N[f"vt.fpr.{split}.max"] = num(min(r), 1), num(max(r), 1)
        N[f"vt.fp.{split}.min"], N[f"vt.fp.{split}.max"] = str(min(k)), str(max(k))
        N[f"vt.n0.{split}"] = str(sc["splits"][split]["size_224"]["counts"]["normal"])
    assert N["vt.n0.val"] == str(V["C1"]["n0_val"])
    assert all(q["sens_val"] <= q["sens_test"] for q in V.values()), "text: sensitivity no higher on validation"
    assert all(q["auc_val"] > an["summaries"][c]["roc_auc"]["mean"] for c, q in V.items()), "text: AUC higher on validation"
    N["vt.auc.val.min"] = num(min(q["auc_val"] for q in V.values()), 4)
    return N


def repro_numbers(jobs):
    """Reproducibility section: protocol commit, the four study jobs' environment and GPU time."""
    from datetime import datetime
    N = {}
    out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%h %aI", "--", "docs/protocol.md"], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.split()
    assert len(out) == 2, "docs/protocol.md added in exactly one commit"
    commit, when = out[0], datetime.fromisoformat(out[1])
    t = lambda x: datetime.strptime(x, "%Y-%m-%dT%H:%M:%S%z")
    first = min(t(j["started"]) for j in jobs)
    assert when < first, "text: protocol committed before the first training job"
    N["repro.protocol.commit"], N["repro.protocol.date"] = commit, when.date().isoformat()
    N["repro.first_job.date"] = first.date().isoformat()
    envs = [(j["python"], j["torch"], j["torchvision"], j["cuda"], j["gpu"]) for j in jobs[:2]]
    envs += [tuple(j["environment"][k] for k in ("python", "torch", "torchvision", "cuda", "gpu")) for j in jobs[2:]]
    assert len(set(envs)) == 1 and envs[0][4] == "Tesla T4", "text: one environment for all four jobs"
    py, torch_v, tv, cuda, _ = envs[0]
    N["env.python"], N["env.torch"], N["env.torchvision"], N["env.cuda"] = py, torch_v.split("+")[0], tv.split("+")[0], cuda
    secs = sum((t(j["finished"]) - t(j["started"])).total_seconds() for j in jobs)
    N["repro.gpu.hours"] = f"{secs / 3600:.1f}"
    return N


def results_numbers(an, gs, ag, per_map):
    """Numbers of the Results section. Each verbal claim next to them is asserted here (and checked
    independently by scripts/check_paper_numbers.py)."""
    N, C = {}, ["C1", "C2", "R1", "R2", "S1"]
    sm, cmp, te, cost = an["summaries"], an["comparisons"], an["temperature_effect"], an["cost"]
    mean = {k: {c: sm[c][k]["mean"] for c in C} for k in sm["C1"]}
    lv95, lv99 = "0.95", str(1 - 0.05 / 6)

    # discrimination
    auc = mean["roc_auc"]
    assert min(auc, key=auc.get) == "C1" and max(auc, key=auc.get) == "R2", "text: lowest C1, highest R2"
    N["auc.c1"], N["auc.r2"] = num(auc["C1"], 4), num(auc["R2"], 4)
    a = cmp["roc_auc"]
    for pair, key in (("C1-R1", "c1_r1"), ("C1-S1", "c1_s1")):
        N[f"cmp.auc.{key}.est"] = signed(a[pair]["estimate"], 4)
        N[f"cmp.auc.{key}.lo"], N[f"cmp.auc.{key}.hi"] = (signed(v, 4) for v in a[pair]["intervals"][lv95])
    N["cmp.auc.r1_r2.hi99"] = signed(a["R1-R2"]["intervals"][lv99][1], 4)
    assert a["C1-R1"]["detectable"] and all(d < 0 for d in a["C1-R1"]["per_seed"]), "text: primary detectable, all negative"
    for pair in ("C2-R2", "C1-C2", "R1-R2", "S1-R1"):
        assert a[pair]["detectable"] and a[pair]["estimate"] < 0, f"text: {pair} detectable, first lower"
    ps = a["C1-S1"]["per_seed"]
    assert not a["C1-S1"]["detectable"] and min(ps) < 0 < max(ps), "text: C1-S1 not detectable, both signs"
    b = cmp["balanced_accuracy_b"]
    for pair in ("C2-R2", "C1-C2", "S1-R1"):
        assert b[pair]["detectable"] and b[pair]["estimate"] < 0, f"text: BA {pair} detectable, first lower"
    for pair in ("C1-R1", "R1-R2", "C1-S1"):
        lo, hi = b[pair]["intervals"][lv95]
        ps = b[pair]["per_seed"]
        assert not b[pair]["detectable"] and (lo > 0 or hi < 0) and min(ps) < 0 < max(ps), \
            f"text: BA {pair} excludes zero but seeds disagree"
    for k, key in (("sensitivity_b", "sens"), ("specificity_b", "spec")):
        N[f"{key}.min"], N[f"{key}.max"] = num(min(mean[k].values()), 4), num(max(mean[k].values()), 4)
    sd_tb = {c: sm[c]["threshold_b"]["sd"] for c in C}
    assert max(sd_tb, key=sd_tb.get) == "R1", "text: threshold (b) varied most for R1"
    N["tb.r1.sd"] = num(sd_tb["R1"], 3)
    for sd in (0, 1, 2):
        N[f"tb.r1_seed{sd}"] = num(an["runs"][f"R1_seed{sd}"]["fitted_on_validation"]["threshold_b"], 3)

    # calibration
    nll = mean["nll"]
    assert min(nll, key=nll.get) == "R2" and max(nll, key=nll.get) == "C1", "text: NLL lowest R2, highest C1"
    N["nll.r2"], N["nll.c1"] = num(nll["R2"], 4), num(nll["C1"], 4)
    T = mean["temperature"]
    assert min(T, key=T.get) == "C2" and max(T, key=T.get) == "C1", "text: T lowest C2, highest C1"
    N["temp.min"], N["temp.max"] = num(T["C2"], 3), num(T["C1"], 3)
    det = {(c, m) for c in C for m in ("nll", "brier") if te[c][m]["detectable"]}
    assert det == {("C1", "nll"), ("C1", "brier")} and te["C1"]["nll"]["estimate"] < 0 \
        and te["C1"]["brier"]["estimate"] < 0, "text: detectable only for C1, both fell"
    for m in ("nll", "brier"):
        N[f"ts.c1.{m}.est"] = signed(te["C1"][m]["estimate"], 4)
        N[f"ts.c1.{m}.lo"], N[f"ts.c1.{m}.hi"] = (signed(v, 4) for v in te["C1"][m]["intervals"][lv95])
        e, (lo, hi), ps = te["C2"][m]["estimate"], te["C2"][m]["intervals"][lv95], te["C2"][m]["per_seed"]
        assert e > 0 and lo > 0 and min(ps) < 0 < max(ps), "text: C2 rose, interval above 0, seeds differ"
        e, (lo, hi), ps = te["R1"][m]["estimate"], te["R1"][m]["intervals"][lv95], te["R1"][m]["per_seed"]
        assert e < 0 and hi < 0 and min(ps) < 0 < max(ps), "text: R1 fell, interval below 0, one seed other sign"
        for c in ("R2", "S1"):
            lo, hi = te[c][m]["intervals"][lv95]
            assert lo <= 0 <= hi, f"text: {c} interval includes zero"
    N["ece.ts.maxabs"] = num(max(abs(mean["ece_ts"][c] - mean["ece"][c]) for c in C), 4)

    # cost
    for dev in ("gpu", "cpu"):
        t = cost[f"inference_seconds_per_image_{dev}"]
        d = 3 if dev == "gpu" else 1
        N[f"{dev}.custom"], N[f"{dev}.resnet"] = num(1000 * t["custom"], d), num(1000 * t["resnet18"], d)
        N[f"save.{dev}"] = num(100 * (1 - t["custom"] / t["resnet18"]), 0)
    tr = {c: cost["training_seconds_per_epoch"][c]["mean"] for c in C}
    assert max(tr["C1"], tr["C2"]) < min(tr["R1"], tr["R2"], tr["S1"]), "text: custom CNN trains faster"
    N["train.min"], N["train.max"] = num(min(tr.values()), 2), num(max(tr.values()), 2)

    # Grad-CAM
    U = gs["settings"]["uniform_border_share"]
    runs = gs["settings"]["runs"]
    bs = {(r[:2], cl): gs["runs"][r]["border_share"][cl]["mean"] for r in runs for cl in ("pneumonia", "normal")}
    above = [k for k, v in bs.items() if v > U]
    assert above == [("S1", "pneumonia")], "text: only S1 pneumonia above uniform"
    rest = [v for k, v in bs.items() if k not in above]
    N["gc.border.s1_pneumonia"] = num(bs[("S1", "pneumonia")], 4)
    N["gc.border.min"], N["gc.border.max_other"] = num(min(rest), 4), num(max(rest), 4)
    for m in ("C1", "R1", "R2", "S1"):
        assert bs[(m, "pneumonia")] > bs[(m, "normal")], f"text: {m} higher for pneumonia"
    assert bs[("C2", "pneumonia")] < bs[("C2", "normal")], "text: C2 lower for pneumonia"
    sim = {r[:2]: gs["runs"][r]["similarity"] for r in runs}
    for sub, pre in (("all", "rnd"), ("displayed", "rnd.disp")):
        s1 = {m: v[0][sub]["median"] for m, v in sim.items()}
        assert max(s1, key=s1.get) == "R2", "text: R2 named apart at step 1"
        others = [v for m, v in s1.items() if m != "R2"]
        later = [st[sub]["median"] for v in sim.values() for st in v[1:]]
        if sub == "all":
            N[f"{pre}.r2.step1"] = num(s1["R2"], 3)
            N[f"{pre}.step1.min_other"], N[f"{pre}.step1.max_other"] = num(min(others), 3), num(max(others), 3)
            N[f"{pre}.later.min"], N[f"{pre}.later.max"] = num(min(later), 3), num(max(later), 3)
        assert max(others) < s1["R2"], "text: R2's step-1 median outside the others' range"
    N["rnd.c1.undef1"] = str(sim["C1"][0]["all"]["n_undefined"])
    other = {(m, st["step"]): st["all"]["n_undefined"] for m, v in sim.items() for st in v if st["all"]["n_undefined"]}
    other.pop(("C1", 1))
    assert {m for m, _ in other} <= {"C1", "C2"}, "text: no undefined values for ResNet18"
    N["rnd.undef.other"] = str(sum(other.values()))

    # visual check
    P = ag["pairs"]["joseph|claude"]
    for part in ("part1", "part2"):
        for q in ("marker", "device"):
            d, k = P[part][q], f"a9.p{part[-1]}.{q}"
            N[f"{k}.kappa"] = num(d["kappa"], 3)
            N[f"{k}.kappa_lo"], N[f"{k}.kappa_hi"] = (num(v, 3) for v in d["kappa_interval"])
            N[f"{k}.po"] = num(d["p_o"], 3)
    N["a9.p2.marker.pe"] = num(P["part2"]["marker"]["p_e"], 3)
    N["a9.p2.device.boot_undef"] = str(P["part2"]["device"]["boot_kappa_undefined"])
    A = ag["answers"]
    N["a9.p2.marker.yes_r1"] = str(A["joseph"]["part2"]["marker"]["yes"])
    N["a9.p2.marker.yes_r2"] = str(A["claude"]["part2"]["marker"]["yes"])
    for r, key in (("joseph", "r1"), ("claude", "r2")):
        N[f"a9.unclear.{key}"] = str(sum(A[r][p][q]["unclear"] for p in ("part1", "part2") for q in ("marker", "device")))
    t = P["part1"]["marker"]["table"]          # rows rater 1, columns rater 2: yes, no, unclear
    N["a9.p1.marker.disagree"] = str(sum(t[i][j] for i in range(3) for j in range(3) if i != j))
    N["a9.p1.marker.no_unclear"] = str(t[1][2])
    for q in ("device", "marker"):
        both = [m for m in per_map if m[f"joseph_{q}"] == "yes" and m[f"claude_{q}"] == "yes"]
        N[f"a9.both.{q}"] = str(len(both))
        N[f"a9.both.{q}.xrays"] = str(len({m["test_index"] for m in both}))
        cells = {(m["run"][:2], m["cell"]) for m in both}
        if q == "device":
            assert {c for _, c in cells} <= {"TP", "FN"} and {r for r, c in cells if c == "TP"} == {"C1", "C2", "R1", "R2"} \
                and {r for r, c in cells if c == "FN"} == {"S1"}, "text: device maps TP of C1, C2, R1, R2; FN of S1"
            N["a9.both.device.tp"] = str(sum(m["cell"] == "TP" for m in both))
            N["a9.both.device.fn"] = str(sum(m["cell"] == "FN" for m in both))
        else:
            assert {c for _, c in cells} <= {"TN", "FP"} and {r for r, c in cells if c == "TN"} == {"C1", "R1", "R2"} \
                and {r for r, c in cells if c == "FP"} == {"S1"}, "text: marker maps TN of C1, R1, R2; FP of S1"
            N["a9.both.marker.tn"] = str(sum(m["cell"] == "TN" for m in both))
            N["a9.both.marker.fp"] = str(sum(m["cell"] == "FP" for m in both))
    assert N["a9.both.marker.fp"] == "1", "text: 'false positive' (singular)"
    area = sorted(float(m["r_area"]) for m in per_map)
    N["a9.r_area.median"] = num(float(np.median(area)), 3)
    N["a9.r_area.min"], N["a9.r_area.max"] = num(area[0], 3), num(area[-1], 3)
    N["a9.r_touch"] = str(sum(m["r_touches_border"] == "1" for m in per_map))
    return N


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "paper"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if (out / "numbers.tex").exists() and not args.force:
        raise SystemExit(f"{out / 'numbers.tex'} exists; use --force to replace it")
    N = numbers()
    lines = ["% generated by scripts/paper_numbers.py; do not edit by hand",
             "\\makeatletter",
             "\\newcommand{\\pn}[1]{\\@ifundefined{pn@#1}{\\PackageError{numbers}{undefined number key #1}{}"
             "\\textbf{??}}{\\@nameuse{pn@#1}}}"]
    lines += [f"\\@namedef{{pn@{k}}}{{{v}}}" for k, v in sorted(N.items())]
    lines += ["\\makeatother", ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.tex").write_text("\n".join(lines))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "scripts/paper_numbers.py",
                            "scripts/short_paper.py", "src/", "results/"],
                           cwd=ROOT, capture_output=True, text=True).stdout.strip() != ""
    record = {"code_commit": commit, "dirty": dirty, "numbers": dict(sorted(N.items())),
              "sources": {k: {"path": f"results/{v}", "sha256": hashlib.sha256((R / v).read_bytes()).hexdigest()}
                          for k, v in SOURCES.items()}}
    (out / "numbers.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {len(N)} numbers to {out / 'numbers.tex'}")


if __name__ == "__main__":
    main()
