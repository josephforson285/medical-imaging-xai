"""Check the protocol's 'Record: Grad-CAM (Section 8, A8)' against the result files, independently of
scripts/record_gradcam.py.

Tables: every cell is parsed and compared with the JSON value (tolerance half a unit in the last shown
decimal; the number of decimals as stated); rows complete and in order. Prose: each stated number or
commit is recomputed here (from the JSON files, git, a rerun of scripts/check_gradcam_summary.py and a
regeneration of summary_arrays.npz in a temporary folder).

Usage: python scripts/check_record_gradcam.py [--protocol docs/protocol.md] [--planted]
  --planted  plant 20 mistakes in copies of the record's text, one at a time; each must be detected
Exit code 1 on any problem.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RG = ROOT / "results/gradcam"
ORDER = ["C1_seed0", "C2_seed0", "R1_seed0", "R2_seed0", "S1_seed0"]
HEADING = "### Record: Grad-CAM (Section 8, A8;"
CHECK_SCRIPTS = ("scripts/check_gradcam_summary.py", "scripts/record_gradcam.py", "scripts/check_record_gradcam.py")


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def section(text):
    assert text.count("### Record: Grad-CAM") == 1, "record heading not found exactly once"
    start = text.index(HEADING)
    return text[start:text.index("\n---\n", start)]


def job_code(G):
    files = git("ls-tree", "-r", "--name-only", G["commit"], "--", "scripts/analyse_gradcam.py", "src/").split()
    assert "scripts/analyse_gradcam.py" in files and "src/gradcam.py" in files, "job commit file list"
    return files


def facts():
    """Everything the record is checked against, computed once."""
    S = json.loads((RG / "summary.json").read_text())
    G = json.loads((RG / "gradcam.json").read_text())
    L = json.loads((RG / "laptop_reinit_hashes.json").read_text())
    out = subprocess.run([sys.executable, "-I", str(ROOT / "scripts/check_gradcam_summary.py"), "--planted"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    n_values = int(re.search(r"all checks passed; (\d+) values compared", out).group(1))
    n_planted = int(re.search(r"all (\d+) planted mistakes detected", out).group(1))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-I", str(ROOT / "scripts/analyse_gradcam.py"), str(RG / "gradcam.npz"),
                        str(ROOT / "results/evaluation/logits.npz"), str(ROOT / "results/evaluation/analysis.json"),
                        tmp], cwd=ROOT, capture_output=True, check=True)
        arrays_sha = hashlib.sha256((Path(tmp) / "summary_arrays.npz").read_bytes()).hexdigest()
    return {"S": S, "G": G, "L": L, "n_values": n_values, "n_planted": n_planted, "arrays_sha": arrays_sha,
            "arrays_tracked": git("ls-files", "results/gradcam/summary_arrays.npz") != "",
            "out_commit": git("log", "-1", "--format=%H", "--", "results/gradcam/gradcam.npz"),
            # the analysis code = the files of scripts/analyse_gradcam.py and src/ present at the job's commit
            "code_last": git("log", "-1", "--format=%H", "--", *job_code(G)),
            "code_changed_since_job": git("diff", "--stat", G["commit"], "HEAD", "--", *job_code(G)),
            "scripts_commit": git("log", "-1", "--format=%H", "--", *CHECK_SCRIPTS),
            "tests": (RG / "kaggle_tests.txt").read_text(),
            "fig": json.loads((ROOT / "results/figures/gradcam_figures.json").read_text()),
            "fig_commit": git("log", "-1", "--format=%H", "--", "scripts/figures_gradcam.py"),
            "fig_planted": int(re.search(r"all (\d+) planted mistakes detected", subprocess.run(
                [sys.executable, "-I", str(ROOT / "scripts/check_figures_gradcam.py"), "--planted"], cwd=ROOT,
                capture_output=True, text=True, check=True).stdout).group(1))}


def check(sec, F):
    S, G, L = F["S"], F["G"], F["L"]
    problems = []
    bad = problems.append

    def num(cell, truth, decimals, where):
        cell = cell.strip()
        if truth is None:
            if cell != "undefined":
                bad(f"{where}: {cell!r} should be undefined")
            return
        m = re.fullmatch(r"-?\d+\.(\d+)", cell)
        if not m or len(m.group(1)) != decimals:
            bad(f"{where}: {cell!r} not a number with {decimals} decimals")
            return
        if abs(float(cell) - truth) > 0.5 * 10 ** -decimals + 1e-12:
            bad(f"{where}: {cell} vs true {truth}")

    def integer(cell, truth, where):
        if cell.strip() != str(truth):
            bad(f"{where}: {cell.strip()!r} vs {truth}")

    def table(header_start):
        lines = sec.splitlines()
        hits = [k for k, l in enumerate(lines) if l.startswith(header_start)]
        if len(hits) != 1:
            bad(f"table {header_start!r} found {len(hits)} times")
            return []
        rows = []
        for l in lines[hits[0] + 2:]:
            if not l.startswith("|"):
                break
            rows.append([c.strip() for c in l.strip().strip("|").split("|")])
        return rows

    def claim(pattern, *truths):
        m = re.search(pattern, sec)
        if not m:
            bad(f"claim not found: {pattern}")
            return
        for g, t in zip(m.groups(), truths):
            if callable(t):
                if not t(g):
                    bad(f"claim {pattern}: {g!r} fails its check")
            elif g != str(t):
                bad(f"claim {pattern}: {g!r} vs {t!r}")

    def prefix_of(full, n=7):
        return lambda g: len(g) >= n and full.startswith(g)

    names = {r: r[:2] for r in ORDER}
    if S["settings"]["runs"] != ORDER:
        bad("run order")

    # table 1: cells and displayed images
    rows = table("| Model | t_b")
    if [r[0] for r in rows] != [names[r] for r in ORDER]:
        bad(f"table 1 rows {[r[0] for r in rows]}")
    for row, r in zip(rows, ORDER):
        s = S["runs"][r]
        if len(row) != 8:
            bad(f"t1 {r}: {len(row)} columns")
            continue
        num(row[1], G["threshold_b"][r], 3, f"t1 {r} t_b")
        for j, c in enumerate(["TP", "TN", "FP", "FN"]):
            integer(row[2 + j], s["cells"][c], f"t1 {r} {c}")
        integer(row[6], sum(len(v) for v in s["displayed"].values()), f"t1 {r} displayed")
        num(row[7], G["trained_check"][r]["min_distance_to_threshold"], 4, f"t1 {r} closest")

    # table 2: border share
    rows = table("| Model | Predicted class")
    want = [(names[r], c) for r in ORDER for c in ("pneumonia", "normal")]
    if [(r[0], r[1]) for r in rows] != want:
        bad(f"table 2 rows {[(r[0], r[1]) for r in rows]}")
    for row, (n, c) in zip(rows, want):
        r = n + "_seed0"
        b = S["runs"][r]["border_share"][c]
        integer(row[2], b["n_images"], f"t2 {r} {c} n")
        integer(row[3], b["n_zero"], f"t2 {r} {c} zero")
        for j, k in enumerate(["mean", "median", "min", "max"]):
            num(row[4 + j], b[k], 4, f"t2 {r} {c} {k}")

    # table 3: randomisation check
    rows = table("| Model | Step | Block added")
    want = [(names[r], str(st["step"]), f"`{st['block']}`") for r in ORDER for st in S["runs"][r]["similarity"]]
    if [tuple(r[:3]) for r in rows] != want:
        bad("table 3 rows differ")
    if want != [(names[r], str(s["step"]), f"`{s['block']}`") for r in ORDER for s in G["steps"][r]]:
        bad("summary blocks differ from the job's steps")
    for row, (n, k, _) in zip(rows, want):
        r = n + "_seed0"
        st = S["runs"][r]["similarity"][int(k) - 1]
        a, d = st["all"], st["displayed"]
        integer(row[3], a["n_undefined"], f"t3 {r} {k} undef")
        for j, q in enumerate(["median", "min", "max"]):
            num(row[4 + j], a[q], 3, f"t3 {r} {k} all {q}")
        integer(row[7], f"{d['n_undefined']} of {d['n_defined'] + d['n_undefined']}", f"t3 {r} {k} disp undef")
        for j, q in enumerate(["median", "min", "max"]):
            num(row[8 + j], d[q], 3, f"t3 {r} {k} disp {q}")
        if a["n_defined"] + a["n_undefined"] != 624:
            bad(f"{r} {k}: all-image counts do not sum to 624")

    # prose: run and checks
    env = G["environment"]
    claim(r"version 1, commit (\w+), 2026-12-20 (\d\d:\d\d)-(\d\d:\d\d) UTC \((\d+) s, of which the test suite (\d+) s\)",
          G["commit"], G["started"][11:16], G["finished"][11:16], round(G["elapsed_seconds"]),
          round(float(re.search(r"in ([\d.]+)s", G["pytest"]["last_line"]).group(1))))
    run_line = next((l for l in sec.splitlines() if l.startswith("- **Run:**")), "")
    for key in ("gpu", "driver", "torch", "torchvision", "cuda", "cudnn", "python", "numpy", "scipy"):
        if f"{env[key]}" not in run_line:
            bad(f"run line lacks {key} {env[key]}")
    claim(r"committed SHA-256 \((\w+)\.\.\., (\w+)\.\.\.\)",
          prefix_of(S["inputs"]["logits"]["sha256"], 6), prefix_of(S["inputs"]["analysis"]["sha256"], 6))
    if G["evaluation_files_sha256"] != {k: S["inputs"][k]["sha256"] for k in ("logits", "analysis")}:
        bad("job's evaluation file hashes differ from the summary's inputs")
    claim(r"Test suite: (\d+) passed, (\d+) skipped", *re.search(r"(\d+) passed, (\d+) skipped", G["pytest"]["last_line"]).groups())
    if not G["pytest"]["accepted"]:
        bad("suite not accepted")
    for a in ("custom", "resnet"):
        if f"test_gradcam_on_cuda_under_strict_mode[{a}] PASSED" not in F["tests"]:
            bad(f"CUDA Grad-CAM test not passed for {a}")
    claim(r"The (\d+) seed-0 checkpoints match", G["checkpoints"]["sha256_checked"])
    if G["checkpoints"]["problems"]:
        bad("checkpoint problems")
    lc = G["label_counts"]
    claim(r"validation (\d+)/(\d+), test (\d+)/(\d+)", *lc["val"], *lc["test"])
    claim(r"largest absolute difference ([\d.]+), all (\d+) models; tolerance 1e-4",
          max(v["max_abs_diff"] for v in G["val_check"].values()), len(G["val_check"]))
    if S["settings"]["logit_atol"] != 1e-4:
        bad("tolerance")
    claim(r"Trained maps of all (\d+) test images: the logits recomputed with the maps equal the stored ones "
          r"\(largest absolute difference ([\d.]+)\)", sum(lc["test"]),
          max(v["max_abs_diff"] for v in G["trained_check"].values()))
    dist = {r: v["min_distance_to_threshold"] for r, v in G["trained_check"].items()}
    rmin = min(dist, key=dist.get)
    claim(r"lies ([\d.]+) from it, (\w+)\)", lambda g: abs(float(g) - dist[rmin]) <= 5e-5, rmin[:2])
    if any(v["side_changes"] or v["n_zero_maps"] for v in G["trained_check"].values()):
        bad("side changes or zero trained maps exist")
    nsteps = {r: len(v) for r, v in G["steps"].items()}
    hashes = [s["state_sha256"] for v in G["steps"].values() for s in v]
    claim(r"(\d+) steps for the custom CNN, (\d+) for ResNet18, (\d+) in all",
          nsteps["C1_seed0"], nsteps["R1_seed0"], len(hashes))
    if nsteps["C2_seed0"] != nsteps["C1_seed0"] or not nsteps["R1_seed0"] == nsteps["R2_seed0"] == nsteps["S1_seed0"]:
        bad("step counts within architecture differ")
    last = {r: v[-1]["state_sha256"] for r, v in G["steps"].items()}
    if not (last["C1_seed0"] == last["C2_seed0"] and last["R1_seed0"] == last["R2_seed0"] == last["S1_seed0"]
            and last["C1_seed0"] != last["R1_seed0"]):
        bad("last-step identity claim false")
    claim(r"\(C1 = C2; R1 = R2 = S1; (\d+) distinct hashes of (\d+)\)", len(set(hashes)), len(hashes))

    # prose: output, summary, checks, laptop
    claim(r"- \*\*Output\*\* \(commit (\w+)\): `results/gradcam/gradcam.npz` \(SHA-256 (\w+)\.\.\.",
          prefix_of(F["out_commit"]),
          lambda g: G["gradcam_sha256"].startswith(g) and S["inputs"]["gradcam"]["sha256"] == G["gradcam_sha256"])
    claim(r"the `src` code it uses, last changed in commit (\w+), before the job's commit, and unchanged since",
          prefix_of(F["code_last"]))
    if F["code_changed_since_job"]:
        bad("analysis code changed since the job's commit")
    if subprocess.run(["git", "merge-base", "--is-ancestor", F["code_last"], G["commit"]], cwd=ROOT).returncode:
        bad("last change of the analysis code is not before the job's commit")
    claim(r"run once on the job output at commit (\w+) \(clean tree\)",
          lambda g: S["code_commit"].startswith(g) and "dirty" not in S["code_commit"])
    claim(r"`summary_arrays.npz` \(per-image values and mean maps, SHA-256 (\w+)\.\.\.\), not committed",
          prefix_of(F["arrays_sha"], 8))
    if F["arrays_tracked"]:
        bad("summary_arrays.npz is tracked by git")
    claim(r"`scripts/check_gradcam_summary.py` \(commit (\w+)\)", prefix_of(F["scripts_commit"]))
    claim(r"the (\d+) numerical values agree to within ([\d.e-]+)\.", F["n_values"], lambda g: float(g) <= 1e-15)
    claim(r"Its `--planted` mode plants (\w+) mistakes", lambda g: {"ten": 10}.get(g) == F["n_planted"])
    claim(r"`scripts/check_record_gradcam.py` \(commit (\w+);", prefix_of(F["scripts_commit"]))
    claim(r"`scripts/check_reinit_hashes.py` \(commit (\w+)\) on the laptop CPU, torch ([^,]+), torchvision ([^,]+),",
          prefix_of(L["code_commit"]), L["torch"], L["torchvision"])
    claim(r"equals the job's at all (\d+) steps", sum(len(v) for v in L["runs"].values()))
    if not L["all_equal"]:
        bad("laptop: not all equal")
    for r, v in L["runs"].items():
        if [(s["block"], s["sha256"]) for s in v] != [(s["block"], s["state_sha256"]) for s in G["steps"][r]]:
            bad(f"laptop hashes differ for {r}")

    # prose: uniform reference and observations
    U = S["settings"]["uniform_border_share"]
    if abs(U - (1 - (180 / 224) ** 2)) > 1e-15:
        bad("uniform reference")
    found = re.findall(r"uniform map gives ([\d.]+)|uniform reference \(([\d.]+)\)", sec)
    if len(found) != 2:
        bad(f"uniform reference stated {len(found)} times")
    for g in found:
        if abs(float(g[0] or g[1]) - U) > 5e-5:
            bad(f"uniform {g}")
    sim = {r: S["runs"][r]["similarity"] for r in ORDER}
    n_c1 = sim["C1_seed0"][0]["all"]["n_undefined"]
    claim(r"Most are at C1's first step \(`fc` only\): (\d+) of 624\. The other (\d+) are spread over C1 and C2",
          n_c1, sum(st["all"]["n_undefined"] for r in ORDER for st in sim[r]) - n_c1)
    if any(st["all"]["n_undefined"] for r in ORDER[2:] for st in sim[r]):
        bad("ResNet18 models have undefined values")
    if not any(st["all"]["n_undefined"] for st in sim["C2_seed0"]) or not any(st["all"]["n_undefined"] for st in sim["C1_seed0"][1:]):
        bad("'spread over C1 and C2' is false")
    for r in ORDER:
        for st, js in zip(sim[r], G["steps"][r]):
            if st["all"]["n_undefined"] != js["n_zero_maps"] or js["n_nonfinite_maps"]:
                bad(f"undefined != zero maps at {r} {st['step']}")
    m = re.search(r"Median ρ at the first step \(`fc` only\): (.+?)\. At every later step, every model's median lies "
                  r"between (\S+) and (\S+); at the last step \(fully re-initialised network\): (.+?)\.\n", sec)
    if not m:
        bad("median bullet not found")
    else:
        try:
            first = dict(x.split() for x in m.group(1).split(", "))
            lastm = dict(x.split() for x in m.group(4).split(", "))
            for r in ORDER:
                num(first[r[:2]], sim[r][0]["all"]["median"], 3, f"first median {r}")
                num(lastm[r[:2]], sim[r][-1]["all"]["median"], 3, f"last median {r}")
            if len(first) != 5 or len(lastm) != 5:
                bad("median lists not 5 models")
        except (ValueError, KeyError) as e:
            bad(f"median bullet unreadable: {e}")
        later = [st["all"]["median"] for r in ORDER for st in sim[r][1:]]
        num(m.group(2), min(later), 3, "later min")
        num(m.group(3), max(later), 3, "later max")
    claim(r"the lowest per-image ρ is at most (\S+) and the highest at least (\S+)\.",
          lambda g: abs(float(g) - max(st["all"]["min"] for r in ORDER for st in sim[r])) <= 5e-4,
          lambda g: abs(float(g) - min(st["all"]["max"] for r in ORDER for st in sim[r])) <= 5e-4)
    means = {(r[:2], c): S["runs"][r]["border_share"][c]["mean"] for r in ORDER for c in ("pneumonia", "normal")}
    above = [k for k, v in means.items() if v > U]
    if len(above) != 1 or len(means) != 10:
        bad("not exactly one of ten means above the reference")
    else:
        rest = [v for k, v in means.items() if k not in above]
        claim(r"one of the ten means lies above the uniform reference \([\d.]+\): (\w+), predicted (\w+), ([\d.]+)\. "
              r"The others range from ([\d.]+) to ([\d.]+)\.",
              above[0][0], above[0][1], lambda g: abs(float(g) - means[above[0]]) <= 5e-5,
              lambda g: abs(float(g) - min(rest)) <= 5e-5, lambda g: abs(float(g) - max(rest)) <= 5e-5)
    # figures
    fig = F["fig"]
    claim(r"`gradcam_displayed_<model>.png`, the (\d+) displayed images", sum(len(v["panels"]) for v in fig["displayed"].values()))
    if sum(len(v["panels"]) for v in fig["displayed"].values()) != sum(S["runs"][r]["n_displayed"] for r in ORDER):
        bad("figure panels differ from the displayed count")
    claim(r"grey (\d+)-(\d+), and with its map: map ÷ its maximum, (\w+) at (\d+) % opacity, dashed (\d+)-pixel border",
          *fig["presentation"]["xray_range"], fig["presentation"]["cmap"], round(fig["presentation"]["alpha"] * 100),
          fig["presentation"]["border_px"])
    claim(r"one colour scale \(0 to ([\d.]+)\)", lambda g: abs(float(g) - fig["mean_maps_vmax"]) <= 0.005)
    claim(r"Made once by `scripts/figures_gradcam.py` \(commit (\w+)\)", prefix_of(F["fig_commit"]))
    if not (fig["code_commit"] == F["fig_commit"] and not fig["dry_run"] and fig["data"]["published_md5"]):
        bad("figure run provenance")
    claim(r"(\d+) planted mistakes detected\.", F["fig_planted"])
    if "still to be made" in sec:
        bad("stale sentence about the figures")
    return problems


PLANTS = [
    ("t_b rounding", "| C2 | 1.141 |", "| C2 | 1.140 |"),
    ("cell swap", "| 389 | 198 | 36 | 1 |", "| 389 | 198 | 1 | 36 |"),
    ("closest logit", "| 0.0047 |", "| 0.0048 |"),
    ("border mean", "| 0.3728 |", "| 0.3782 |"),
    ("border count", "| R2 | pneumonia | 427 |", "| R2 | pneumonia | 197 |"),
    ("rho sign", "| C1 | 4 | `stages[3]` | 4 | -0.063 |", "| C1 | 4 | `stages[3]` | 4 | 0.063 |"),
    ("undefined count", "| C1 | 1 | `fc` | 228 |", "| C1 | 1 | `fc` | 227 |"),
    ("displayed n", "| 8 of 25 |", "| 8 of 24 |"),
    ("displayed max", "| 0.619 | -0.081 | 0.842 |", "| 0.619 | -0.081 | 0.824 |"),
    ("decimals", "| 0.2950 |", "| 0.295 |"),
    ("row dropped", "| S1 | 6 | `stem` | 0 | -0.078 | -0.523 | 0.519 | 0 of 28 | -0.035 | -0.433 | 0.200 |\n", ""),
    ("suite count", "453 passed, 2 skipped (the", "452 passed, 2 skipped (the"),
    ("distinct hashes", "29 distinct hashes of 32", "30 distinct hashes of 32"),
    ("last median", "R2 -0.193, S1 -0.078.", "R2 -0.193, S1 -0.087."),
    ("above-uniform mean", "S1, predicted pneumonia, 0.3728", "S1, predicted pneumonia, 0.3782"),
    ("laptop torch", "torch 2.16.0+cpu, torchvision", "torch 2.11.0+cpu, torchvision"),
    ("planted count", "plants ten mistakes", "plants nine mistakes"),
    ("arrays hash", "SHA-256 05560a23...), not committed", "SHA-256 05560a32...), not committed"),
    ("figure opacity", "viridis at 50 % opacity", "viridis at 40 % opacity"),
    ("figure panels", "the 131 displayed images", "the 130 displayed images"),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "docs/protocol.md"))
    ap.add_argument("--planted", action="store_true")
    args = ap.parse_args(argv)
    sec = section(Path(args.protocol).read_text())
    F = facts()
    problems = check(sec, F)
    print("\n".join(problems) if problems else "record OK: all tables and stated numbers agree with the result files")
    if problems:
        sys.exit(1)
    if args.planted:
        missed = []
        for name, old, new in PLANTS:
            if sec.count(old) != 1:
                sys.exit(f"plant {name!r}: text found {sec.count(old)} times")
            found = check(sec.replace(old, new), F)
            print(f"planted: {name}: {'detected: ' + found[0][:70] if found else 'MISSED'}")
            if not found:
                missed.append(name)
        if missed:
            sys.exit(f"{len(missed)} planted mistakes missed")
        print(f"all {len(PLANTS)} planted mistakes detected")


if __name__ == "__main__":
    main()
