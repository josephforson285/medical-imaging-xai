"""Generate the protocol's 'Record: Grad-CAM (Section 8, A8)' from the result files (no number typed by hand).

Reads results/gradcam/{gradcam,summary,laptop_reinit_hashes}.json and results/evaluation/analysis.json;
reruns scripts/check_gradcam_summary.py --planted; regenerates summary_arrays.npz with
scripts/analyse_gradcam.py in a temporary folder for its SHA-256 (and compares it with
results/gradcam/summary_arrays.npz if present). Asserts every job check before writing.
Checked by scripts/check_record_gradcam.py once the text is in docs/protocol.md.

Usage: python scripts/record_gradcam.py <out.md> [--download DIR] [--draft]
  --download  the folder the job output was downloaded into; its gradcam.npz, gradcam.json and
              test_output.txt must equal the committed files, and the record then says so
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
R = ROOT / "results"
CHECK_SCRIPTS = ("scripts/check_gradcam_summary.py", "scripts/record_gradcam.py", "scripts/check_record_gradcam.py")


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def run(*args):
    return subprocess.run([sys.executable, "-I", *map(str, args)], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout


def f(x, d):
    if x is None:
        return "undefined"
    s = f"{x:.{d}f}"
    return "0." + "0" * d if float(s) == 0 else s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--download", default=None)
    ap.add_argument("--draft", action="store_true",
                    help="allow uncommitted check scripts (their commit is written as DRAFT); never for the record")
    args = ap.parse_args(argv)

    S = json.loads((R / "gradcam/summary.json").read_text())
    G = json.loads((R / "gradcam/gradcam.json").read_text())
    L = json.loads((R / "gradcam/laptop_reinit_hashes.json").read_text())
    AN = json.loads((R / "evaluation/analysis.json").read_text())["runs"]
    RUNS = S["settings"]["runs"]
    short = {r: r.split("_")[0] for r in RUNS}
    CELLS = S["settings"]["cells"]
    U = S["settings"]["uniform_border_share"]

    # independent recomputation and its planted mistakes
    chk = run(ROOT / "scripts/check_gradcam_summary.py", "--planted")
    m = re.search(r"all checks passed; (\d+) values compared; worst abs difference (\S+)", chk)
    n_compared, worst = int(m.group(1)), float(m.group(2))
    n_planted = int(re.search(r"all (\d+) planted mistakes detected", chk).group(1))
    words = {10: "ten"}

    # summary_arrays.npz: regenerated with the unchanged script, hashed
    with tempfile.TemporaryDirectory() as tmp:
        run(ROOT / "scripts/analyse_gradcam.py", R / "gradcam/gradcam.npz", R / "evaluation/logits.npz",
            R / "evaluation/analysis.json", tmp)
        regen = json.loads((Path(tmp) / "summary.json").read_text())
        arrays_sha = hashlib.sha256((Path(tmp) / "summary_arrays.npz").read_bytes()).hexdigest()
    assert {k: v for k, v in regen.items() if k != "code_commit"} == {k: v for k, v in S.items() if k != "code_commit"}
    local = R / "gradcam/summary_arrays.npz"
    if local.exists():
        assert hashlib.sha256(local.read_bytes()).hexdigest() == arrays_sha
    assert git("ls-files", "results/gradcam/summary_arrays.npz") == ""

    # figures: the sidecar, the figure script's commit, the figure checker rerun
    FIG = json.loads((R / "figures/gradcam_figures.json").read_text())
    fig_commit = git("log", "-1", "--format=%h", "--", "scripts/figures_gradcam.py")
    assert FIG["code_commit"].startswith(fig_commit) and not FIG["dry_run"] and FIG["data"]["published_md5"]
    figchk = run(ROOT / "scripts/check_figures_gradcam.py", "--planted")
    n_fig_planted = int(re.search(r"all (\d+) planted mistakes detected", figchk).group(1))
    n_panels = sum(len(v["panels"]) for v in FIG["displayed"].values())
    pres = FIG["presentation"]

    # commits
    out_commit = git("log", "-1", "--format=%h", "--", "results/gradcam/gradcam.npz")
    # the analysis code: every file of scripts/analyse_gradcam.py and src/ that existed at the job's commit
    # (files added to src/ later, such as the A9 modules, cannot be imported by unchanged older files)
    job_code = git("ls-tree", "-r", "--name-only", G["commit"], "--", "scripts/analyse_gradcam.py", "src/").split()
    assert "scripts/analyse_gradcam.py" in job_code and "src/gradcam.py" in job_code
    code_last = git("log", "-1", "--format=%h", "--", *job_code)
    subprocess.run(["git", "merge-base", "--is-ancestor", code_last, G["commit"]], cwd=ROOT, check=True)
    assert git("diff", "--stat", G["commit"], "HEAD", "--", *job_code) == ""
    scripts_commit = git("log", "-1", "--format=%h", "--", *CHECK_SCRIPTS)
    if args.draft:
        scripts_commit = "DRAFT"
    else:
        assert scripts_commit and git("status", "--porcelain", "--", *CHECK_SCRIPTS) == "", "check scripts not committed"

    downloaded = False
    if args.download:
        dl = Path(args.download)
        for a, b in (("gradcam.npz", "gradcam.npz"), ("gradcam.json", "gradcam.json"),
                     ("test_output.txt", "kaggle_tests.txt")):
            assert (dl / a).read_bytes() == (R / "gradcam" / b).read_bytes(), a
        downloaded = True

    # job facts
    env = G["environment"]
    suite = re.search(r"(\d+) passed, (\d+) skipped, \d+ warnings in ([\d.]+)s", G["pytest"]["last_line"])
    assert G["completed"] and G["tamper"] is None and G["pytest"]["accepted"] and not G["checkpoints"]["problems"]
    assert not G["val_check_problems"] and not G["trained_check_problems"]
    assert G["evaluation_files_sha256"] == {k: S["inputs"][k]["sha256"] for k in ("logits", "analysis")}
    assert G["gradcam_sha256"] == S["inputs"]["gradcam"]["sha256"]
    assert all(G["threshold_b"][r] == AN[r]["fitted_on_validation"]["threshold_b"] for r in RUNS)
    tests = (R / "gradcam/kaggle_tests.txt").read_text()
    assert all(f"test_gradcam_on_cuda_under_strict_mode[{a}] PASSED" in tests for a in ("custom", "resnet"))
    val_max = max(G["val_check"][r]["max_abs_diff"] for r in RUNS)
    test_max = max(G["trained_check"][r]["max_abs_diff"] for r in RUNS)
    assert all(not G["trained_check"][r]["side_changes"] for r in RUNS)
    closest_run = min(RUNS, key=lambda r: G["trained_check"][r]["min_distance_to_threshold"])
    closest = G["trained_check"][closest_run]["min_distance_to_threshold"]
    assert sum(G["trained_check"][r]["n_zero_maps"] for r in RUNS) == 0
    steps = {r: len(G["steps"][r]) for r in RUNS}
    n_steps = sum(steps.values())
    groups = {}
    for r in RUNS:
        groups.setdefault(G["steps"][r][-1]["state_sha256"], []).append(short[r])
    groups = list(groups.values())
    assert sorted(map(tuple, groups)) == [("C1", "C2"), ("R1", "R2", "S1")]
    n_distinct = len({s["state_sha256"] for r in RUNS for s in G["steps"][r]})
    t0, t1 = G["started"][11:16], G["finished"][11:16]
    lab = G["label_counts"]
    lap_steps = sum(len(v) for v in L["runs"].values())
    assert L["all_equal"] and all(s["equal_to_job"] for v in L["runs"].values() for s in v) and lap_steps == n_steps
    for r in RUNS:     # undefined rho = all-zero randomised maps (zero maps are undefined; equal counts => same sets)
        assert S["runs"][r]["n_zero_trained_maps"] == 0
        for st, js in zip(S["runs"][r]["similarity"], G["steps"][r]):
            assert st["block"] == js["block"] and st["all"]["n_undefined"] == js["n_zero_maps"]
            assert js["n_nonfinite_maps"] == 0

    lines = []
    w = lines.append
    w("### Record: Grad-CAM (Section 8, A8; 2026-12-20, not an amendment)")
    w(f"- **Run:** Kaggle job `kaggle/11_gradcam/`, version 1, commit {G['commit']}, 2026-12-20 {t0}-{t1} UTC "
      f"({G['elapsed_seconds']:.0f} s, of which the test suite {float(suite.group(3)):.0f} s); {env['gpu']} (one visible), "
      f"driver {env['driver']}, torch {env['torch']}, torchvision {env['torchvision']}, CUDA {env['cuda']}, cuDNN {env['cudnn']}, "
      f"Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}; internet off; the checkpoints come from the "
      f"confirmatory job's output (job 09, a kernel source). Models: the seed-0 run of each configuration (A8).")
    w("- **Checks, in order; each had to pass before the next step** (`kaggle/11_gradcam/gradcam_job.py`):")
    w(f"  1. The bundled `results/evaluation/logits.npz` and `analysis.json` have their committed SHA-256 "
      f"({S['inputs']['logits']['sha256'][:8]}..., {S['inputs']['analysis']['sha256'][:6]}...).")
    w(f"  2. Test suite: {suite.group(1)} passed, {suite.group(2)} skipped (the cached-ImageNet-weights tests only; "
      f"the job has no internet and needs none). The CUDA Grad-CAM test under strict mode ran and passed for both architectures.")
    w(f"  3. The {G['checkpoints']['sha256_checked']} seed-0 checkpoints match `results/confirmatory/weights_sha256.json`, "
      f"and their settings match their run names; deterministic mode and its self-check (A4) passed.")
    w(f"  4. For every run, t_b in `analysis.json` equals Youden's threshold refitted on the stored validation logits; "
      f"the dataset labels equal the stored ones (validation {lab['val'][0]}/{lab['val'][1]}, test "
      f"{lab['test'][0]}/{lab['test'][1]}, normal/pneumonia).")
    w(f"  5. Before any test image: validation logits recomputed without gradients equal the stored ones "
      f"(largest absolute difference {val_max}, all {len(RUNS)} models; tolerance 1e-4).")
    w(f"  6. Trained maps of all {sum(lab['test'])} test images: the logits recomputed with the maps "
      f"equal the stored ones (largest absolute difference {test_max}); no image changed side of t_b (the stored test "
      f"logit closest to t_b lies {f(closest, 4)} from it, {short[closest_run]}); no trained map is all zero.")
    w(f"  7. Cascading randomisation: {steps[RUNS[0]]} steps for the custom CNN, {steps[RUNS[2]]} for ResNet18, "
      f"{n_steps} in all, with the SHA-256 of each step's weights recorded. At the last step the weights are identical "
      f"within each architecture ({' = '.join(groups[0])}; {' = '.join(groups[1])}; {n_distinct} distinct hashes of "
      f"{n_steps}), as re-initialising every block after `torch.manual_seed(0)` implies.")
    w(f"- **Output** (commit {out_commit}): `results/gradcam/gradcam.npz` (SHA-256 {G['gradcam_sha256'][:8]}..., as "
      f"recorded by the job), `gradcam.json`, `kaggle_tests.txt` (the job's test output)."
      + (" The downloaded files equal the committed ones byte for byte." if downloaded else ""))
    w(f"- **Summary:** `scripts/analyse_gradcam.py` and the `src` code it uses, last changed in commit {code_last}, "
      f"before the job's commit, and unchanged since, run once on the job output at commit {S['code_commit'][:7]} "
      f"(clean tree). Before summarising it repeats the checks of steps 4 and 6 (t_b against Youden refitted, labels, "
      f"side changes, tolerance) and checks that each mean border share equals the border share of the mean map. "
      f"Output: `results/gradcam/summary.json`, with the SHA-256 of its four inputs (`gradcam.npz`, `logits.npz`, "
      f"`analysis.json`, `split_counts.json`); and `summary_arrays.npz` (per-image values and mean maps, SHA-256 "
      f"{arrays_sha[:8]}...), not committed (Joseph's decision, 2026-12-20): it is derived, and the same script "
      f"regenerates it byte for byte (checked 2026-12-20).")
    w(f"- **Independent check:** `scripts/check_gradcam_summary.py` (commit {scripts_commit}) recomputes `summary.json` "
      f"without `src.gradcam` or `src.gradcam_analysis`: bilinear upsampling by an explicit 224 × 7 weight matrix, the "
      f"border by an integer pixel rule, Spearman's ρ by `scipy.stats.spearmanr`, statistics by Python's `statistics` "
      f"module, A8's display selection replayed, and the cells by brute force (they also equal the threshold-(b) "
      f"confusion matrices in `analysis.json`). All counts and indices agree exactly; the {n_compared} numerical values "
      f"agree to within {worst:.1e}. Its `--planted` mode plants {words[n_planted]} mistakes one at a time in copies "
      f"of `summary.json` (border shares, ρ statistics, counts, a displayed index, a cell count, the uniform reference); "
      f"each is detected.")
    w(f"- **Laptop check of the re-initialisation** (A8, Implementation): `scripts/check_reinit_hashes.py` (commit "
      f"{L['code_commit'][:7]}) on the laptop CPU, torch {L['torch']}, torchvision {L['torchvision']}, weights only, no "
      f"data: each checkpoint is first checked against `weights_sha256.json`, then the cascade is repeated. The SHA-256 "
      f"of the weights equals the job's at all {lap_steps} steps (`results/gradcam/laptop_reinit_hashes.json`).")
    w(f"- **This record:** generated from the result files by `scripts/record_gradcam.py` and checked against them by "
      f"`scripts/check_record_gradcam.py` (commit {scripts_commit}; its `--planted` mode plants mistakes in copies of the text). "
      f"*[Correction 2026-12-21: from commit 8241548 both scripts stopped, because their rule counted any file added to "
      f"`src/` (the A9 modules) as a change to the analysis code; found while checking the A9 record. The rule now "
      f"covers the files of `scripts/analyse_gradcam.py` and `src/` present at the job's commit, none of which has "
      f"changed. The record was regenerated with the corrected scripts: only the scripts' commit and this note "
      f"changed; no result changed.]*")
    w(f"- **Cells and displayed images** (seed-0 models, test set, threshold (b); t_b fitted on validation, rounded to 3 "
      f"decimals; displayed = min(8, n) per cell, A8):")
    w("")
    w("| Model | t_b (validation) | TP | TN | FP | FN | Displayed images | Closest stored test logit to t_b |")
    w("|---|---|---|---|---|---|---|---|")
    for r in RUNS:
        s = S["runs"][r]
        w(f"| {short[r]} | {f(s['threshold_b'], 3)} | " + " | ".join(str(s["cells"][c]) for c in CELLS)
          + f" | {s['n_displayed']} | {f(G['trained_check'][r]['min_distance_to_threshold'], 4)} |")
    w("")
    w(f"- **Border share** of the trained maps (A8: 22 pixels per side; each map upsampled and divided by its sum; a "
      f"uniform map gives {f(U, 4)}). Per model and predicted class: number of maps, all-zero maps left out, and the "
      f"mean, median, minimum and maximum over the maps used; rounded to 4 decimals. Each mean equals the border share "
      f"of the class's mean map (checked by the summary script and the independent check).")
    w("")
    w("| Model | Predicted class | Maps | All-zero | Mean | Median | Min | Max |")
    w("|---|---|---|---|---|---|---|---|")
    for r in RUNS:
        for cls in S["settings"]["classes"]:
            b = S["runs"][r]["border_share"][cls]
            w(f"| {short[r]} | {cls} | {b['n_images']} | {b['n_zero']} | {f(b['mean'], 4)} | {f(b['median'], 4)} | "
              f"{f(b['min'], 4)} | {f(b['max'], 4)} |")
    w("")
    w("- **Randomisation check** (A8; cascading: at step k the top k blocks are re-initialised). Spearman's ρ between "
      "each image's trained map and its map at that step, for all 624 test images and, as Section 8 originally planned, "
      "for the displayed images only; undefined values (a constant map) are counted and left out; median, minimum and "
      "maximum rounded to 3 decimals.")
    w("")
    w("| Model | Step | Block added | All: undefined | All: median | All: min | All: max | Displayed: undefined (of n) "
      "| Displayed: median | Displayed: min | Displayed: max |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in RUNS:
        n_disp = S["runs"][r]["n_displayed"]
        for st in S["runs"][r]["similarity"]:
            a, d = st["all"], st["displayed"]
            w(f"| {short[r]} | {st['step']} | `{st['block']}` | {a['n_undefined']} | {f(a['median'], 3)} | "
              f"{f(a['min'], 3)} | {f(a['max'], 3)} | {d['n_undefined']} of {n_disp} | {f(d['median'], 3)} | "
              f"{f(d['min'], 3)} | {f(d['max'], 3)} |")
    w("")

    sim = {r: S["runs"][r]["similarity"] for r in RUNS}
    und = {(short[r], st["step"]): st["all"]["n_undefined"] for r in RUNS for st in sim[r] if st["all"]["n_undefined"]}
    c1 = sim["C1_seed0"][0]["all"]["n_undefined"]
    others = sum(v for k, v in und.items() if k != ("C1", 1))
    others_runs = sorted({k[0] for k in und if k != ("C1", 1)})
    assert others_runs == ["C1", "C2"]
    later = [st["all"]["median"] for r in RUNS for st in sim[r][1:]]
    above = [(short[r], c, S["runs"][r]["border_share"][c]["mean"]) for r in RUNS for c in S["settings"]["classes"]
             if S["runs"][r]["border_share"][c]["mean"] > U]
    assert len(above) == 1
    below = [S["runs"][r]["border_share"][c]["mean"] for r in RUNS for c in S["settings"]["classes"]
             if S["runs"][r]["border_share"][c]["mean"] <= U]
    w("- **Observed, not interpreted:**")
    w(f"  - Every undefined ρ comes from an all-zero map of the randomised model (at every step the count equals the "
      f"job's count of all-zero maps, and no map has a non-finite value). Most are at C1's first step (`fc` only): "
      f"{c1} of 624. The other {others} are spread over {' and '.join(others_runs)} (table above); the three ResNet18 "
      f"models have none.")
    w("  - Median ρ at the first step (`fc` only): "
      + ", ".join(f"{short[r]} {f(sim[r][0]['all']['median'], 3)}" for r in RUNS)
      + f". At every later step, every model's median lies between {f(min(later), 3)} and {f(max(later), 3)}; at the "
      f"last step (fully re-initialised network): "
      + ", ".join(f"{short[r]} {f(sim[r][-1]['all']['median'], 3)}" for r in RUNS) + ".")
    w(f"  - At every step of every model, the lowest per-image ρ is at most "
      f"{f(max(st['all']['min'] for r in RUNS for st in sim[r]), 3)} and the highest at least "
      f"{f(min(st['all']['max'] for r in RUNS for st in sim[r]), 3)}.")
    w(f"  - Border share: one of the ten means lies above the uniform reference ({f(U, 4)}): {above[0][0]}, predicted "
      f"{above[0][1]}, {f(above[0][2], 4)}. The others range from {f(min(below), 4)} to {f(max(below), 4)}.")
    w("  - The maps were not compared with any annotation; nothing here shows where lesions are, or concerns clinical "
      "use (Section 8).")
    w(f"- **Figures** (`results/figures/`, plotting only, no model): `gradcam_displayed_<model>.png`, the {n_panels} "
      f"displayed images (each as stored, grey {pres['xray_range'][0]}-{pres['xray_range'][1]}, and with its map: map "
      f"÷ its maximum, {pres['cmap']} at {int(pres['alpha'] * 100)} % opacity, dashed {pres['border_px']}-pixel "
      f"border); `gradcam_mean_maps.png`, the mean map per model and predicted class × 224² (1 = uniform), one colour "
      f"scale (0 to {FIG['mean_maps_vmax']:.2f}); `gradcam_randomisation.png`, the medians and ranges of the table "
      f"above. Made by `scripts/figures_gradcam.py` (commit {fig_commit}) from the published data file (MD5 as "
      f"published). The presentation was fixed before the first run (Joseph, 2026-12-20; commit 9ba8d93); the figures were "
      f"redrawn on 2026-12-26 at the paper's text width, with larger text and shorter titles: same images, maps, colours "
      f"and scales. `scripts/check_figures_gradcam.py` "
      f"checks every panel and value in `gradcam_figures.json`, and the PNG hashes, against the source files; "
      f"{n_fig_planted} planted mistakes detected.")
    w("- **Deviations:** A8 itself is a deviation (written after the test metrics). The job and the summary followed A8 "
      "and its Implementation bullet; no further deviation.")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}: {len(lines)} lines")


if __name__ == "__main__":
    main()
