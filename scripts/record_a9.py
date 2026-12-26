"""Generate the protocol's 'Record: visual check (A9)' from the committed files (no number typed by hand).

Reads results/a9/{agreement.json, sheet_manifest.json, key.json, forms/*}, git, and the two rater
records; reruns scripts/check_a9_sheet.py --planted and scripts/check_a9_analysis.py --planted and
takes their counts from their output. Asserts every fact before writing. The disclosures about the
rating sessions (events seen in the main session, not in any file) are fixed text; every time, hash
and commit in them is read from the files or git. Checked by scripts/check_record_a9.py.

Usage: python scripts/record_a9.py <out.md> [--draft]
  --draft  allow uncommitted record scripts (their commit is written as DRAFT); never for the record
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A9 = ROOT / "results/a9"
RECORD_SCRIPTS = ("scripts/record_a9.py", "scripts/check_record_a9.py")
ANALYSIS_CODE = ("scripts/analyse_a9.py", "src/agreement.py", "src/a9_sheet.py", "src/stats.py")
# SHA-256 of each form as recorded when it was handed in (Joseph's before Claude's session started)
RECORDED = {"joseph": "6bf1e0f2976dcdeeb466527ac25844c5f5661fa1ec659fcc5d62a515373bcad8",
            "claude": "f5125e063ffaec991867174b33d4405019dcd437eb8ea0fa8f8d09d877324951"}
RUNS = ["C1_seed0", "C2_seed0", "R1_seed0", "R2_seed0", "S1_seed0"]
CELLS = ["TP", "TN", "FP", "FN"]
CATS = ["yes", "no", "unclear"]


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


def iv(v, d=3):
    return "none" if v is None else f"[{f(v[0], d)}, {f(v[1], d)}]"


def record_fields(path):
    """The rater record's fields, by the label before its first parenthesis."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"(rater|start|end|device and screen used to view the sheet|zoomed in) \([^)]*\): ?(.*)", line)
        if m:
            out[m.group(1)] = m.group(2).strip()
        elif re.match(r"device and screen used to view the sheet: ?(.*)", line):
            out["device and screen used to view the sheet"] = line.split(":", 1)[1].strip()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--draft", action="store_true")
    args = ap.parse_args(argv)

    A = json.loads((A9 / "agreement.json").read_text())
    M = json.loads((A9 / "sheet_manifest.json").read_text())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

    # inputs and hashes
    assert not A["dry_run"] and not M["dry_run"] and A["raters"] == ["joseph", "claude"]
    for name in ("joseph", "claude"):
        assert sha(A9 / f"forms/form_{name}.csv") == RECORDED[name] == A["inputs"]["forms_sha256"][name]
    key_sha = sha(A9 / "key.json")
    assert key_sha == M["key_sha256"] == A["inputs"]["key_sha256"]
    assert sha(A9 / "sheet_manifest.json") == A["inputs"]["manifest_sha256"]
    for fn, h in A["outputs"].items():
        assert sha(A9 / fn) == h, fn
    n1, n2, nx = A["n_items"]["part1"], A["n_items"]["part2"], A["n_xrays"]
    assert (n1, n2, nx) == (80, 131, 80) and A["settings"]["categories"] == CATS

    # commits, in the order A9 requires: sheet, forms, key, analysis; code unchanged since before rating
    c = lambda *p: git("log", "-1", "--format=%h", "--", *p)
    sheet_c, forms_c, key_c, out_c = (c("results/a9/sheet_manifest.json"), c("results/a9/forms"),
                                      c("results/a9/key.json"), c("results/a9/agreement.json"))
    code_c = c(*ANALYSIS_CODE)
    for a, b in ((code_c, sheet_c), (sheet_c, forms_c), (forms_c, key_c), (key_c, out_c)):
        assert a != b and subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=ROOT).returncode == 0, (a, b)
    assert A["code_commit"].startswith(key_c)
    assert git("diff", "--stat", code_c, "HEAD", "--", *ANALYSIS_CODE) == ""
    assert M["code_commit"].startswith(code_c)
    rec_c = c(*RECORD_SCRIPTS)
    if args.draft:
        rec_c = "DRAFT"
    else:
        assert rec_c and git("status", "--porcelain", "--", *RECORD_SCRIPTS) == "", "record scripts not committed"

    # independent checks, rerun now
    sh = run(ROOT / "scripts/check_a9_sheet.py", "--out", A9 / "sheet", "--key", A9 / "key.json", "--planted")
    assert sh.startswith("sheet OK")
    sh_p = re.search(r"planted: (\d+) of (\d+) detected", sh)
    assert sh_p.group(1) == sh_p.group(2)
    an = run(ROOT / "scripts/check_a9_analysis.py", "--key", A9 / "key.json",
             "--form", "joseph", A9 / "forms/form_joseph.csv", "--form", "claude", A9 / "forms/form_claude.csv",
             "--planted")
    assert an.startswith("analysis OK")
    an_p = re.search(r"planted: (\d+) of (\d+) detected", an)
    assert an_p.group(1) == an_p.group(2)

    # rater records
    J = record_fields(A9 / "forms/rater_record_joseph.txt")
    C = record_fields(A9 / "forms/rater_record_claude.txt")
    assert C["rater"].startswith("claude-opus-5-5") and "effort: high" in C["rater"]
    cs, ce = C["start"][11:19], C["end"][11:19]
    assert C["start"][:10] == C["end"][:10] == "2026-12-21"
    hms = lambda t: int(t[:2]) * 3600 + int(t[3:5]) * 60 + int(t[6:8])
    dur = hms(ce) - hms(cs)
    js, je = re.search(r"(\d\d:\d\d) CAT", J["start"]).group(1), re.search(r"(\d\d:\d\d) CAT", J["end"]).group(1)
    assert J["rater"] == "Joseph Adu-Gyamfi Forson"
    crec = (A9 / "forms/rater_record_claude.txt").read_text(encoding="utf-8")
    item89 = re.search(r"compacted .*? at Part (\d) item (\d+)", crec)
    assert item89.groups() == ("2", "89")

    opening = (A9 / "rater2_opening_message.txt").read_text(encoding="utf-8")
    open_sha = sha(A9 / "rater2_opening_message.txt")
    quote = "effort: high, set by Joseph with /model"
    assert quote in opening and quote in crec
    P = A["pairs"]["joseph|claude"]
    ans = A["answers"]
    T1m = P["part1"]["marker"]["table"]
    dis1m = n1 - sum(T1m[k][k] for k in range(3))
    no_unc = T1m[1][2]

    lines = []
    w = lines.append
    w("### Record: visual check (A9; 2026-12-21, not an amendment)")
    w(f"- **Sheet** (GRRAS items 6, 7, 11 [cited: entry 7]): made once from the clean tree at commit {M['code_commit'][:7]} "
      f"and committed in {sheet_c} before any rating: {nx} test X-rays (Part 1) and the {n2} displayed maps (Part 2), "
      f"{n1 + n2} items, two questions each (marker, device), answers {', '.join(CATS)}. Key SHA-256 {key_sha[:8]}..., "
      f"recorded in the manifest before rating. `scripts/check_a9_sheet.py`, rerun for this record on the committed "
      f"sheet with the committed key: every page, the key's item order, the blank form and the manifest are rebuilt "
      f"and equal; {sh_p.group(1)} of {sh_p.group(2)} planted mistakes detected. The rating folder used by the second "
      f"rater held only the sheet; its pages equal the manifest (checked by hash after rating).")
    w(f"- **Rater 1, Joseph** (items 4, 8, 9, 12): mathematics and data science background, no training in radiology. "
      f"Rated outside the repository on 2026-12-21, {js}-{je} CAT; device and screen as recorded: \"{J['device and screen used to view the sheet']}\"; "
      f"zoomed in: {J['zoomed in'].split(';')[0]}. Form handed in 16:06 CAT with SHA-256 {RECORDED['joseph'][:8]}..., "
      f"recorded before the second rater's session started.")
    w(f"- **Rater 2, Claude** (items 4, 8, 9, 12): `claude-opus-5-5`, effort high, in Claude Code v2.1.353, started in a "
      f"folder outside the repository holding only the sheet (no project notes loaded; a team account whose "
      f"administrator may apply managed settings). Given only the sheet, the instructions and an opening message "
      f"written by the main session, the Claude session working on the project, and pasted by Joseph "
      f"(`results/a9/rater2_opening_message.txt`, SHA-256 {open_sha[:8]}..., the text as given to Joseph; the pasted "
      f"copy itself was not saved, and the rater record quotes its step 3): work only in that folder, no web, no "
      f"script except `check_form.py`, write each item's answers before the next page, note any loss of context. Joseph approved its actions (manual approval, then "
      f"automatic approval of file edits inside the folder). Rated 2026-12-21, {cs}-{ce} CAT "
      f"({dur // 60} min {dur % 60} s for {n1 + n2} items), each page viewed as an image through its file-reading tool, "
      f"no zoom. Form SHA-256 {RECORDED['claude'][:8]}....")
    w(f"- **Commits, in A9's order:** sheet {sheet_c}; both forms and rater records, unchanged, {forms_c}; key {key_c}; "
      f"analysis {out_c}. Each form equals its recorded SHA-256.")
    w("- **Disclosures and deviations** (events during and after rating, before the analysis):")
    w("  1. During his rating Joseph asked the main session whether a letter cut off by the image edge counts. The "
      "answer only quoted the instructions ((a) includes \"characters that are cut off by the image edge or only partly "
      "visible\"; 'unclear' only when the rater cannot decide "
      "after looking carefully); no item was named. His rater record does not mention it.")
    w(f"  2. Joseph's first format check (`check_form.py`) found 4 answers with a stray space. The main session saw "
      f"only the line numbers and the type of problem, through filtered output, never the answers; Joseph removed the "
      f"spaces himself; the checked form is the one recorded ({RECORDED['joseph'][:8]}...).")
    w("  3. **Deviation from the instructions** (rater 2): a question arose during rating, not before it (whether small, "
      "regularly spaced tick marks along an image edge count as symbols under (a)). The instructions ask raters to "
      "stop before rating and not to interpret unclear rules; the rater instead answered 'unclear' for the marker "
      "question wherever such ticks were the only possible marker, the same way throughout, and changed one earlier "
      "answer (Part 1, item 1) accordingly (changes are allowed before hand-in). Its record calls this not "
      "interpreting the rule; it is reported here as an interpretation.")
    w(f"  4. Rater 2's context was compacted at Part {item89.group(1)}, item {item89.group(2)}, after the page was "
      f"viewed and before its answers were written; its record says the answers were written 'from that viewing', "
      f"without viewing the page again.")
    w("  5. After Joseph's form was hashed, parts of rater 2's record were visible on his screen and in the main "
      "session, before the analysis. That record states one answer (Part 1, item 1, marker: unclear); no other answer of "
      "either form was seen before the analysis.")
    w(f"- **Analysis** (items 10, 13): `scripts/analyse_a9.py` and the `src` code it uses, last changed in commit "
      f"{code_c} (before any rating) and unchanged since, run once at commit {A['code_commit'][:7]} (clean tree); "
      f"Joseph is the first rater (table rows). {A['settings']['n_boot']:,} resamples of the {nx} X-rays, "
      f"`default_rng({A['settings']['seed']})`, as A9. Software: Python {A['versions']['python']}, NumPy "
      f"{A['versions']['numpy']}, SciPy {A['versions']['scipy']}. Independent check: `scripts/check_a9_analysis.py` "
      f"(scikit-learn, its own bootstrap) recomputes every value and agrees; {an_p.group(1)} of {an_p.group(2)} planted "
      f"mistakes detected.")
    w(f"- **This record:** generated by `scripts/record_a9.py` and checked by `scripts/check_record_a9.py` (commit "
      f"{rec_c}; its `--planted` mode plants mistakes in copies of the text).")
    w("- **Agreement** (Cohen's κ, unweighted, three categories; p_o the proportion of agreement, p_e the chance "
      "agreement; 95 % percentile intervals from the cluster bootstrap over X-rays; resamples with undefined κ left "
      "out and counted; rounded to 3 decimals):")
    w("")
    w("| Part | Question | Items | κ | κ 95 % | Undefined resamples | p_o | p_o 95 % | p_e |")
    w("|---|---|---|---|---|---|---|---|---|")
    for part in ("part1", "part2"):
        for q in ("marker", "device"):
            d = P[part][q]
            assert d["n"] == (n1 if part == "part1" else n2) and d["n_boot"] == A["settings"]["n_boot"]
            w(f"| {part[-1]} | {q} | {d['n']} | {f(d['kappa'], 3)} | {iv(d['kappa_interval'])} | "
              f"{d['boot_kappa_undefined']} | {f(d['p_o'], 3)} | {iv(d['p_o_interval'])} | {f(d['p_e'], 3)} |")
    w("")
    w("- **Full tables** (GRRAS item 15): rows Joseph's answer, columns Claude's.")
    w("")
    w("| Part | Question | Joseph | Claude: yes | Claude: no | Claude: unclear | Total |")
    w("|---|---|---|---|---|---|---|")
    for part in ("part1", "part2"):
        for q in ("marker", "device"):
            T = P[part][q]["table"]
            for i, cat in enumerate(CATS):
                w(f"| {part[-1]} | {q} | {cat} | {T[i][0]} | {T[i][1]} | {T[i][2]} | {sum(T[i])} |")
    w("")
    w("- **Part 2 by model and cell** (descriptive, no intervals): maps; answers 'yes' per rater and both 'yes'; "
      "R's area (share of the image) and border share (share of R's pixels in the 22-pixel border), median [min, max], "
      "rounded to 3 decimals; maps whose R touches the border.")
    w("")
    w("| Model | Cell | Maps | Marker yes: J / C / both | Device yes: J / C / both | R area | R border share | R touches border |")
    w("|---|---|---|---|---|---|---|---|")
    for r in RUNS:
        for cell in CELLS:
            d = A["part2_by_model_cell"][r][cell]
            a, by = d["answers"], d["both_yes"]["joseph|claude"]
            ra, rb = d["r_area"], d["r_border_share"]
            w(f"| {r[:2]} | {cell} | {d['n_maps']} | {a['joseph']['marker']['yes']} / {a['claude']['marker']['yes']} / "
              f"{by['marker']} | {a['joseph']['device']['yes']} / {a['claude']['device']['yes']} / {by['device']} | "
              f"{f(ra['median'], 3)} [{f(ra['min'], 3)}, {f(ra['max'], 3)}] | "
              f"{f(rb['median'], 3)} [{f(rb['min'], 3)}, {f(rb['max'], 3)}] | {d['r_touches_border']} |")
    w("")
    unc = {n: [ans[n][p][q]["unclear"] for p in ("part1", "part2") for q in ("marker", "device")] for n in ("joseph", "claude")}
    yes2m = (ans["joseph"]["part2"]["marker"]["yes"], ans["claude"]["part2"]["marker"]["yes"])
    w("- **Observed, not interpreted:**")
    w(f"  - Part 2, marker: p_o {f(P['part2']['marker']['p_o'], 3)} but κ {f(P['part2']['marker']['kappa'], 3)} with a "
      f"wide interval; 'yes' is rare (Joseph {yes2m[0]}, Claude {yes2m[1]} of {n2}), so p_e is "
      f"{f(P['part2']['marker']['p_e'], 3)}. κ can be low despite high agreement when the answers are unbalanced "
      f"[cited: entry 9, p. 544].")
    w(f"  - 'Unclear' answers (Part 1 marker, device; Part 2 marker, device): Joseph {', '.join(map(str, unc['joseph']))}; "
      f"Claude {', '.join(map(str, unc['claude']))}.")
    w(f"  - Part 1, marker: {dis1m} disagreements, {no_unc} of them Joseph 'no' and Claude 'unclear'. Whether these are "
      f"the tick-mark images of disclosure 3 was not checked.")
    w("  - No verbal labels for κ (GRRAS item 14). The raters are not radiologists; agreement between them does not "
      "show that an answer is right, and overlap of R with an object does not show what a model uses (A9, Not claimed).")
    w("")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
