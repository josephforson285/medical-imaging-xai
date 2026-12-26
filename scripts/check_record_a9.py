"""Check the protocol's 'Record: visual check (A9)' independently of scripts/record_a9.py.

The agreement tables, kappa, p_o, p_e, answer counts and the per model and cell counts are recomputed
here from the two forms and the key (csv module, scikit-learn), not taken from agreement.json; the
bootstrap intervals and undefined counts, and R's measures, are compared with agreement.json and
per_map.csv (both recomputed independently by scripts/check_a9_analysis.py, rerun here). Times are
read from the rater records, hashes from the files, commits from git; both sheet and analysis
checkers are rerun with --planted for their counts. Table cells: tolerance half a unit in the last
shown decimal, with the number of decimals as stated; rows complete and in order.

Usage: python scripts/check_record_a9.py [--protocol docs/protocol.md | --record FILE] [--planted]
  --planted  plant mistakes in copies of the record's text, one at a time; each must be detected
Exit code 1 on any problem.
"""

import argparse
import csv
import hashlib
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
A9 = ROOT / "results/a9"
HEADING = "### Record: visual check (A9;"
RUNS = ["C1_seed0", "C2_seed0", "R1_seed0", "R2_seed0", "S1_seed0"]
CELLS = ["TP", "TN", "FP", "FN"]
CATS = ["yes", "no", "unclear"]
QS = ["marker", "device"]
RECORDED = {"joseph": "6bf1e0f2976dcdeeb466527ac25844c5f5661fa1ec659fcc5d62a515373bcad8",
            "claude": "f5125e063ffaec991867174b33d4405019dcd437eb8ea0fa8f8d09d877324951"}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def py(*args):
    return subprocess.run([sys.executable, "-I", *map(str, args)], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout


def section(text):
    assert text.count("### Record: visual check (A9") == 1, "record heading not found exactly once"
    start = text.index(HEADING)
    end = text.find("\n---\n", start)
    nxt = text.find("\n### ", start + 1)
    ends = [e for e in (end, nxt) if e != -1]
    return text[start:min(ends)] if ends else text[start:]


def read_form(path):
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    assert rows[0] == ["part", "item", "question", "answer"]
    return {(int(p), int(k), q): a for p, k, q, a in rows[1:]}


def facts():
    key = json.loads((A9 / "key.json").read_text())
    forms = {n: read_form(A9 / f"forms/form_{n}.csv") for n in ("joseph", "claude")}
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    F = {"key": key, "forms": forms,
         "A": json.loads((A9 / "agreement.json").read_text()),
         "M": json.loads((A9 / "sheet_manifest.json").read_text()),
         "per_map": list(csv.DictReader((A9 / "per_map.csv").read_text().splitlines())),
         "form_sha": {n: sha(A9 / f"forms/form_{n}.csv") for n in forms},
         "key_sha": sha(A9 / "key.json"),
         "open_sha": sha(A9 / "rater2_opening_message.txt"),
         "opening": (A9 / "rater2_opening_message.txt").read_text(encoding="utf-8"),
         "rec": {n: (A9 / f"forms/rater_record_{n}.txt").read_text(encoding="utf-8") for n in forms}}
    c = lambda *p: git("log", "-1", "--format=%H", "--", *p)
    F["commits"] = {"sheet": c("results/a9/sheet_manifest.json"), "forms": c("results/a9/forms"),
                    "key": c("results/a9/key.json"), "analysis": c("results/a9/agreement.json"),
                    "code": c("scripts/analyse_a9.py", "src/agreement.py", "src/a9_sheet.py", "src/stats.py"),
                    "record": c("scripts/record_a9.py", "scripts/check_record_a9.py")}
    sh = py(ROOT / "scripts/check_a9_sheet.py", "--out", A9 / "sheet", "--key", A9 / "key.json", "--planted")
    an = py(ROOT / "scripts/check_a9_analysis.py", "--key", A9 / "key.json", "--form", "joseph",
            A9 / "forms/form_joseph.csv", "--form", "claude", A9 / "forms/form_claude.csv", "--planted")
    F["sheet_ok"], F["analysis_ok"] = sh.startswith("sheet OK"), an.startswith("analysis OK")
    F["sheet_planted"] = re.search(r"planted: (\d+) of (\d+) detected", sh).groups()
    F["analysis_planted"] = re.search(r"planted: (\d+) of (\d+) detected", an).groups()
    return F


def check(sec, F):
    problems = []
    bad = problems.append
    A, M, key, forms = F["A"], F["M"], F["key"], F["forms"]

    def num(cell, truth, decimals, where):
        cell = cell.strip()
        m = re.fullmatch(r"-?\d+\.(\d+)", cell)
        if not m or len(m.group(1)) != decimals:
            bad(f"{where}: {cell!r} not a number with {decimals} decimals")
        elif abs(float(cell) - truth) > 0.5 * 10 ** -decimals + 1e-12:
            bad(f"{where}: {cell} vs true {truth}")

    def interval(cell, truth, where):
        m = re.fullmatch(r"\[(\S+), (\S+)\]", cell.strip())
        if truth is None or not m:
            bad(f"{where}: {cell!r} vs {truth}")
            return
        num(m.group(1), truth[0], 3, where + " low")
        num(m.group(2), truth[1], 3, where + " high")

    def integer(cell, truth, where):
        if cell.strip() != str(truth):
            bad(f"{where}: {cell.strip()!r} vs {truth}")

    def table(header_start, ncols):
        lines = sec.splitlines()
        hits = [k for k, l in enumerate(lines) if l.startswith(header_start)]
        if len(hits) != 1:
            bad(f"table {header_start!r} found {len(hits)} times")
            return []
        rows = []
        for l in lines[hits[0] + 2:]:
            if not l.startswith("|"):
                break
            row = [x.strip() for x in l.strip().strip("|").split("|")]
            if len(row) != ncols:
                bad(f"{header_start}: row with {len(row)} columns: {l}")
            rows.append(row)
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

    pre = lambda full: (lambda g: len(g) >= 7 and full.startswith(g))
    n1, n2 = len(key["part1"]), len(key["part2"])

    # answers per part and question, recomputed from the forms
    def answers(name, part, q):
        n = n1 if part == 1 else n2
        return [forms[name][(part, k, q)] for k in range(1, n + 1)]

    stats = {}
    for part in (1, 2):
        for q in QS:
            a, b = answers("joseph", part, q), answers("claude", part, q)
            T = confusion_matrix(a, b, labels=CATS)
            N = len(a)
            po = sum(x == y for x, y in zip(a, b)) / N
            pe = sum(a.count(k) * b.count(k) for k in CATS) / N ** 2
            stats[(part, q)] = {"T": T, "N": N, "po": po, "pe": pe, "kappa": cohen_kappa_score(a, b, labels=CATS),
                                "boot": A["pairs"]["joseph|claude"][f"part{part}"][q]}

    # agreement table
    rows = table("| Part | Question | Items |", 9)
    want = [(str(p), q) for p in (1, 2) for q in QS]
    if [(r[0], r[1]) for r in rows] != want:
        bad(f"agreement rows {[(r[0], r[1]) for r in rows]}")
    for row, (p, q) in zip(rows, [(1, "marker"), (1, "device"), (2, "marker"), (2, "device")]):
        if len(row) != 9:
            continue
        s, where = stats[(p, q)], f"agreement {p} {q}"
        integer(row[2], s["N"], where + " n")
        num(row[3], s["kappa"], 3, where + " kappa")
        interval(row[4], s["boot"]["kappa_interval"], where + " kappa interval")
        integer(row[5], s["boot"]["boot_kappa_undefined"], where + " undefined")
        num(row[6], s["po"], 3, where + " p_o")
        interval(row[7], s["boot"]["p_o_interval"], where + " p_o interval")
        num(row[8], s["pe"], 3, where + " p_e")

    # full tables
    rows = table("| Part | Question | Joseph |", 7)
    want = [(str(p), q, c) for p in (1, 2) for q in QS for c in CATS]
    if [tuple(r[:3]) for r in rows] != want:
        bad("full-table rows incomplete or out of order")
    for row in rows:
        if len(row) != 7 or tuple(row[:3]) not in want:
            continue
        T = stats[(int(row[0]), row[1])]["T"]
        i = CATS.index(row[2])
        for j in range(3):
            integer(row[3 + j], int(T[i][j]), f"full table {row[:3]} col {CATS[j]}")
        integer(row[6], int(T[i].sum()), f"full table {row[:3]} total")

    # Part 2 by model and cell, counts from key + forms, R measures from per_map.csv
    rows = table("| Model | Cell | Maps |", 8)
    want = [(r[:2], c) for r in RUNS for c in CELLS]
    if [(r[0], r[1]) for r in rows] != want:
        bad("model/cell rows incomplete or out of order")
    pm = {}
    for r in F["per_map"]:
        pm.setdefault((r["run"], r["cell"]), []).append(r)
    for row in rows:
        if len(row) != 8 or (row[0], row[1]) not in want:
            continue
        run = RUNS[[x[:2] for x in RUNS].index(row[0])]
        items = [e["item"] for e in key["part2"] if e["run"] == run and e["cell"] == row[1]]
        where = f"cell {row[0]} {row[1]}"
        integer(row[2], len(items), where + " maps")
        for col, q in ((3, "marker"), (4, "device")):
            j = sum(forms["joseph"][(2, k, q)] == "yes" for k in items)
            cl = sum(forms["claude"][(2, k, q)] == "yes" for k in items)
            both = sum(forms["joseph"][(2, k, q)] == forms["claude"][(2, k, q)] == "yes" for k in items)
            integer(row[col], f"{j} / {cl} / {both}", where + " " + q)
        maps = pm[(run, row[1])]
        if sorted(int(m["item"]) for m in maps) != sorted(items):
            bad(where + ": per_map items differ from the key")
        for col, field in ((5, "r_area"), (6, "r_border_share")):
            v = [float(m[field]) for m in maps]
            m_ = re.fullmatch(r"(\S+) \[(\S+), (\S+)\]", row[col])
            if not m_:
                bad(f"{where} {field}: {row[col]!r}")
                continue
            for g, t, nm in zip(m_.groups(), (statistics.median(v), min(v), max(v)), ("median", "min", "max")):
                num(g, t, 3, f"{where} {field} {nm}")
        integer(row[7], sum(int(m["r_touches_border"]) for m in maps), where + " touches border")

    # prose: sheet, hashes, commits, checks
    co = F["commits"]
    claim(r"made once from the clean tree at commit (\w+) and committed in (\w+) before any rating: (\d+) test "
          r"X-rays \(Part 1\) and the (\d+) displayed maps \(Part 2\), (\d+) items",
          pre(M["code_commit"]), pre(co["sheet"]), n1, n2, n1 + n2)
    claim(r"Key SHA-256 (\w+)\.\.\., recorded in the manifest", lambda g: F["key_sha"].startswith(g) and M["key_sha256"] == F["key_sha"])
    claim(r"(\d+) of (\d+) planted mistakes detected\. The rating folder", *F["sheet_planted"])
    if not F["sheet_ok"] or not F["analysis_ok"]:
        bad("a checker did not pass")
    claim(r"\*\*Commits, in A9's order:\*\* sheet (\w+); both forms and rater records, unchanged, (\w+); key (\w+); "
          r"analysis (\w+)\.", pre(co["sheet"]), pre(co["forms"]), pre(co["key"]), pre(co["analysis"]))
    for a_, b_ in (("code", "sheet"), ("sheet", "forms"), ("forms", "key"), ("key", "analysis")):
        if subprocess.run(["git", "merge-base", "--is-ancestor", co[a_], co[b_]], cwd=ROOT).returncode or co[a_] == co[b_]:
            bad(f"commit order {a_} before {b_}")
    for n in ("joseph", "claude"):
        if F["form_sha"][n] != RECORDED[n] or A["inputs"]["forms_sha256"][n] != RECORDED[n]:
            bad(f"{n}: form hash")
    claim(r"Form handed in 16:06 CAT with SHA-256 (\w+)\.\.\.", pre(RECORDED["joseph"]))
    claim(r"Form SHA-256 (\w+)\.\.\.\.", pre(RECORDED["claude"]))
    claim(r"the checked form is the one recorded \((\w+)\.\.\.\)", pre(RECORDED["joseph"]))
    claim(r"last changed in commit (\w+) \(before any rating\) and unchanged since, run once at commit (\w+) ",
          pre(co["code"]), pre(A["code_commit"]))
    if git("diff", "--stat", co["code"], "HEAD", "--", "scripts/analyse_a9.py", "src/agreement.py", "src/a9_sheet.py",
           "src/stats.py"):
        bad("analysis code changed since its last commit")
    claim(r"([\d,]+) resamples of the (\d+) X-rays, `default_rng\((\d+)\)`",
          f"{A['settings']['n_boot']:,}", A["n_xrays"], A["settings"]["seed"])
    v = A["versions"]
    claim(r"Software: Python (\S+), NumPy (\S+), SciPy (\S+)\.", v["python"], v["numpy"], v["scipy"])
    claim(r"(\d+) of (\d+) planted\s+mistakes detected\.\n", *F["analysis_planted"])
    claim(r"`scripts/check_record_a9.py` \(commit (\w+);",
          lambda g: g == "DRAFT" or (pre(co["record"])(g) and not git("status", "--porcelain", "--",
                                                                           "scripts/record_a9.py", "scripts/check_record_a9.py")))

    # prose: rater records
    rj, rc = F["rec"]["joseph"], F["rec"]["claude"]
    tj = re.search(r"start \([^)]*\): .*?(\d\d:\d\d) CAT", rj).group(1), re.search(r"end \([^)]*\): .*?(\d\d:\d\d) CAT", rj).group(1)
    claim(r"Rated outside the repository on 2026-12-21, (\d\d:\d\d)-(\d\d:\d\d) CAT", *tj)
    dev = re.search(r"device and screen used to view the sheet: (.*)", rj).group(1).strip()
    claim(r'device and screen as recorded: "([^"]*)"', dev)
    claim(r"zoomed in: (\w+)\.", re.search(r"zoomed in \([^)]*\): (\w+)", rj).group(1))
    cs = re.search(r"start \([^)]*\): 2026-12-21 (\d\d:\d\d:\d\d)", rc).group(1)
    ce = re.search(r"end \([^)]*\): 2026-12-21 (\d\d:\d\d:\d\d)", rc).group(1)
    secs = lambda t: int(t[:2]) * 3600 + int(t[3:5]) * 60 + int(t[6:])
    d = secs(ce) - secs(cs)
    claim(r"Rated 2026-12-21, (\S+)-(\S+) CAT \((\d+) min (\d+) s for (\d+) items\)", cs, ce, d // 60, d % 60, n1 + n2)
    claim(r"`(claude-opus-5-5)`, effort (high)", lambda g: g in re.search(r"rater \([^)]*\): (.*)", rc).group(1),
          lambda g: f"effort: {g}" in rc)
    claim(r"`results/a9/rater2_opening_message.txt`, SHA-256 (\w+)\.\.\., the text as given to Joseph",
          lambda g: F["open_sha"].startswith(g) and len(g) >= 8)
    q3 = re.search(r"exact model ID and effort setting \((effort: \w+, set by Joseph with /model)\)", F["opening"])
    if not q3 or q3.group(1) not in rc or "rater2_opening_message.txt" not in git("ls-files", "results/a9"):
        bad("opening message: step 3 not quoted in the rater record, or file not committed")
    claim(r"compacted at Part (\d), item (\d+), after", *re.search(r"compacted .*? at Part (\d) item (\d+)", rc).groups())
    claim(r"changed one earlier\s+answer \(Part (\d), item (\d+)\)",
          *re.search(r"changed one earlier answer \(Part (\d) item (\d+)", rc).groups())
    claim(r"That record states one answer \(Part (\d), item (\d+), (\w+): (\w+)\)",
          "1", "1", "marker", forms["claude"][(1, 1, "marker")])

    # prose: observed
    s2m = stats[(2, "marker")]
    claim(r"Part 2, marker: p_o (\S+) but κ (\S+) with a\s+wide interval; 'yes' is rare \(Joseph (\d+), Claude (\d+) "
          r"of (\d+)\), so p_e is (\S+)\.",
          lambda g: abs(float(g) - s2m["po"]) <= 5e-4, lambda g: abs(float(g) - s2m["kappa"]) <= 5e-4,
          answers("joseph", 2, "marker").count("yes"), answers("claude", 2, "marker").count("yes"), n2,
          lambda g: abs(float(g) - s2m["pe"]) <= 5e-4)
    unc = {n: ", ".join(str(answers(n, p, q).count("unclear")) for p in (1, 2) for q in QS) for n in forms}
    claim(r"device\): Joseph ([\d, ]+); Claude ([\d, ]+)\.", unc["joseph"], unc["claude"])
    T1 = stats[(1, "marker")]["T"]
    claim(r"Part 1, marker: (\d+) disagreements, (\d+) of them Joseph 'no' and Claude 'unclear'",
          int(n1 - T1.trace()), int(T1[1][2]))
    return problems


PLANTS = [
    ("kappa rounding", "| 1 | marker | 80 | 0.739 |", "| 1 | marker | 80 | 0.740 |"),
    ("kappa interval", "[0.148, 0.854]", "[0.148, 0.845]"),
    ("p_o value", "| 0.947 |", "| 0.974 |"),
    ("p_e decimals", "| 0.616 |", "| 0.62 |"),
    ("undefined resamples", "| 1 | 0.947 |", "| 0 | 0.947 |"),
    ("full table cell", "| 1 | marker | no | 1 | 57 | 7 | 65 |", "| 1 | marker | no | 1 | 58 | 6 | 65 |"),
    ("full table transposed row", "| 2 | device | no | 3 | 112 | 2 | 117 |", "| 2 | device | no | 2 | 112 | 3 | 117 |"),
    ("full table row dropped", "| 2 | device | unclear | 0 | 1 | 0 | 1 |\n", ""),
    ("cell maps", "| R2 | FN | 3 |", "| R2 | FN | 2 |"),
    ("cell both-yes", "| C2 | TP | 8 | 1 / 0 / 0 | 2 / 3 / 2 |", "| C2 | TP | 8 | 1 / 0 / 0 | 2 / 3 / 3 |"),
    ("raters swapped in a cell", "| R1 | TP | 8 | 0 / 1 / 0 |", "| R1 | TP | 8 | 1 / 0 / 0 |"),
    ("R area", "0.669 [0.550, 0.892]", "0.669 [0.550, 0.829]"),
    ("R border share", "0.495 [0.369, 0.837]", "0.459 [0.369, 0.837]"),
    ("touches border", "| 0.092 [0.000, 0.244] | 3 |", "| 0.092 [0.000, 0.244] | 4 |"),
    ("sheet commit", "committed in 95db708 before", "committed in 0946fcb before"),
    ("commit order", "key e2052cb; analysis d5a65ba", "key d5a65ba; analysis e2052cb"),
    ("form hash", "Form SHA-256 f5125e06....", "Form SHA-256 f5125e60...."),
    ("rating time", "(13 min 41 s for 211 items)", "(13 min 26 s for 211 items)"),
    ("Joseph's times", "11:00-15:48 CAT", "11:00-15:58 CAT"),
    ("compaction item", "compacted at Part 2, item 89", "compacted at Part 2, item 98"),
    ("stated answer", "(Part 1, item 1, marker: unclear)", "(Part 1, item 1, marker: no)"),
    ("unclear counts", "Claude 7, 2, 4, 2.", "Claude 7, 2, 2, 4."),
    ("disagreements", "8 disagreements, 7 of them", "8 disagreements, 6 of them"),
    ("resamples", "2,000 resamples of the 80 X-rays", "2,000 resamples of the 131 X-rays"),
    ("analysis planted", "19 of 19 planted", "18 of 19 planted"),
    ("opening message hash", "rater2_opening_message.txt`, SHA-256 ", "rater2_opening_message.txt`, SHA-256 0"),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "docs/protocol.md"))
    ap.add_argument("--record", default=None, help="a file holding only the record (a draft)")
    ap.add_argument("--planted", action="store_true")
    args = ap.parse_args(argv)
    sec = section(Path(args.record or args.protocol).read_text())
    F = facts()
    problems = check(sec, F)
    print("\n".join(problems) if problems else "record OK: all tables and stated numbers agree with the source files")
    if problems:
        sys.exit(1)
    if args.planted:
        missed = []
        for name, old, new in PLANTS:
            if sec.count(old) != 1:
                sys.exit(f"plant {name!r}: text found {sec.count(old)} times")
            found = check(sec.replace(old, new), F)
            print(f"planted: {name}: {'detected: ' + found[0][:80] if found else 'MISSED'}")
            if not found:
                missed.append(name)
        if missed:
            sys.exit(f"{len(missed)} planted mistakes missed")
        print(f"all {len(PLANTS)} planted mistakes detected")


if __name__ == "__main__":
    main()
