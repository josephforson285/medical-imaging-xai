"""Analysis of the blinded visual check (protocol A9): agreement between raters and descriptive
counts. Run once, after both forms are committed; plotting only, no model, no image.

Inputs: the key and the sheet manifest (scripts/make_a9_sheet.py; the key's SHA-256 must equal the
manifest's), the stored maps (results/gradcam/gradcam.npz, for R), and one form per rater with
the SHA-256 recorded when it was handed in (A9: Joseph's recorded before Claude's session).

Per rater pair (forms in the order given) and per part and question: Cohen's kappa (unweighted,
yes / no / unclear), p_o, p_e and the full 3 x 3 table (rows: first rater), with 95 % percentile
bootstrap intervals for kappa and p_o from one set of 2,000 resamples of the 80 X-rays
(src.agreement; Part 2 resamples every map of each drawn X-ray). Per rater: answer counts. Per
model and cell (Part 2): answer counts per rater, the count where a pair both answer "yes", and
R's area and border share (median, min, max) and the number of R touching the border.
Per map and per X-ray: every answer and R's measures (per_map.csv, per_xray.csv).

Usage: python scripts/analyse_a9.py --key FILE --form NAME PATH SHA256 [--form ...]
                                    [--manifest F] [--out DIR] [--dry-run]
  --dry-run  allow a dry-run manifest and a dirty tree.
Refuses to overwrite.
"""

import argparse
import csv
import hashlib
import io
import json
import platform
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scipy  # noqa: E402
import torch  # noqa: E402

from src import a9_sheet as S  # noqa: E402
from src.agreement import CATEGORIES, LEVEL, N_BOOT, SEED, agreement, resample_indices  # noqa: E402
from src.gradcam import CELLS  # noqa: E402
from src.gradcam_analysis import GRADCAM_RUNS  # noqa: E402
from src.train import code_commit  # noqa: E402

OUTPUTS = ("agreement.json", "per_map.csv", "per_xray.csv")
NAME = re.compile(r"^[a-z][a-z0-9_-]*$")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def stats(values):
    v = np.asarray(values, dtype=np.float64)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}


def counts(answers):
    c = Counter(answers)
    return {k: c.get(k, 0) for k in CATEGORIES}


def csv_text(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--form", nargs=3, action="append", metavar=("NAME", "PATH", "SHA256"), required=True)
    ap.add_argument("--manifest", default=str(ROOT / "results/a9/sheet_manifest.json"))
    ap.add_argument("--out", default=str(ROOT / "results/a9"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    for name in OUTPUTS:
        if (out / name).exists():
            raise SystemExit(f"{out / name} exists; not overwriting")
    commit = code_commit()
    if not args.dry_run and (commit is None or commit.endswith("+dirty")):
        raise SystemExit(f"code commit {commit}: run from a clean, committed tree")

    # --- key and manifest ---------------------------------------------------------------
    manifest = json.loads(Path(args.manifest).read_text())
    key_bytes = Path(args.key).read_bytes()
    if sha256_bytes(key_bytes) != manifest["key_sha256"]:
        raise SystemExit("key SHA-256 differs from the sheet manifest")
    if manifest["dry_run"] and not args.dry_run:
        raise SystemExit("the sheet manifest is from a dry run")
    key = json.loads(key_bytes)
    summary_path = ROOT / "results/gradcam/summary.json"
    gradcam_path = ROOT / "results/gradcam/gradcam.npz"
    for p, k in ((summary_path, "summary"), (gradcam_path, "gradcam")):
        if sha256_bytes(p.read_bytes()) != manifest["inputs"][k]["sha256"]:
            raise SystemExit(f"{p.name} differs from the file the sheet was made from")
    displayed = {r: json.loads(summary_path.read_text())["runs"][r]["displayed"] for r in GRADCAM_RUNS}
    rebuilt = S.make_key(displayed)
    if {k: key[k] for k in ("seed", "part1", "part2")} != rebuilt:
        raise SystemExit("key differs from the one rebuilt from summary.json")
    n1, n2 = len(key["part1"]), len(key["part2"])

    # --- forms ---------------------------------------------------------------------------
    names = [f[0] for f in args.form]
    if len(set(names)) != len(names) or not all(NAME.match(n) for n in names):
        raise SystemExit(f"rater names must be distinct, lower case: {names}")
    forms, form_sha = {}, {}
    for name, path, want in args.form:
        data = Path(path).read_bytes()
        form_sha[name] = sha256_bytes(data)
        if form_sha[name] != want.lower():
            raise SystemExit(f"{name}: form SHA-256 {form_sha[name]} is not the recorded {want}")
        try:
            forms[name] = S.read_form(data, n1, n2)
        except S.FormError as e:
            raise SystemExit(f"{name}: {e}") from None

    def answers(name, part, q):
        return [forms[name][(part, k, q)] for k in range(1, (n1 if part == 1 else n2) + 1)]

    # --- clusters (X-rays) and resamples -----------------------------------------------------
    ids = np.array(sorted(e["test_index"] for e in key["part1"]))
    if len(set(ids.tolist())) != n1 or set(e["test_index"] for e in key["part2"]) != set(ids.tolist()):
        raise SystemExit("Part 1 X-rays are not the distinct X-rays of Part 2")
    clusters = {1: np.array([e["test_index"] for e in key["part1"]]),
                2: np.array([e["test_index"] for e in key["part2"]])}
    idx = resample_indices(len(ids), N_BOOT, SEED)

    # --- R measures ----------------------------------------------------------------------
    with np.load(gradcam_path) as g:
        trained = {r: g[f"{r}_trained"] for r in GRADCAM_RUNS}
    meas = {}
    for e in key["part2"]:
        meas[e["item"]] = S.measures(S.region(trained[e["run"]][e["test_index"]])[0])
    areas = np.array([m["area"] for m in meas.values()])
    check = {"touches_edge": sum(m["touches_edge"] for m in meas.values()),
             "holes": sum(m["hole"] for m in meas.values()),
             "parts": {str(k): v for k, v in sorted(Counter(m["parts"] for m in meas.values()).items())},
             "area_min": round(float(areas.min()), 3), "area_max": round(float(areas.max()), 3),
             "area_median": round(float(np.median(areas)), 3)}
    if any(check[k] != manifest["r_measures"][k] for k in check):
        raise SystemExit("R measures differ from the sheet manifest")

    # --- agreement -------------------------------------------------------------------------
    result = {
        "code_commit": commit, "dry_run": args.dry_run,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__},
        "settings": {"categories": list(CATEGORIES), "n_boot": N_BOOT, "seed": SEED, "level": LEVEL,
                     "questions": list(S.QUESTIONS), "first_rater_is_rows": True},
        "inputs": {"key_sha256": manifest["key_sha256"], "manifest_sha256": sha256_bytes(Path(args.manifest).read_bytes()),
                   "gradcam_sha256": manifest["inputs"]["gradcam"]["sha256"], "forms_sha256": form_sha},
        "raters": names, "n_items": {"part1": n1, "part2": n2}, "n_xrays": len(ids),
        "answers": {n: {f"part{p}": {q: counts(answers(n, p, q)) for q in S.QUESTIONS} for p in (1, 2)} for n in names},
        "pairs": {},
    }
    for a, b in combinations(names, 2):
        result["pairs"][f"{a}|{b}"] = {
            f"part{p}": {q: agreement(answers(a, p, q), answers(b, p, q), clusters[p], ids, idx) for q in S.QUESTIONS}
            for p in (1, 2)}

    # --- per model and cell (Part 2) --------------------------------------------------------
    by = {}
    for r in GRADCAM_RUNS:
        by[r] = {}
        for c in CELLS:
            mine = [e["item"] for e in key["part2"] if e["run"] == r and e["cell"] == c]
            entry = {"n_maps": len(mine),
                     "answers": {n: {q: counts([forms[n][(2, k, q)] for k in mine]) for q in S.QUESTIONS} for n in names},
                     "both_yes": {f"{a}|{b}": {q: sum(forms[a][(2, k, q)] == forms[b][(2, k, q)] == "yes" for k in mine)
                                               for q in S.QUESTIONS} for a, b in combinations(names, 2)}}
            if mine:
                entry["r_area"] = stats([meas[k]["area"] for k in mine])
                entry["r_border_share"] = stats([meas[k]["border_share"] for k in mine])
                entry["r_touches_border"] = sum(meas[k]["touches_border"] for k in mine)
            by[r][c] = entry
    result["part2_by_model_cell"] = by
    if sum(by[r][c]["n_maps"] for r in GRADCAM_RUNS for c in CELLS) != n2:
        raise SystemExit("maps per model and cell do not add up")

    # --- per map and per X-ray files --------------------------------------------------------
    order = sorted(key["part2"], key=lambda e: (GRADCAM_RUNS.index(e["run"]), CELLS.index(e["cell"]), e["test_index"]))
    map_rows = [[e["run"], e["cell"], e["test_index"], e["item"], repr(meas[e["item"]]["area"]),
                 repr(meas[e["item"]]["border_share"]), int(meas[e["item"]]["touches_border"]),
                 int(meas[e["item"]]["touches_edge"]), meas[e["item"]]["parts"]]
                + [forms[n][(2, e["item"], q)] for n in names for q in S.QUESTIONS] for e in order]
    xray_rows = [[e["test_index"], e["item"]] + [forms[n][(1, e["item"], q)] for n in names for q in S.QUESTIONS]
                 for e in sorted(key["part1"], key=lambda e: e["test_index"])]
    rater_cols = [f"{n}_{q}" for n in names for q in S.QUESTIONS]
    out.mkdir(parents=True, exist_ok=True)
    (out / "per_map.csv").write_text(csv_text(
        ["run", "cell", "test_index", "item", "r_area", "r_border_share", "r_touches_border", "r_touches_edge", "r_parts"]
        + rater_cols, map_rows))
    (out / "per_xray.csv").write_text(csv_text(["test_index", "item"] + rater_cols, xray_rows))
    result["outputs"] = {n: sha256_bytes((out / n).read_bytes()) for n in ("per_map.csv", "per_xray.csv")}
    (out / "agreement.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(f"wrote {', '.join(OUTPUTS)} to {out} for raters {names} (commit {commit}{', DRY RUN' if args.dry_run else ''})")


if __name__ == "__main__":
    main()
