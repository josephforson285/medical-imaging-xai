"""Check the A9 analysis (scripts/analyse_a9.py) independently of src.agreement and src.a9_sheet.

Recomputed here: the forms (csv module, own rules), the item -> X-ray links from the key, every
kappa, p_o, p_e and table (scikit-learn), the bootstrap (own default_rng(20261223) draws, each
resample's answers expanded item by item, scikit-learn on each), the percentile intervals
(numpy.percentile), answer counts and per model and cell counts by loops, R's measures (the
functions of scripts/check_a9_sheet.py, which do not use src), and both CSV files. Every value
in agreement.json is compared (floats to 1e-12), and every key of it must be expected here.

Usage: python scripts/check_a9_analysis.py --key FILE --form NAME PATH [--form ...]
                                            [--manifest F] [--out DIR] [--allow-dry-run] [--planted]
  --planted  plant mistakes in copies of the outputs, one at a time; each must be detected.
Exit code 1 on any problem.
"""

import argparse
import copy
import csv
import hashlib
import importlib.util
import io
import json
import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
RUNS = ["C1_seed0", "C2_seed0", "R1_seed0", "R2_seed0", "S1_seed0"]
CELLS = ["TP", "TN", "FP", "FN"]
CATS = ["yes", "no", "unclear"]
QS = ["marker", "device"]
N_BOOT, SEED, LEVEL = 2000, 20261223, 0.95


def load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(b):
    return hashlib.sha256(b).hexdigest()


def parse_form(path, n1, n2):
    rows = list(csv.reader(io.StringIO(Path(path).read_bytes().decode("utf-8"), newline="")))
    assert rows[0] == ["part", "item", "question", "answer"], "header"
    want = [(p, k, q) for p, n in ((1, n1), (2, n2)) for k in range(1, n + 1) for q in QS]
    assert len(rows) - 1 == len(want), "row count"
    out = {}
    for w, r in zip(want, rows[1:]):
        assert len(r) == 4 and (int(r[0]), int(r[1]), r[2]) == w and r[1] == str(w[1]) and r[3] in CATS, f"row {r}"
        out[w] = r[3]
    return out


def sk_kappa(a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = cohen_kappa_score(a, b, labels=CATS)
    return None if np.isnan(k) else float(k)


def pair_values(a, b, item_cluster, ids, idx):
    """a, b: answers by item (list); item_cluster: X-ray of each item."""
    t = confusion_matrix(a, b, labels=CATS)
    n = t.sum()
    p_o = np.trace(t) / n
    p_e = float((t.sum(1) * t.sum(0)).sum()) / n ** 2
    k = sk_kappa(a, b)
    if (k is None) != (p_e == 1.0):
        raise AssertionError("sklearn and p_e disagree on undefined kappa")
    items_of = {c: [i for i, x in enumerate(item_cluster) if x == c] for c in ids}
    kb, pb = [], []
    for row in idx:
        sel = [i for j in row for i in items_of[ids[j]]]
        aa, bb = [a[i] for i in sel], [b[i] for i in sel]
        kb.append(sk_kappa(aa, bb))
        pb.append(sum(x == y for x, y in zip(aa, bb)) / len(sel))
    defined = [v for v in kb if v is not None]
    return {"n": int(n), "p_o": float(p_o), "p_e": p_e, "kappa": k, "categories": CATS, "table": t.tolist(),
            "n_clusters": len(ids), "n_boot": len(idx), "level": LEVEL,
            "kappa_interval": (np.percentile(defined, [2.5, 97.5]).tolist() if k is not None and defined else None),
            "boot_kappa_undefined": len(kb) - len(defined),
            "p_o_interval": np.percentile(pb, [2.5, 97.5]).tolist()}


def expected(key, forms, gradcam_path):
    """Everything agreement.json and the CSV files report, recomputed."""
    sheet_check = load_by_path("check_a9_sheet", ROOT / "scripts/check_a9_sheet.py")
    names = list(forms)
    n1, n2 = len(key["part1"]), len(key["part2"])
    ids = sorted(e["test_index"] for e in key["part1"])
    xr = {1: [e["test_index"] for e in sorted(key["part1"], key=lambda e: e["item"])],
          2: [e["test_index"] for e in sorted(key["part2"], key=lambda e: e["item"])]}
    idx = np.random.default_rng(SEED).integers(0, len(ids), (N_BOOT, len(ids)))
    ans = {(n, p, q): [forms[n][(p, k, q)] for k in range(1, (n1 if p == 1 else n2) + 1)]
           for n in names for p in (1, 2) for q in QS}
    exp = {"raters": names, "n_items": {"part1": n1, "part2": n2}, "n_xrays": len(ids),
           "settings": {"categories": CATS, "n_boot": N_BOOT, "seed": SEED, "level": LEVEL, "questions": QS,
                        "first_rater_is_rows": True},
           "answers": {n: {f"part{p}": {q: {c: ans[(n, p, q)].count(c) for c in CATS} for q in QS} for p in (1, 2)}
                       for n in names},
           "pairs": {f"{a}|{b}": {f"part{p}": {q: pair_values(ans[(a, p, q)], ans[(b, p, q)], xr[p], ids, idx)
                                               for q in QS} for p in (1, 2)}
                     for a, b in combinations(names, 2)}}
    border = np.zeros((224, 224), bool)
    border[:22] = border[-22:] = True
    border[:, :22] = border[:, -22:] = True
    with np.load(gradcam_path) as g:
        maps = {r: g[f"{r}_trained"] for r in RUNS}
    meas = {}
    for e in key["part2"]:
        R = sheet_check.bright_region(maps[e["run"]][e["test_index"]])
        m = sheet_check.r_measures(R)
        meas[e["item"]] = {**m, "border_share": (R & border).sum() / R.sum(), "touches_border": bool((R & border).any())}
    by = {}
    for r in RUNS:
        by[r] = {}
        for c in CELLS:
            mine = [e["item"] for e in key["part2"] if (e["run"], e["cell"]) == (r, c)]
            d = {"n_maps": len(mine),
                 "answers": {n: {q: {v: sum(forms[n][(2, k, q)] == v for k in mine) for v in CATS} for q in QS} for n in names},
                 "both_yes": {f"{a}|{b}": {q: sum(forms[a][(2, k, q)] == "yes" and forms[b][(2, k, q)] == "yes" for k in mine)
                                           for q in QS} for a, b in combinations(names, 2)}}
            if mine:
                for field, src in (("r_area", "area"), ("r_border_share", "border_share")):
                    v = [meas[k][src] for k in mine]
                    d[field] = {"median": float(np.median(v)), "min": float(min(v)), "max": float(max(v))}
                d["r_touches_border"] = sum(meas[k]["touches_border"] for k in mine)
            by[r][c] = d
    exp["part2_by_model_cell"] = by
    rows = sorted(key["part2"], key=lambda e: (RUNS.index(e["run"]), CELLS.index(e["cell"]), e["test_index"]))
    per_map = [[e["run"], e["cell"], e["test_index"], e["item"], meas[e["item"]]["area"], meas[e["item"]]["border_share"],
                int(meas[e["item"]]["touches_border"]), int(meas[e["item"]]["touches_edge"]), meas[e["item"]]["parts"]]
               + [forms[n][(2, e["item"], q)] for n in names for q in QS] for e in rows]
    per_xray = [[e["test_index"], e["item"]] + [forms[n][(1, e["item"], q)] for n in names for q in QS]
                for e in sorted(key["part1"], key=lambda e: e["test_index"])]
    return exp, per_map, per_xray


def compare(got, want, path, bad):
    if isinstance(want, dict):
        if not isinstance(got, dict) or set(got) != set(want):
            bad(f"{path}: keys {sorted(got) if isinstance(got, dict) else got} vs {sorted(want)}")
            return
        for k in want:
            compare(got[k], want[k], f"{path}.{k}", bad)
    elif isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            bad(f"{path}: {got} vs {want}")
            return
        for i, (g, w) in enumerate(zip(got, want)):
            compare(g, w, f"{path}[{i}]", bad)
    elif isinstance(want, float) and not isinstance(want, bool):
        if not isinstance(got, (int, float)) or isinstance(got, bool) or abs(got - want) > 1e-12:
            bad(f"{path}: {got} vs {want}")
    elif got != want or type(got) is not type(want):
        bad(f"{path}: {got!r} vs {want!r}")


def check(out, key_path, manifest_path, forms_given, allow_dry_run=False):
    problems = []
    bad = problems.append
    out = Path(out)
    res = json.loads((out / "agreement.json").read_text())
    man = json.loads(Path(manifest_path).read_text())
    key_bytes = Path(key_path).read_bytes()
    key = json.loads(key_bytes)
    if sha(key_bytes) != man["key_sha256"] or res["inputs"]["key_sha256"] != man["key_sha256"]:
        bad("key SHA-256 differs from the manifest or the analysis")
    if res["inputs"]["manifest_sha256"] != sha(Path(manifest_path).read_bytes()):
        bad("manifest SHA-256 differs")
    gradcam = ROOT / "results/gradcam/gradcam.npz"
    if sha(gradcam.read_bytes()) != res["inputs"]["gradcam_sha256"] or res["inputs"]["gradcam_sha256"] != man["inputs"]["gradcam"]["sha256"]:
        bad("gradcam.npz SHA-256 differs")
    if (res["dry_run"] or man["dry_run"]) and not allow_dry_run:
        bad("analysis or sheet from a dry run")
    if not allow_dry_run and (res["code_commit"] is None or res["code_commit"].endswith("+dirty")):
        bad("analysis not run from a clean commit")
    n1, n2 = len(key["part1"]), len(key["part2"])
    forms = {}
    for name, path in forms_given:
        forms[name] = parse_form(path, n1, n2)
        if res["inputs"]["forms_sha256"].get(name) != sha(Path(path).read_bytes()):
            bad(f"{name}: form SHA-256 differs from the analysis")
    if set(res["inputs"]["forms_sha256"]) != set(forms):
        bad("forms in the analysis differ from those given here")
    exp, per_map, per_xray = expected(key, forms, gradcam)
    want_keys = set(exp) | {"code_commit", "dry_run", "versions", "inputs", "outputs"}
    if set(res) != want_keys:
        bad(f"agreement.json keys: unexpected {sorted(set(res) - want_keys)}, missing {sorted(want_keys - set(res))}")
    for k in exp:
        if k in res:
            compare(res[k], exp[k], k, bad)
    for name, rows in (("per_map.csv", per_map), ("per_xray.csv", per_xray)):
        data = (out / name).read_bytes()
        if res["outputs"].get(name) != sha(data):
            bad(f"{name}: SHA-256 differs from agreement.json")
        got = list(csv.reader(io.StringIO(data.decode(), newline="")))
        cols = len(rows[0]) if rows else 0
        if len(got) != len(rows) + 1 or any(len(g) != cols for g in got[1:]):
            bad(f"{name}: shape")
            continue
        for i, (g, w) in enumerate(zip(got[1:], rows)):
            for j, (gv, wv) in enumerate(zip(g, w)):
                same = abs(float(gv) - wv) <= 1e-15 if isinstance(wv, (float, np.floating)) else gv == str(wv)
                if not same:
                    bad(f"{name} row {i + 1} column {got[0][j]}: {gv} vs {wv}")
    return problems


# --- planted mistakes ---------------------------------------------------------------------

def _json_plant(f):
    def g(d):
        p = d / "agreement.json"
        j = json.loads(p.read_text())
        f(j)
        p.write_text(json.dumps(j, indent=1))
    return g


def _csv_plant(name, f):
    def g(d):
        p = d / name
        rows = list(csv.reader(io.StringIO(p.read_text(), newline="")))
        f(rows)
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(rows)
        p.write_text(buf.getvalue())
        j = json.loads((d / "agreement.json").read_text())
        j["outputs"][name] = sha(p.read_bytes())          # so the content check must find it
        (d / "agreement.json").write_text(json.dumps(j, indent=1))
    return g


def plants(res):
    pair = next(iter(res["pairs"]))
    r0 = res["raters"][0]

    def first_defined(j):
        for p in ("part1", "part2"):
            for q in QS:
                if j["pairs"][pair][p][q]["kappa"] is not None:
                    return j["pairs"][pair][p][q]
        raise AssertionError("no defined kappa to plant in")

    def flip(v):
        return "no" if v != "no" else "yes"

    return [
        ("kappa changed by 1e-6", _json_plant(lambda j: first_defined(j).__setitem__("kappa", first_defined(j)["kappa"] + 1e-6))),
        ("kappa interval bound changed", _json_plant(lambda j: first_defined(j)["kappa_interval"].__setitem__(0, first_defined(j)["kappa_interval"][0] - 0.001))),
        ("p_o interval bound changed", _json_plant(lambda j: j["pairs"][pair]["part2"]["device"]["p_o_interval"].__setitem__(1, 0.5))),
        ("table transposed", _json_plant(lambda j: j["pairs"][pair]["part2"]["marker"].__setitem__("table", np.array(j["pairs"][pair]["part2"]["marker"]["table"]).T.tolist() if np.array(j["pairs"][pair]["part2"]["marker"]["table"]).T.tolist() != j["pairs"][pair]["part2"]["marker"]["table"] else [[0, 0, 0]] * 3))),
        ("p_e changed", _json_plant(lambda j: j["pairs"][pair]["part1"]["marker"].__setitem__("p_e", j["pairs"][pair]["part1"]["marker"]["p_e"] + 0.01))),
        ("undefined resample count changed", _json_plant(lambda j: j["pairs"][pair]["part1"]["device"].__setitem__("boot_kappa_undefined", j["pairs"][pair]["part1"]["device"]["boot_kappa_undefined"] + 1))),
        ("n_boot changed", _json_plant(lambda j: j["settings"].__setitem__("n_boot", 1999))),
        ("raters swapped", _json_plant(lambda j: j.__setitem__("raters", j["raters"][::-1]))),
        ("answer count changed", _json_plant(lambda j: j["answers"][r0]["part1"]["marker"].__setitem__("yes", j["answers"][r0]["part1"]["marker"]["yes"] + 1))),
        ("both-yes count changed", _json_plant(lambda j: j["part2_by_model_cell"]["C1_seed0"]["TP"]["both_yes"][pair].__setitem__("device", j["part2_by_model_cell"]["C1_seed0"]["TP"]["both_yes"][pair]["device"] + 1))),
        ("R area median changed", _json_plant(lambda j: j["part2_by_model_cell"]["R2_seed0"]["FP"]["r_area"].__setitem__("median", j["part2_by_model_cell"]["R2_seed0"]["FP"]["r_area"]["median"] + 1e-9))),
        ("R touching the border miscounted", _json_plant(lambda j: j["part2_by_model_cell"]["S1_seed0"]["TN"].__setitem__("r_touches_border", j["part2_by_model_cell"]["S1_seed0"]["TN"]["r_touches_border"] - 1))),
        ("an extra key in agreement.json", _json_plant(lambda j: j.__setitem__("note", "x"))),
        ("a kappa interval added or removed", _json_plant(lambda j: j["pairs"][pair]["part1"]["marker"].__setitem__("kappa_interval", [0.0, 1.0]) if j["pairs"][pair]["part1"]["marker"]["kappa_interval"] is None else j["pairs"][pair]["part1"]["marker"].__setitem__("kappa_interval", None))),
        ("a form hash changed", _json_plant(lambda j: j["inputs"]["forms_sha256"].__setitem__(r0, "0" * 64))),
        ("per_map: an answer changed", _csv_plant("per_map.csv", lambda rows: rows[5].__setitem__(9, flip(rows[5][9])))),
        ("per_map: an R area changed", _csv_plant("per_map.csv", lambda rows: rows[7].__setitem__(4, repr(float(rows[7][4]) + 1e-12)))),
        ("per_map: two rows swapped", _csv_plant("per_map.csv", lambda rows: rows.__setitem__(slice(1, 3), rows[2:0:-1]))),
        ("per_xray: an answer changed", _csv_plant("per_xray.csv", lambda rows: rows[3].__setitem__(2, flip(rows[3][2])))),
    ]


def planted(out, key_path, manifest_path, forms_given, allow_dry_run):
    import shutil
    import tempfile
    res = json.loads((Path(out) / "agreement.json").read_text())
    missed, names = [], [n for n, _ in plants(res)]
    with tempfile.TemporaryDirectory() as tmp:
        for k, name in enumerate(names):
            d = Path(tmp) / f"p{k}"
            shutil.copytree(out, d)
            dict(plants(res))[name](d)
            found = check(d, key_path, manifest_path, forms_given, allow_dry_run)
            print(f"  planted: {name}: {'detected: ' + found[0][:90] if found else 'MISSED'}")
            if not found:
                missed.append(name)
    return names, missed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--form", nargs=2, action="append", metavar=("NAME", "PATH"), required=True)
    ap.add_argument("--manifest", default=str(ROOT / "results/a9/sheet_manifest.json"))
    ap.add_argument("--out", default=str(ROOT / "results/a9"))
    ap.add_argument("--allow-dry-run", action="store_true")
    ap.add_argument("--planted", action="store_true")
    args = ap.parse_args(argv)
    problems = check(args.out, args.key, args.manifest, args.form, args.allow_dry_run)
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        sys.exit(1)
    print("analysis OK: every value recomputed here agrees")
    if args.planted:
        names, missed = planted(args.out, args.key, args.manifest, args.form, args.allow_dry_run)
        print(f"planted: {len(names) - len(missed)} of {len(names)} detected")
        if missed:
            sys.exit(1)


if __name__ == "__main__":
    main()
