"""Make the rating sheet of the blinded visual check (protocol A9). Plotting only, no model.

Writes, before any rating:
  <out>/pages/part1_item001.png ... part1_item080.png, part2_item001.png ... part2_item131.png
  <out>/form_blank.csv, <out>/rater_record.txt, <out>/rater_instructions.md (copy of docs/),
  <out>/check_form.py (copy of scripts/a9_check_form.py: the raters' format check)
  <key>       item -> X-ray (Part 1) and item -> model, cell, test index (Part 2). Written
              outside the repository; only its SHA-256 is committed before rating (Joseph,
              2026-12-21); the file is committed after both forms.
  <manifest>  (default results/a9/sheet_manifest.json, committed): SHA-256 of every file
              above and of the key, inputs, versions, settings and the checks below. Nothing in
              it links an item to a model, cell or X-ray.

Checks before writing (each stops the script):
  input SHA-256 against summary.json; data file MD5 against the published one (unless
  --dry-run); test labels equal in the data file, logits.npz and gradcam.npz; displayed
  indices recomputed by src.gradcam.select_display equal summary.json's, and each map's cell
  from its stored logit and t_b; 131 maps of 80 X-rays (50 shown once, 30 two to five times);
  no displayed map all zero; the R measures equal those in A9's Implementation bullet.

Usage: python scripts/make_a9_sheet.py --out DIR --key FILE [--data F] [--manifest F] [--dry-run]
  --dry-run  allow a data file that is not the published one (fake images) and a dirty tree.
Refuses to overwrite, and refuses an --out or --key inside the repository.
"""

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import PIL  # noqa: E402
import scipy  # noqa: E402
import torch  # noqa: E402

from src import a9_sheet as S  # noqa: E402
from src.analysis import load_logits  # noqa: E402
from src.gradcam import CELLS, cells, select_display  # noqa: E402
from src.gradcam_analysis import GRADCAM_RUNS  # noqa: E402
from src.train import code_commit  # noqa: E402

# A9 Implementation bullet (measured 2026-12-21 on the 131 displayed maps, before rating)
EXPECTED_R = {"touches_edge": 123, "parts": {1: 97, 2: 26, 3: 8}, "holes": 0,
              "area_min": 0.088, "area_max": 0.950, "area_median": 0.331}
EXPECTED_ITEMS = {"maps": 131, "xrays": 80, "shown_once": 50, "shown_more": 30, "max_shown": 5}
INSTRUCTIONS = ROOT / "docs/a9_rater_instructions.md"
FORM_CHECK = ROOT / "scripts/a9_check_form.py"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def inside_repo(path):
    return Path(path).resolve().is_relative_to(ROOT.resolve())


def page_name(part, item):
    return f"part{part}_item{item:03d}.png"


def r_summary(meas):
    areas = np.array([m["area"] for m in meas])
    return {"touches_edge": sum(m["touches_edge"] for m in meas),
            "parts": dict(sorted(Counter(m["parts"] for m in meas).items())),
            "holes": sum(m["hole"] for m in meas),
            "area_min": round(float(areas.min()), 3), "area_max": round(float(areas.max()), 3),
            "area_median": round(float(np.median(areas)), 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/pneumoniamnist_224.npz"))
    ap.add_argument("--manifest", default=str(ROOT / "results/a9/sheet_manifest.json"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    out, key_path, manifest_path = Path(args.out), Path(args.key), Path(args.manifest)

    for p, what in ((out, "--out"), (key_path, "--key")):
        if inside_repo(p):
            raise SystemExit(f"{what} {p} is inside the repository; raters must not find it there")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; not overwriting")
    for p in (key_path, manifest_path):
        if p.exists():
            raise SystemExit(f"{p} exists; not overwriting")
    commit = code_commit()
    if not args.dry_run and (commit is None or commit.endswith("+dirty")):
        raise SystemExit(f"code commit {commit}: run from a clean, committed tree")

    # --- inputs -----------------------------------------------------------------------
    files = {"gradcam": ROOT / "results/gradcam/gradcam.npz", "logits": ROOT / "results/evaluation/logits.npz",
             "analysis": ROOT / "results/evaluation/analysis.json"}
    summary_path = ROOT / "results/gradcam/summary.json"
    summary = json.loads(summary_path.read_text())
    for k, p in files.items():
        if sha256(p) != summary["inputs"][k]["sha256"]:
            raise SystemExit(f"{p.name} differs from the file summary.json was computed from")
    published = json.loads((ROOT / "results/data_checks/md5.json").read_text())["files"]["pneumoniamnist_224.npz"]["published"]
    data_md5 = md5(args.data)
    if data_md5 != published and not args.dry_run:
        raise SystemExit(f"data file MD5 {data_md5} is not the published {published}")

    _, y_test, logits = load_logits(files["logits"])
    analysis = json.loads(files["analysis"].read_text())["runs"]
    with np.load(files["gradcam"]) as g:
        y_gradcam = g["test_labels"].astype(np.int64)
        trained = {r: g[f"{r}_trained"] for r in GRADCAM_RUNS}
    with np.load(args.data) as d:
        images = d["test_images"]
        y_data = d["test_labels"].reshape(-1).astype(np.int64)
    if images.shape != (624, 224, 224) or images.dtype != np.uint8:
        raise SystemExit(f"test images {images.shape} {images.dtype}")
    if not (np.array_equal(y_data, y_test) and np.array_equal(y_gradcam, y_test)):
        raise SystemExit("test labels differ between the data file, logits.npz and gradcam.npz")

    # --- displayed maps ---------------------------------------------------------------
    displayed = {}
    for r in GRADCAM_RUNS:
        t_b = analysis[r]["fitted_on_validation"]["threshold_b"]
        z = np.asarray(logits[r]["test"], dtype=np.float64)
        shown = select_display(cells(y_test, z, t_b))
        displayed[r] = {c: shown[c].tolist() for c in CELLS}
        if displayed[r] != summary["runs"][r]["displayed"]:
            raise SystemExit(f"{r}: displayed indices differ from summary.json")
        for c in CELLS:
            for i in displayed[r][c]:
                if (c in ("TP", "FP")) != bool(z[i] >= np.float64(t_b)) or (c in ("TP", "FN")) != bool(y_test[i] == 1):
                    raise SystemExit(f"{r}: image {i} is not in cell {c}")
    maps = S.canonical_maps(displayed)
    shown_count = Counter(i for _, _, i in maps)
    items = {"maps": len(maps), "xrays": len(shown_count),
             "shown_once": sum(v == 1 for v in shown_count.values()),
             "shown_more": sum(v > 1 for v in shown_count.values()), "max_shown": max(shown_count.values())}
    if items != EXPECTED_ITEMS:
        raise SystemExit(f"items {items}, A9 states {EXPECTED_ITEMS}")

    regions, meas = {}, []
    for r, c, i in maps:
        if not trained[r][i].any():
            raise SystemExit(f"{r} image {i}: all-zero map")
        regions[(r, i)] = S.region(trained[r][i])[0]
        meas.append(S.measures(regions[(r, i)]))
    measured = r_summary(meas)
    if measured != EXPECTED_R:
        raise SystemExit(f"R measures {measured} differ from A9's Implementation bullet {EXPECTED_R}")

    dup = json.loads((ROOT / "results/data_checks/duplicates.json").read_text())
    pairs = {tuple(sorted((p["query_index"], p["match_index"])))
             for p in dup["near_duplicates"]["test_vs_test"]["flagged_pairs"]}
    xrays = set(shown_count)
    duplicates = {"test_pairs_flagged": len(pairs), "both_shown": sum(set(p) <= xrays for p in pairs),
                  "one_shown": sum(len(set(p) & xrays) == 1 for p in pairs)}

    # --- write ------------------------------------------------------------------------
    key = S.make_key(displayed)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    pages = {}
    for e in key["part1"]:
        name = page_name(1, e["item"])
        (out / "pages" / name).write_bytes(S.png_bytes(S.page(1, e["item"], images[e["test_index"]])))
        pages[name] = sha256(out / "pages" / name)
    for e in key["part2"]:
        name = page_name(2, e["item"])
        R = regions[(e["run"], e["test_index"])]
        (out / "pages" / name).write_bytes(S.png_bytes(S.page(2, e["item"], images[e["test_index"]], R)))
        pages[name] = sha256(out / "pages" / name)
    n1, n2 = len(key["part1"]), len(key["part2"])
    (out / "form_blank.csv").write_bytes(S.blank_form(n1, n2))
    (out / "rater_record.txt").write_text(S.RECORD_TEMPLATE)
    (out / "rater_instructions.md").write_bytes(INSTRUCTIONS.read_bytes())
    (out / "check_form.py").write_bytes(FORM_CHECK.read_bytes())
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_record = {**key, "inputs": {k: sha256(p) for k, p in files.items()}, "data_md5": data_md5,
                  "dry_run": args.dry_run, "code_commit": commit}
    key_path.write_text(json.dumps(key_record, indent=1) + "\n")

    manifest = {
        "code_commit": commit, "dry_run": args.dry_run,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                     "scipy": scipy.__version__, "pillow": PIL.__version__},
        "inputs": {**{k: {"file": p.name, "sha256": sha256(p)} for k, p in files.items()},
                   "summary": {"file": summary_path.name, "sha256": sha256(summary_path)},
                   "instructions": {"file": INSTRUCTIONS.name, "sha256": sha256(INSTRUCTIONS)},
                   "form_check": {"file": FORM_CHECK.name, "sha256": sha256(FORM_CHECK)},
                   "data": {"file": Path(args.data).name, "md5": data_md5, "published_md5": data_md5 == published}},
        "settings": {"half": S.HALF, "sheet_seed": S.SHEET_SEED, "scale": S.SCALE, "line_px": S.LINE_PX,
                     "line_rgb": list(S.LINE_RGB), "tint_percent": S.TINT_PERCENT, "margin": S.MARGIN,
                     "gap": S.GAP, "header": S.HEADER, "font_size": S.FONT_SIZE, "runs": list(GRADCAM_RUNS)},
        "items": {**items, "part1_items": n1, "part2_items": n2, "form_rows": len(S.form_rows(n1, n2))},
        "r_measures": {**measured, "parts": {str(k): v for k, v in measured["parts"].items()}},
        "duplicates": duplicates,
        "key_sha256": sha256(key_path),
        "files": {**{f"pages/{n}": h for n, h in sorted(pages.items())},
                  **{n: sha256(out / n) for n in ("form_blank.csv", "rater_record.txt", "rater_instructions.md", "check_form.py")}},
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {len(pages)} pages and 4 files to {out}, key to {key_path}, manifest to {manifest_path} "
          f"(commit {commit}{', DRY RUN' if args.dry_run else ''})")


if __name__ == "__main__":
    main()
