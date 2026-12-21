"""Check the A9 rating sheet (scripts/make_a9_sheet.py) independently of src.a9_sheet and src.gradcam.

Recomputed here: the canonical list of displayed maps (from summary.json) and each map's cell
(from the stored logit and t_b); the X-rays; the item order from default_rng(20261222); R from
an own separable bilinear upsampling; R's measures (parts by explicit 4-connectivity, holes by
labelling the background); every page pixel (header re-rendered, white margins, the enlarged
X-ray, line by a chessboard distance transform, tint in integer arithmetic); PNG chunks by an
own reader; the blank form; the instructions copy; every SHA-256 in the manifest and the key.

Usage: python scripts/check_a9_sheet.py --out DIR --key FILE [--data F] [--manifest F]
                                         [--allow-dry-run] [--planted]
  --planted  plant mistakes in copies of the sheet, key and manifest, one at a time (the manifest
             hashes are updated, so the deeper checks must find them); each must be detected.
Exit code 1 on any problem.
"""

import argparse
import hashlib
import io
import json
import shutil
import struct
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
RUNS = ["C1_seed0", "C2_seed0", "R1_seed0", "R2_seed0", "S1_seed0"]
CELLS = ["TP", "TN", "FP", "FN"]
SEED = 20261222
SETTINGS = {"half": 0.5, "sheet_seed": 20261222, "scale": 3, "line_px": 2, "line_rgb": [255, 140, 0],
            "tint_percent": 15, "margin": 16, "gap": 32, "header": 56, "font_size": 28, "runs": RUNS}
A9_R = {"touches_edge": 123, "parts": {"1": 97, "2": 26, "3": 8}, "holes": 0,
        "area_min": 0.088, "area_max": 0.95, "area_median": 0.331}
EXTRA = ["form_blank.csv", "rater_record.txt", "rater_instructions.md", "check_form.py"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def upsample_224(m):
    """Bilinear 7 -> 224, align_corners=False: pixel d reads source (d + 0.5) / 32 - 0.5, clipped to [0, 6]."""
    src = np.clip((np.arange(224) + 0.5) / 32 - 0.5, 0, 6)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, 6)
    fr = src - lo
    rows = m[lo, :] * (1 - fr)[:, None] + m[hi, :] * fr[:, None]
    return rows[:, lo] * (1 - fr)[None, :] + rows[:, hi] * fr[None, :]


def bright_region(m):
    up = upsample_224(np.asarray(m, dtype=np.float64))
    return up >= 0.5 * up.max()


def r_measures(R):
    four = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    _, parts = ndimage.label(R, structure=four)
    bg, _ = ndimage.label(~R, structure=four)
    edge_labels = set(np.unique(np.r_[bg[0], bg[-1], bg[:, 0], bg[:, -1]])) - {0}
    hole = bool(((bg > 0) & ~np.isin(bg, list(edge_labels))).any())
    return {"area": R.sum() / 224 ** 2, "touches_edge": bool(R[0].any() | R[-1].any() | R[:, 0].any() | R[:, -1].any()),
            "parts": int(parts), "hole": hole}


def chunk_types(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    out, pos = [], 8
    while pos + 12 <= len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        if struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])[0] != zlib.crc32(data[pos + 4:pos + 8 + n]):
            return None
        out.append(kind.decode("latin-1"))
        pos += 12 + n
    return out


def expected_page(part, item, x, R):
    """The page as the settings define it, built here."""
    s, mg, gap, head = SETTINGS["scale"], SETTINGS["margin"], SETTINGS["gap"], SETTINGS["header"]
    P = 224 * s
    w = 2 * mg + P + (P + gap if part == 2 else 0)
    page = np.full((head + P + mg, w, 3), 255, dtype=np.uint8)
    hdr = Image.new("RGB", (w, head), (255, 255, 255))
    ImageDraw.Draw(hdr).text((mg, 14), f"Part {part}, item {item}", fill=(0, 0, 0),
                             font=ImageFont.load_default(size=SETTINGS["font_size"]))
    page[:head] = np.asarray(hdr)
    big = np.kron(x.astype(np.int64), np.ones((s, s), dtype=np.int64))
    page[head:head + P, mg:mg + P] = big[..., None]
    if part == 2:
        bigR = np.kron(R.astype(np.uint8), np.ones((s, s), dtype=np.uint8)).astype(bool)
        if (~bigR).any():
            dist = ndimage.distance_transform_cdt(bigR, metric="chessboard")   # to the nearest pixel outside R
        else:
            dist = np.full(bigR.shape, 10 ** 6)
        line = bigR & (dist <= SETTINGS["line_px"])
        tint = bigR & ~line
        right = np.repeat(big[..., None], 3, axis=2)
        t = SETTINGS["tint_percent"]
        for ch, c in enumerate(SETTINGS["line_rgb"]):
            right[..., ch][tint] = (2 * (big[tint] * (100 - t) + c * t) + 100) // 200
            right[..., ch][line] = c
        page[head:head + P, mg + P + gap:mg + 2 * P + gap] = right.astype(np.uint8)
    return page


def check(out, key_path, manifest_path, data_path, allow_dry_run=False, problems=None):
    problems = [] if problems is None else problems
    bad = problems.append
    out, key_path, manifest_path = Path(out), Path(key_path), Path(manifest_path)
    man = json.loads(manifest_path.read_text())
    key = json.loads(key_path.read_text())
    res = ROOT / "results"

    # provenance
    if man["dry_run"] and not allow_dry_run:
        bad("manifest is from a dry run")
    if not allow_dry_run and (man["code_commit"] is None or man["code_commit"].endswith("+dirty")
                              or not man["inputs"]["data"]["published_md5"]):
        bad("not made from a clean commit and the published data file")
    published = json.loads((res / "data_checks/md5.json").read_text())["files"]["pneumoniamnist_224.npz"]["published"]
    data_md5 = hashlib.md5(Path(data_path).read_bytes()).hexdigest()
    if data_md5 != man["inputs"]["data"]["md5"] or (data_md5 == published) != man["inputs"]["data"]["published_md5"]:
        bad("data file differs from the one the manifest records")
    for k, p in {"gradcam": res / "gradcam/gradcam.npz", "logits": res / "evaluation/logits.npz",
                 "analysis": res / "evaluation/analysis.json", "summary": res / "gradcam/summary.json",
                 "instructions": ROOT / "docs/a9_rater_instructions.md",
                 "form_check": ROOT / "scripts/a9_check_form.py"}.items():
        if sha256(p) != man["inputs"][k]["sha256"]:
            bad(f"input {k} differs from the manifest")
    if man["settings"] != SETTINGS:
        bad(f"settings {man['settings']} differ from those fixed before rating")
    if sha256(key_path) != man["key_sha256"]:
        bad("key SHA-256 differs from the manifest")

    # files
    present = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()}
    if present != set(man["files"]):
        bad(f"files differ: missing {sorted(set(man['files']) - present)[:3]}, extra {sorted(present - set(man['files']))[:3]}")
    for name, h in man["files"].items():
        if (out / name).exists() and sha256(out / name) != h:
            bad(f"{name}: SHA-256 differs from the manifest")

    # maps, cells, items
    summary = json.loads((res / "gradcam/summary.json").read_text())
    analysis = json.loads((res / "evaluation/analysis.json").read_text())["runs"]
    with np.load(res / "evaluation/logits.npz") as d:
        y = d["test_labels"].astype(np.int64)
        z = {r: d[f"{r}_test"].astype(np.float64) for r in RUNS}
    with np.load(res / "gradcam/gradcam.npz") as g:
        maps7 = {r: g[f"{r}_trained"].astype(np.float64) for r in RUNS}
    with np.load(data_path) as d:
        images = d["test_images"]
        if not np.array_equal(d["test_labels"].reshape(-1).astype(np.int64), y):
            bad("data file labels differ from logits.npz")
    canon = []
    for r in RUNS:
        t_b = analysis[r]["fitted_on_validation"]["threshold_b"]
        for c in CELLS:
            for i in sorted(summary["runs"][r]["displayed"][c]):
                pred, pos = bool(z[r][i] >= t_b), bool(y[i] == 1)
                cell = {(True, True): "TP", (False, False): "TN", (True, False): "FP", (False, True): "FN"}[(pred, pos)]
                if cell != c:
                    bad(f"{r} image {i}: summary cell {c}, recomputed {cell}")
                canon.append((r, c, i))
    xrays = sorted({i for _, _, i in canon})
    rng = np.random.default_rng(SEED)
    p1, p2 = rng.permutation(len(xrays)), rng.permutation(len(canon))
    want1 = [{"item": k + 1, "test_index": xrays[j]} for k, j in enumerate(p1)]
    want2 = [{"item": k + 1, "run": canon[j][0], "cell": canon[j][1], "test_index": canon[j][2]} for k, j in enumerate(p2)]
    if key.get("seed") != SEED or key.get("part1") != want1 or key.get("part2") != want2:
        bad("key differs from the item order recomputed here")
    shown = Counter(i for _, _, i in canon)
    items = {"maps": len(canon), "xrays": len(xrays), "shown_once": sum(v == 1 for v in shown.values()),
             "shown_more": sum(v > 1 for v in shown.values()), "max_shown": max(shown.values()),
             "part1_items": len(xrays), "part2_items": len(canon), "form_rows": 2 * (len(xrays) + len(canon))}
    if man["items"] != items or (items["maps"], items["xrays"], items["shown_once"]) != (131, 80, 50):
        bad(f"items {man['items']} vs recomputed {items}")
    regions = {(r, i): bright_region(maps7[r][i]) for r, _, i in canon}
    ms = [r_measures(regions[(r, i)]) for r, _, i in canon]
    areas = np.array([m["area"] for m in ms])
    rm = {"touches_edge": sum(m["touches_edge"] for m in ms),
          "parts": {str(k): v for k, v in sorted(Counter(m["parts"] for m in ms).items())},
          "holes": sum(m["hole"] for m in ms), "area_min": round(float(areas.min()), 3),
          "area_max": round(float(areas.max()), 3), "area_median": round(float(np.median(areas)), 3)}
    if rm != A9_R or man["r_measures"] != rm:
        bad(f"R measures: manifest {man['r_measures']}, recomputed {rm}, A9 {A9_R}")
    dup = json.loads((res / "data_checks/duplicates.json").read_text())
    pairs = {tuple(sorted((p["query_index"], p["match_index"]))) for p in dup["near_duplicates"]["test_vs_test"]["flagged_pairs"]}
    dd = {"test_pairs_flagged": len(pairs), "both_shown": sum(set(p) <= set(xrays) for p in pairs),
          "one_shown": sum(len(set(p) & set(xrays)) == 1 for p in pairs)}
    if man["duplicates"] != dd:
        bad(f"duplicates {man['duplicates']} vs {dd}")

    # pages
    entries = [(1, e["item"], e["test_index"], None) for e in want1] + \
              [(2, e["item"], e["test_index"], regions[(e["run"], e["test_index"])]) for e in want2]
    for part, item, i, R in entries:
        name = f"pages/part{part}_item{item:03d}.png"
        if not (out / name).exists():
            continue
        data = (out / name).read_bytes()
        kinds = chunk_types(data)
        if kinds is None or kinds[0] != "IHDR" or kinds[-1] != "IEND" or set(kinds[1:-1]) != {"IDAT"}:
            bad(f"{name}: PNG chunks {kinds}")
        img = Image.open(io.BytesIO(data))
        if img.mode != "RGB" or not np.array_equal(np.asarray(img), expected_page(part, item, images[i], R)):
            bad(f"{name}: pixels differ from the page rebuilt here")

    # other files
    rows = [f"{p},{k},{q}," for p, n in ((1, len(xrays)), (2, len(canon))) for k in range(1, n + 1) for q in ("marker", "device")]
    if (out / "form_blank.csv").exists() and (out / "form_blank.csv").read_bytes() != ("part,item,question,answer\n" + "\n".join(rows) + "\n").encode():
        bad("form_blank.csv differs from the form rebuilt here")
    if (out / "rater_instructions.md").exists() and (out / "rater_instructions.md").read_bytes() != (ROOT / "docs/a9_rater_instructions.md").read_bytes():
        bad("rater_instructions.md is not the committed instructions")
    if not (out / "check_form.py").exists() or (out / "check_form.py").read_bytes() != (ROOT / "scripts/a9_check_form.py").read_bytes():
        bad("check_form.py is not the committed scripts/a9_check_form.py")
    rec = (out / "rater_record.txt").read_text() if (out / "rater_record.txt").exists() else ""
    if not all(w in rec for w in ("rater", "start", "end", "device and screen", "zoomed", "went wrong")):
        bad("rater_record.txt lacks a field of the instructions")
    return problems


# --- planted mistakes ---------------------------------------------------------------------

def _rehash(d, name):
    m = json.loads((d / "manifest.json").read_text())
    if name == "KEY":
        m["key_sha256"] = sha256(d / "key.json")
    else:
        m["files"][name] = sha256(d / "sheet" / name)
    (d / "manifest.json").write_text(json.dumps(m, indent=1))


def _edit_png(d, name, f):
    p = d / "sheet" / name
    a = np.array(Image.open(p))
    f(a)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG")
    p.write_bytes(buf.getvalue())
    _rehash(d, name)


def _set(a, idx, v):
    a[idx] = v


def _edit_json(path, f):
    j = json.loads(path.read_text())
    f(j)
    path.write_text(json.dumps(j, indent=1))


def plants(d):
    """(description, function) pairs; each plants one mistake in the copy at d."""
    m = json.loads((d / "manifest.json").read_text())
    key = json.loads((d / "key.json").read_text())
    s, mg, gap, head = SETTINGS["scale"], SETTINGS["margin"], SETTINGS["gap"], SETTINGS["header"]
    P = 224 * s
    x0 = mg + P + gap

    def find_pixel(name, want_line):
        """A right-panel pixel on the line (want_line) or in the tint, of a Part 2 page."""
        a = np.asarray(Image.open(d / "sheet" / name)).astype(int)
        right = a[head:head + P, x0:x0 + P]
        is_line = (right == SETTINGS["line_rgb"]).all(axis=2)
        coloured = right[..., 0] != right[..., 2]
        ys, xs = np.nonzero(is_line if want_line else coloured & ~is_line)
        return head + ys[len(ys) // 2], x0 + xs[len(xs) // 2]

    def swap_pages(d):
        a, b = d / "sheet/pages/part2_item001.png", d / "sheet/pages/part2_item002.png"
        tmp = a.read_bytes()
        a.write_bytes(b.read_bytes())
        b.write_bytes(tmp)
        _rehash(d, "pages/part2_item001.png")
        _rehash(d, "pages/part2_item002.png")

    def other_xray(d):
        e = key["part1"][0]
        _edit_png(d, "pages/part1_item001.png", lambda a: a.__setitem__(
            (slice(head, head + P), slice(mg, mg + P)), d_images()[e["test_index"] + 1].repeat(s, 0).repeat(s, 1)[..., None]))

    def with_text_chunk(d):
        p = d / "sheet/pages/part1_item005.png"
        info = PngImagePlugin.PngInfo()
        info.add_text("Comment", "C1 TP")
        buf = io.BytesIO()
        Image.open(p).save(buf, format="PNG", pnginfo=info)
        p.write_bytes(buf.getvalue())
        _rehash(d, "pages/part1_item005.png")

    def wrong_header(d):
        p = d / "sheet/pages/part2_item010.png"
        a = np.array(Image.open(p))
        hdr = Image.new("RGB", (a.shape[1], head), (255, 255, 255))
        ImageDraw.Draw(hdr).text((mg, 14), "Part 2, item 11", fill=(0, 0, 0),
                                 font=ImageFont.load_default(size=SETTINGS["font_size"]))
        a[:head] = np.asarray(hdr)
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, format="PNG")
        p.write_bytes(buf.getvalue())
        _rehash(d, "pages/part2_item010.png")

    def edit_text_file(d, name, old, new):
        p = d / "sheet" / name
        p.write_bytes(p.read_bytes().replace(old, new, 1))
        _rehash(d, name)

    def key_swap(j):
        j["part2"][0]["test_index"], j["part2"][1]["test_index"] = j["part2"][1]["test_index"], j["part2"][0]["test_index"]

    def key_cell(j):
        j["part2"][3]["cell"] = "FN" if j["part2"][3]["cell"] != "FN" else "TP"

    def key_planted(f):
        def g(d):
            _edit_json(d / "key.json", f)
            _rehash(d, "KEY")
        return g

    images_cache = {}

    def d_images():
        if "x" not in images_cache:
            with np.load(DATA_FOR_PLANTS) as z:
                images_cache["x"] = z["test_images"]
        return images_cache["x"]

    lp = find_pixel("pages/part2_item003.png", True)
    tp = find_pixel("pages/part2_item004.png", False)
    return [
        ("one pixel of a Part 1 X-ray off by one",
         lambda d: _edit_png(d, "pages/part1_item007.png", lambda a: _set(a, (head + 300, mg + 300), (a[head + 300, mg + 300].astype(int) + 1) % 256))),
        ("a line pixel drawn in another colour",
         lambda d: _edit_png(d, "pages/part2_item003.png", lambda a: _set(a, lp, (255, 141, 0)))),
        ("a tint pixel off by one",
         lambda d: _edit_png(d, "pages/part2_item004.png", lambda a: _set(a, tp, (a[tp].astype(int) + 1) % 256))),
        ("the left panel of a Part 2 item tinted",
         lambda d: _edit_png(d, "pages/part2_item005.png", lambda a: _set(a, (head + 10, mg + 10), (200, 120, 30)))),
        ("a white margin pixel grey",
         lambda d: _edit_png(d, "pages/part1_item008.png", lambda a: _set(a, (a.shape[0] - 2, 5), (128, 128, 128)))),
        ("another X-ray shown in Part 1", other_xray),
        ("two Part 2 pages swapped", swap_pages),
        ("a PNG with a text chunk", with_text_chunk),
        ("a header with the wrong item number", wrong_header),
        ("a page missing", lambda d: (d / "sheet/pages/part1_item080.png").unlink()),
        ("an extra file in the sheet", lambda d: (d / "sheet/pages/notes.txt").write_text("x")),
        ("a page hash wrong in the manifest", lambda d: _edit_json(d / "manifest.json", lambda j: j["files"].__setitem__("pages/part1_item002.png", "0" * 64))),
        ("the key's X-rays of two items swapped", key_planted(key_swap)),
        ("a key cell wrong", key_planted(key_cell)),
        ("the key changed without its hash", lambda d: _edit_json(d / "key.json", lambda j: j.__setitem__("seed", SEED + 1))),
        ("a blank form row changed", lambda d: edit_text_file(d, "form_blank.csv", b"1,3,device,", b"1,3,marker,")),
        ("the instructions copy edited", lambda d: edit_text_file(d, "rater_instructions.md", b"unclear", b"uncertain")),
        ("the form check copy edited", lambda d: edit_text_file(d, "check_form.py", b"N1, N2 = 80, 131", b"N1, N2 = 80, 130")),
        ("the rater record lacks a field", lambda d: edit_text_file(d, "rater_record.txt", b"zoomed in", b"zoom")),
        ("manifest R measures changed", lambda d: _edit_json(d / "manifest.json", lambda j: j["r_measures"].__setitem__("holes", 1))),
        ("manifest tint setting changed", lambda d: _edit_json(d / "manifest.json", lambda j: j["settings"].__setitem__("tint_percent", 20))),
        ("manifest item counts changed", lambda d: _edit_json(d / "manifest.json", lambda j: j["items"].__setitem__("shown_once", 49))),
        ("manifest duplicates changed", lambda d: _edit_json(d / "manifest.json", lambda j: j["duplicates"].__setitem__("both_shown", 1))),
    ]


DATA_FOR_PLANTS = None


def planted(out, key_path, manifest_path, data_path, allow_dry_run):
    global DATA_FOR_PLANTS
    DATA_FOR_PLANTS = data_path
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "base"
        shutil.copytree(out, base / "sheet")
        shutil.copy(key_path, base / "key.json")
        shutil.copy(manifest_path, base / "manifest.json")
        names = [n for n, _ in plants(base)]
        missed = []
        for k, name in enumerate(names):
            d = Path(tmp) / f"p{k}"
            shutil.copytree(base, d)
            dict(plants(d))[name](d)
            found = check(d / "sheet", d / "key.json", d / "manifest.json", data_path, allow_dry_run)
            print(f"  planted: {name}: {'detected: ' + '; '.join(f[:70] for f in found) if found else 'MISSED'}")
            if not found:
                missed.append(name)
            shutil.rmtree(d)
        return names, missed


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/pneumoniamnist_224.npz"))
    ap.add_argument("--manifest", default=str(ROOT / "results/a9/sheet_manifest.json"))
    ap.add_argument("--allow-dry-run", action="store_true")
    ap.add_argument("--planted", action="store_true")
    args = ap.parse_args(argv)
    problems = check(args.out, args.key, args.manifest, args.data, args.allow_dry_run)
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        sys.exit(1)
    print("sheet OK: every page, the key, the form and the manifest match what is rebuilt here")
    if args.planted:
        names, missed = planted(args.out, args.key, args.manifest, args.data, args.allow_dry_run)
        print(f"planted: {len(names) - len(missed)} of {len(names)} detected")
        if missed:
            sys.exit(1)


if __name__ == "__main__":
    main()
