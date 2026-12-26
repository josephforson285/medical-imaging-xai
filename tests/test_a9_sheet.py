"""Tests for src/a9_sheet.py (protocol A9). Fake data only.

References: an explicit bilinear weight matrix written from the torch rule
(source position (d + 0.5) * 7 / 224 - 0.5, clamped at 0), hand-worked regions,
brute-force pixel rules (neighbour loops, Chebyshev distance), Pillow's own PNG
reader, and the csv module.
"""

import io
import itertools

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from src.a9_sheet import (
    FORM_HEADER, GAP, HALF, HEADER, LINE_PX, LINE_RGB, MARGIN, PANEL, QUESTIONS, SCALE, SHEET_SEED,
    TEXT_XY, TINT_PERCENT, FONT_SIZE, FormError, blank_form, canonical_maps, form_rows, header_text,
    item_order, line_and_tint, make_key, measures, overlay, page, page_shape, png_bytes, png_chunks,
    read_form, region,
)

RUNS = ["C1_seed0", "C2_seed0", "R1_seed0", "R2_seed0", "S1_seed0"]


def weights():
    w = np.zeros((224, 7))
    for d in range(224):
        s = max((d + 0.5) * 7 / 224 - 0.5, 0.0)
        i0 = int(np.floor(s))
        i1 = min(i0 + 1, 6)
        w[d, i0] += 1 - (s - i0)
        w[d, i1] += s - i0
    return w


def border():
    outer = np.array([i < 22 or i >= 202 for i in range(224)])
    return outer[:, None] | outer[None, :]


def fake_map(seed):
    rng = np.random.default_rng(seed)
    m = rng.random((7, 7)) ** 3
    m[rng.random((7, 7)) < 0.3] = 0          # Grad-CAM maps have zeros (ReLU)
    m[rng.integers(7), rng.integers(7)] += 0.1
    return m.astype(np.float32)


def fake_xray(seed):
    return np.random.default_rng(seed).integers(0, 256, (224, 224), dtype=np.uint8)


# --- constants -------------------------------------------------------------------------

def test_constants_follow_a9_and_joseph_2026_12_21():
    assert (HALF, SHEET_SEED, SCALE, LINE_PX, LINE_RGB, TINT_PERCENT) == (0.5, 20261222, 3, 2, (255, 140, 0), 15)
    assert QUESTIONS == ("marker", "device") and FORM_HEADER == ("part", "item", "question", "answer")


# --- R ---------------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(30))
def test_region_equals_the_weight_matrix_reference(seed):
    m = fake_map(seed)
    R, up = region(m)
    W = weights()
    ref = W @ m.astype(np.float64) @ W.T
    assert np.abs(up - ref).max() < 1e-14
    thr = HALF * ref.max()
    close = np.abs(ref - thr) < 1e-12           # pixels the two computations could put on either side
    assert np.array_equal(R[~close], (ref >= thr)[~close])
    assert np.array_equal(R, ref >= thr)


def test_region_hand_worked_step():
    # Cells in columns 0-2 = 1, 3-6 = 0: up = 3 - s between cell centres 79.5 and 111.5,
    # s = (d + 0.5) / 32 - 0.5; up >= 0.5 iff d <= 95.5: columns 0..95.
    m = np.zeros((7, 7))
    m[:, :3] = 1
    R, up = region(m)
    assert up.max() == 1.0
    assert R[:, :96].all() and not R[:, 96:].any()
    assert measures(R)["area"] == 96 / 224


def test_region_ties_are_inside():
    # Corner cells keep their value on a 16 x 16 plateau (A9): max exactly 1, and the
    # opposite plateau exactly 0.5 = half the maximum, which must be inside R.
    m = np.zeros((7, 7))
    m[0, 0], m[6, 6] = 1.0, 0.5
    R, up = region(m)
    tie = up == 0.5 * up.max()
    assert up.max() == 1.0 and tie.sum() == 256 and tie[208:, 208:].all()   # the premise
    assert R[tie].all()
    assert region(np.full((7, 7), 0.3))[0].all()


def test_region_threshold_is_the_upsampled_maximum_not_the_cell_maximum():
    # A single interior cell peaks at (63/64)^2 after upsampling (A9); half of that, not of 1.
    m = np.zeros((7, 7))
    m[3, 3] = 1.0
    R, up = region(m)
    assert up.max() == pytest.approx((63 / 64) ** 2, abs=1e-15)
    assert np.array_equal(R, up >= 0.5 * (63 / 64) ** 2)
    assert not np.array_equal(R, up >= 0.5)


@pytest.mark.parametrize("bad", [np.zeros((7, 7)), -np.ones((7, 7)), np.full((7, 7), np.nan),
                                 np.full((7, 7), np.inf), np.ones((7, 6)), np.ones((14, 14))])
def test_region_rejects_invalid_maps(bad):
    with pytest.raises(ValueError):
        region(bad)


def test_region_does_not_change_its_input():
    m = fake_map(3)
    before = m.copy()
    region(m)
    assert np.array_equal(m, before) and m.dtype == np.float32


# --- measures --------------------------------------------------------------------------

def brute_parts(R):
    """Number of 4-connected parts by flood fill."""
    seen, parts = np.zeros_like(R), 0
    for start in zip(*np.nonzero(R)):
        if seen[start]:
            continue
        parts += 1
        stack = [start]
        seen[start] = True
        while stack:
            y, x = stack.pop()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                v, u = y + dy, x + dx
                if 0 <= v < 224 and 0 <= u < 224 and R[v, u] and not seen[v, u]:
                    seen[v, u] = True
                    stack.append((v, u))
    return parts


def brute_hole(R):
    """A hole: a pixel outside R not 4-connected to the image edge through pixels outside R."""
    out = ~R
    reach = np.zeros_like(R)
    stack = [(y, x) for y in range(224) for x in (0, 223)] + [(y, x) for x in range(224) for y in (0, 223)]
    stack = [p for p in stack if out[p]]
    for p in stack:
        reach[p] = True
    while stack:
        y, x = stack.pop()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            v, u = y + dy, x + dx
            if 0 <= v < 224 and 0 <= u < 224 and out[v, u] and not reach[v, u]:
                reach[v, u] = True
                stack.append((v, u))
    return bool((out & ~reach).any())


def structured_maps():
    """Shapes the random maps miss: a central blob (one part, away from the edge),
    a ring of cells around a zero centre (a hole), two separate blobs."""
    y, x = np.mgrid[0:7, 0:7]
    blob = np.exp(-((y - 3) ** 2 + (x - 3) ** 2) / 1.0)
    ring = np.zeros((7, 7))
    ring[2:5, 2:5] = 1.0
    ring[3, 3] = 0.0
    two = np.exp(-((y - 1) ** 2 + (x - 1) ** 2) / 0.5) + np.exp(-((y - 5) ** 2 + (x - 5) ** 2) / 0.5)
    return [blob, ring, two]


def coverage_maps():
    return [fake_map(s) for s in range(12)] + structured_maps()


def test_measures_test_maps_cover_the_cases():
    m = [measures(region(x)[0]) for x in coverage_maps()]
    assert any(v["parts"] == 1 for v in m) and any(v["parts"] > 1 for v in m)
    assert any(v["hole"] for v in m) and any(not v["hole"] for v in m)
    assert any(not v["touches_edge"] for v in m) and any(v["touches_edge"] for v in m)
    assert any(not v["touches_border"] for v in m)


@pytest.mark.parametrize("k", range(15))
def test_measures_equal_brute_force(k):
    R, _ = region(coverage_maps()[k])
    out = measures(R)
    B = border()
    assert out["area"] == R.sum() / 224 ** 2
    assert out["border_share"] == (R & B).sum() / R.sum()
    assert out["touches_border"] == bool((R & B).any())
    assert out["touches_edge"] == bool(R[[0, -1]].any() or R[:, [0, -1]].any())
    assert out["parts"] == brute_parts(R)
    assert out["hole"] == brute_hole(R)


def test_measures_hand_cases():
    full = measures(np.ones((224, 224), bool))
    assert full == {"area": 1.0, "border_share": 17776 / 50176, "touches_border": True,
                    "touches_edge": True, "parts": 1, "hole": False}
    centre = np.zeros((224, 224), bool)
    centre[22:202, 22:202] = True                  # exactly the inside of the border
    assert measures(centre)["touches_border"] is False and measures(centre)["border_share"] == 0.0
    centre[21, 100] = True                         # one pixel into the border, not the edge
    c = measures(centre)
    assert c["touches_border"] and not c["touches_edge"] and c["border_share"] == 1 / (180 * 180 + 1)


def test_measures_parts_use_4_connectivity_and_holes_are_found():
    R = np.zeros((224, 224), bool)
    R[10:20, 10:20] = True
    R[20:30, 20:30] = True                         # touches the first only at a corner
    assert measures(R)["parts"] == 2               # 8-connectivity would give 1
    ring = np.zeros((224, 224), bool)
    ring[50:100, 50:100] = True
    ring[60:90, 60:90] = False
    assert measures(ring)["hole"] and not measures(R)["hole"]
    edge_bay = np.zeros((224, 224), bool)
    edge_bay[0:50, 0:50] = True
    edge_bay[0:10, 20:30] = False                  # open to the image edge: not a hole
    assert not measures(edge_bay)["hole"]


@pytest.mark.parametrize("bad", [np.zeros((224, 224), bool), np.ones((224, 224)), np.ones((10, 10), bool)])
def test_measures_rejects_invalid_regions(bad):
    with pytest.raises(ValueError):
        measures(bad)


# --- items and key ---------------------------------------------------------------------

def fake_displayed(seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for r in RUNS:
        idx = rng.choice(60, 26, replace=False)     # indices repeat across runs, as in the real data
        sizes = [8, 8, 8, 2]
        cuts = np.cumsum([0] + sizes)
        out[r] = {c: [int(i) for i in rng.permutation(idx[cuts[k]:cuts[k + 1]])]
                  for k, c in enumerate(("TP", "TN", "FP", "FN"))}
    return out


def test_canonical_maps_order():
    d = fake_displayed()
    maps = canonical_maps(d, RUNS)
    ref = [(r, c, i) for r in RUNS for c in ("TP", "TN", "FP", "FN") for i in sorted(d[r][c])]
    assert maps == ref and len(maps) == 130


def test_canonical_maps_rejects_bad_cells():
    d = fake_displayed()
    d["C1_seed0"]["TN"].append(d["C1_seed0"]["TP"][0])
    with pytest.raises(ValueError):
        canonical_maps(d, RUNS)
    d = fake_displayed()
    del d["C2_seed0"]["FN"]
    with pytest.raises(ValueError):
        canonical_maps(d, RUNS)


def test_item_order_known_answer():
    # Recorded with NumPy 2.5.5 (2026-12-21): one generator, Part 1 first.
    p1, p2 = item_order(80, 131)
    assert p1[:10].tolist() == [79, 41, 70, 40, 22, 75, 15, 38, 72, 59]
    assert p2[:10].tolist() == [25, 60, 88, 31, 33, 126, 2, 129, 94, 55] and p2[-3:].tolist() == [85, 43, 29]
    assert sorted(p1.tolist()) == list(range(80)) and sorted(p2.tolist()) == list(range(131))


def test_key_maps_items_to_the_shuffled_canonical_lists():
    d = fake_displayed(1)
    key = make_key(d, RUNS)
    maps = canonical_maps(d, RUNS)
    xrays = sorted({i for _, _, i in maps})
    rng = np.random.default_rng(SHEET_SEED)
    p1, p2 = rng.permutation(len(xrays)), rng.permutation(len(maps))
    assert key["seed"] == SHEET_SEED
    assert [e["item"] for e in key["part1"]] == list(range(1, len(xrays) + 1))
    assert [e["test_index"] for e in key["part1"]] == [xrays[j] for j in p1]
    assert [(e["run"], e["cell"], e["test_index"]) for e in key["part2"]] == [maps[j] for j in p2]
    assert sorted(e["test_index"] for e in key["part1"]) == xrays
    assert sorted((e["run"], e["cell"], e["test_index"]) for e in key["part2"]) == sorted(maps)


# --- pages -----------------------------------------------------------------------------

def brute_line_tint(R):
    """Display pixel p of R is line if some display pixel within Chebyshev distance LINE_PX,
    inside the image, is outside R; tint otherwise."""
    big = np.repeat(np.repeat(R, SCALE, 0), SCALE, 1)
    outside = ~big
    near = np.zeros_like(big)
    for dy, dx in itertools.product(range(-LINE_PX, LINE_PX + 1), repeat=2):
        shifted = np.zeros_like(big)
        ys = slice(max(dy, 0), PANEL + min(dy, 0))
        yd = slice(max(-dy, 0), PANEL + min(-dy, 0))
        xs = slice(max(dx, 0), PANEL + min(dx, 0))
        xd = slice(max(-dx, 0), PANEL + min(-dx, 0))
        shifted[yd, xd] = outside[ys, xs]
        near |= shifted
    return big & near, big & ~near


@pytest.mark.parametrize("k", [0, 1, 2, 3, 12, 13, 14])
def test_line_and_tint_equal_brute_force(k):
    R, _ = region(coverage_maps()[k])
    line, tint = line_and_tint(R)
    ref_line, ref_tint = brute_line_tint(R)
    assert np.array_equal(line, ref_line) and np.array_equal(tint, ref_tint)


def test_line_is_never_drawn_along_the_image_edge():
    line, tint = line_and_tint(np.ones((224, 224), bool))
    assert not line.any() and tint.all()
    R = np.zeros((224, 224), bool)
    R[:, :96] = True                               # the hand-worked step: one vertical edge
    line, _ = line_and_tint(R)
    cols = np.flatnonzero(line.any(axis=0))
    assert cols.tolist() == [96 * SCALE - 2, 96 * SCALE - 1]     # 2 display pixels, inside R
    assert line[:, cols].all()


def test_overlay_pixels():
    x = fake_xray(0)
    R, _ = region(fake_map(0))
    out = overlay(x, R).astype(int)
    big_x = np.repeat(np.repeat(x, SCALE, 0), SCALE, 1).astype(int)
    big_R = np.repeat(np.repeat(R, SCALE, 0), SCALE, 1)
    line, tint = brute_line_tint(R)
    for ch, c in enumerate(LINE_RGB):
        assert np.array_equal(out[..., ch][~big_R], big_x[~big_R])
        assert (out[..., ch][line] == c).all()
        # round half up; values are k / 100, so 1e-9 only settles exact .5 ties against float error
        expect = np.floor(big_x[tint] * 0.85 + c * 0.15 + 0.5 + 1e-9).astype(int)
        assert np.array_equal(out[..., ch][tint], expect)
    assert overlay(x, R).dtype == np.uint8


def test_page_layout_part1():
    x = fake_xray(1)
    p = page(1, 7, x)
    assert p.shape == page_shape(1) == (HEADER + PANEL + MARGIN, 2 * MARGIN + PANEL, 3)
    big = np.repeat(np.repeat(x, SCALE, 0), SCALE, 1)
    for ch in range(3):
        assert np.array_equal(p[HEADER:HEADER + PANEL, MARGIN:MARGIN + PANEL, ch], big)
    white = np.ones(p.shape[:2], bool)
    white[HEADER:HEADER + PANEL, MARGIN:MARGIN + PANEL] = False
    white[:HEADER] = False
    assert (p[white] == 255).all()


def test_page_layout_part2():
    x = fake_xray(2)
    R, _ = region(fake_map(2))
    p = page(2, 131, x, R)
    assert p.shape == page_shape(2) == (HEADER + PANEL + MARGIN, 2 * MARGIN + 2 * PANEL + GAP, 3)
    left = p[HEADER:HEADER + PANEL, MARGIN:MARGIN + PANEL]
    right = p[HEADER:HEADER + PANEL, MARGIN + PANEL + GAP:MARGIN + 2 * PANEL + GAP]
    big = np.repeat(np.repeat(x, SCALE, 0), SCALE, 1)
    assert all(np.array_equal(left[..., ch], big) for ch in range(3))
    assert np.array_equal(right, overlay(x, R))
    white = np.ones(p.shape[:2], bool)
    white[:HEADER] = False
    white[HEADER:HEADER + PANEL, MARGIN:MARGIN + PANEL] = False
    white[HEADER:HEADER + PANEL, MARGIN + PANEL + GAP:MARGIN + 2 * PANEL + GAP] = False
    assert (p[white] == 255).all()


def test_page_header_holds_only_the_item_text():
    x = fake_xray(3)
    p = page(1, 42, x)
    font = ImageFont.load_default(size=FONT_SIZE)
    ref = Image.new("RGB", (p.shape[1], HEADER), (255, 255, 255))
    ImageDraw.Draw(ref).text(TEXT_XY, "Part 1, item 42", fill=(0, 0, 0), font=font)
    assert np.array_equal(p[:HEADER], np.asarray(ref))
    assert (p[:HEADER] < 255).any()
    l, t, r, b = ImageDraw.Draw(ref).textbbox(TEXT_XY, header_text(2, 131), font=font)
    assert b < HEADER and r < p.shape[1]           # the longest text fits the band
    assert not np.array_equal(page(1, 42, x)[:HEADER], page(1, 43, x)[:HEADER])
    assert header_text(2, 5) == "Part 2, item 5"


def test_page_rejects_wrong_inputs():
    x = fake_xray(4)
    R, _ = region(fake_map(4))
    for bad in [lambda: page(1, 1, x, R), lambda: page(2, 1, x), lambda: page(3, 1, x),
                lambda: page(1, 1, x.astype(np.int16)), lambda: page(1, 1, x[:100])]:
        with pytest.raises(ValueError):
            bad()


def test_png_round_trip_has_no_metadata_and_is_deterministic():
    x = fake_xray(5)
    R, _ = region(fake_map(5))
    p = page(2, 9, x, R)
    data = png_bytes(p)
    assert data == png_bytes(p)
    kinds = png_chunks(data)
    assert kinds[0] == "IHDR" and kinds[-1] == "IEND" and set(kinds[1:-1]) == {"IDAT"}
    img = Image.open(io.BytesIO(data))
    assert img.mode == "RGB" and not img.info
    assert np.array_equal(np.asarray(img), p)


def test_png_chunks_rejects_damage():
    data = bytearray(png_bytes(page(1, 1, fake_xray(6))))
    with pytest.raises(ValueError):
        png_chunks(b"GIF89a" + bytes(data[6:]))
    data[40] ^= 1
    with pytest.raises(ValueError):
        png_chunks(bytes(data))


# --- form ------------------------------------------------------------------------------

def filled(n1=80, n2=131, seed=0):
    rng = np.random.default_rng(seed)
    rows = form_rows(n1, n2)
    ans = rng.choice(["yes", "no", "unclear"], len(rows)).tolist()
    text = "part,item,question,answer\n" + "".join(f"{p},{i},{q},{a}\n" for (p, i, q), a in zip(rows, ans))
    return text, dict(zip(rows, ans))


def test_blank_form_rows_and_bytes():
    rows = form_rows(80, 131)
    assert len(rows) == 422 and rows[:3] == [(1, 1, "marker"), (1, 1, "device"), (1, 2, "marker")]
    assert rows[159] == (1, 80, "device") and rows[160] == (2, 1, "marker") and rows[-1] == (2, 131, "device")
    text = blank_form(80, 131).decode("ascii")
    lines = text.split("\n")
    assert lines[0] == "part,item,question,answer" and lines[1] == "1,1,marker," and lines[-2] == "2,131,device,"
    assert lines[-1] == "" and len(lines) == 424


def test_blank_form_is_not_a_valid_finished_form():
    with pytest.raises(FormError):
        read_form(blank_form(80, 131), 80, 131)


def test_read_form_accepts_a_valid_form_lf_crlf_and_quoting():
    text, ans = filled()
    assert read_form(text.encode(), 80, 131) == ans
    assert read_form(text.replace("\n", "\r\n").encode(), 80, 131) == ans
    assert read_form(text.replace(",yes\n", ',"yes"\n').encode(), 80, 131) == ans
    assert read_form(text.rstrip("\n").encode(), 80, 131) == ans


def mutate_line(text, k, new):
    lines = text.split("\n")
    lines[k] = new
    return "\n".join(lines).encode()


@pytest.mark.parametrize("case", [
    "bom", "header", "missing", "extra", "swapped", "duplicate", "empty", "Yes", "space_before",
    "space_after", "five_fields", "blank_line", "not_utf8", "item_number", "question_name"])
def test_read_form_rejects_invalid_forms(case):
    text, _ = filled()
    lines = text.split("\n")
    data = {
        "bom": b"\xef\xbb\xbf" + text.encode(),
        "header": mutate_line(text, 0, "part,item,question,Answer"),
        "missing": "\n".join(lines[:5] + lines[6:]).encode(),
        "extra": (text + "2,132,marker,no\n").encode(),
        "swapped": "\n".join(lines[:1] + [lines[2], lines[1]] + lines[3:]).encode(),
        "duplicate": "\n".join(lines[:1] + [lines[1], lines[1]] + lines[3:]).encode(),
        "empty": mutate_line(text, 10, ",".join(lines[10].split(",")[:3]) + ","),
        "Yes": mutate_line(text, 10, ",".join(lines[10].split(",")[:3]) + ",Yes"),
        "space_before": mutate_line(text, 10, ",".join(lines[10].split(",")[:3]) + ", no"),
        "space_after": mutate_line(text, 10, ",".join(lines[10].split(",")[:3]) + ",no "),
        "five_fields": mutate_line(text, 10, lines[10] + ",x"),
        "blank_line": "\n".join(lines[:10] + [""] + lines[10:]).encode(),
        "not_utf8": text.encode().replace(b"unclear", b"unclear\xff", 1),
        "item_number": mutate_line(text, 1, "1,01,marker,no"),
        "question_name": mutate_line(text, 1, "1,1,Marker,no"),
    }[case]
    with pytest.raises(FormError):
        read_form(data, 80, 131)


def test_read_form_names_the_byte_order_mark():
    text, _ = filled()
    with pytest.raises(FormError, match="byte-order mark"):
        read_form(b"\xef\xbb\xbf" + text.encode(), 80, 131)


def test_read_form_reports_every_problem():
    text, _ = filled()
    lines = text.split("\n")
    for k in (3, 50, 300):
        lines[k] = ",".join(lines[k].split(",")[:3]) + ",maybe"
    with pytest.raises(FormError) as e:
        read_form("\n".join(lines).encode(), 80, 131)
    assert len(e.value.problems) == 3 and all("maybe" in p for p in e.value.problems)
