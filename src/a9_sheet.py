"""Rating sheet of the blinded visual check (protocol A9): bright region R, its
measures, item order and key, pages, and the rating form.

Plotting only: no model is run. Inputs are the stored 7 x 7 maps and the test X-rays.

R (A9): the pixels where the upsampled 224 x 224 map (bilinear, align_corners=False,
float64; A8) is at least half of that map's own maximum.

Pages (presentation fixed before rating; Joseph, 2026-12-21): one item per PNG, built
pixel by pixel so every pixel can be checked. The X-ray is shown as stored (grey 0..255)
and enlarged SCALE times by repetition. Part 2's right panel draws R's line on R's own
pixels (display pixels of R within LINE_PX of a pixel outside R, the image edge not
counting as outside, so no line runs along the edge) and tints the rest of R. So
"inside R or under its line" (rater instructions) is exactly R. The only text is
"Part p, item n". The PNG has no metadata chunks.
"""

import csv
import io
import struct
import zlib

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from src.agreement import CATEGORIES
from src.gradcam import CELLS, border_mask, upsample
from src.gradcam_analysis import GRADCAM_RUNS

SIZE = 224
HALF = 0.5                         # A9: R = up >= HALF * max(up)
SHEET_SEED = 20261222              # A9: item order
QUESTIONS = ("marker", "device")   # rater instructions: (a) text or marker, (b) device
SCALE = 3                          # display pixels per image pixel (nearest neighbour)
LINE_PX = 2                        # line width in display pixels
LINE_RGB = (255, 140, 0)           # orange
TINT_PERCENT = 15                  # tint: (g * 85 + c * 15 + 50) // 100 per channel
MARGIN, GAP, HEADER, FONT_SIZE = 16, 32, 56, 28
PANEL = SIZE * SCALE
TEXT_XY = (MARGIN, 14)
FORM_HEADER = ("part", "item", "question", "answer")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# --- R and its measures ----------------------------------------------------------------

def region(map7):
    """(R, up): R (224, 224) bool and the float64 upsampled map. The map must be
    7 x 7, finite, >= 0 and not all zero (A9: R is never empty)."""
    m = np.asarray(map7, dtype=np.float64)
    if m.shape != (7, 7) or not np.isfinite(m).all() or (m < 0).any():
        raise ValueError("map must be a finite 7 x 7 array >= 0")
    if m.max() == 0:
        raise ValueError("an all-zero map has no bright region")
    up = upsample(torch.from_numpy(m)[None])[0].numpy()
    return up >= HALF * up.max(), up


def measures(R):
    """A9 measures of one R (224 x 224 bool): area (share of all pixels), border share
    (share of R's pixels in the 22-pixel border of A8), whether R touches that border
    and the image edge, number of parts (4-connectivity) and whether R has a hole."""
    R = np.asarray(R)
    if R.shape != (SIZE, SIZE) or R.dtype != bool or not R.any():
        raise ValueError("R must be a non-empty 224 x 224 bool array")
    border = border_mask().numpy()
    in_border = int((R & border).sum())
    edge = R[0].any() or R[-1].any() or R[:, 0].any() or R[:, -1].any()
    _, parts = ndimage.label(R)                       # default structure: 4-connectivity in 2-D
    hole = bool((ndimage.binary_fill_holes(R) & ~R).any())
    return {"area": float(R.sum() / R.size), "border_share": in_border / int(R.sum()),
            "touches_border": in_border > 0, "touches_edge": bool(edge),
            "parts": int(parts), "hole": hole}


# --- items and key ---------------------------------------------------------------------

def canonical_maps(displayed, runs=GRADCAM_RUNS):
    """The displayed maps in canonical order: runs as given, cells TP, TN, FP, FN,
    ascending test index. displayed: {run: {cell: [test indices]}} (summary.json)."""
    out = []
    for r in runs:
        if set(displayed[r]) != set(CELLS):
            raise ValueError(f"{r}: cells {sorted(displayed[r])}")
        seen = [i for c in CELLS for i in displayed[r][c]]
        if len(seen) != len(set(seen)):
            raise ValueError(f"{r}: a test index is in two cells")
        out += [(r, c, int(i)) for c in CELLS for i in sorted(displayed[r][c])]
    return out


def item_order(n_xrays, n_maps, seed=SHEET_SEED):
    """One numpy.random.default_rng(seed): permutation(n_xrays) for Part 1, then
    permutation(n_maps) for Part 2. Item k (from 1) shows element perm[k - 1]."""
    rng = np.random.default_rng(seed)
    return rng.permutation(n_xrays), rng.permutation(n_maps)


def make_key(displayed, runs=GRADCAM_RUNS, seed=SHEET_SEED):
    """Item -> X-ray (Part 1) and item -> map (Part 2). Part 1's X-rays are the distinct
    test indices of the displayed maps, in ascending order before shuffling."""
    maps = canonical_maps(displayed, runs)
    xrays = sorted({i for _, _, i in maps})
    p1, p2 = item_order(len(xrays), len(maps), seed)
    return {"seed": seed,
            "part1": [{"item": k + 1, "test_index": xrays[j]} for k, j in enumerate(p1.tolist())],
            "part2": [{"item": k + 1, "run": maps[j][0], "cell": maps[j][1], "test_index": maps[j][2]}
                      for k, j in enumerate(p2.tolist())]}


# --- pages -----------------------------------------------------------------------------

def enlarge(a, scale=SCALE):
    return np.repeat(np.repeat(a, scale, axis=0), scale, axis=1)


def line_and_tint(R):
    """Display-resolution masks (PANEL x PANEL): line = display pixels of R within LINE_PX
    (Chebyshev distance) of a pixel outside R; tint = the rest of R. Outside the image
    counts as R, so no line is drawn along the image edge."""
    big = enlarge(np.asarray(R, dtype=bool))
    inner = ndimage.binary_erosion(big, structure=np.ones((3, 3), bool), iterations=LINE_PX,
                                   border_value=1)
    return big & ~inner, inner


def overlay(xray, R):
    """Right panel of a Part 2 item: (PANEL, PANEL, 3) uint8."""
    g = enlarge(np.asarray(xray, dtype=np.uint8)).astype(np.int64)
    line, tint = line_and_tint(R)
    out = np.repeat(g[..., None], 3, axis=2)
    for ch, c in enumerate(LINE_RGB):
        out[..., ch][tint] = (g[tint] * (100 - TINT_PERCENT) + c * TINT_PERCENT + 50) // 100
        out[..., ch][line] = c
    return out.astype(np.uint8)


def panel_origins(part):
    """Top-left (row, column) of each panel on the page."""
    left = (HEADER, MARGIN)
    return [left] if part == 1 else [left, (HEADER, MARGIN + PANEL + GAP)]


def page_shape(part):
    width = 2 * MARGIN + PANEL + (PANEL + GAP if part == 2 else 0)
    return HEADER + PANEL + MARGIN, width, 3


def header_text(part, item):
    return f"Part {part}, item {item}"


def page(part, item, xray, R=None):
    """One item: (H, W, 3) uint8 on white. Part 1: the X-ray. Part 2: the X-ray, and the
    X-ray with R. Text only in the header band, above the panels."""
    xray = np.asarray(xray)
    if xray.shape != (SIZE, SIZE) or xray.dtype != np.uint8:
        raise ValueError("X-ray must be 224 x 224 uint8")
    if (part == 1) != (R is None) or part not in (1, 2):
        raise ValueError("Part 1 takes no R; Part 2 needs R")
    out = np.full(page_shape(part), 255, dtype=np.uint8)
    panels = [np.repeat(enlarge(xray)[..., None], 3, axis=2)]
    if part == 2:
        panels.append(overlay(xray, R))
    for (r, c), p in zip(panel_origins(part), panels):
        out[r:r + PANEL, c:c + PANEL] = p
    head = Image.fromarray(np.ascontiguousarray(out[:HEADER]))
    ImageDraw.Draw(head).text(TEXT_XY, header_text(part, item), fill=(0, 0, 0),
                              font=ImageFont.load_default(size=FONT_SIZE))
    out[:HEADER] = np.asarray(head)
    return out


def png_bytes(arr):
    """PNG of an RGB uint8 array, no metadata chunks."""
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr)).save(buf, format="PNG")
    return buf.getvalue()


def png_chunks(data):
    """Chunk types of a PNG, in order (CRC checked)."""
    if data[:8] != PNG_SIGNATURE:
        raise ValueError("not a PNG")
    types, pos = [], 8
    while pos < len(data):
        n, = struct.unpack(">I", data[pos:pos + 4])
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        if struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])[0] != zlib.crc32(kind + body):
            raise ValueError("bad CRC")
        types.append(kind.decode("ascii"))
        pos += 12 + n
    return types


# --- form ------------------------------------------------------------------------------

def form_rows(n1, n2):
    """(part, item, question) of every row, in the form's order."""
    return [(p, i, q) for p, n in ((1, n1), (2, n2)) for i in range(1, n + 1) for q in QUESTIONS]


def blank_form(n1, n2):
    lines = [",".join(FORM_HEADER)] + [f"{p},{i},{q}," for p, i, q in form_rows(n1, n2)]
    return ("\n".join(lines) + "\n").encode("ascii")


class FormError(ValueError):
    def __init__(self, problems):
        self.problems = problems
        super().__init__(f"invalid form ({len(problems)} problems): " + "; ".join(problems[:10]))


def read_form(data, n1, n2):
    """Answers of a finished form (bytes), {(part, item, question): answer}.

    Valid only if: UTF-8 without byte-order mark; header exactly FORM_HEADER; one row
    per (part, item, question), in the blank form's order; four fields per row; every
    answer exactly one of CATEGORIES (no spaces, no other case). CSV quoting and CRLF
    line ends are read as CSV defines them. Every problem found is reported.
    """
    problems = []
    if data.startswith(b"\xef\xbb\xbf"):
        raise FormError(["file starts with a byte-order mark"])
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise FormError([f"not UTF-8: {e}"]) from None
    try:
        rows = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error as e:
        raise FormError([f"not readable as CSV: {e}"]) from None
    if not rows or tuple(rows[0]) != FORM_HEADER:
        raise FormError([f"header must be {','.join(FORM_HEADER)}"])
    expected, got = form_rows(n1, n2), rows[1:]
    if len(got) != len(expected):
        problems.append(f"{len(got)} rows, expected {len(expected)}")
    out = {}
    for k, (want, row) in enumerate(zip(expected, got), start=2):
        if len(row) != 4:
            problems.append(f"line {k}: {len(row)} fields")
            continue
        if tuple(row[:3]) != tuple(map(str, want)):
            problems.append(f"line {k}: {','.join(row[:3])} where {','.join(map(str, want))} was expected")
            continue
        if row[3] not in CATEGORIES:
            problems.append(f"line {k}: answer {row[3]!r} is not one of {', '.join(CATEGORIES)}")
            continue
        out[want] = row[3]
    if problems:
        raise FormError(problems)
    return out


RECORD_TEMPLATE = """\
Rater record (protocol A9; see the rater instructions)

rater (name, or for a language model the exact model ID):
start (date and time, with time zone):
end (date and time, with time zone):
device and screen used to view the sheet:
zoomed in (yes/no; how):
anything that went wrong or might matter:
"""
