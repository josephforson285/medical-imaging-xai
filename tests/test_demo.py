"""Demo (demo/): image reading, duplicate check, tally, page server, and the whole
path against the study's stored validation logits. No test image reaches a model."""

import hashlib
import http.client
import io
import json
import os
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "demo").is_dir():
    pytest.skip("demo/ not present", allow_module_level=True)
sys.path.insert(0, str(ROOT / "demo"))
import app  # noqa: E402
import xray_demo as xd  # noqa: E402

NPZ = ROOT / "data/pneumoniamnist_224.npz"
WEIGHTS = Path(os.environ.get("XRAY_DEMO_WEIGHTS", ROOT / "weights"))   # <run>/best.pt
needs_data = pytest.mark.skipif(not NPZ.exists(), reason="dataset not present")
needs_weights = pytest.mark.skipif(not (NPZ.exists() and WEIGHTS.is_dir()), reason="trained weights not present")


def encode(array, mode=None, fmt="PNG", **kw):
    buf = io.BytesIO()
    im = Image.fromarray(array)
    (im.convert(mode) if mode else im).save(buf, fmt, **kw)
    return buf.getvalue()


def noise(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w), dtype=np.uint8)


# --- reading -------------------------------------------------------------------

def test_224_grey_png_is_unchanged():
    a = noise(224, 224)
    out, warnings = xd.read_image(encode(a))
    assert np.array_equal(out, a) and warnings == []
    assert np.array_equal(xd.read_image(encode(a, "RGB"))[0], a)


@pytest.mark.parametrize("shape,box", [((224, 300), (slice(None), slice(38, 262))),
                                       ((301, 224), (slice(38, 262), slice(None)))])
def test_centre_crop(shape, box):
    a = noise(*shape)
    assert np.array_equal(xd.read_image(encode(a))[0], a[box])


def test_resize_keeps_orientation_and_values():
    a = np.zeros((896, 896), np.uint8)
    a[:448, :448] = 200                      # top left bright
    out, _ = xd.read_image(encode(a))
    assert out.shape == (224, 224)
    assert (out[:108, :108] == 200).all() and (out[116:] == 0).all() and (out[:, 116:] == 0).all()


@pytest.mark.parametrize("side", [150, 700])
def test_resize_is_bicubic(side):
    """Against torch's antialiased bicubic, a separate implementation."""
    a = noise(side, side) // 2 + 64          # away from 0 and 255, so no clipping
    ref = torch.nn.functional.interpolate(torch.from_numpy(a.astype(np.float64))[None, None], size=(224, 224),
                                          mode="bicubic", antialias=True, align_corners=False)[0, 0].numpy()
    assert np.abs(xd.read_image(encode(a))[0] - ref).max() <= 1.5


def test_exif_rotation_is_applied():
    a = noise(224, 224)
    exif = Image.Exif()
    exif[0x0112] = 6                         # stored rotated: show it turned 90 degrees clockwise
    assert np.array_equal(xd.read_image(encode(a, exif=exif))[0], np.rot90(a, -1))


def test_warnings():
    rgb = np.repeat(noise(224, 224)[..., None], 3, axis=2)
    rgb[0, 0] = (255, 0, 0)
    assert "colour" in xd.read_image(encode(rgb))[1][0]
    assert "small" in xd.read_image(encode(noise(100, 150)))[1][0]


@pytest.mark.parametrize("data,why", [
    (b"not an image", "readable"),
    (encode(noise(224, 224).astype(np.uint16) * 200), "8 bits"),
    (encode(np.full((224, 224), 9, np.uint8)), "flat"),
    (encode(noise(224, 224))[:2000], "readable"),
])
def test_refusals(data, why):
    with pytest.raises(xd.Refused, match=why):
        xd.read_image(data)


# --- duplicate check --------------------------------------------------------------

@pytest.fixture(scope="module")
def index():
    return xd.DatasetIndex(NPZ)


@needs_data
@pytest.mark.parametrize("split", ["test", "val", "train"])
def test_dataset_images_are_found(index, split):
    with np.load(NPZ) as d:
        im = d[f"{split}_images"][3]
    assert index.match(im)[0] == split
    changed, _ = xd.read_image(encode(np.asarray(Image.fromarray(im).resize((900, 900)))))
    changed = (changed * 0.8 + 20).astype(np.uint8)      # rescaled, darker, less contrast
    assert index.match(changed)[0] == split


@needs_data
def test_other_images_are_not_matched(index):
    split, rho = index.match(noise(224, 224))
    assert split is None and rho < 0.5


def test_a_test_match_wins_over_a_training_match():
    i = object.__new__(xd.DatasetIndex)
    i.dup = xd._duplicates_module()
    a = noise(224, 224)
    v = i.dup.ncc_vectors(a[None])
    i.vectors = {s: v for s in xd.SPLITS}
    i.hashes = {"test": set(), "val": set(), "train": {hashlib.sha256(a.tobytes()).hexdigest()}}
    assert i.match(a)[0] == "test"


# --- models -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def demo():
    return xd.Demo(WEIGHTS)


@needs_weights
def test_validation_images_reproduce_the_study(demo):
    """PNG file -> logit, decision and probability, against the stored GPU logits."""
    stored = np.load(ROOT / "results/evaluation/logits.npz")
    fitted = json.loads((ROOT / "results/evaluation/analysis.json").read_text())["runs"]
    with np.load(NPZ) as d:
        images = d["val_images"][:6]
    assert len(demo.models.runs) == 15
    for i, im in enumerate(images):
        r = demo.run(encode(im))
        assert r["seen_in"] in ("val", "train") and "Not a fair test" in r["warnings"][-1]
        for run, p in r["runs"].items():
            z, f = float(stored[f"{run}_val"][i]), fitted[run]["fitted_on_validation"]
            assert p["logit"] == pytest.approx(z, abs=1e-3)
            assert p["pneumonia"] == (z >= f["threshold_b"])
            assert p["probability"] == pytest.approx(1 / (1 + np.exp(-z / f["temperature"])), abs=1e-3)


@needs_weights
def test_a_test_image_never_reaches_a_model(demo, monkeypatch):
    def boom(*a):
        raise AssertionError("a model was run")
    monkeypatch.setattr(demo.models, "logits", boom)
    with np.load(NPZ) as d:
        im = d["test_images"][0]
    with pytest.raises(xd.Refused, match="test set"):
        demo.run(encode(im))


@needs_weights
def test_heatmap(demo):
    h = demo.models.heatmap(noise(224, 224), "R2_seed0", True)
    assert h is None or (h.shape == (224, 224) and h.min() >= 0 and h.max() == pytest.approx(1))


@needs_weights
def test_wrong_weights_are_refused(tmp_path):
    (tmp_path / "C1_seed0").mkdir()
    (tmp_path / "C1_seed0/best.pt").write_bytes(b"x")
    with pytest.raises(SystemExit, match="SHA-256"):
        xd.Models(tmp_path, NPZ)


# --- tally ------------------------------------------------------------------------

def entry(h, label, says, seen=None, refused=None, pixels=None):
    e = {"file_sha256": h, "pixels_sha256": pixels or h, "label": label, "seen_in": seen,
         "runs": {f"{c}_seed{s}": {"pneumonia": says} for c in xd.CONFIGS for s in xd.SEEDS}}
    if refused:
        e = {"file_sha256": h, "label": label, "refused": refused}
    return e


def test_tally_by_hand():
    a, b, c = entry("a", "pneumonia", True), entry("b", "normal", True), entry("c", "normal", False)
    b["runs"]["C1_seed1"]["pneumonia"] = False
    t = xd.tally([a, b, c, entry("a", "normal", True), entry("d", "unknown", True),
                  entry("e", "normal", False, seen="train"), entry("f", "normal", False, refused="x"),
                  entry("g", "pneumonia", False, pixels="a")])
    assert t["images"] == 3
    assert t["configs"]["C1"] == {"pneumonia": [3, 3], "normal": [4, 6]}
    assert t["configs"]["S1"] == {"pneumonia": [3, 3], "normal": [3, 6]}


# --- page server --------------------------------------------------------------------

class FakeDemo:
    class models:
        @staticmethod
        def heatmap(image, run, positive):
            return None if run == "C1_seed0" else np.ones((224, 224)) * 0.5

    def run(self, data):
        image, warnings = xd.read_image(data)
        return {"image": image, "warnings": warnings, "seen_in": None, "best_rho": 0.1,
                "runs": {f"{c}_seed{s}": {"logit": 1.0, "probability": 0.7, "pneumonia": True}
                         for c in xd.CONFIGS for s in xd.SEEDS}}


@pytest.fixture
def server(tmp_path):
    log = tmp_path / "new/log.jsonl"
    s = ThreadingHTTPServer(("127.0.0.1", 0), app.make_handler(FakeDemo(), log))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s.server_address[1], log
    s.shutdown()
    s.server_close()


def ask(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body, headers or {})
    r = c.getresponse()
    return r.status, r.read()


def test_server(server):
    port, log = server
    assert ask(port, "GET", "/")[0] == 200
    status, body = ask(port, "POST", "/run?label=pneumonia&name=a%20b.png", encode(noise(224, 224)))
    r = json.loads(body)
    assert status == 200 and len(r["runs"]) == 15
    assert r["maps"]["C1"] is None and r["maps"]["R2"].startswith("data:image/png")
    assert r["tally"]["configs"]["R1"]["pneumonia"] == [3, 3]
    r = json.loads(ask(port, "POST", "/run?label=normal", b"junk")[1])
    assert "readable" in r["refused"] and "runs" not in r
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert [x["label"] for x in lines] == ["pneumonia", "normal"] and lines[0]["file"] == "a b.png"
    assert "image" not in lines[0]


def test_server_refuses_other_sites_and_bad_requests(server):
    port, log = server
    img = encode(noise(224, 224))
    assert ask(port, "POST", "/run?label=normal", img, {"Origin": "http://evil.example"})[0] == 403
    assert ask(port, "GET", "/tally", headers={"Host": "evil.example"})[0] == 403
    assert ask(port, "POST", "/run?label=maybe", img)[0] == 400
    assert ask(port, "GET", "/../README.md")[0] == 404
    assert not log.exists()
