"""Tests for src/gradcam_analysis.py and scripts/analyse_gradcam.py (Section 8, A8).

References that do not use src/gradcam.py:
- bilinear upsampling as U = W M W^T, with W (224 x 7) built from the
  half-pixel definition (source (d + 0.5) * 7 / 224 - 0.5, clamped at 0);
- the border in integer pixel arithmetic: row or column i < 22 or i >= 202
  (centre i + 0.5 within 22.4 of an edge);
- scipy.stats.spearmanr, Python's statistics module, brute-force cells, and
  A8's display selection replayed with its own generator;
- hand cases: a uniform map (share 17776 / 50176), a centre-cell map (share 0).
"""

import copy
import importlib.util
import json
import statistics
from pathlib import Path

import numpy as np
import pytest
import scipy.stats
import torch

from src.analysis import RUNS, to_json_safe
from src.gradcam_analysis import (
    CLASSES, GRADCAM_RUNS, LOGIT_ATOL, block_names, border_summary, gradcam_keys,
    load_gradcam, summarise, summarise_run,
)
from src.metrics import youden_threshold

N_PIX = 224
CELL_ORDER = ("TP", "TN", "FP", "FN")
NAMES = {r: block_names(r) for r in GRADCAM_RUNS}


# --- independent references ---------------------------------------------------------------

def bilinear_weights(n_out=N_PIX, n_in=7):
    W = np.zeros((n_out, n_in))
    for d in range(n_out):
        src = max((d + 0.5) * n_in / n_out - 0.5, 0.0)
        i0 = int(np.floor(src))
        i1 = min(i0 + 1, n_in - 1)
        lam = src - i0
        W[d, i0] += 1 - lam
        W[d, i1] += lam
    return W


W = bilinear_weights()
OUTER = np.array([i < 22 or i >= 202 for i in range(N_PIX)])
BORDER = OUTER[:, None] | OUTER[None, :]


def ref_upsampled(m):
    return W @ np.asarray(m, dtype=np.float64) @ W.T


def ref_border_share(m):
    u = ref_upsampled(m)
    return u[BORDER].sum() / u.sum()


def ref_cells(y, z, t):
    out = {c: [] for c in CELL_ORDER}
    for i, (yi, zi) in enumerate(zip(y, z)):
        pred = float(zi) >= float(t)
        out[("T" if pred == bool(yi) else "F") + ("P" if pred else "N")].append(i)
    return out


def ref_display(cell_lists):
    rng = np.random.default_rng(20261221)
    out = {}
    for c in CELL_ORDER:
        pop = np.array(sorted(cell_lists[c]), dtype=np.int64)    # A8: choice even when n = 0
        out[c] = sorted(rng.choice(pop, size=min(8, len(pop)), replace=False).tolist())
    return out


def ref_spearman(a, b):
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return scipy.stats.spearmanr(a.ravel(), b.ravel()).statistic


# --- fake inputs ------------------------------------------------------------------------------

def labels(n, rng):
    y = np.r_[np.zeros(n // 3), np.ones(n - n // 3)].astype(np.int64)
    rng.shuffle(y)
    return y


def fake_inputs(n_val=60, n_test=50, seed=0, zero_maps=(3, 17)):
    """Labels, logits of all 15 runs (float32 values, as the evaluation file),
    thresholds (b), and gradcam arrays of the 5 seed-0 runs. Validation logits
    are multiples of 1/4, so each t_b is a float32-exact multiple of 1/8 and
    test image 7's logit is set exactly to it (z = t counts as pneumonia).
    Trained maps of `zero_maps` are all zero; step 2's map of image 5 is
    constant and of image 6 has a NaN, so their similarity is undefined."""
    rng = np.random.default_rng(seed)
    y_val, y_test = labels(n_val, rng), labels(n_test, rng)
    logits, thresholds, gradcam = {}, {}, {}
    for r in RUNS:
        zv = np.round(4 * (rng.normal(0, 1, n_val) + 1.5 * y_val)) / 4
        zt = (rng.normal(0, 1, n_test) + 1.5 * y_test).astype(np.float32).astype(np.float64)
        t = youden_threshold(y_val, zv)[0]
        zt[7] = t
        assert float(np.float32(t)) == t
        logits[r] = {"val": zv, "test": zt}
        thresholds[r] = t
    for r in GRADCAM_RUNS:
        trained = np.maximum(rng.normal(0, 1, (n_test, 7, 7)), 0).astype(np.float32)
        trained[list(zero_maps)] = 0
        steps = []
        for k in range(len(NAMES[r])):
            noise = np.maximum(rng.normal(0, 1, (n_test, 7, 7)), 0)
            steps.append((trained * (1 - k / 8) + noise).astype(np.float32))
        steps[1][5] = 0.25
        steps[1][6, 2, 3] = np.nan
        gradcam[r] = {"trained": trained, "z": logits[r]["test"].astype(np.float32),
                      "steps": steps,
                      "z_steps": [rng.normal(0, 3, n_test).astype(np.float32) for _ in steps]}
    return y_val, y_test, logits, thresholds, gradcam


@pytest.fixture(scope="module")
def fake():
    y_val, y_test, logits, thresholds, gradcam = fake_inputs()
    result, arrays = summarise(y_val, y_test, logits, thresholds, y_test, gradcam, NAMES)
    return y_val, y_test, logits, thresholds, gradcam, result, arrays


# --- references themselves -----------------------------------------------------------------

def test_reference_border_and_weights():
    assert BORDER.sum() == 17776 and OUTER.sum() == 44
    assert np.allclose(W.sum(axis=1), 1) and (W >= 0).all()
    # an inner cell's value lands at its block's centre: cell 3's centre is at
    # 112, between pixels 111 and 112 (sources 3 - 1/64 and 3 + 1/64), so the
    # two pixels weigh it equally and mirror their neighbours
    assert W[111, 3] == W[112, 3] == 63 / 64 and W[111, 2] == W[112, 4] == 1 / 64
    # the outer 16 pixels repeat the edge cell (source clamped at 0)
    assert (W[:16, 0] == 1).all() and W[16, 0] == 63 / 64


# --- per-run numbers against the references -------------------------------------------------

@pytest.mark.parametrize("run", GRADCAM_RUNS)
def test_cells_and_display(fake, run):
    _, y_test, logits, thresholds, _, result, _ = fake
    cells_ref = ref_cells(y_test, logits[run]["test"], thresholds[run])
    s = result["runs"][run]
    assert s["cells"] == {c: len(cells_ref[c]) for c in CELL_ORDER}
    shown = ref_display(cells_ref)
    assert {c: list(v) for c, v in s["displayed"].items()} == shown
    assert s["n_displayed"] == sum(len(v) for v in shown.values())
    assert s["threshold_b"] == thresholds[run]


@pytest.mark.parametrize("run", GRADCAM_RUNS)
def test_border_share_per_image(fake, run):
    _, _, _, _, gradcam, _, arrays = fake
    got = arrays[f"{run}_border_share"]
    for i, m in enumerate(gradcam[run]["trained"]):
        if m.sum() == 0:
            assert np.isnan(got[i])
        else:
            assert abs(got[i] - ref_border_share(m)) < 1e-12


@pytest.mark.parametrize("run", GRADCAM_RUNS)
def test_border_summary_and_mean_map_per_predicted_class(fake, run):
    _, _, logits, thresholds, gradcam, result, arrays = fake
    pred = [float(z) >= float(thresholds[run]) for z in logits[run]["test"]]
    maps = gradcam[run]["trained"]
    for cls in CLASSES:
        sel = [i for i, p in enumerate(pred) if p == (cls == "pneumonia")]
        used = [i for i in sel if maps[i].sum() > 0]
        shares = [ref_border_share(maps[i]) for i in used]
        s = result["runs"][run]["border_share"][cls]
        assert (s["n_images"], s["n_used"], s["n_zero"]) == (len(sel), len(used), len(sel) - len(used))
        assert abs(s["mean"] - statistics.fmean(shares)) < 1e-12
        assert abs(s["median"] - statistics.median(shares)) < 1e-12
        assert abs(s["min"] - min(shares)) < 1e-12 and abs(s["max"] - max(shares)) < 1e-12
        mean_ref = np.mean([ref_upsampled(maps[i]) / ref_upsampled(maps[i]).sum() for i in used], axis=0)
        assert np.abs(arrays[f"{run}_mean_{cls}"] - mean_ref).max() < 1e-15
        assert abs(s["mean_map_border_share"] - mean_ref[BORDER].sum()) < 1e-12
    assert result["runs"][run]["n_zero_trained_maps"] == 2


@pytest.mark.parametrize("run", GRADCAM_RUNS)
def test_similarity_per_step(fake, run):
    _, y_test, logits, thresholds, gradcam, result, arrays = fake
    shown = ref_display(ref_cells(y_test, logits[run]["test"], thresholds[run]))
    displayed = sorted(i for v in shown.values() for i in v)
    steps = result["runs"][run]["similarity"]
    assert [(s["step"], s["block"]) for s in steps] == list(enumerate(NAMES[run], start=1))
    for k, s in enumerate(steps, start=1):
        rho_ref = np.array([ref_spearman(a, b) for a, b in
                            zip(gradcam[run]["trained"], gradcam[run]["steps"][k - 1])])
        got = arrays[f"{run}_rho_step{k}"]
        assert np.array_equal(np.isnan(got), np.isnan(rho_ref))
        assert np.nanmax(np.abs(got - rho_ref)) < 1e-12
        for part, idx in (("all", range(len(rho_ref))), ("displayed", displayed)):
            vals = [rho_ref[i] for i in idx if not np.isnan(rho_ref[i])]
            p = s[part]
            assert p["n_defined"] == len(vals) and p["n_undefined"] == len(idx) - len(vals)
            assert abs(p["median"] - statistics.median(vals)) < 1e-12
            assert abs(p["min"] - min(vals)) < 1e-12 and abs(p["max"] - max(vals)) < 1e-12
    # images 3 and 17 (all-zero trained map) undefined at every step; 5 and 6 also at step 2
    assert steps[0]["all"]["n_undefined"] == 2 and steps[1]["all"]["n_undefined"] == 4


def test_hand_cases_uniform_and_centre_maps():
    y_val, y_test, logits, thresholds, gradcam = fake_inputs()
    for r in GRADCAM_RUNS:
        gradcam[r]["trained"][0] = 1.0          # uniform
        gradcam[r]["trained"][1] = 0.0
        gradcam[r]["trained"][1, 3, 3] = 2.0    # centre cell only
    _, arrays = summarise(y_val, y_test, logits, thresholds, y_test, gradcam, NAMES)
    for r in GRADCAM_RUNS:
        assert abs(arrays[f"{r}_border_share"][0] - 17776 / 50176) < 1e-15
        assert arrays[f"{r}_border_share"][1] == 0.0


def test_settings(fake):
    s = fake[5]["settings"]
    assert s["runs"] == ["C1_seed0", "C2_seed0", "R1_seed0", "R2_seed0", "S1_seed0"]
    assert s["border_pixels_per_side"] == 22 and s["border_pixels"] == 17776
    assert s["uniform_border_share"] == 17776 / 50176
    assert (s["display_seed"], s["display_per_cell"], s["logit_atol"]) == (20261221, 8, 1e-4)


# --- checks that must stop the summary -------------------------------------------------------

def run_one(mutate):
    y_val, y_test, logits, thresholds, gradcam = fake_inputs()
    r = "C2_seed0"
    mutate(y_val, y_test, logits, thresholds, gradcam, r)
    return summarise_run(y_val, logits[r]["val"], y_test, logits[r]["test"],
                         thresholds[r], gradcam[r], NAMES[r])


def nearest_to_threshold(logits, thresholds, r):
    z, t = logits[r]["test"], thresholds[r]
    return int(np.argmin(np.abs(z - t))), z, t


def test_side_change_within_tolerance_stops():
    def mutate(y_val, y_test, logits, thresholds, gradcam, r):
        i, z, t = nearest_to_threshold(logits, thresholds, r)
        # stored logit moved to just beside t, recomputed one just across: |dz| < LOGIT_ATOL
        z[i] = t + 1e-6 if z[i] >= t else t - 1e-6
        gradcam[r]["z"][i] = np.float32(t - 2e-5 if z[i] >= t else t + 2e-5)
    with pytest.raises(ValueError, match="other side"):
        run_one(mutate)


def test_logit_difference_above_tolerance_stops_and_below_passes():
    def far(y_val, y_test, logits, thresholds, gradcam, r):
        i = int(np.argmax(np.abs(logits[r]["test"] - thresholds[r])))
        gradcam[r]["z"][i] += np.float32(2 * LOGIT_ATOL)
    with pytest.raises(ValueError, match="differ"):
        run_one(far)

    def near(y_val, y_test, logits, thresholds, gradcam, r):
        i = int(np.argmax(np.abs(logits[r]["test"] - thresholds[r])))
        gradcam[r]["z"][i] = np.float32(logits[r]["test"][i] + 0.5 * LOGIT_ATOL)
    s, _ = run_one(near)
    assert 0 < s["max_abs_logit_difference"] <= LOGIT_ATOL


def test_threshold_not_from_validation_stops():
    def mutate(y_val, y_test, logits, thresholds, gradcam, r):
        thresholds[r] = thresholds[r] + 1e-9
    with pytest.raises(ValueError, match="threshold"):
        run_one(mutate)


def test_labels_must_match():
    y_val, y_test, logits, thresholds, gradcam = fake_inputs()
    other = y_test.copy()
    other[0] = 1 - other[0]
    with pytest.raises(ValueError, match="labels"):
        summarise(y_val, y_test, logits, thresholds, other, gradcam, NAMES)


def test_class_without_defined_maps_is_reported_not_hidden():
    y_val, y_test, logits, thresholds, gradcam = fake_inputs()
    r = "R1_seed0"
    normal = logits[r]["test"] < thresholds[r]
    gradcam[r]["trained"][normal] = 0
    result, arrays = summarise(y_val, y_test, logits, thresholds, y_test, gradcam, NAMES)
    s = result["runs"][r]["border_share"]["normal"]
    assert s["n_used"] == 0 and s["n_zero"] == s["n_images"] == int(normal.sum()) > 0
    assert s["mean"] is None and s["mean_map_border_share"] is None
    assert f"{r}_mean_normal" not in arrays and f"{r}_mean_pneumonia" in arrays


def test_border_summary_empty_selection():
    s = border_summary(np.array([0.3, np.nan]), np.array([True, False]), np.array([False, False]))
    assert s == {"n_images": 0, "n_used": 0, "n_zero": 0, "mean": None, "median": None,
                 "min": None, "max": None}


def test_block_names_leave_random_state_untouched():
    torch.manual_seed(3)
    before = torch.get_rng_state()
    assert block_names("C1_seed0")[0] == "fc" and block_names("S1_seed0")[-1] == "stem"
    assert torch.equal(torch.get_rng_state(), before)


# --- the gradcam file --------------------------------------------------------------------------

def write_gradcam(path, y_test, gradcam, drop=None, extra=None):
    arrays = {"test_labels": y_test}
    for r, a in gradcam.items():
        arrays[f"{r}_trained"], arrays[f"{r}_z"] = a["trained"], a["z"]
        for k, (m, z) in enumerate(zip(a["steps"], a["z_steps"]), start=1):
            arrays[f"{r}_step{k}"], arrays[f"{r}_z_step{k}"] = m, z
    assert set(arrays) == gradcam_keys(NAMES)
    if drop:
        del arrays[drop]
    arrays.update(extra or {})
    np.savez(path, **arrays)
    return path


def test_load_gradcam_round_trip(tmp_path):
    _, y_test, _, _, gradcam = fake_inputs()
    y, runs = load_gradcam(write_gradcam(tmp_path / "g.npz", y_test, gradcam), NAMES)
    assert np.array_equal(y, y_test) and y.dtype == np.int64
    for r in GRADCAM_RUNS:
        assert np.array_equal(runs[r]["trained"], gradcam[r]["trained"])
        assert len(runs[r]["steps"]) == len(NAMES[r]) == (7 if r.startswith("C") else 6)
        for a, b in zip(runs[r]["steps"], gradcam[r]["steps"]):
            assert np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("change, match", [
    ("missing", "missing"), ("extra", "unexpected"), ("neg", "finite and >= 0"),
    ("nan", "finite and >= 0"), ("map_shape", "shape"), ("z_shape", "shape"), ("label", "labels"),
])
def test_load_gradcam_refuses_bad_files(tmp_path, change, match):
    _, y_test, _, _, gradcam = fake_inputs()
    g = copy.deepcopy(gradcam)
    drop, extra = None, None
    if change == "missing":
        drop = "S1_seed0_step6"
    elif change == "extra":
        extra = {"S1_seed0_step7": g["S1_seed0"]["steps"][0]}
    elif change == "neg":
        g["R2_seed0"]["trained"][4, 0, 0] = -1e-7
    elif change == "nan":
        g["R2_seed0"]["trained"][4, 0, 0] = np.nan
    elif change == "map_shape":
        g["C1_seed0"]["steps"][3] = g["C1_seed0"]["steps"][3][:, :6]
    elif change == "z_shape":
        g["C1_seed0"]["z_steps"][0] = g["C1_seed0"]["z_steps"][0][:-1]
    else:
        y_test = y_test.copy()
        y_test[0] = 2
    with pytest.raises(ValueError, match=match):
        load_gradcam(write_gradcam(tmp_path / "g.npz", y_test, g, drop, extra), NAMES)


# --- the script ----------------------------------------------------------------------------------

def script_main(argv):
    """scripts/analyse_gradcam.py's main, loaded by file path (an installed
    `scripts` package must not shadow ours)."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "analyse_gradcam.py"
    spec = importlib.util.spec_from_file_location("analyse_gradcam_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main(argv)


def test_script_end_to_end(tmp_path):
    rng = np.random.default_rng(9)
    y_val = rng.permutation(np.r_[np.zeros(135), np.ones(389)]).astype(np.int64)
    y_test = rng.permutation(np.r_[np.zeros(234), np.ones(390)]).astype(np.int64)
    arrays, thresholds, gradcam = {"val_labels": y_val, "test_labels": y_test}, {}, {}
    for r in RUNS:
        arrays[f"{r}_val"] = (rng.normal(0, 1, 524) + 1.5 * y_val).astype(np.float32)
        arrays[f"{r}_test"] = (rng.normal(0, 1, 624) + 1.5 * y_test).astype(np.float32)
        thresholds[r] = youden_threshold(y_val, arrays[f"{r}_val"])[0]
    for r in GRADCAM_RUNS:
        trained = np.maximum(rng.normal(0, 1, (624, 7, 7)), 0).astype(np.float32)
        steps = [np.maximum(rng.normal(0, 1, (624, 7, 7)), 0).astype(np.float32) for _ in NAMES[r]]
        gradcam[r] = {"trained": trained, "z": arrays[f"{r}_test"], "steps": steps,
                      "z_steps": [rng.normal(0, 1, 624).astype(np.float32) for _ in steps]}
    np.savez(tmp_path / "logits.npz", **arrays)
    write_gradcam(tmp_path / "gradcam.npz", y_test, gradcam)
    analysis = {"runs": {r: {"fitted_on_validation": {"threshold_b": t}} for r, t in thresholds.items()}}
    (tmp_path / "analysis.json").write_text(json.dumps(analysis))
    inputs = [str(tmp_path / f) for f in ("gradcam.npz", "logits.npz", "analysis.json")]

    script_main(inputs + [str(tmp_path / "out1")])
    script_main(inputs + [str(tmp_path / "out2")])
    text = (tmp_path / "out1" / "summary.json").read_text()
    res = json.loads(text)
    assert str(tmp_path) not in text and "NaN" not in text
    assert {k: v["file"] for k, v in res["inputs"].items()} == {
        "gradcam": "gradcam.npz", "logits": "logits.npz", "analysis": "analysis.json",
        "split_counts": "split_counts.json"}
    assert res["inputs"]["gradcam"]["sha256"] == __import__("hashlib").sha256(
        (tmp_path / "gradcam.npz").read_bytes()).hexdigest()
    assert set(res["runs"]) == set(GRADCAM_RUNS) and res["code_commit"]

    # same numbers as summarise() called directly; two runs give the same content
    logits = {r: {"val": arrays[f"{r}_val"].astype(np.float64),
                  "test": arrays[f"{r}_test"].astype(np.float64)} for r in RUNS}
    direct, direct_arrays = summarise(y_val, y_test, logits, thresholds, y_test, gradcam, NAMES)
    assert res["runs"] == json.loads(json.dumps(to_json_safe(direct["runs"])))
    assert (tmp_path / "out2" / "summary.json").read_text() == text
    with np.load(tmp_path / "out1" / "summary_arrays.npz") as a, \
            np.load(tmp_path / "out2" / "summary_arrays.npz") as b:
        assert set(a.files) == set(b.files) == set(direct_arrays)
        for k in a.files:
            assert np.array_equal(a[k], b[k], equal_nan=True)
            assert np.array_equal(a[k], direct_arrays[k], equal_nan=True)

    with pytest.raises(SystemExit, match="not overwriting"):
        script_main(inputs + [str(tmp_path / "out1")])

    # --split-counts: another counts file is used (and recorded); wrong counts stop the script
    counts = {"splits": {s: {"size_224": {"counts": {"normal": n0, "pneumonia": n1}}}
                         for s, n0, n1 in (("val", 135, 389), ("test", 234, 391))}}
    (tmp_path / "counts.json").write_text(json.dumps(counts))
    with pytest.raises(ValueError, match="test label counts"):
        script_main(inputs + [str(tmp_path / "out3"), "--split-counts", str(tmp_path / "counts.json")])
    counts["splits"]["test"]["size_224"]["counts"]["pneumonia"] = 390
    (tmp_path / "counts.json").write_text(json.dumps(counts))
    script_main(inputs + [str(tmp_path / "out4"), "--split-counts", str(tmp_path / "counts.json")])
    res4 = json.loads((tmp_path / "out4" / "summary.json").read_text())
    assert res4["inputs"]["split_counts"]["file"] == "counts.json" and res4["runs"] == res["runs"]
