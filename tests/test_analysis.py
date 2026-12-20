"""Tests for src/analysis.py and scripts/analyse.py (protocol Sections 5-7, A7).

Fake logits with the real class counts. Each configuration has a known
quality, so the direction of every comparison is known in advance. Every
reported number is recomputed directly from src/metrics and src/stats, to
check the wiring: which runs, which seeds, which threshold, which direction,
and that validation alone sets thresholds and temperatures.
"""

import copy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.analysis import (
    COMPARISONS, RUNS, SEEDS, analyse, inference_seconds_per_image, load_logits,
    summarise, to_json_safe, training_seconds_per_epoch,
)
from src.metrics import (
    brier, ece, fit_temperature, nll, roc_auc, threshold_metrics, youden_threshold,
)
from src.stats import bootstrap_values, compare, percentile_interval, stratified_indices


def analyse_main(argv):
    """scripts/analyse.py's main, loaded by file path: `import scripts.analyse` can be
    shadowed by an installed package named `scripts`, as `tests` was on Kaggle."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "analyse.py"
    spec = importlib.util.spec_from_file_location("analyse_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main(argv)


COUNTS = {"val": (135, 389), "test": (234, 390)}
QUALITY = {"C1": 1.5, "C2": 1.3, "R1": 3.0, "R2": 2.5, "S1": 1.0}
N_BOOT = 60   # small for speed; the real value (2000) is tested in test_stats


def labels(split, seed):
    n0, n1 = COUNTS[split]
    return np.random.default_rng(seed).permutation(np.r_[np.zeros(n0, int), np.ones(n1, int)])


def fake(scale=2.0):
    """Labels and logits; logits are scaled up (overconfident), so temperature helps."""
    y_val, y_test = labels("val", 1), labels("test", 2)
    runs = {}
    for k, r in enumerate(RUNS):
        q = QUALITY[r.split("_")[0]] + 0.1 * int(r[-1])   # seeds differ a little
        rng = np.random.default_rng(1000 + k)
        runs[r] = {s: scale * (rng.normal(size=len(y)) + q * (y - 0.5))
                   for s, y in (("val", y_val), ("test", y_test))}
    return y_val, y_test, runs


@pytest.fixture(scope="module")
def result():
    y_val, y_test, runs = fake()
    return (y_val, y_test, runs), analyse(y_val, y_test, runs, n_boot=N_BOOT)


# --- per run ---------------------------------------------------------------------------

@pytest.mark.parametrize("run", ["C1_seed0", "R2_seed1", "S1_seed2"])
def test_run_values_match_direct_computation(result, run):
    (y_val, y_test, runs), out = result
    zv, zt = runs[run]["val"], runs[run]["test"]
    r = out["runs"][run]
    t_b, j = youden_threshold(y_val, zv)
    temp = fit_temperature(y_val, zv)
    assert r["fitted_on_validation"] == {"threshold_b": t_b, "youden_j_val": j, "temperature": temp}
    assert r["test"]["roc_auc"] == roc_auc(y_test, zt)
    assert r["test"]["nll"] == nll(y_test, zt) and r["test"]["brier"] == brier(y_test, zt)
    assert r["test"]["ece"] == ece(y_test, zt)
    assert r["test"]["threshold_a"] == threshold_metrics(y_test, zt, 0.0)
    assert r["test"]["threshold_b"] == threshold_metrics(y_test, zt, t_b)
    assert r["test"]["nll_ts"] == nll(y_test, zt / temp)
    assert r["test"]["brier_ts"] == brier(y_test, zt / temp)
    assert r["test"]["ece_ts"] == ece(y_test, zt / temp)
    idx = stratified_indices(y_test, N_BOOT)
    ref = bootstrap_values(y_test, zt, lambda y, z: nll(y, z / temp), idx)
    assert r["interval95"]["nll_ts"] == percentile_interval(ref, 0.95)
    ref = bootstrap_values(y_test, zt, lambda y, z: threshold_metrics(y, z, t_b)["balanced_accuracy"], idx)
    assert r["interval95"]["balanced_accuracy_b"] == percentile_interval(ref, 0.95)


def test_each_run_has_its_own_threshold_and_temperature(result):
    _, out = result
    fitted = [out["runs"][r]["fitted_on_validation"] for r in RUNS]
    assert len({f["threshold_b"] for f in fitted}) > 1
    assert len({f["temperature"] for f in fitted}) == len(RUNS)


def test_fits_use_validation_only():
    y_val, y_test, runs = fake()
    base = analyse(y_val, y_test, runs, n_boot=5)
    # change every test logit and shuffle the test labels: nothing fitted may move
    runs2 = copy.deepcopy(runs)
    for r in RUNS:
        runs2[r]["test"] = runs2[r]["test"][::-1] * 0.3 + 1.0
    changed_test = analyse(y_val, np.random.default_rng(9).permutation(y_test), runs2, n_boot=5)
    for r in RUNS:
        assert changed_test["runs"][r]["fitted_on_validation"] == base["runs"][r]["fitted_on_validation"]
    # change the validation logits: the fits move
    runs3 = copy.deepcopy(runs)
    for r in RUNS:
        runs3[r]["val"] = runs3[r]["val"] * 0.5
    changed_val = analyse(y_val, y_test, runs3, n_boot=5)
    for r in RUNS:
        assert changed_val["runs"][r]["fitted_on_validation"]["temperature"] != \
            base["runs"][r]["fitted_on_validation"]["temperature"]


def test_temperature_leaves_every_decision_unchanged(result):
    # thresholds are logits (Section 5): z >= t exactly when z / T >= t / T
    (y_val, y_test, runs), out = result
    for r in RUNS:
        f = out["runs"][r]["fitted_on_validation"]
        z, T = runs[r]["test"], f["temperature"]
        for t in (0.0, f["threshold_b"]):
            a, b = threshold_metrics(y_test, z, t), threshold_metrics(y_test, z / T, t / T)
            assert (a["tp"], a["fp"], a["tn"], a["fn"]) == (b["tp"], b["fp"], b["tn"], b["fn"])


# --- summaries and comparisons --------------------------------------------------------------

def test_summaries_are_mean_and_sample_sd_over_the_three_seeds(result):
    (y_val, y_test, runs), out = result
    for c in QUALITY:
        aucs = [roc_auc(y_test, runs[f"{c}_seed{s}"]["test"]) for s in SEEDS]
        s = out["summaries"][c]["roc_auc"]
        assert s["mean"] == pytest.approx(np.mean(aucs), abs=1e-15)
        assert s["sd"] == pytest.approx(np.std(aucs, ddof=1), abs=1e-15)


def test_comparisons_are_the_six_of_section_7_in_order():
    assert COMPARISONS == [("C1", "R1"), ("C2", "R2"), ("C1", "C2"), ("R1", "R2"),
                           ("S1", "R1"), ("C1", "S1")]


@pytest.mark.parametrize("metric", ["roc_auc", "balanced_accuracy_b"])
@pytest.mark.parametrize("pair", ["C1-R1", "S1-R1", "C1-C2"])
def test_comparison_matches_direct_computation(result, metric, pair):
    (y_val, y_test, runs), out = result
    a, b = pair.split("-")
    idx = stratified_indices(y_test, N_BOOT)

    def scorer(run):
        if metric == "roc_auc":
            return roc_auc
        t_b = youden_threshold(y_val, runs[run]["val"])[0]
        return lambda y, z: threshold_metrics(y, z, t_b)["balanced_accuracy"]

    def side(c):
        names = [f"{c}_seed{s}" for s in SEEDS]
        return ([scorer(n)(y_test, runs[n]["test"]) for n in names],
                [bootstrap_values(y_test, runs[n]["test"], scorer(n), idx) for n in names])

    ref = compare(*side(a), *side(b))
    assert out["comparisons"][metric][pair] == ref


def test_comparison_direction_is_a_minus_b(result):
    _, out = result
    # R1 was made better than C1 and S1: "C1-R1" and "S1-R1" must be negative
    assert out["comparisons"]["roc_auc"]["C1-R1"]["estimate"] < 0
    assert out["comparisons"]["roc_auc"]["S1-R1"]["estimate"] < 0
    assert out["comparisons"]["roc_auc"]["C1-S1"]["estimate"] > 0


def test_temperature_effect_is_after_minus_before(result):
    (y_val, y_test, runs), out = result
    for c in QUALITY:
        names = [f"{c}_seed{s}" for s in SEEDS]
        temps = [fit_temperature(y_val, runs[n]["val"]) for n in names]
        after = [nll(y_test, runs[n]["test"] / t) for n, t in zip(names, temps)]
        before = [nll(y_test, runs[n]["test"]) for n in names]
        eff = out["temperature_effect"][c]["nll"]
        assert eff["estimate"] == pytest.approx(np.mean(after) - np.mean(before), abs=1e-15)
        assert eff["estimate"] < 0   # overconfident fake logits: scaling lowers the NLL


def test_undefined_temperature_is_reported_not_hidden():
    y_val, y_test, runs = fake()
    # C2 seed 1: validation logits that separate the classes at 0 -> no finite temperature
    runs["C2_seed1"]["val"] = np.where(y_val == 1, 3.0, -3.0)
    out = analyse(y_val, y_test, runs, n_boot=5)
    assert out["runs"]["C2_seed1"]["fitted_on_validation"]["temperature"] is None
    assert "nll_ts" not in out["runs"]["C2_seed1"]["test"]
    assert out["temperature_effect"]["C2"]["nll"] == {"undefined": "no finite temperature for seed(s) [1]"}
    assert out["summaries"]["C2"]["nll_ts"]["undefined"] is True
    assert "estimate" in out["temperature_effect"]["C1"]["nll"]
    json.dumps(to_json_safe(out), allow_nan=False)   # still valid JSON


def test_summarise_undefined_values():
    assert summarise([0.1, None, 0.3])["mean"] is None
    assert summarise([0.1, math.nan, 0.3])["undefined"] is True
    assert summarise([1.0, 2.0, 3.0]) == {"mean": 2.0, "sd": 1.0}


def test_analysis_is_reproducible():
    y_val, y_test, runs = fake()
    a = json.dumps(to_json_safe(analyse(y_val, y_test, runs, n_boot=20)), allow_nan=False)
    b = json.dumps(to_json_safe(analyse(y_val, y_test, runs, n_boot=20)), allow_nan=False)
    assert a == b


# --- input file -------------------------------------------------------------------------------

def write_logits(path, y_val, y_test, runs, drop=None, extra=None):
    arrays = {"val_labels": y_val, "test_labels": y_test}
    for r in RUNS:
        arrays[f"{r}_val"], arrays[f"{r}_test"] = runs[r]["val"], runs[r]["test"]
    if drop:
        del arrays[drop]
    if extra:
        arrays[extra] = y_val
    np.savez(path, **arrays)
    return path


def test_load_logits_round_trip(tmp_path):
    y_val, y_test, runs = fake()
    yv, yt, loaded = load_logits(write_logits(tmp_path / "l.npz", y_val, y_test, runs), COUNTS)
    assert np.array_equal(yv, y_val) and np.array_equal(yt, y_test)
    assert all(np.array_equal(loaded[r][s], runs[r][s]) for r in RUNS for s in ("val", "test"))


@pytest.mark.parametrize("change, match", [
    ("drop", "missing"), ("extra", "unexpected"), ("counts", "counts"),
    ("nan", "not finite"), ("short", "shape"),
])
def test_load_logits_refuses_bad_files(tmp_path, change, match):
    y_val, y_test, runs = fake()
    counts = COUNTS
    if change == "counts":
        counts = {"val": (135, 389), "test": (235, 389)}
    if change == "nan":
        runs["R1_seed2"]["test"][7] = np.nan
    if change == "short":
        runs["S1_seed0"]["val"] = runs["S1_seed0"]["val"][:-1]
    path = write_logits(tmp_path / "l.npz", y_val, y_test, runs,
                        drop="C2_seed2_test" if change == "drop" else None,
                        extra="C3_seed0_val" if change == "extra" else None)
    with pytest.raises(ValueError, match=match):
        load_logits(path, counts)


# --- cost ---------------------------------------------------------------------------------------

def test_training_seconds_per_epoch():
    files = {r: {"log": [{"train_seconds": 10.0 + k}, {"train_seconds": 12.0 + k}]}
             for k, r in enumerate(RUNS)}
    out = training_seconds_per_epoch(files)
    assert out["C1"]["per_seed"] == [11.0, 12.0, 13.0]          # runs 0, 1, 2
    assert out["C1"]["mean"] == 12.0 and out["C1"]["sd"] == 1.0
    assert out["S1"]["per_seed"] == [23.0, 24.0, 25.0]          # runs 12, 13, 14


def test_inference_seconds_per_image():
    timing = {"batch_size": 64, "warmup_batches": 10, "batches_per_repeat": 10,
              "models": {"custom": [6.4, 0.64, 1.28, 12.8, 3.2]}}
    assert inference_seconds_per_image(timing)["custom"] == pytest.approx(3.2 / 640)
    with pytest.raises(ValueError, match="A7"):
        inference_seconds_per_image({**timing, "batch_size": 32})
    with pytest.raises(ValueError, match="5 positive"):
        inference_seconds_per_image({**timing, "models": {"custom": [1.0] * 4}})


def test_to_json_safe():
    out = to_json_safe({"a": np.array([1.0, np.nan]), 0.95: (np.float64(np.inf), np.int64(3))})
    assert out == {"a": [1.0, None], "0.95": [None, 3]}


# --- the script, end to end -------------------------------------------------------------------------

def test_script_end_to_end(tmp_path):
    y_val, y_test, runs = fake()
    logits = write_logits(tmp_path / "logits.npz", y_val, y_test, runs)
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    for k, r in enumerate(RUNS):
        (runs_dir / f"{r}.json").write_text(json.dumps({"log": [{"train_seconds": 10.0 + k}]}))
    timing = tmp_path / "gpu.json"
    timing.write_text(json.dumps({"batch_size": 64, "warmup_batches": 10, "batches_per_repeat": 10,
                                  "models": {"custom": [1.0] * 5, "resnet18": [2.0] * 5},
                                  "environment": {"gpu": "fake"}}))
    out = tmp_path / "analysis.json"
    analyse_main([str(logits), str(out), "--gpu-timing", str(timing), "--n-boot", "10",
                  "--runs-dir", str(runs_dir)])
    res = json.loads(out.read_text())
    assert res["settings"]["n_boot"] == 10 and res["settings"]["n_test"] == [234, 390]
    assert res["cost"]["parameters"] == {"custom": 2360401, "resnet18": 11177025}
    assert res["cost"]["inference_seconds_per_image_gpu"] == {"custom": 1 / 640, "resnet18": 2 / 640}
    assert res["inputs"]["logits"]["file"] == "logits.npz"          # no local folder names
    assert str(tmp_path) not in out.read_text()
    assert set(res["runs"]) == set(RUNS)
