"""Analysis of the evaluation logits (protocol Sections 5-7, amendment A7).

Input: labels and logits of the validation and test images for the 15
confirmatory runs, as the evaluation job writes them. Thresholds (b) and
temperatures are fitted on validation only; the test logits are only scored.
Every reported number is computed here, from the logits (A7, step 3).
"""

import math

import numpy as np

from src.metrics import (
    average_precision, brier, ece, fit_temperature, nll, reliability, roc_auc,
    threshold_metrics, youden_threshold,
)
from src.stats import LEVELS, N_BOOT, SEED, compare, mean_sd, percentile_interval, \
    bootstrap_values, stratified_indices
from src.train import CONFIGS

SEEDS = (0, 1, 2)
RUNS = [f"{c}_seed{s}" for c in CONFIGS for s in SEEDS]
# Section 7: primary first; each is "A minus B"
COMPARISONS = [("C1", "R1"), ("C2", "R2"), ("C1", "C2"), ("R1", "R2"), ("S1", "R1"), ("C1", "S1")]
COMPARED_METRICS = ("roc_auc", "balanced_accuracy_b")   # primary; key secondary (Section 5)
CALIBRATION_METRICS = ("nll", "brier")                    # temperature effect (Section 6)
THRESHOLD_KEYS = ("sensitivity", "specificity", "precision", "f1", "accuracy", "balanced_accuracy")


# --- input --------------------------------------------------------------------------

def load_logits(path, expected_counts=None):
    """Read the evaluation job's logits file and check it.

    Keys: val_labels, test_labels, and <run>_val, <run>_test for every run in RUNS.
    expected_counts: {"val": (n_normal, n_pneumonia), "test": (...)} to check the labels.
    Returns (y_val, y_test, {run: {"val": z, "test": z}}).
    """
    with np.load(path) as d:
        keys = set(d.files)
        want = {"val_labels", "test_labels"} | {f"{r}_{s}" for r in RUNS for s in ("val", "test")}
        if keys != want:
            raise ValueError(f"logits file keys: missing {sorted(want - keys)}, unexpected {sorted(keys - want)}")
        y_val, y_test = d["val_labels"].astype(np.int64), d["test_labels"].astype(np.int64)
        runs = {r: {"val": d[f"{r}_val"].astype(np.float64),
                    "test": d[f"{r}_test"].astype(np.float64)} for r in RUNS}
    for split, y in (("val", y_val), ("test", y_test)):
        if y.ndim != 1 or not np.isin(y, (0, 1)).all():
            raise ValueError(f"{split} labels must be 1-D, 0 or 1")
        counts = (int(np.sum(y == 0)), int(np.sum(y == 1)))
        if expected_counts is not None and counts != tuple(expected_counts[split]):
            raise ValueError(f"{split} label counts {counts} != expected {tuple(expected_counts[split])}")
        for r in RUNS:
            z = runs[r][split]
            if z.shape != y.shape or not np.isfinite(z).all():
                raise ValueError(f"{r} {split} logits: shape {z.shape} vs {y.shape}, or not finite")
    return y_val, y_test, runs


# --- per run -------------------------------------------------------------------------

def _scored(metric, scale=1.0, t=None, key=None):
    """metric(y, z / scale), or a threshold metric at t; arguments bound now, not at call time."""
    if t is not None:
        return lambda y, z, t=t, key=key: threshold_metrics(y, z, t)[key]
    return lambda y, z, metric=metric, scale=scale: metric(y, z / scale)


def analyse_run(y_val, z_val, y_test, z_test, idx):
    """Everything for one run. Fits on validation; scores test; bootstrap over idx."""
    t_b, j_val = youden_threshold(y_val, z_val)
    temp = fit_temperature(y_val, z_val)
    out = {
        "fitted_on_validation": {"threshold_b": t_b, "youden_j_val": j_val, "temperature": temp},
        "test": {
            "roc_auc": roc_auc(y_test, z_test),
            "average_precision": average_precision(y_test, z_test),
            "nll": nll(y_test, z_test), "brier": brier(y_test, z_test), "ece": ece(y_test, z_test),
            "reliability": reliability(y_test, z_test),
            "threshold_a": threshold_metrics(y_test, z_test, 0.0),
            "threshold_b": threshold_metrics(y_test, z_test, t_b),
        },
    }
    scorers = {
        "roc_auc": _scored(roc_auc), "average_precision": _scored(average_precision),
        "balanced_accuracy_a": _scored(None, t=0.0, key="balanced_accuracy"),
        "balanced_accuracy_b": _scored(None, t=t_b, key="balanced_accuracy"),
        "nll": _scored(nll), "brier": _scored(brier),
    }
    if temp is not None:
        out["test"].update({
            "nll_ts": nll(y_test, z_test / temp), "brier_ts": brier(y_test, z_test / temp),
            "ece_ts": ece(y_test, z_test / temp), "reliability_ts": reliability(y_test, z_test / temp),
        })
        scorers.update({"nll_ts": _scored(nll, scale=temp), "brier_ts": _scored(brier, scale=temp)})
    points = {k: f(y_test, z_test) for k, f in scorers.items()}
    boots = {k: bootstrap_values(y_test, z_test, f, idx) for k, f in scorers.items()}
    out["interval95"] = {k: percentile_interval(boots[k], 0.95) for k in scorers}
    return out, points, boots


def scalar_metrics(run_out):
    """Flat {name: value} of a run's test metrics, for the summaries over seeds."""
    t = run_out["test"]
    flat = {k: t[k] for k in ("roc_auc", "average_precision", "nll", "brier", "ece",
                              "nll_ts", "brier_ts", "ece_ts") if k in t}
    for thr in ("a", "b"):
        for k in THRESHOLD_KEYS:
            flat[f"{k}_{thr}"] = t[f"threshold_{thr}"][k]
    flat["threshold_b"] = run_out["fitted_on_validation"]["threshold_b"]
    flat["temperature"] = run_out["fitted_on_validation"]["temperature"]
    return flat


def summarise(values):
    """Mean and SD over seeds; undefined if any seed's value is undefined."""
    if any(v is None or (isinstance(v, float) and not math.isfinite(v)) for v in values):
        return {"mean": None, "sd": None, "undefined": True}
    m, s = mean_sd(values)
    return {"mean": m, "sd": s}


# --- whole analysis --------------------------------------------------------------------

def analyse(y_val, y_test, runs, n_boot=N_BOOT, seed=SEED):
    """All runs, summaries per configuration, comparisons and temperature effects."""
    idx = stratified_indices(y_test, n_boot, seed)
    per_run, points, boots = {}, {}, {}
    for r in RUNS:
        per_run[r], points[r], boots[r] = analyse_run(y_val, runs[r]["val"], y_test, runs[r]["test"], idx)

    summaries = {}
    for c in CONFIGS:
        flats = [scalar_metrics(per_run[f"{c}_seed{s}"]) for s in SEEDS]
        names = sorted(set().union(*flats))
        summaries[c] = {k: summarise([f.get(k) for f in flats]) for k in names}

    def stacked(config, metric):
        names = [f"{config}_seed{s}" for s in SEEDS]
        return ([points[n][metric] for n in names], [boots[n][metric] for n in names])

    comparisons = {}
    for metric in COMPARED_METRICS:
        comparisons[metric] = {}
        for a, b in COMPARISONS:
            pa, ba = stacked(a, metric)
            pb, bb = stacked(b, metric)
            comparisons[metric][f"{a}-{b}"] = compare(pa, ba, pb, bb)

    temperature_effect = {}
    for c in CONFIGS:
        temperature_effect[c] = {}
        missing = [s for s in SEEDS if f"nll_ts" not in points[f"{c}_seed{s}"]]
        for metric in CALIBRATION_METRICS:
            if missing:
                temperature_effect[c][metric] = {
                    "undefined": f"no finite temperature for seed(s) {missing}"}
                continue
            pa, ba = stacked(c, f"{metric}_ts")
            pb, bb = stacked(c, metric)
            temperature_effect[c][metric] = compare(pa, ba, pb, bb)   # after minus before

    return {
        "settings": {"n_boot": n_boot, "seed": seed, "levels": list(LEVELS), "seeds": list(SEEDS),
                     "comparisons": [f"{a}-{b}" for a, b in COMPARISONS],
                     "n_val": [int(np.sum(y_val == 0)), int(np.sum(y_val == 1))],
                     "n_test": [int(np.sum(y_test == 0)), int(np.sum(y_test == 1))]},
        "runs": per_run, "summaries": summaries, "comparisons": comparisons,
        "temperature_effect": temperature_effect,
    }


# --- cost (Section 5, A7) ------------------------------------------------------------------

def training_seconds_per_epoch(run_files):
    """{config: mean and SD over seeds of each run's mean training seconds per epoch}."""
    out = {}
    for c in CONFIGS:
        per_seed = []
        for s in SEEDS:
            log = run_files[f"{c}_seed{s}"]["log"]
            per_seed.append(float(np.mean([e["train_seconds"] for e in log])))
        out[c] = {"per_seed": per_seed, **summarise(per_seed)}
    return out


def inference_seconds_per_image(timing):
    """Median repeat time / (batch size x batches per repeat), per model (A7).

    timing: {"batch_size": 64, "warmup_batches": 10, "batches_per_repeat": 10,
             "models": {name: [5 repeat times in seconds]}, ...}
    """
    if (timing["batch_size"], timing["warmup_batches"], timing["batches_per_repeat"]) != (64, 10, 10):
        raise ValueError("timing settings differ from A7 (batch 64, 10 warm-up, 10 per repeat)")
    out = {}
    for name, repeats in timing["models"].items():
        if len(repeats) != 5 or not all(math.isfinite(x) and x > 0 for x in repeats):
            raise ValueError(f"{name}: need 5 positive repeat times, got {repeats}")
        out[name] = float(np.median(repeats)) / (64 * 10)
    return out


# --- output ---------------------------------------------------------------------------------

def to_json_safe(obj):
    """Arrays to lists, non-finite floats to None (undefined), tuples to lists, keys to str."""
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj
