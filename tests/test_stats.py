"""Tests for src/stats.py (protocol Section 7, amendment A7).

References: the exact variance of a stratified bootstrap mean (theory), a
plain loop over resamples, small hand-worked cases, and NumPy's percentile.
"""

import numpy as np
import pytest

from src.metrics import roc_auc
from src.stats import (
    LEVELS, N_BOOT, SEED, bootstrap_values, compare, detectable, mean_sd,
    percentile_interval, stratified_indices,
)


def labels(n_neg=234, n_pos=390, seed=0):
    """Test-set-sized labels, shuffled so the classes are interleaved."""
    y = np.r_[np.zeros(n_neg, int), np.ones(n_pos, int)]
    return np.random.default_rng(seed).permutation(y)


# --- constants ---------------------------------------------------------------------

def test_constants_follow_a7():
    assert (N_BOOT, SEED) == (2000, 20261220)
    assert LEVELS[0] == 0.95
    assert LEVELS[1] == pytest.approx(0.991666666, abs=1e-9)   # 1 - 0.05 / 6, "99.17 %"


# --- resampling -------------------------------------------------------------------

def test_indices_keep_class_counts_and_stay_in_class():
    y = labels()
    idx = stratified_indices(y, n_boot=300)
    assert idx.shape == (300, 624)
    assert (y[idx[:, :234]] == 0).all() and (y[idx[:, 234:]] == 1).all()
    assert (y[idx].sum(axis=1) == 390).all()


def test_indices_are_reproducible_and_depend_on_seed():
    y = labels()
    assert np.array_equal(stratified_indices(y, 50), stratified_indices(y, 50))
    assert not np.array_equal(stratified_indices(y, 50), stratified_indices(y, 50, seed=1))


def test_indices_follow_the_documented_draws():
    y = labels()
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    rng = np.random.default_rng(SEED)
    ref_neg = neg[rng.integers(0, 234, (40, 234))]
    ref_pos = pos[rng.integers(0, 390, (40, 390))]
    assert np.array_equal(stratified_indices(y, 40), np.c_[ref_neg, ref_pos])


def test_every_image_is_drawn_about_once_per_resample():
    y = labels()
    n_boot = 20000
    counts = np.bincount(stratified_indices(y, n_boot).ravel(), minlength=len(y))
    assert counts.sum() == n_boot * len(y)
    # each count is Binomial(n_boot * n_c, 1 / n_c): mean n_boot, sd about sqrt(n_boot)
    assert np.abs(counts - n_boot).max() < 6 * np.sqrt(n_boot)


def test_bootstrap_variance_of_a_mean_matches_stratified_theory():
    y = labels()
    rng = np.random.default_rng(5)
    v = rng.normal(size=len(y)) + 2.0 * y   # per-image values, class means differ
    idx = stratified_indices(y, n_boot=20000)
    boot = v[idx].mean(axis=1)
    n = len(y)
    theory = sum((np.sum(y == c) / n) ** 2 * v[y == c].var() / np.sum(y == c) for c in (0, 1))
    assert boot.var() == pytest.approx(theory, rel=0.05)
    assert boot.mean() == pytest.approx(v.mean(), abs=4 * np.sqrt(theory / 20000))
    # an unstratified bootstrap would add the class-mix variance: clearly larger
    unstrat = v.var() / n
    assert unstrat > 1.5 * theory


def test_bad_labels_refused():
    with pytest.raises(ValueError):
        stratified_indices([0, 2, 1])
    with pytest.raises(ValueError, match="both classes"):
        stratified_indices([1, 1, 1])


# --- intervals, summaries, reading rule ------------------------------------------------

def test_percentile_interval_by_hand():
    v = np.arange(101.0)   # the q-th percentile of 0..100 is q (linear)
    assert percentile_interval(v, 0.95) == pytest.approx((2.5, 97.5))
    assert percentile_interval(v, LEVELS[1]) == pytest.approx((0.4166667, 99.5833333))


def test_percentile_interval_refuses_non_finite():
    with pytest.raises(ValueError):
        percentile_interval([0.1, np.nan, 0.3], 0.95)


def test_mean_sd_uses_n_minus_1():
    assert mean_sd([1.0, 2.0, 3.0]) == (2.0, 1.0)


@pytest.mark.parametrize("interval, per_seed, expected", [
    ((0.01, 0.05), [0.02, 0.03, 0.01], True),
    ((-0.05, -0.01), [-0.02, -0.03, -0.01], True),
    ((-0.01, 0.05), [0.02, 0.03, 0.01], False),    # interval includes 0
    ((0.01, 0.05), [0.02, -0.03, 0.01], False),    # signs differ
    ((0.01, 0.05), [0.02, 0.0, 0.01], False),      # a zero has no sign
    ((0.0, 0.05), [0.02, 0.03, 0.01], False),      # interval touching 0 does not exclude it
])
def test_reading_rule(interval, per_seed, expected):
    assert detectable(interval, per_seed) is expected


# --- comparisons -----------------------------------------------------------------------

def three_runs(y, seed, quality):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=len(y)) + quality * (y - 0.5) for _ in range(3)]


def test_compare_matches_a_plain_loop():
    y = labels()
    za, zb = three_runs(y, 1, 2.0), three_runs(y, 2, 1.5)
    idx = stratified_indices(y, n_boot=200)
    pa = [roc_auc(y, z) for z in za]
    pb = [roc_auc(y, z) for z in zb]
    ba = [bootstrap_values(y, z, roc_auc, idx) for z in za]
    bb = [bootstrap_values(y, z, roc_auc, idx) for z in zb]
    out = compare(pa, ba, pb, bb)
    # reference: everything recomputed per resample in a loop
    diffs = [np.mean([roc_auc(y[i], z[i]) for z in za]) - np.mean([roc_auc(y[i], z[i]) for z in zb])
             for i in idx]
    assert out["estimate"] == pytest.approx(np.mean(pa) - np.mean(pb), abs=1e-15)
    assert out["per_seed"] == pytest.approx([a - b for a, b in zip(pa, pb)], abs=1e-15)
    for level in LEVELS:
        ref = np.percentile(diffs, [50 * (1 - level), 50 * (1 + level)])
        assert out["intervals"][level] == pytest.approx(tuple(ref), abs=1e-14)
    assert out["detectable"] == detectable(out["intervals"][0.95], out["per_seed"])


def test_identical_configurations_differ_by_exactly_zero():
    y = labels()
    z = three_runs(y, 3, 2.0)
    idx = stratified_indices(y, n_boot=100)
    p = [roc_auc(y, s) for s in z]
    b = [bootstrap_values(y, s, roc_auc, idx) for s in z]
    out = compare(p, b, p, b)
    assert out["estimate"] == 0 and out["intervals"][0.95] == (0.0, 0.0)
    assert out["detectable"] is False


def test_pairing_same_images_on_both_sides():
    # metric = mean logit; B = A - 1 on every image: every resample differs by exactly 1
    y = labels()
    za = three_runs(y, 4, 1.0)
    zb = [z - 1.0 for z in za]
    mean = lambda yy, zz: float(np.mean(zz))
    idx = stratified_indices(y, n_boot=100)
    out = compare([mean(y, z) for z in za], [bootstrap_values(y, z, mean, idx) for z in za],
                  [mean(y, z) for z in zb], [bootstrap_values(y, z, mean, idx) for z in zb])
    lo, hi = out["intervals"][0.95]
    assert lo == pytest.approx(1.0, abs=1e-12) and hi == pytest.approx(1.0, abs=1e-12)
    assert out["detectable"] is True


def test_paired_interval_is_narrower_than_unpaired_for_similar_models():
    y = labels()
    za = three_runs(y, 6, 2.0)
    rng = np.random.default_rng(7)
    zb = [z + 0.3 * rng.normal(size=len(y)) for z in za]   # B close to A, image by image
    idx = stratified_indices(y, n_boot=300)
    other = stratified_indices(y, n_boot=300, seed=SEED + 1)
    pa = [roc_auc(y, z) for z in za]
    pb = [roc_auc(y, z) for z in zb]
    paired = compare(pa, [bootstrap_values(y, z, roc_auc, idx) for z in za],
                     pb, [bootstrap_values(y, z, roc_auc, idx) for z in zb])
    unpaired = compare(pa, [bootstrap_values(y, z, roc_auc, idx) for z in za],
                       pb, [bootstrap_values(y, z, roc_auc, other) for z in zb])
    width = lambda r: r["intervals"][0.95][1] - r["intervals"][0.95][0]
    assert width(paired) < 0.5 * width(unpaired)


def test_reading_rule_uses_the_95_interval_not_the_bonferroni_one():
    # differences spread evenly over [-0.01, 0.99]: the 2.5 % point is 0.015 (> 0),
    # the 0.4167 % point is about -0.0058 (< 0)
    diffs = np.linspace(-0.01, 0.99, 1001)
    out = compare([0.9, 0.9, 0.9], np.tile(diffs, (3, 1)), [0.8, 0.8, 0.8], np.zeros((3, 1001)))
    assert out["intervals"][0.95][0] > 0 > out["intervals"][LEVELS[1]][0]
    assert out["detectable"] is True


def test_compare_refuses_mismatched_shapes():
    with pytest.raises(ValueError):
        compare([0.9, 0.8, 0.85], np.zeros((3, 10)), [0.9, 0.8], np.zeros((2, 10)))
