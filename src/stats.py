"""Bootstrap and comparisons (protocol Section 7, amendment A7).

One set of stratified resamples of the test images is drawn once and shared
by every run, metric and comparison, so comparisons are paired: in each
resample both configurations are scored on the same images. Thresholds and
temperatures are fitted on validation and stay fixed (A7); the functions
here only see test labels, test logits and a metric.
"""

import numpy as np

N_BOOT = 2000
SEED = 20261220
N_COMPARISONS = 6                                   # Section 7: 1 primary + 5 secondary
LEVELS = (0.95, 1 - 0.05 / N_COMPARISONS)           # 95 % and Bonferroni 99.17 %


def stratified_indices(y, n_boot=N_BOOT, seed=SEED):
    """(n_boot, N) indices into the test set, drawn with replacement within each class.

    Each row holds n_neg indices of normal images, then n_pos of pneumonia
    images, so every resample keeps the class counts (and the prevalence).
    Drawn as rng.integers for all normal rows, then for all pneumonia rows,
    from numpy.random.default_rng(seed).
    """
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, (0, 1)).all():
        raise ValueError("y must be 1-D with labels 0 or 1")
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    if len(neg) == 0 or len(pos) == 0:
        raise ValueError("both classes must be present")
    rng = np.random.default_rng(seed)
    draw_neg = neg[rng.integers(0, len(neg), (n_boot, len(neg)))]
    draw_pos = pos[rng.integers(0, len(pos), (n_boot, len(pos)))]
    return np.concatenate([draw_neg, draw_pos], axis=1)


def bootstrap_values(y, z, metric, idx):
    """metric(y[i], z[i]) for each resample row i of idx: shape (n_boot,)."""
    y, z = np.asarray(y), np.asarray(z)
    return np.array([metric(y[i], z[i]) for i in idx], dtype=np.float64)


def percentile_interval(values, level):
    """Percentile interval: the (1 - level) / 2 and (1 + level) / 2 quantiles, linear (NumPy default)."""
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("bootstrap values must be finite")
    lo, hi = np.percentile(values, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def mean_sd(values):
    """Mean and sample standard deviation (n - 1) over seeds."""
    v = np.asarray(values, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1))


def detectable(interval95, per_seed):
    """Section 7 reading rule: the 95 % interval excludes 0 and all per-seed differences
    have the same sign. A per-seed difference of exactly 0 has no sign, so the rule fails."""
    lo, hi = interval95
    excludes_zero = lo > 0 or hi < 0
    d = np.asarray(per_seed, dtype=np.float64)
    same_sign = bool(np.all(d > 0) or np.all(d < 0))
    return bool(excludes_zero and same_sign)


def compare(point_a, boot_a, point_b, boot_b, levels=LEVELS):
    """Difference A - B of the mean over seeds, with paired bootstrap intervals.

    point_*: the metric of each seed's run on the full test set, shape (n_seeds,),
    in the same seed order for A and B. boot_*: the same metric in each shared
    resample, shape (n_seeds, n_boot).
    Returns the estimate, the per-seed differences (same seed index), the
    intervals per level, and the reading rule.
    """
    pa, pb = np.asarray(point_a, np.float64), np.asarray(point_b, np.float64)
    ba, bb = np.asarray(boot_a, np.float64), np.asarray(boot_b, np.float64)
    if pa.shape != pb.shape or pa.ndim != 1 or ba.shape != bb.shape or ba.shape[0] != len(pa):
        raise ValueError(f"shapes differ: {pa.shape}, {pb.shape}, {ba.shape}, {bb.shape}")
    boot_diff = ba.mean(axis=0) - bb.mean(axis=0)
    per_seed = pa - pb
    intervals = {level: percentile_interval(boot_diff, level) for level in levels}
    return {
        "estimate": float(pa.mean() - pb.mean()),
        "per_seed": [float(d) for d in per_seed],
        "intervals": intervals,
        "detectable": detectable(intervals[0.95], per_seed),
    }
