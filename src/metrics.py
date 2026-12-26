"""Evaluation metrics on logits (protocol Sections 5 and 6, amendment A7).

Every function takes labels y (0 = normal, 1 = pneumonia; pneumonia is the
positive class) and logits z, both 1-D and of the same length, and works in
float64. Probabilities are p = sigmoid(z). The decision rule is
"pneumonia if z >= t" for a threshold t stored as a logit (A7).

Where A7 differs from scikit-learn, the docstring says so; the tests check
every other case against scikit-learn.
"""

import math

import numpy as np

N_BINS = 15  # ECE and reliability diagram (Section 6)


def _check(y, z):
    y = np.asarray(y)
    z = np.asarray(z, dtype=np.float64)
    if y.ndim != 1 or z.ndim != 1 or len(y) != len(z) or len(y) == 0:
        raise ValueError(f"y and z must be 1-D of the same non-zero length, got {y.shape}, {z.shape}")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    if not np.isfinite(z).all():
        raise ValueError("logits must be finite")
    return y.astype(np.int64), z


def _both_classes(y):
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("both classes must be present")
    return n_pos, n_neg


def sigmoid(z):
    """1 / (1 + e^-z), without overflow for large |z|."""
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


# --- ranking metrics ----------------------------------------------------------

def _average_ranks(z):
    """Ranks 1..n of z, tied values sharing the mean of their ranks."""
    order = np.argsort(z, kind="mergesort")
    zs = z[order]
    ranks = np.empty(len(z))
    i = 0
    while i < len(z):
        j = i
        while j + 1 < len(z) and zs[j + 1] == zs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1   # mean of ranks i+1 .. j+1
        i = j + 1
    return ranks


def roc_auc(y, z):
    """P(z of a random pneumonia image > z of a random normal image), ties count 1/2.

    Mann-Whitney form: (sum of the positives' ranks - n_pos (n_pos + 1) / 2) / (n_pos n_neg),
    with average ranks for ties.
    """
    y, z = _check(y, z)
    n_pos, n_neg = _both_classes(y)
    r = _average_ranks(z)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y, z):
    """AP = sum_n (R_n - R_{n-1}) P_n over the distinct thresholds, not interpolated.

    Thresholds are the distinct logits from high to low; at each, every image
    with z >= threshold is predicted positive (ties enter together). R_0 = 0.
    """
    y, z = _check(y, z)
    n_pos, _ = _both_classes(y)
    order = np.argsort(-z, kind="mergesort")
    zs, ys = z[order], y[order]
    last = np.r_[np.flatnonzero(zs[1:] != zs[:-1]), len(zs) - 1]   # end of each tie group
    tp = np.cumsum(ys)[last]
    predicted = last + 1
    precision = tp / predicted
    recall = tp / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


# --- threshold metrics --------------------------------------------------------

def confusion(y, z, t):
    """Counts (tp, fp, tn, fn) for the rule "pneumonia if z >= t"."""
    y, z = _check(y, z)
    pred = z >= t
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum(~pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    return tp, fp, tn, fn


def threshold_metrics(y, z, t):
    """Section 5 threshold metrics at threshold t (a logit).

    Precision and F1 are NaN (undefined) when nothing is predicted positive
    (A7). scikit-learn's f1_score returns 0 in that case; precision_score
    with zero_division=np.nan returns NaN, as here.
    """
    y, z = _check(y, z)
    _both_classes(y)
    tp, fp, tn, fn = confusion(y, z, t)
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    if tp + fp == 0:
        prec = f1 = math.nan
    else:
        prec = tp / (tp + fp)
        f1 = 2 * tp / (2 * tp + fp + fn)
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity": sens, "specificity": spec, "precision": prec, "f1": f1,
        "accuracy": (tp + tn) / len(y), "balanced_accuracy": (sens + spec) / 2,
    }


def youden_threshold(y, z):
    """Threshold (b) of A7, fitted on validation logits.

    J(t) = sensitivity + specificity - 1 only changes where t crosses a logit,
    so it is constant between consecutive distinct logits. Candidates: the
    midpoint of each such gap, and 0. Among the candidates with maximal J,
    the one closest to 0; if two are equally close, the smaller.

    J is compared exactly as the integer tp * n_neg + tn * n_pos (that is,
    (J + 1) * n_pos * n_neg), so float rounding cannot create or break a tie.
    Returns (t, J).
    """
    y, z = _check(y, z)
    n_pos, n_neg = _both_classes(y)
    u = np.unique(z)
    mids = (u[:-1] + u[1:]) / 2
    if not ((mids > u[:-1]) & (mids < u[1:])).all():
        raise ValueError("a midpoint is not strictly between its logits")
    candidates = np.r_[mids, 0.0]
    best_t, best_score = None, None
    for t in candidates:
        tp, fp, tn, fn = confusion(y, z, t)
        score = tp * n_neg + tn * n_pos
        better = (best_score is None or score > best_score
                  or (score == best_score and (abs(t) < abs(best_t)
                                               or (abs(t) == abs(best_t) and t < best_t))))
        if better:
            best_t, best_score = float(t), score
    return best_t, best_score / (n_pos * n_neg) - 1


# --- calibration --------------------------------------------------------------

def nll(y, z):
    """Mean binary cross-entropy on logits (natural log), as in training.

    Per image: log(1 + e^z) - y z, computed as max(z, 0) - y z + log(1 + e^-|z|).
    """
    y, z = _check(y, z)
    return float(np.mean(np.maximum(z, 0) - y * z + np.log1p(np.exp(-np.abs(z)))))


def brier(y, z):
    """Mean of (p - y)^2 with p = sigmoid(z)."""
    y, z = _check(y, z)
    return float(np.mean((sigmoid(z) - y) ** 2))


def bin_index(p, n_bins=N_BINS):
    """Bin b holds p in [e_b, e_{b+1}), the last bin also p = 1, with e = linspace(0, 1, n_bins + 1)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    return np.searchsorted(edges[1:-1], p, side="right")


def reliability(y, z, n_bins=N_BINS):
    """Per bin: count n_b, mean predicted p, observed share of pneumonia (NaN for empty bins)."""
    y, z = _check(y, z)
    p = sigmoid(z)
    b = bin_index(p, n_bins)
    n = np.bincount(b, minlength=n_bins)
    sum_p = np.bincount(b, weights=p, minlength=n_bins)
    sum_y = np.bincount(b, weights=y, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"count": n, "mean_p": sum_p / n, "share_pos": sum_y / n}


def ece(y, z, n_bins=N_BINS):
    """sum_b (n_b / N) |share_pos_b - mean_p_b| over non-empty bins."""
    r = reliability(y, z, n_bins)
    keep = r["count"] > 0
    return float(np.sum(r["count"][keep] / r["count"].sum()
                        * np.abs(r["share_pos"][keep] - r["mean_p"][keep])))


def _nll_slope(y, z, beta):
    """d/d beta of nll(y, beta z) = mean((sigmoid(beta z) - y) z); non-decreasing in beta."""
    return float(np.mean((sigmoid(beta * z) - y) * z))


def fit_temperature(y, z, tol=1e-12, max_beta=2.0 ** 40):
    """T = 1 / beta, beta > 0 minimising the validation nll(y, beta z) (A7).

    nll(y, beta z) is convex in beta, so its minimiser is the root of the
    non-decreasing slope. Returns None when there is no finite positive root:
    - slope at 0 >= 0: the minimum is not at a positive beta;
    - every non-zero logit on its correct side of 0 (pneumonia z > 0, normal
      z < 0): each slope term is negative for every beta, so the nll keeps
      falling as beta grows. Tested exactly, because in floating point
      sigmoid(beta z) rounds to 0 or 1 for large beta and the computed
      slope would reach 0 falsely.
    Otherwise some image is on the wrong side, its term tends to |z| / N > 0,
    the slope turns positive, and bisection runs until the bracket is
    narrower than tol; returns T for the bracket's midpoint. max_beta is
    only a guard against an endless loop.
    """
    y, z = _check(y, z)
    _both_classes(y)
    if _nll_slope(y, z, 0.0) >= 0:
        return None
    nonzero = z != 0
    if np.all(np.sign(z[nonzero]) == 2 * y[nonzero] - 1):
        return None
    lo, hi = 0.0, 1.0
    while _nll_slope(y, z, hi) < 0:
        lo, hi = hi, 2 * hi
        if hi > max_beta:
            raise RuntimeError("no sign change of the slope below max_beta")
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if mid <= lo or mid >= hi:   # bracket at float resolution
            break
        if _nll_slope(y, z, mid) < 0:
            lo = mid
        else:
            hi = mid
    return 1 / ((lo + hi) / 2)
