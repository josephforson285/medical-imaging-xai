"""Tests for src/metrics.py (protocol Sections 5 and 6, amendment A7).

References are independent of the code under test: scikit-learn (metrics,
calibration_curve, unpenalised logistic regression for the temperature),
torch for the loss and sigmoid, brute-force searches, and small hand-worked
cases. Where A7 differs from scikit-learn (F1 with no predicted positives,
ECE bin edges), the difference itself is tested.
"""

import inspect
import math

import numpy as np
import pytest
import torch
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score,
    roc_curve,
)

from src.metrics import (
    N_BINS, average_precision, bin_index, brier, confusion, ece, fit_temperature, nll,
    reliability, roc_auc, sigmoid, threshold_metrics, youden_threshold,
)


def sample(seed, n=300, ties=False, shift=1.5, scale=1.0):
    """Labels with both classes and logits that separate them partly."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    y[:2] = (0, 1)
    z = scale * (rng.normal(size=n) + shift * (y - 0.5))
    if ties:
        z = np.round(z, 1)   # many tied logits
    return y, z


CASES = [(s, t) for s in range(4) for t in (False, True)]


# --- sigmoid ------------------------------------------------------------------

def test_sigmoid_matches_torch_and_has_no_overflow():
    z = np.array([-800.0, -50.0, -3.0, -1e-9, 0.0, 1e-9, 3.0, 50.0, 800.0])
    with np.errstate(over="raise", invalid="raise", divide="raise"):   # underflow to 0 is fine
        p = sigmoid(z)
    ref = torch.sigmoid(torch.tensor(z, dtype=torch.float64)).numpy()
    np.testing.assert_allclose(p, ref, rtol=1e-15, atol=0)
    assert p[0] == 0.0 and p[-1] == 1.0 and p[4] == 0.5


# --- ROC-AUC and average precision -----------------------------------------------

@pytest.mark.parametrize("seed, ties", CASES)
def test_roc_auc_matches_sklearn(seed, ties):
    y, z = sample(seed, ties=ties)
    assert roc_auc(y, z) == pytest.approx(roc_auc_score(y, z), abs=1e-12)


def test_roc_auc_by_hand():
    # pairs (pos, neg): (0.35, 0.1) win, (0.35, 0.4) loss, (0.8, .) 2 wins -> 3 / 4
    assert roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    assert roc_auc([0, 1], [1.0, 1.0]) == 0.5                   # a tie counts one half
    assert roc_auc([0, 0, 1], [2.0, 1.0, 1.0]) == 0.25          # one tie, one loss


@pytest.mark.parametrize("seed, ties", CASES)
def test_average_precision_matches_sklearn(seed, ties):
    y, z = sample(seed, ties=ties)
    assert average_precision(y, z) == pytest.approx(average_precision_score(y, z), abs=1e-12)


def test_average_precision_by_hand():
    # thresholds 3, 2, 1: (P, R) = (1, 1/2), (1/2, 1/2), (2/3, 1) -> 1/2 * 1 + 0 + 1/2 * 2/3
    assert average_precision([1, 0, 1], [3.0, 2.0, 1.0]) == pytest.approx(5 / 6, abs=1e-15)
    # a tie enters at once: one threshold, P = 1/2, R = 1
    assert average_precision([1, 0], [1.0, 1.0]) == 0.5


def test_average_precision_is_not_the_trapezoid():
    y, z = [1, 0, 1], [3.0, 2.0, 1.0]
    # trapezoid over (R, P) points (0, 1), (1/2, 1), (1/2, 1/2), (1, 2/3) gives 0.7916...
    assert average_precision(y, z) != pytest.approx(0.5 + 0.5 * (0.5 + 2 / 3) / 2)


# --- threshold metrics ----------------------------------------------------------

@pytest.mark.parametrize("seed, ties", CASES)
@pytest.mark.parametrize("t", [-1.0, 0.0, 0.3, 1.0])
def test_threshold_metrics_match_sklearn(seed, ties, t):
    y, z = sample(seed, ties=ties)
    pred = (z >= t).astype(int)
    m = threshold_metrics(y, z, t)
    (tn, fp), (fn, tp) = confusion_matrix(y, pred, labels=[0, 1])
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (tp, fp, tn, fn)
    assert m["sensitivity"] == pytest.approx(recall_score(y, pred), abs=1e-15)
    assert m["specificity"] == pytest.approx(recall_score(y, pred, pos_label=0), abs=1e-15)
    assert m["precision"] == pytest.approx(precision_score(y, pred), abs=1e-15)
    assert m["f1"] == pytest.approx(f1_score(y, pred), abs=1e-15)
    assert m["accuracy"] == pytest.approx(accuracy_score(y, pred), abs=1e-15)
    assert m["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, pred), abs=1e-15)


def test_logit_equal_to_threshold_counts_as_pneumonia():
    assert confusion([1, 0], [0.5, 0.5], 0.5) == (1, 1, 0, 0)
    assert confusion([1, 0], [0.5, 0.5], 0.5000001) == (0, 0, 1, 1)


def test_no_predicted_positives_precision_and_f1_undefined():
    y, z = [1, 1, 0], [-1.0, -2.0, -3.0]
    m = threshold_metrics(y, z, 0.0)
    assert math.isnan(m["precision"]) and math.isnan(m["f1"])
    assert m["sensitivity"] == 0 and m["specificity"] == 1
    pred = [0, 0, 0]
    assert math.isnan(precision_score(y, pred, zero_division=np.nan))   # same as sklearn
    assert f1_score(y, pred, zero_division=np.nan) == 0.0                # A7 differs here


# --- Youden threshold ----------------------------------------------------------

def j_at(y, z, t):
    m = threshold_metrics(y, z, t)
    return m["sensitivity"] + m["specificity"] - 1


@pytest.mark.parametrize("seed, ties", CASES)
def test_youden_reaches_the_best_j_of_sklearn_roc_curve(seed, ties):
    y, z = sample(seed, ties=ties)
    t, j = youden_threshold(y, z)
    fpr, tpr, _ = roc_curve(y, z, drop_intermediate=False)
    assert j == pytest.approx(np.max(tpr - fpr), abs=1e-12)
    assert j_at(y, z, t) == pytest.approx(j, abs=1e-12)


@pytest.mark.parametrize("seed, ties", CASES)
def test_youden_closest_to_zero_among_maximisers_brute_force(seed, ties):
    y, z = sample(seed, ties=ties)
    t, j = youden_threshold(y, z)
    u = np.unique(z)
    cands = np.r_[(u[:-1] + u[1:]) / 2, 0.0]
    js = np.array([j_at(y, z, c) for c in cands])
    best = cands[np.isclose(js, js.max(), rtol=0, atol=1e-12)]
    closest = best[np.abs(best) == np.abs(best).min()].min()
    assert t == closest
    grid = np.linspace(z.min() - 1, z.max() + 1, 4001)   # no threshold anywhere does better
    assert max(j_at(y, z, g) for g in grid) <= j + 1e-12


def test_youden_by_hand():
    # J = 1 on the gap (-1, 3), which contains 0: t = 0, not the midpoint 1
    assert youden_threshold([0, 1], [-1.0, 3.0]) == (0.0, 1.0)
    # J = 1 only on the gap (2, 3): t = 2.5
    assert youden_threshold([0, 0, 1], [1.0, 2.0, 3.0]) == (2.5, 1.0)
    # J = 1/2 at -1.5 and at 1.5, equally close to 0: the smaller
    assert youden_threshold([0, 1, 0, 1], [-2.0, -1.0, 1.0, 2.0]) == (-1.5, 0.5)


# --- NLL, Brier ---------------------------------------------------------------

@pytest.mark.parametrize("seed, ties", CASES)
def test_nll_matches_sklearn_and_torch(seed, ties):
    y, z = sample(seed, ties=ties, scale=3.0)
    assert nll(y, z) == pytest.approx(log_loss(y, sigmoid(z)), rel=1e-12)
    ref = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor(z), torch.tensor(y, dtype=torch.float64))
    assert nll(y, z) == pytest.approx(ref.item(), rel=1e-12)


def test_nll_large_logits_stay_finite_and_match_torch():
    y = np.array([1, 0, 1, 0])
    z = np.array([800.0, -800.0, -800.0, 800.0])   # two right, two wrong by 800
    ref = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor(z), torch.tensor(y, dtype=torch.float64))
    assert nll(y, z) == pytest.approx(ref.item(), rel=1e-15) == pytest.approx(400.0)


@pytest.mark.parametrize("seed, ties", CASES)
def test_brier_matches_sklearn(seed, ties):
    y, z = sample(seed, ties=ties)
    assert brier(y, z) == pytest.approx(brier_score_loss(y, sigmoid(z)), abs=1e-15)


# --- reliability and ECE -------------------------------------------------------

@pytest.mark.parametrize("seed", range(4))
def test_reliability_matches_sklearn_calibration_curve(seed):
    y, z = sample(seed, n=2000, scale=2.0)
    r = reliability(y, z)
    true, pred = calibration_curve(y, sigmoid(z), n_bins=N_BINS, strategy="uniform")
    keep = r["count"] > 0
    np.testing.assert_allclose(r["share_pos"][keep], true, rtol=0, atol=1e-12)
    np.testing.assert_allclose(r["mean_p"][keep], pred, rtol=0, atol=1e-12)
    assert r["count"].sum() == len(y)


def test_bin_edges_follow_a7_not_calibration_curve():
    edges = np.linspace(0, 1, N_BINS + 1)
    assert list(bin_index(edges[:-1])) == list(range(N_BINS))   # [e_b, e_b+1): edge goes up
    assert bin_index(np.array([1.0]))[0] == N_BINS - 1          # p = 1 in the last bin
    assert bin_index(np.array([0.0]))[0] == 0
    sk = np.searchsorted(edges[1:-1], edges[1:-1])               # calibration_curve's rule
    assert list(sk) == list(range(N_BINS - 1))                   # it puts edges one bin lower


def ece_reference(y, p):
    edges = np.linspace(0, 1, N_BINS + 1)
    total = 0.0
    for b in range(N_BINS):
        hi_ok = p <= edges[b + 1] if b == N_BINS - 1 else p < edges[b + 1]
        m = (p >= edges[b]) & hi_ok
        if m.any():
            total += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return total


@pytest.mark.parametrize("seed, ties", CASES)
def test_ece_matches_loop_reference(seed, ties):
    y, z = sample(seed, ties=ties, scale=2.0)
    assert ece(y, z) == pytest.approx(ece_reference(y, sigmoid(z)), abs=1e-14)


def test_ece_by_hand():
    logit = lambda q: math.log(q / (1 - q))
    # p = 0.9 (bin 13) for a pneumonia image, p = 0.1 (bin 1) for a normal one
    assert ece([1, 0], [logit(0.9), logit(0.1)]) == pytest.approx(0.1, abs=1e-15)
    # both in one bin: |share 1/2 - mean p 0.5| = 0
    assert ece([1, 0], [0.0, 0.0]) == 0.0


# --- temperature ----------------------------------------------------------------

def beta_sklearn(y, z):
    """Unpenalised logistic regression without intercept: its coefficient is beta.

    scikit-learn 1.10 writes "no penalty" as alpha=0 (penalty was removed);
    earlier versions (>= 1.2), as on Kaggle in 2026-12, as penalty=None.
    """
    no_penalty = ({"alpha": 0.0} if "alpha" in inspect.signature(LogisticRegression).parameters
                  else {"penalty": None})
    lr = LogisticRegression(**no_penalty, fit_intercept=False, solver="newton-cholesky",
                            tol=1e-12, max_iter=1000)
    return lr.fit(z.reshape(-1, 1), y).coef_[0, 0]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("over", [0.4, 1.0, 3.0])
def test_temperature_matches_unpenalised_logistic_regression(seed, over):
    rng = np.random.default_rng(100 + seed)
    w = rng.normal(scale=2.0, size=500)
    y = (rng.random(500) < sigmoid(w)).astype(int)   # labels drawn from sigmoid(w)
    z = over * w                                     # over-/under-confident logits
    t = fit_temperature(y, z)
    assert 1 / t == pytest.approx(beta_sklearn(y, z), rel=1e-8)
    # the fitted value is a minimum: the nll is not lower slightly to either side
    for f in (1 - 1e-4, 1 + 1e-4):
        assert nll(y, z / t) <= nll(y, z / (t * f))


def test_temperature_undefined_cases():
    # perfectly separated at 0: the nll keeps falling as beta grows
    assert fit_temperature([0, 1, 0, 1], [-1.0, 2.0, -3.0, 0.5]) is None
    # the same with large logits, where floating point would fake a root
    assert fit_temperature([0, 1], [-60.0, 60.0]) is None
    # logits pointing the wrong way on average: slope at 0 is positive
    assert fit_temperature([0, 1, 1], [2.0, -1.0, 0.5]) is None
    # all logits 0: slope 0 everywhere
    assert fit_temperature([0, 1], [0.0, 0.0]) is None


def test_temperature_with_one_wrong_image_is_finite():
    y = np.array([0, 1, 0, 1])
    z = np.array([-1.0, 2.0, 0.5, 1.5])   # the normal image at 0.5 is on the wrong side
    t = fit_temperature(y, z)
    assert t is not None and 1 / t == pytest.approx(beta_sklearn(y, z), rel=1e-8)


# --- input checks ---------------------------------------------------------------

@pytest.mark.parametrize("y, z", [
    ([0, 2], [0.0, 1.0]),            # label not 0/1
    ([0, 1], [0.0, float("nan")]),   # non-finite logit
    ([0, 1], [0.0]),                 # lengths differ
    ([], []),                        # empty
])
def test_bad_input_is_refused(y, z):
    with pytest.raises(ValueError):
        nll(y, z)


@pytest.mark.parametrize("f", [roc_auc, average_precision, youden_threshold, fit_temperature])
def test_one_class_is_refused(f):
    with pytest.raises(ValueError, match="both classes"):
        f([1, 1, 1], [0.1, 0.2, 0.3])
