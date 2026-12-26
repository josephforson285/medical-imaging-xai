"""Tests for src/agreement.py (protocol A9).

References: scikit-learn (cohen_kappa_score, confusion_matrix), Cohen's Eq. 1 in
exact fractions, the published examples (Cohen 1960, Table 2; Feinstein &
Cicchetti 1990, Tables 1-6; reading notes entries 8, 9), hand-worked cases, a
plain loop that expands each resample's answers, and NumPy's percentile.
"""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from src.agreement import (
    CATEGORIES, LEVEL, N_BOOT, SEED, agreement, bootstrap_tables, cluster_tables, kappa,
    kappa_arrays, resample_indices, table,
)

C = list(CATEGORIES)


def answers(n, seed, p=(0.3, 0.6, 0.1), agree=0.7):
    """Two raters: b copies a with probability `agree`, else draws afresh from p."""
    rng = np.random.default_rng(seed)
    a = rng.choice(C, size=n, p=p)
    b = np.where(rng.random(n) < agree, a, rng.choice(C, size=n, p=p))
    return a.tolist(), b.tolist()


def expand(t):
    """Answer lists of a table (rows rater a, columns rater b)."""
    a, b = [], []
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            a += [i] * int(t[i, j])
            b += [j] * int(t[i, j])
    return a, b


def exact_kappa(t):
    """Cohen's Eq. 1 in exact fractions (None if p_e = 1)."""
    n = int(t.sum())
    p_o = Fraction(int(np.trace(t)), n)
    p_e = sum(Fraction(int(t[i].sum()) * int(t[:, i].sum()), n * n) for i in range(len(t)))
    return p_o, p_e, (None if p_e == 1 else (p_o - p_e) / (1 - p_e))


def sk_kappa(a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return cohen_kappa_score(a, b, labels=C)


# --- constants -------------------------------------------------------------------------

def test_constants_follow_a9_and_the_instructions():
    assert CATEGORIES == ("yes", "no", "unclear")
    assert (N_BOOT, SEED, LEVEL) == (2000, 20261223, 0.95)


# --- table -----------------------------------------------------------------------------

def test_table_rows_are_rater_a_and_columns_rater_b():
    a = ["yes", "yes", "no", "unclear", "no"]
    b = ["no", "yes", "no", "yes", "unclear"]
    t = table(a, b)
    assert t.tolist() == [[1, 1, 0], [0, 1, 1], [1, 0, 0]]
    assert table(b, a).tolist() == t.T.tolist()
    assert t.dtype == np.int64


@pytest.mark.parametrize("seed", range(5))
def test_table_equals_sklearn_confusion_matrix(seed):
    a, b = answers(57, seed)
    assert np.array_equal(table(a, b), confusion_matrix(a, b, labels=C))


@pytest.mark.parametrize("bad", ["Yes", "yes ", " no", "", "YES", "maybe", None, 1])
def test_table_rejects_answers_not_spelled_exactly(bad):
    with pytest.raises(ValueError):
        table(["yes", bad], ["no", "no"])
    with pytest.raises(ValueError):
        table(["yes", "no"], ["no", bad])


def test_table_rejects_unequal_or_empty_lists():
    with pytest.raises(ValueError):
        table(["yes"], ["yes", "no"])
    with pytest.raises(ValueError):
        table([], [])


# --- kappa: independent references ---------------------------------------------------

@pytest.mark.parametrize("seed", range(40))
def test_kappa_equals_sklearn_and_exact_fractions(seed):
    rng = np.random.default_rng(1000 + seed)
    n = int(rng.integers(2, 200))
    p = rng.dirichlet(np.ones(3)) if seed % 4 else np.array([0.5, 0.5, 0.0])   # some unused category
    a, b = answers(n, seed, p=p, agree=float(rng.random()))
    t = table(a, b)
    out = kappa(t)
    p_o, p_e, k = exact_kappa(t)
    assert out["n"] == n
    assert out["p_o"] == pytest.approx(float(p_o), abs=1e-15)
    assert out["p_e"] == pytest.approx(float(p_e), abs=1e-15)
    if k is None:
        assert out["kappa"] is None and np.isnan(sk_kappa(a, b))
    else:
        assert out["kappa"] == pytest.approx(float(k), abs=1e-14)
        assert out["kappa"] == pytest.approx(sk_kappa(a, b), abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_kappa_is_symmetric_in_the_raters(seed):
    a, b = answers(80, seed)
    assert kappa(table(a, b)) == kappa(table(b, a))


# Published examples: (table rows = observer/judge B, columns = A, as printed; kappa as printed; p_o; p_e)
PUBLISHED = {
    "Cohen 1960 Table 2": ([[88, 14, 18], [10, 40, 10], [2, 6, 12]], 0.492, 0.70, 0.41),
    "F&C 1990 Table 1": ([[40, 9], [6, 45]], 0.70, 0.85, 0.50),
    "F&C 1990 Table 2": ([[80, 10], [5, 5]], 0.32, 0.85, 0.78),
    "F&C 1990 Table 3": ([[45, 15], [25, 15]], 0.13, 0.60, 0.54),
    "F&C 1990 Table 4": ([[25, 35], [5, 35]], 0.26, 0.60, 0.46),
    "F&C 1990 Table 5": ([[85, 5], [5, 5]], 0.44, 0.90, 0.82),
    "F&C 1990 Table 6": ([[70, 10], [0, 20]], 0.74, 0.90, 0.62),
}


@pytest.mark.parametrize("name", PUBLISHED)
def test_kappa_reproduces_the_published_examples(name):
    rows, k_printed, p_o, p_e = PUBLISHED[name]
    t = np.array(rows)
    out = kappa(t)
    decimals = len(str(k_printed).split(".")[1])
    assert round(out["kappa"], decimals) == k_printed
    assert round(out["p_o"], 2) == p_o and round(out["p_e"], 2) == p_e
    assert kappa(t.T)["kappa"] == out["kappa"]
    a, b = expand(t)
    assert out["kappa"] == pytest.approx(cohen_kappa_score(a, b), abs=1e-12)


# --- kappa: hand-worked cases -------------------------------------------------------

def test_perfect_agreement_gives_one():
    out = kappa(table(["yes", "no", "no", "unclear"], ["yes", "no", "no", "unclear"]))
    assert (out["p_o"], out["kappa"]) == (1.0, 1.0)


def test_one_shared_category_is_undefined_not_one():
    out = kappa(table(["no"] * 9, ["no"] * 9))       # p_o = p_e = 1: 0/0
    assert out == {"n": 9, "p_o": 1.0, "p_e": 1.0, "kappa": None}
    assert np.isnan(sk_kappa(["no"] * 9, ["no"] * 9))   # NaN in sklearn 1.6.1 and 1.10.0 (checked 2026-12-21)


def test_one_constant_rater_gives_zero():
    # a always "yes"; b "yes" 3 of 8: p_o = 3/8, p_e = 8 * 3 / 64 = 3/8, kappa = 0
    out = kappa(table(["yes"] * 8, ["yes"] * 3 + ["no"] * 5))
    assert out["p_o"] == out["p_e"] == 0.375 and out["kappa"] == 0.0


def test_complete_disagreement_on_balanced_answers_gives_minus_one():
    out = kappa(table(["yes", "no"], ["no", "yes"]))
    assert (out["p_o"], out["p_e"], out["kappa"]) == (0.0, 0.5, -1.0)


def test_two_raters_with_different_single_categories():
    # a all "yes", b all "no": p_o = 0, p_e = 0, kappa = 0 (defined)
    out = kappa(table(["yes"] * 4, ["no"] * 4))
    assert (out["p_o"], out["p_e"], out["kappa"]) == (0.0, 0.0, 0.0)


def test_kappa_arrays_marks_undefined_with_nan_and_matches_kappa():
    ts = np.array([[[3, 0, 0], [0, 0, 0], [0, 0, 0]], [[2, 1, 0], [1, 4, 0], [0, 1, 1]]])
    p_o, p_e, k = kappa_arrays(ts)
    assert np.isnan(k[0]) and p_o[0] == 1.0 and p_e[0] == 1.0
    assert k[1] == kappa(ts[1])["kappa"]


@pytest.mark.parametrize("bad", [np.zeros((3, 3), int), np.array([[1, -1], [0, 2]]),
                                 np.ones((2, 3), int), np.eye(3) * 2.0])
def test_kappa_rejects_invalid_tables(bad):
    with pytest.raises(ValueError):
        kappa(bad)


# --- clusters and resamples -----------------------------------------------------------

def clustered(n_clusters=12, seed=0, max_items=5):
    """Fake Part-2-like data: cluster ids increasing, 1..max_items items each, items shuffled."""
    rng = np.random.default_rng(seed)
    ids = np.sort(rng.choice(624, n_clusters, replace=False))
    sizes = rng.integers(1, max_items + 1, n_clusters)
    clusters = rng.permutation(np.repeat(ids, sizes))
    a, b = answers(len(clusters), seed + 1)
    return a, b, clusters, ids


def test_cluster_tables_add_up_to_the_whole_table():
    a, b, clusters, ids = clustered()
    per = cluster_tables(a, b, clusters, ids)
    assert per.shape == (len(ids), 3, 3)
    assert np.array_equal(per.sum(axis=0), table(a, b))
    for j, c in enumerate(ids):
        mine = np.flatnonzero(clusters == c)
        assert np.array_equal(per[j], table([a[i] for i in mine], [b[i] for i in mine]))


def test_cluster_tables_hand_case():
    a = ["yes", "no", "no", "unclear"]
    b = ["yes", "yes", "no", "unclear"]
    per = cluster_tables(a, b, [40, 7, 40, 7], [7, 40])
    assert per[0].tolist() == [[0, 0, 0], [1, 0, 0], [0, 0, 1]]     # cluster 7: items 1, 3
    assert per[1].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 0]]     # cluster 40: items 0, 2


@pytest.mark.parametrize("ids, reason", [([7, 40, 41], "at least one item"), ([40, 7], "strictly increasing"),
                                         ([7, 7, 40], "strictly increasing"), ([], "non-empty"),
                                         ([7, 39], "not in cluster_ids")])
def test_cluster_tables_rejects_bad_cluster_ids(ids, reason):
    # Each case must fail for its own reason, not through a later check.
    with pytest.raises(ValueError, match=reason):
        cluster_tables(["yes"] * 3, ["no"] * 3, [7, 40, 40], ids)


def test_cluster_tables_rejects_one_cluster_per_item_mismatch():
    with pytest.raises(ValueError):
        cluster_tables(["yes"] * 3, ["no"] * 3, [7, 40], [7, 40])


def test_resample_indices_known_answer():
    # Recorded with NumPy 2.5.5 (2026-12-21); guards a change of the generator between versions.
    idx = resample_indices(80)
    assert idx.shape == (2000, 80)
    assert idx[0, :10].tolist() == [62, 43, 75, 66, 72, 77, 68, 51, 67, 65]
    assert idx[1999, -5:].tolist() == [57, 59, 71, 40, 66]
    assert int(idx.sum()) == 6312405


def test_resample_indices_follow_the_documented_draw():
    ref = np.random.default_rng(SEED).integers(0, 80, (N_BOOT, 80))
    assert np.array_equal(resample_indices(80), ref)
    assert not np.array_equal(resample_indices(80, seed=1), ref)
    assert resample_indices(5, 30).min() >= 0 and resample_indices(5, 30).max() <= 4


def loop_tables(a, b, clusters, ids, idx):
    """Reference: per resample, the answers of every item of every drawn cluster,
    repeated as often as the cluster is drawn, then sklearn's confusion matrix."""
    out = []
    for row in idx:
        aa, bb = [], []
        for j in row:
            mine = np.flatnonzero(clusters == ids[j])
            aa += [a[i] for i in mine]
            bb += [b[i] for i in mine]
        out.append(confusion_matrix(aa, bb, labels=C))
    return np.array(out)


@pytest.mark.parametrize("seed", range(3))
def test_bootstrap_tables_equal_the_loop_over_expanded_answers(seed):
    a, b, clusters, ids = clustered(seed=seed)
    idx = resample_indices(len(ids), 150, seed=seed)
    boot = bootstrap_tables(cluster_tables(a, b, clusters, ids), idx)
    assert np.array_equal(boot, loop_tables(a, b, clusters, ids, idx))


def test_bootstrap_identity_resample_gives_the_point_table():
    a, b, clusters, ids = clustered()
    per = cluster_tables(a, b, clusters, ids)
    boot = bootstrap_tables(per, np.arange(len(ids))[None])
    assert np.array_equal(boot[0], table(a, b))


def test_bootstrap_one_cluster_drawn_every_time():
    a, b, clusters, ids = clustered()
    per = cluster_tables(a, b, clusters, ids)
    boot = bootstrap_tables(per, np.full((1, len(ids)), 3))
    assert np.array_equal(boot[0], len(ids) * per[3])


def test_bootstrap_rejects_indices_out_of_range_or_wrong_width():
    per = np.ones((4, 3, 3), dtype=np.int64)
    with pytest.raises(ValueError):
        bootstrap_tables(per, np.array([[0, 1, 2, 4]]))
    with pytest.raises(ValueError):
        bootstrap_tables(per, np.array([[0, 1, 2]]))


def test_one_item_per_cluster_is_the_ordinary_item_bootstrap():
    # Part 1: each X-ray is one item, so resampling clusters resamples items.
    a, b = answers(30, 4)
    ids = np.arange(100, 130)
    idx = resample_indices(30, 200, seed=2)
    boot = bootstrap_tables(cluster_tables(a, b, ids, ids), idx)
    for r in (0, 77, 199):
        assert np.array_equal(boot[r], confusion_matrix(np.array(a)[idx[r]], np.array(b)[idx[r]], labels=C))


# --- agreement: point, intervals, undefined resamples --------------------------------

def test_agreement_point_and_intervals_against_references():
    a, b, clusters, ids = clustered(n_clusters=40, seed=5)
    idx = resample_indices(len(ids), 400, seed=9)
    out = agreement(a, b, clusters, ids, idx)
    assert out["table"] == table(a, b).tolist()
    assert out["kappa"] == pytest.approx(sk_kappa(a, b), abs=1e-12)
    ref = loop_tables(a, b, clusters, ids, idx)
    k_ref = np.array([cohen_kappa_score(*expand(t)) if exact_kappa(t)[2] is not None else np.nan for t in ref])
    p_ref = np.trace(ref, axis1=1, axis2=2) / ref.sum(axis=(1, 2))
    keep = ~np.isnan(k_ref)
    assert out["boot_kappa_undefined"] == int((~keep).sum())
    assert out["kappa_interval"] == pytest.approx(np.percentile(k_ref[keep], [2.5, 97.5]).tolist(), abs=1e-12)
    assert out["p_o_interval"] == pytest.approx(np.percentile(p_ref, [2.5, 97.5]).tolist(), abs=1e-15)
    assert (out["n_clusters"], out["n_boot"], out["level"]) == (40, 400, 0.95)
    assert out["categories"] == C


def test_agreement_leaves_out_and_counts_undefined_resamples():
    # Cluster 0: both "yes"; clusters 1-3: both "no"; cluster 4: disagree.
    # A resample drawing only "no" clusters has p_e = 1: undefined.
    a = ["yes", "no", "no", "no", "yes"]
    b = ["yes", "no", "no", "no", "no"]
    ids = np.arange(5)
    idx = np.array([[1, 2, 3, 1, 2], [0, 1, 2, 3, 4], [0, 0, 4, 4, 1], [3, 3, 3, 3, 3]])
    out = agreement(a, b, ids, ids, idx)
    assert out["boot_kappa_undefined"] == 2
    k_rows = [kappa(table(np.array(a)[r], np.array(b)[r]))["kappa"] for r in idx[[1, 2]]]
    assert out["kappa_interval"] == pytest.approx(np.percentile(k_rows, [2.5, 97.5]).tolist(), abs=1e-15)
    assert out["p_o_interval"] == pytest.approx(np.percentile([1, 0.8, 0.6, 1], [2.5, 97.5]).tolist())


def test_agreement_without_point_kappa_has_no_kappa_interval():
    out = agreement(["no"] * 4, ["no"] * 4, np.arange(4), np.arange(4), resample_indices(4, 50))
    assert out["kappa"] is None and out["kappa_interval"] is None
    assert out["boot_kappa_undefined"] == 50 and out["p_o_interval"] == [1.0, 1.0]


def test_agreement_with_every_resample_undefined_has_no_kappa_interval():
    # Point kappa defined (two categories), but each resample draws one cluster only.
    a = b = ["yes", "no"]
    out = agreement(a, b, [0, 1], [0, 1], np.array([[0, 0], [1, 1]]))
    assert out["kappa"] == 1.0
    assert out["boot_kappa_undefined"] == 2 and out["kappa_interval"] is None


def test_agreement_uses_the_resamples_it_is_given():
    a, b, clusters, ids = clustered(n_clusters=20, seed=6)
    i1, i2 = resample_indices(20, 100, seed=1), resample_indices(20, 100, seed=2)
    assert agreement(a, b, clusters, ids, i1) == agreement(a, b, clusters, ids, i1)
    assert agreement(a, b, clusters, ids, i1)["p_o_interval"] != agreement(a, b, clusters, ids, i2)["p_o_interval"]
