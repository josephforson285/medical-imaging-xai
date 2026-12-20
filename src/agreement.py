"""Interrater agreement for the visual check of the Grad-CAM maps (protocol A9).

Two raters answer each item with one of three categories. For one question,
the table T (rows: rater a, columns: rater b, categories in CATEGORIES order)
gives, with N items, row sums r and column sums c [Cohen 1960, Eq. 1]:

    p_o = tr T / N,    p_e = sum_i r_i c_i / N^2,    kappa = (p_o - p_e) / (1 - p_e).

Multiplying by N^2 gives kappa = (N tr T - sum r_i c_i) / (N^2 - sum r_i c_i), which is
computed in integers up to one final division. kappa is undefined exactly when
p_e = 1, that is sum r_i c_i = N^2 (both raters give every item the same single
category); then it is None (point value) or NaN (resamples) and p_o is still given.

Uncertainty (A9): a percentile bootstrap that resamples X-rays (clusters), not
items. kappa depends only on the table and tables add, so a resample that draws
X-ray j m_j times has the table sum_j m_j T_j, where T_j is the table of X-ray j's
items (one item in Part 1, its 1 to 5 maps in Part 2). One set of resamples is
drawn once and shared by both parts, all questions and all rater pairs.
"""

import numpy as np

from src.stats import percentile_interval

CATEGORIES = ("yes", "no", "unclear")   # the exact answers of the rater instructions
N_BOOT = 2000                           # A9
SEED = 20261223                         # A9: numpy.random.default_rng(20261223)
LEVEL = 0.95                            # A9: 95 % percentile intervals


def table(a, b, categories=CATEGORIES):
    """Counts (k, k), int64: T[i, j] = items that rater a answered categories[i]
    and rater b answered categories[j]. Answers must match a category exactly."""
    a, b = list(a), list(b)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(f"need two equal, non-empty answer lists, got {len(a)} and {len(b)}")
    pos = {c: i for i, c in enumerate(categories)}
    bad = [x for x in a + b if not isinstance(x, str) or x not in pos]
    if bad:
        raise ValueError(f"answers not in {categories}: {sorted(set(map(repr, bad)))[:5]}")
    out = np.zeros((len(categories), len(categories)), dtype=np.int64)
    np.add.at(out, ([pos[x] for x in a], [pos[x] for x in b]), 1)
    return out


def _check_tables(tables):
    t = np.asarray(tables)
    if t.ndim < 2 or t.shape[-1] != t.shape[-2] or not np.issubdtype(t.dtype, np.integer):
        raise ValueError(f"tables must be integer arrays (..., k, k), got {t.shape} {t.dtype}")
    if (t < 0).any():
        raise ValueError("counts must be >= 0")
    if (t.sum(axis=(-2, -1)) == 0).any():
        raise ValueError("a table with no items has no agreement")
    return t.astype(np.int64)


def kappa_arrays(tables):
    """p_o, p_e and kappa of each table in (..., k, k); kappa NaN where undefined (p_e = 1)."""
    t = _check_tables(tables)
    n = t.sum(axis=(-2, -1))
    agree = np.trace(t, axis1=-2, axis2=-1)
    chance = (t.sum(axis=-1) * t.sum(axis=-2)).sum(axis=-1)       # sum_i r_i c_i
    nn = n * n
    defined = chance != nn
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(defined, (n * agree - chance) / np.where(defined, nn - chance, 1), np.nan)
    return agree / n, chance / nn, k


def kappa(T):
    """Point values of one table: dict n, p_o, p_e, kappa (None if undefined)."""
    t = _check_tables(T)
    if t.ndim != 2:
        raise ValueError("kappa takes one table; use kappa_arrays for many")
    p_o, p_e, k = kappa_arrays(t)
    return {"n": int(t.sum()), "p_o": float(p_o), "p_e": float(p_e),
            "kappa": None if np.isnan(k) else float(k)}


def cluster_tables(a, b, clusters, cluster_ids, categories=CATEGORIES):
    """(n_clusters, k, k): the table of each cluster's items, in cluster_ids order.

    clusters[i] is item i's cluster (its X-ray's test index). cluster_ids fixes
    the order the resample indices refer to; A9's order is ascending test index,
    so it must be strictly increasing. Every cluster must have at least one item.
    """
    a, b, clusters = list(a), list(b), np.asarray(clusters)
    ids = np.asarray(cluster_ids)
    if ids.ndim != 1 or len(ids) == 0 or not (np.diff(ids) > 0).all():
        raise ValueError("cluster_ids must be non-empty and strictly increasing")
    if clusters.shape != (len(a),):
        raise ValueError(f"one cluster per item: {clusters.shape} for {len(a)} items")
    where = np.searchsorted(ids, clusters)
    if not (where < len(ids)).all() or not (ids[np.minimum(where, len(ids) - 1)] == clusters).all():
        raise ValueError("an item's cluster is not in cluster_ids")
    if len(np.unique(where)) != len(ids):
        raise ValueError("every cluster must have at least one item")
    out = np.zeros((len(ids), len(categories), len(categories)), dtype=np.int64)
    for j in range(len(ids)):
        mine = np.flatnonzero(where == j)
        out[j] = table([a[i] for i in mine], [b[i] for i in mine], categories)
    return out


def resample_indices(n_clusters, n_boot=N_BOOT, seed=SEED):
    """(n_boot, n_clusters) cluster positions drawn with replacement: one
    rng.integers call from numpy.random.default_rng(seed), as src.stats does."""
    if n_clusters < 1 or n_boot < 1:
        raise ValueError("need at least one cluster and one resample")
    return np.random.default_rng(seed).integers(0, n_clusters, (n_boot, n_clusters))


def bootstrap_tables(per_cluster, idx):
    """(n_boot, k, k): resample r's table is sum_j m_rj T_j, m_rj = times cluster j is drawn."""
    t = np.asarray(per_cluster)
    idx = np.asarray(idx)
    n_boot, n = idx.shape
    if t.ndim != 3 or t.shape[0] != n:
        raise ValueError(f"{t.shape[0] if t.ndim == 3 else t.shape} cluster tables for {n} drawn columns")
    if idx.min() < 0 or idx.max() >= n:
        raise ValueError("resample index out of range")
    m = np.bincount((idx + n * np.arange(n_boot)[:, None]).ravel(), minlength=n * n_boot).reshape(n_boot, n)
    k = t.shape[1]
    return (m @ t.reshape(n, k * k).astype(np.int64)).reshape(n_boot, k, k)


def agreement(a, b, clusters, cluster_ids, idx, level=LEVEL, categories=CATEGORIES):
    """Point values and bootstrap intervals for one question and one rater pair (A9).

    Resamples with undefined kappa are counted and left out of kappa's interval;
    if the point kappa is undefined, or every resample is, kappa has no interval.
    p_o is always defined.
    """
    per = cluster_tables(a, b, clusters, cluster_ids, categories)
    point = kappa(per.sum(axis=0))
    p_o_b, _, k_b = kappa_arrays(bootstrap_tables(per, idx))
    undefined = int(np.isnan(k_b).sum())
    k_int = None
    if point["kappa"] is not None and undefined < len(k_b):
        k_int = list(percentile_interval(k_b[~np.isnan(k_b)], level))
    return {**point, "categories": list(categories), "table": per.sum(axis=0).tolist(),
            "n_clusters": len(per), "n_boot": len(k_b), "level": level,
            "kappa_interval": k_int, "boot_kappa_undefined": undefined,
            "p_o_interval": list(percentile_interval(p_o_b, level))}
