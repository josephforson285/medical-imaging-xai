"""Phase 1 data check: exact and near-duplicate images within and across splits.

Method (protocol Section 2, as amended in Section 10, A1):
- Exact duplicates: identical SHA-256 of the raw 224x224 uint8 pixels.
- Near-duplicates: zero-mean normalised cross-correlation (rho), following
  Vangala et al., arXiv:2610.00421 (2026, preprint), Sec. II-A. Each image is
  reduced to 64x64, mean-centred and scaled to unit L2 norm; the dot product
  of two such vectors is rho in [-1, 1], the Pearson correlation of their
  pixels. rho does not change under global brightness or contrast changes.
  A pair is a near-duplicate at rho >= 0.98 (their threshold); the sweep
  0.90 ... 0.995 is reported so the threshold can be checked.

Why not a perceptual hash: on the Kermany chest X-rays (our source data), a
64-bit difference hash at Hamming radius 5 flagged 93 % of the test split,
where byte- and pixel-level checks found none (Vangala et al., Sec. II-A,
Appendix C). Chest X-rays share anatomy and pose, so coarse hashes collide.
They audited a 5,216 / 624 version of the Kermany data (Table I), not MedMNIST+.

Units: exact counts are surplus copies (n - unique), so with pairs only,
"within_train: 18" means 18 pairs = 36 images. Near-duplicate counts are
images whose best match reaches the threshold (a pair counts twice within a
split). flagged_pairs records one partner per image (the best match).

Our choice, not from the paper: 224 -> 64 by PIL BOX (at scale 3.5: the mean of the 3 or 4 pixels whose
centres fall in each window, per direction; not an exact area average), since
the paper does not state its resizing method.

Outputs (decision D2): results/data_checks/duplicates.json and figures in
results/figures/ for visual inspection.

Usage: python scripts/check_duplicates.py (from any directory)
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/pneumoniamnist_224.npz"
OUT_JSON = ROOT / "results/data_checks/duplicates.json"
FIG_DIR = ROOT / "results/figures"
SPLITS = ("train", "val", "test")
THRESHOLD = 0.98                          # Vangala et al., Sec. II-A
SWEEP = (0.90, 0.95, 0.98, 0.99, 0.995)   # Vangala et al., Sec. II-A
SIDE = 64                                 # Vangala et al., Sec. II-A
# Cross-split pairs that can leak: (query split, reference split).
CROSS = (("test", "train"), ("test", "val"), ("val", "train"))


def load():
    npz = np.load(DATA)
    images = {s: npz[f"{s}_images"] for s in SPLITS}
    labels = {s: npz[f"{s}_labels"].ravel() for s in SPLITS}
    return images, labels


def exact_hashes(images):
    """SHA-256 of each image's raw bytes."""
    return {s: [hashlib.sha256(im.tobytes()).hexdigest() for im in images[s]]
            for s in SPLITS}


def ncc_vectors(images):
    """64x64 (PIL BOX), mean-centred, unit-norm vectors (one row per image)."""
    rows = []
    for im in images:
        small = np.asarray(
            Image.fromarray(im).resize((SIDE, SIDE), Image.Resampling.BOX),
            dtype=np.float64).ravel()
        small -= small.mean()
        norm = np.linalg.norm(small)
        # A constant image has no correlation with anything; keep it at zero.
        rows.append(small / norm if norm > 0 else small)
    return np.stack(rows)


def best_match(q, r, same_split):
    """For each row of q: the highest rho with any row of r, and its index.

    Within one split, an image's match with itself (rho = 1) is excluded.
    """
    # Clip: rounding can push rho a hair past 1 (e.g. 1.0000000000000004).
    rho = np.clip(q @ r.T, -1.0, 1.0)
    if same_split:
        np.fill_diagonal(rho, -np.inf)
    idx = rho.argmax(axis=1)
    return rho[np.arange(len(q)), idx], idx


def main():
    images, labels = load()

    # 1. Exact duplicates.
    hashes = exact_hashes(images)
    exact = {}
    for s in SPLITS:
        exact[f"within_{s}"] = len(hashes[s]) - len(set(hashes[s]))
    # Size of each group of identical images (2 = a pair), per split.
    group_sizes = {s: sorted(c for c in Counter(hashes[s]).values() if c > 1)
                   for s in SPLITS}
    for q, r in CROSS:
        ref = set(hashes[r])
        exact[f"{q}_in_{r}"] = sum(h in ref for h in hashes[q])

    # 2. Near-duplicates by normalised cross-correlation.
    vec = {s: ncc_vectors(images[s]) for s in SPLITS}
    comparisons = [(q, r) for q, r in CROSS] + [(s, s) for s in SPLITS]
    near, best = {}, {}
    for q, r in comparisons:
        rho, idx = best_match(vec[q], vec[r], same_split=(q == r))
        key = f"{q}_vs_{r}"
        best[key] = (rho, idx)
        flagged = np.flatnonzero(rho >= THRESHOLD)
        near[key] = {
            "n_query": int(len(rho)),
            "best_rho_median": float(np.median(rho)),
            "best_rho_max": float(rho.max()),
            "flagged_by_threshold": {str(t): int((rho >= t).sum()) for t in SWEEP},
            "flagged_pairs": [
                {"query_index": int(i), "match_index": int(idx[i]),
                 "rho": float(rho[i]),
                 "query_label": int(labels[q][i]),
                 "match_label": int(labels[r][idx[i]])}
                for i in flagged[np.argsort(-rho[flagged])]],
        }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(
        {"method": {"exact": "sha256 of 224x224 uint8 bytes",
                    "near": f"zero-mean NCC at {SIDE}x{SIDE} (PIL BOX resize)",
                    "threshold": THRESHOLD, "sweep": SWEEP,
                    "source": "Vangala et al., arXiv:2610.00421, Sec. II-A"},
         "units": {"exact_duplicates": "surplus copies (n - unique); "
                   "cross-split: query images whose exact copy is in the reference split",
                   "near_duplicates": "query images whose best match has rho >= t"},
         "exact_duplicates": exact,
         "exact_group_sizes": group_sizes,
         "near_duplicates": near}, indent=2))

    # 3. Figures for visual inspection.
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=False)
    for ax, (q, r) in zip(axes, CROSS):
        rho = best[f"{q}_vs_{r}"][0]
        ax.hist(rho, bins=50, range=(min(0.5, rho.min()), 1.0), color="0.4")
        ax.axvline(THRESHOLD, color="C3", lw=1, ls="--", label=f"τ = {THRESHOLD}")
        ax.set_title(f"{q} → best match in {r}")
        ax.set_xlabel("best-match ρ")
    axes[0].set_ylabel("images")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "duplicates_best_match_hist.png", dpi=150)
    plt.close(fig)

    # The 6 highest-rho cross-split pairs per comparison, flagged or not, so the
    # closest pairs can be judged by eye whatever the threshold says.
    fig, axes = plt.subplots(2 * len(CROSS), 6, figsize=(12, 4.2 * len(CROSS)))
    for row, (q, r) in enumerate(CROSS):
        rho, idx = best[f"{q}_vs_{r}"]
        for col, i in enumerate(np.argsort(-rho)[:6]):
            for k, (split, j) in enumerate(((q, i), (r, idx[i]))):
                ax = axes[2 * row + k, col]
                ax.imshow(images[split][j], cmap="gray", vmin=0, vmax=255)
                ax.set_xticks([]), ax.set_yticks([])
                ax.set_title(f"{split}[{j}] y={labels[split][j]}"
                             + (f"\nρ={rho[i]:.4f}" if k == 0 else ""), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "duplicates_closest_pairs.png", dpi=110)
    plt.close(fig)

    # 4. Console summary.
    print("Exact duplicates (SHA-256):", exact)
    print(f"\nNear-duplicates: images whose best match has rho >= t")
    print(f"{'comparison':18} {'n':>5} {'median':>7} {'max':>7} "
          + " ".join(f"{t:>6}" for t in SWEEP))
    for key, v in near.items():
        print(f"{key:18} {v['n_query']:5d} {v['best_rho_median']:7.4f} "
              f"{v['best_rho_max']:7.4f} "
              + " ".join(f"{v['flagged_by_threshold'][str(t)]:6d}" for t in SWEEP))
    print(f"\nWritten: {OUT_JSON}, {FIG_DIR}/duplicates_*.png")


if __name__ == "__main__":
    main()
