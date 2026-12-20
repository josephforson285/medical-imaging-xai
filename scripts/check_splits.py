"""Phase 1 data check: split sizes, class counts and basic array properties.

Compares the downloaded PneumoniaMNIST files against published values and
writes the counts to results/data_checks/split_counts.json (decision D2:
every number in the paper comes from code).

Reference values (see papers/reading-notes.md):
- split sizes 4,708 / 524 / 624: MedMNIST v2 (entry 1); MedMNIST+ Table 1,
  p. 4 of arXiv:2404.15786v3 (entry 5)
- train + val = Kermany training set (MedMNIST v2 split it 9:1, entry 1):
  3,883 pneumonia / 1,349 normal; test 390 pneumonia / 234 normal.
  Kermany et al., Cell 172 (2018), p. 1127 (entry 2)
- Shannon equitability 0.82 / 0.82 / 0.95 (train / val / test):
  MedMNIST+ Table 1, p. 4; definition Eq. 3 (entry 5)

Usage: python scripts/check_splits.py (from any directory)
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "results/data_checks/split_counts.json"
FILES = {28: DATA / "pneumoniamnist.npz", 224: DATA / "pneumoniamnist_224.npz"}
SPLITS = ("train", "val", "test")
LABELS = {0: "normal", 1: "pneumonia"}  # medmnist INFO["pneumoniamnist"]["label"]


def equitability(counts):
    """Shannon equitability E_H = -sum(p_i ln p_i) / ln(S) (MedMNIST+, Eq. 3).

    0 means every sample is in one class; 1 means all S classes are equally common.
    """
    p = np.asarray(counts, dtype=float) / sum(counts)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(len(counts)))


def same_image_order(files, split):
    """Is image i at 28x28 the same X-ray as image i at 224x224, for every i?

    Each 224 image is shrunk to 28x28 by area averaging (our choice; the two
    files may have been resized differently, so rho is below 1). For each 28
    image we find its best-correlated shrunk image. It counts as a match if
    that is index i, or an exact copy of image i (exact duplicates tie).
    Returns the number of images that do not match.
    """
    def unit(x):
        x = x - x.mean(axis=1, keepdims=True)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    small = np.load(files[28])[f"{split}_images"]
    big = np.load(files[224])[f"{split}_images"]
    shrunk = np.stack([
        np.asarray(Image.fromarray(im).resize((28, 28), Image.Resampling.BOX), float).ravel()
        for im in big])
    rho = unit(small.reshape(len(small), -1).astype(float)) @ unit(shrunk).T
    best = rho.argmax(axis=1)
    return int(sum(not np.array_equal(big[j], big[i]) for i, j in enumerate(best)))


def main():
    report = {}
    labels_by_size = {}
    for size, path in FILES.items():
        npz = np.load(path)
        labels_by_size[size] = {}
        for split in SPLITS:
            x, y = npz[f"{split}_images"], npz[f"{split}_labels"].ravel()
            labels_by_size[size][split] = y
            counts = [int((y == k).sum()) for k in LABELS]
            report.setdefault(split, {})[f"size_{size}"] = {
                "n": int(len(y)),
                "image_shape": list(x.shape[1:]),
                "dtype": str(x.dtype),
                "pixel_min": int(x.min()),
                "pixel_max": int(x.max()),
                "label_values": sorted(int(v) for v in np.unique(y)),
                "counts": dict(zip(LABELS.values(), counts)),
                "pneumonia_share": counts[1] / len(y),
                "equitability": equitability(counts),
            }

    # Same image order in both sizes? Equal labels are necessary, not
    # sufficient, so the images are compared too (same_image_order).
    same_labels = {
        s: bool(np.array_equal(labels_by_size[28][s], labels_by_size[224][s]))
        for s in SPLITS
    }

    order_mismatches = {s: same_image_order(FILES, s) for s in SPLITS}

    r224 = {s: report[s]["size_224"] for s in SPLITS}
    trainval = {
        c: r224["train"]["counts"][c] + r224["val"]["counts"][c] for c in LABELS.values()
    }
    checks = {
        "split sizes 4708/524/624 (entries 1, 5)": [r224[s]["n"] for s in SPLITS]
        == [4708, 524, 624],
        "train+val = 3883 pneumonia / 1349 normal (entry 2)": trainval
        == {"normal": 1349, "pneumonia": 3883},
        "test = 390 pneumonia / 234 normal (entry 2)": r224["test"]["counts"]
        == {"normal": 234, "pneumonia": 390},
        "equitability 0.82/0.82/0.95 to 2 d.p. (entry 5)": [
            round(r224[s]["equitability"], 2) for s in SPLITS] == [0.82, 0.82, 0.95],
        "labels identical at 28 and 224": all(same_labels.values()),
        "same image order at 28 and 224": not any(order_mismatches.values()),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(
        {"splits": report, "train_plus_val_counts": trainval,
         "labels_identical_28_vs_224": same_labels,
         "image_order_mismatches_28_vs_224": order_mismatches, "checks": checks},
        indent=2))

    print(f"{'split':6} {'n':>5} {'normal':>7} {'pneum.':>7} {'share':>6} {'equit.':>6}")
    for s in SPLITS:
        r = r224[s]
        print(f"{s:6} {r['n']:5d} {r['counts']['normal']:7d} {r['counts']['pneumonia']:7d}"
              f" {r['pneumonia_share']:6.3f} {r['equitability']:6.3f}")
    print(f"\n224 images: shape {r224['train']['image_shape']}, {r224['train']['dtype']}, "
          f"range {min(r224[s]['pixel_min'] for s in SPLITS)}–"
          f"{max(r224[s]['pixel_max'] for s in SPLITS)}")
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print(f"\nWritten: {OUT}")


if __name__ == "__main__":
    main()
