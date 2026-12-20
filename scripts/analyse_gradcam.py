"""Compute every reported Grad-CAM number from the Grad-CAM job's output (protocol Section 8, A8).

Inputs:
  gradcam    the Grad-CAM job's gradcam.npz (maps and recomputed logits of the 5 seed-0 models)
  logits     results/evaluation/logits.npz (stored logits: cells and classes come from these)
  analysis   results/evaluation/analysis.json (threshold (b) of each run)
  results/data_checks/split_counts.json   expected class counts (checked against the labels)
Writes <out_dir>/summary.json (undefined values as null; SHA-256 of every input
and the code commit) and <out_dir>/summary_arrays.npz (per model: border share
and Spearman rho per image, mean map per predicted class). Refuses to overwrite.
The rules are in src/gradcam_analysis.py and src/gradcam.py (tested in tests/).
This script is not changed after the Grad-CAM job has run.
Usage: python scripts/analyse_gradcam.py <gradcam.npz> <logits.npz> <analysis.json> <out_dir>
       [--split-counts F]   (another counts file only for dry runs on fake data; recorded)
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis import load_logits, to_json_safe  # noqa: E402
from src.gradcam_analysis import GRADCAM_RUNS, block_names, load_gradcam, summarise  # noqa: E402
from src.train import code_commit  # noqa: E402

SPLIT_COUNTS = ROOT / "results/data_checks/split_counts.json"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("gradcam")
    ap.add_argument("logits")
    ap.add_argument("analysis")
    ap.add_argument("out_dir")
    ap.add_argument("--split-counts", default=str(SPLIT_COUNTS))
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    summary_path, arrays_path = out_dir / "summary.json", out_dir / "summary_arrays.npz"
    for p in (summary_path, arrays_path):
        if p.exists():
            raise SystemExit(f"{p} exists; not overwriting")

    counts = json.loads(Path(args.split_counts).read_text())["splits"]
    expected = {s: (counts[s]["size_224"]["counts"]["normal"], counts[s]["size_224"]["counts"]["pneumonia"])
                for s in ("val", "test")}
    y_val, y_test, logits = load_logits(args.logits, expected)
    runs = json.loads(Path(args.analysis).read_text())["runs"]
    thresholds = {r: runs[r]["fitted_on_validation"]["threshold_b"] for r in GRADCAM_RUNS}
    names = {r: block_names(r) for r in GRADCAM_RUNS}
    y_gradcam, gradcam = load_gradcam(args.gradcam, names)

    result, arrays = summarise(y_val, y_test, logits, thresholds, y_gradcam, gradcam, names)
    inputs = {"gradcam": args.gradcam, "logits": args.logits, "analysis": args.analysis,
              "split_counts": args.split_counts}
    # file names only: full paths would put local folder names into a committed file
    result["inputs"] = {k: {"file": Path(v).name, "sha256": sha256(v)} for k, v in inputs.items()}
    result["code_commit"] = code_commit()

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(to_json_safe(result), indent=2, allow_nan=False) + "\n")
    np.savez(arrays_path, **arrays)
    print(f"wrote {summary_path} and {arrays_path} (commit {result['code_commit']})")


if __name__ == "__main__":
    main()
