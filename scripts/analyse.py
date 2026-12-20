"""Compute every reported evaluation number from the evaluation logits (protocol A7, step 3).

Inputs:
  logits   the evaluation job's logits file (labels and logits, val and test, 15 runs)
  results/data_checks/split_counts.json   expected class counts (checked against the labels)
  results/confirmatory/runs/<run>.json    training logs (training seconds per epoch)
  --gpu-timing, --cpu-timing   optional inference timing files (A7, cost)
Writes the analysis as JSON (undefined values as null), with the SHA-256 of
every input and the code commit. The rules are in src/analysis.py, src/metrics.py
and src/stats.py (tested in tests/). This script is not changed after the
evaluation job has run (A7).
Usage: python scripts/analyse.py <logits.npz> <out.json> [--gpu-timing F] [--cpu-timing F]
       [--n-boot N]   (N other than 2000 only for dry runs; recorded in the output)
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.analysis import (  # noqa: E402
    RUNS, analyse, inference_seconds_per_image, load_logits, to_json_safe,
    training_seconds_per_epoch,
)
from src.models import CustomCNN, count_params, resnet18  # noqa: E402
from src.stats import N_BOOT  # noqa: E402
from src.train import code_commit  # noqa: E402

SPLIT_COUNTS = ROOT / "results/data_checks/split_counts.json"
RUNS_DIR = ROOT / "results/confirmatory/runs"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("logits")
    ap.add_argument("out")
    ap.add_argument("--gpu-timing")
    ap.add_argument("--cpu-timing")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    args = ap.parse_args(argv)

    counts = json.loads(SPLIT_COUNTS.read_text())["splits"]
    expected = {s: (counts[s]["size_224"]["counts"]["normal"], counts[s]["size_224"]["counts"]["pneumonia"])
                for s in ("val", "test")}
    y_val, y_test, runs = load_logits(args.logits, expected)

    run_files = {r: json.loads((Path(args.runs_dir) / f"{r}.json").read_text()) for r in RUNS}
    result = analyse(y_val, y_test, runs, n_boot=args.n_boot)
    result["cost"] = {
        "parameters": {"custom": count_params(CustomCNN()), "resnet18": count_params(resnet18(False))},
        "training_seconds_per_epoch": training_seconds_per_epoch(run_files),
    }
    inputs = {"logits": args.logits, "split_counts": str(SPLIT_COUNTS)}
    for kind in ("gpu", "cpu"):
        path = getattr(args, f"{kind}_timing")
        if path:
            timing = json.loads(Path(path).read_text())
            result["cost"][f"inference_seconds_per_image_{kind}"] = inference_seconds_per_image(timing)
            result["cost"][f"timing_environment_{kind}"] = timing.get("environment")
            inputs[f"{kind}_timing"] = path
    # file names only: full paths would put local folder names into a committed file
    result["inputs"] = {k: {"file": Path(v).name, "sha256": sha256(v)} for k, v in inputs.items()}
    result["inputs"]["run_files_sha256"] = {r: sha256(Path(args.runs_dir) / f"{r}.json") for r in RUNS}
    result["code_commit"] = code_commit()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(to_json_safe(result), indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.out} (n_boot {args.n_boot}, commit {result['code_commit']})")


if __name__ == "__main__":
    main()
