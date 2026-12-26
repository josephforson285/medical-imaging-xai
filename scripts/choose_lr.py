"""Choose the learning rate per model from the learning-rate runs (protocol Section 4).

Reads every run.json in results/lr_runs/runs/ (downloaded from the Kaggle job
kaggle/08_lr_runs), keyed by each file's own settings (arch, lr), not its name.
The rule and its checks are in src/lr_choice.py (tested in tests/test_lr_choice.py).
Writes results/lr_runs/lr_choice.json and prints a table.
Usage: python scripts/choose_lr.py (from any directory)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.lr_choice import choose  # noqa: E402

RUNS_DIR = ROOT / "results/lr_runs/runs"
OUT = ROOT / "results/lr_runs/lr_choice.json"

runs, files = {}, {}
for path in sorted(RUNS_DIR.glob("*.json")):
    run = json.loads(path.read_text())
    key = (run["settings"]["arch"], run["settings"]["lr"])
    if key in files:
        sys.exit(f"two files for {key}: {files[key]} and {path.name}")
    files[key] = path.name
    runs.setdefault(key[0], {})[key[1]] = run
if not files:
    sys.exit(f"no run files in {RUNS_DIR}")

results = choose(runs)
out = {"rule": "protocol Section 4: minimum validation loss over epochs; ties to the smaller rate",
       "files": {f"{a} {lr:g}": name for (a, lr), name in sorted(files.items())},
       "models": {arch: {**res, "candidates": {f"{lr:g}": c for lr, c in res["candidates"].items()}}
                  for arch, res in results.items()}}
OUT.write_text(json.dumps(out, indent=2) + "\n")

for arch, res in results.items():
    chosen = "none" if res["chosen_lr"] is None else f"{res['chosen_lr']:g}"
    print(f"{arch}: chosen {chosen}" + (f" ({res['reason']})" if res.get("reason") else ""))
    for lr, c in res["candidates"].items():
        loss = "no finite loss" if c["min_val_loss"] is None else f"{c['min_val_loss']:.6f}"
        print(f"  {lr:g}: min val loss {loss}, best epoch {c['best_epoch']}, "
              f"{c['epochs_logged']} epochs, {c['stopped']}"
              + (f", PROBLEMS {c['problems']}" if c["problems"] else ""))
print(f"written {OUT.relative_to(ROOT)}")
