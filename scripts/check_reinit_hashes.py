"""A8, Implementation: re-initialise the 5 seed-0 checkpoints with the cascade on this
machine's CPU and compare each step's state_dict SHA-256 with the Grad-CAM job's.

Weights only, no data. Each checkpoint is first checked against
results/confirmatory/weights_sha256.json.
Usage: python scripts/check_reinit_hashes.py <weights_dir with <run>/best.pt> <out.json>
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
import torchvision  # noqa: E402

from src.gradcam import cascade, state_dict_sha256  # noqa: E402
from src.gradcam_analysis import GRADCAM_RUNS  # noqa: E402
from src.models import CustomCNN, resnet18  # noqa: E402
from src.train import code_commit  # noqa: E402


def main(weights_dir, out_path):
    committed = json.loads((ROOT / "results/confirmatory/weights_sha256.json").read_text())["files"]
    job = json.loads((ROOT / "results/gradcam/gradcam.json").read_text())["steps"]
    runs, all_equal = {}, True
    for run in GRADCAM_RUNS:
        path = Path(weights_dir) / run / "best.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != committed[run]:
            raise SystemExit(f"{run}: best.pt differs from the committed SHA-256")
        model = CustomCNN() if run.startswith("C") else resnet18(pretrained=False)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"], strict=True)
        local = [(name, state_dict_sha256(m)) for _, name, m in cascade(model.eval())]
        remote = [(s["block"], s["state_sha256"]) for s in job[run]]
        all_equal &= local == remote
        runs[run] = [{"step": k, "block": n, "sha256": h, "equal_to_job": (n, h) == r}
                     for k, ((n, h), r) in enumerate(zip(local, remote), start=1)]
        if len(local) != len(remote):
            all_equal = False
        print(run, "equal" if local == remote else "DIFFERENT")
    record = {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__), "device": "cpu",
              "code_commit": code_commit(), "all_equal": all_equal, "runs": runs}
    Path(out_path).write_text(json.dumps(record, indent=2) + "\n")
    print("ALL EQUAL" if all_equal else "DIFFERENCES FOUND")


if __name__ == "__main__":
    main(*sys.argv[1:3])
