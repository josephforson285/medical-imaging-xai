"""Amendment A4 check on Kaggle: full test suite, then GPU determinism.

Development run, not a result: trains on the training split only, for a few
hundred steps; no validation or test images pass through a model.

Parts (each training run is a separate process, so flags and environment
cannot leak between runs):
1. Full pytest suite.
2. Negative control (run after part 3): the old pooling (AdaptiveAvgPool2d) under strict mode
   must raise RuntimeError on the GPU (torch docstring), showing that strict
   mode is active and catches what A4 is about.
3. Main check: per model, two identical runs (A4 pooling, strict mode, same
   seed) must give bit-identical weights, buffers and losses.
4. Baseline, for information: per model, two identical runs with the old
   pooling and without strict mode (cuDNN deterministic only). If they differ,
   the comparison in part 3 is shown able to detect differences.

Settings as protocol Section 4 and D17: batch 64, BCEWithLogitsLoss, AdamW
(lr 1e-4, weight decay 0.01), num_workers 0, one GPU, augmentation on, seed 0.
ResNet18 with random weights (no internet; same operations as pretrained).
Locally (no /kaggle/input) it runs a short CPU dry run.
Writes /kaggle/working/determinism.json and test_output.txt.
"""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

KAGGLE = os.path.isdir("/kaggle/input")
HERE = os.path.abspath(__file__)
STEPS = 150 if KAGGLE else 3
OUT_DIR = "/kaggle/working" if KAGGLE else os.path.join(os.path.dirname(HERE), "dry_run")
TMP = "/tmp/determinism"


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


# --- one training run (child process) ----------------------------------------

def train_once(repo, data, model_name, pooling, strict, path):
    sys.path.insert(0, repo)
    import torch
    import torch.nn as nn
    from src.data import build_datasets, make_loader
    from src.models import CustomCNN, resnet18
    from src.repro import seed_everything, set_deterministic

    result = {"model": model_name, "pooling": pooling, "strict": strict, "steps": STEPS,
              "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    seed_everything(0)
    if strict:
        set_deterministic()
    else:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = "custom" if model_name == "custom" else "resnet"
    train = build_datasets(data, pipeline, augment=True)["train"]
    loader = make_loader(train, 64, shuffle=True, seed=0, num_workers=0)
    model = CustomCNN() if model_name == "custom" else resnet18(pretrained=False)
    if pooling == "adaptive":  # the pre-A4 pooling
        if model_name == "custom":
            model.pool = nn.AdaptiveAvgPool2d(1)
        else:
            model.avgpool = nn.AdaptiveAvgPool2d(1)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    losses, step = [], 0
    try:
        while step < STEPS:
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                loss = loss_fn(model(x).squeeze(1), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.item())
                step += 1
                if step == STEPS:
                    break
        torch.save({"state": model.state_dict(), "losses": losses}, path)
        result.update(ok=True, final_loss=losses[-1])
    except RuntimeError as e:
        result.update(ok=False, error=str(e)[:2000], steps_done=step)
    print("RESULT " + json.dumps(result), flush=True)


def child(repo, data, model_name, pooling, strict, tag, extra_env=None):
    path = os.path.join(TMP, f"{tag}.pt")
    env = dict(os.environ)
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    env.update(extra_env or {})
    t0 = time.time()
    proc = subprocess.run([sys.executable, HERE, "child", repo, data, model_name, pooling,
                           str(int(strict)), path], capture_output=True, text=True, env=env)
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    if not lines:
        return {"ok": False, "error": "no result; exit code %d; stderr tail: %s"
                % (proc.returncode, proc.stderr[-2000:]), "tag": tag}
    r = json.loads(lines[-1][len("RESULT "):])
    r.update(tag=tag, path=path, seconds=round(time.time() - t0, 1))
    log(tag, "ok" if r["ok"] else "ERROR: " + r["error"][:200])
    return r


def compare(path_a, path_b):
    import torch
    a, b = torch.load(path_a), torch.load(path_b)
    differing, max_diff = [], 0.0
    for k in a["state"]:
        ta, tb = a["state"][k], b["state"][k]
        if not torch.equal(ta, tb):
            differing.append(k)
            if ta.is_floating_point():
                max_diff = max(max_diff, (ta - tb).abs().max().item())
    return {"tensors": len(a["state"]), "tensors_differing": len(differing),
            "first_differing": differing[:5], "max_abs_diff": max_diff,
            "losses_identical": a["losses"] == b["losses"],
            "bit_identical": not differing and a["losses"] == b["losses"]}


def pair(repo, data, model_name, pooling, strict, label, extra_env=None):
    runs = [child(repo, data, model_name, pooling, strict, f"{label}_{i}", extra_env)
            for i in (1, 2)]
    out = {"runs": runs}
    if all(r["ok"] for r in runs):
        out["comparison"] = compare(runs[0]["path"], runs[1]["path"])
        log(label, out["comparison"])
    return out


# --- orchestrator -------------------------------------------------------------

def main():
    import torch
    import torchvision

    out = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kaggle": KAGGLE,
           "python": sys.version.split()[0], "torch": torch.__version__,
           "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    try:
        out["driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        out["driver"] = None
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    if KAGGLE:
        repo = "/tmp/repo"
        bundles = glob.glob("/kaggle/input/**/code-*.tar.gz", recursive=True)
        if bundles:
            with tarfile.open(bundles[0]) as tar:
                tar.extractall(repo, filter="data")
        else:  # Kaggle unpacks archives on upload
            found = glob.glob("/kaggle/input/**/src/data.py", recursive=True)
            assert len(found) == 1, found
            shutil.copytree(os.path.dirname(os.path.dirname(found[0])), repo)
        os.makedirs(f"{repo}/data", exist_ok=True)
        for name in ("pneumoniamnist.npz", "pneumoniamnist_224.npz"):
            found = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
            assert len(found) == 1, (name, found)
            os.symlink(found[0], f"{repo}/data/{name}")
    else:
        repo = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
    commit_file = os.path.join(repo, "COMMIT")
    out["commit"] = open(commit_file).read().strip() if os.path.exists(commit_file) else None
    data = os.path.join(repo, "data/pneumoniamnist_224.npz")
    out["settings"] = {"steps": STEPS, "batch_size": 64, "lr": 1e-4, "weight_decay": 0.01,
                       "num_workers": 0, "augment": True, "seed": 0}

    # 1. test suite
    if KAGGLE:
        log("pytest")
        res = subprocess.run([sys.executable, "-m", "pytest", "-v", "-rA", "-W", "default",
                              "-p", "no:cacheprovider"], cwd=repo, capture_output=True, text=True)
        with open(os.path.join(OUT_DIR, "test_output.txt"), "w") as f:
            f.write(res.stdout + "\n--- stderr ---\n" + res.stderr)
        out["pytest_exit_code"] = res.returncode
        out["pytest_last_line"] = res.stdout.strip().splitlines()[-1]
        log(out["pytest_last_line"])

    # 3. main check; a cuBLAS requirement is taken from torch's own error message
    out["main"], extra_env = {}, None
    for model_name in ("custom", "resnet"):
        log("main", model_name)
        p = pair(repo, data, model_name, "a4", True, f"main_{model_name}", extra_env)
        errors = " ".join(r.get("error", "") for r in p["runs"])
        m = re.search(r"CUBLAS_WORKSPACE_CONFIG=(:\d+:\d+)", errors)
        if m and extra_env is None:
            extra_env = {"CUBLAS_WORKSPACE_CONFIG": m.group(1)}
            out["cublas_retry"] = {"reason": errors[:2000], "value": m.group(1)}
            log("retry with", extra_env)
            p = pair(repo, data, model_name, "a4", True, f"main_{model_name}_cublas", extra_env)
        out["main"][model_name] = p

    # 2. negative control (after part 3, with the same cuBLAS setting, so that
    # only the pooling can cause the error)
    log("negative control")
    neg = child(repo, data, "custom", "adaptive", True, "negative", extra_env)
    neg["error_names_adaptive_avg_pool2d"] = "adaptive_avg_pool2d" in neg.get("error", "")
    neg.pop("path", None)
    out["negative_control"] = neg

    # 4. baseline
    out["baseline"] = {}
    for model_name in ("custom", "resnet"):
        log("baseline", model_name)
        out["baseline"][model_name] = pair(repo, data, model_name, "adaptive", False,
                                           f"base_{model_name}")

    for section in ("main", "baseline"):
        for p in out[section].values():
            for r in p["runs"]:
                r.pop("path", None)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(os.path.join(OUT_DIR, "determinism.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("SUMMARY", json.dumps({k: out[k] for k in ("torch", "gpu", "commit")}))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        _, _, repo, data, model_name, pooling, strict, path = sys.argv
        train_once(repo, data, model_name, pooling, strict == "1", path)
    else:
        main()
