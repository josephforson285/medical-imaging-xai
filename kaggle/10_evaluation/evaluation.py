"""Evaluation job (protocol Sections 5-7, amendment A7, step 2): the single use of the test set.

Order, each step only if the previous one passed:
  1. the full test suite; it must pass, with no skips other than the two
     cached-ImageNet-weights tests (this job has no internet and needs none);
  2. the 15 selected checkpoints (best.pt, output of job 09, a kernel source)
     are found and checked against results/confirmatory/weights_sha256.json,
     and each file's settings must match its run name;
  3. validation logits of all 15 models; for each, the validation loss
     recomputed from them must equal the val_loss stored in best.pt during
     training. This checks weights, architecture and normalisation on
     validation only; if any model fails, the job stops before any test
     image is passed through a model;
  4. test logits of all 15 models;
  5. inference timing on random inputs (src/timing.py, A7).
No metric is computed here: scripts/analyse.py does that from logits.npz.

Models are built without ImageNet weights (resnet18(pretrained=False),
CustomCNN()) and every parameter and buffer is then loaded from best.pt
with strict=True, so no download is needed. Eval mode, no gradients, no
augmentation, the normalisation used in training (src/data.build_datasets),
batch 64 in index order, seed 0, deterministic mode with its self-check (A4).

Output (OUT_DIR): logits.npz (val_labels, test_labels, <run>_val, <run>_test),
gpu_timing.json, evaluation.json (environment, commit, suite, checks),
test_output.txt.

Locally (no /kaggle/input) it is a CPU dry run on a small fake data file with
fake checkpoints written by the dry run itself; the real data and the real
weights are never used locally. EVAL_TAMPER=1 changes one fake checkpoint
after its hash is recorded (step 2 must stop the job); EVAL_TAMPER=2 changes
one stored validation loss by 0.1 % and its hash with it (step 3 must stop
the job before any test image is used).
"""

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")   # one GPU (D17); before torch is imported

KAGGLE = os.path.isdir("/kaggle/input")
HERE = os.path.abspath(__file__)
OUT_DIR = "/kaggle/working" if KAGGLE else os.path.join(os.path.dirname(HERE), "dry_run")
DRY = "/tmp/evaluation_dry"   # dry run inputs (fake data, fake checkpoints)

CONFIGS = {"C1": ("custom", False), "C2": ("custom", True),
           "R1": ("resnet_pretrained", False), "R2": ("resnet_pretrained", True),
           "S1": ("resnet_scratch", False)}
SEEDS = (0, 1, 2)
RUNS = [f"{c}_seed{s}" for c in CONFIGS for s in SEEDS]
BATCH = 64
VAL_LOSS_RTOL = 1e-5      # recomputed vs stored validation loss (float32 sums vs float64 mean)
ALLOWED_SKIP = "resnet18-f37072fd.pth not present"


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def write(out):
    out["last_update"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(os.path.join(OUT_DIR, "evaluation.json"), "w") as f:
        json.dump(out, f, indent=2)


def stop(out, reason):
    out["stopped"] = reason
    write(out)
    log("STOPPED:", reason)
    sys.exit(1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --- step 1: the test suite ---------------------------------------------------------

def suite_ok(returncode, stdout):
    """(ok, reason). Exit code 0, and every skip is a cached-ImageNet-weights test."""
    if returncode != 0:
        return False, f"pytest exit code {returncode}"
    skips = [line for line in stdout.splitlines() if line.startswith("SKIPPED")]
    bad = [line for line in skips if ALLOWED_SKIP not in line]
    if bad:
        return False, f"unexpected skips: {bad}"
    n_skipped = sum(int(m.group(1)) for line in skips
                    for m in [re.match(r"SKIPPED \[(\d+)\]", line)] if m)
    if n_skipped > 2:
        return False, f"{n_skipped} skipped, at most the 2 cached-weights tests allowed"
    return True, f"passed; skipped {n_skipped} (cached ImageNet weights)"


# --- step 2: checkpoints ---------------------------------------------------------------

def find_checkpoints(root):
    """{run: path of weights/<run>/best.pt under root}; each must be found exactly once."""
    paths = {}
    for r in RUNS:
        found = glob.glob(os.path.join(root, "**", "weights", r, "best.pt"), recursive=True)
        if len(found) != 1:
            raise RuntimeError(f"{r}: best.pt found {len(found)} times under {root}: {found}")
        paths[r] = found[0]
    return paths


def check_checkpoints(paths, expected):
    """Problems: SHA-256 differs from the committed hash, or the set of runs differs."""
    problems = []
    if set(expected) != set(RUNS):
        problems.append(f"hash file runs {sorted(expected)} != {RUNS}")
    for r, p in paths.items():
        got = sha256(p)
        if got != expected.get(r):
            problems.append(f"{r}: sha256 {got} != committed {expected.get(r)}")
    return problems


def settings_problems(run, ck):
    config, seed = run.split("_seed")
    arch, augment = CONFIGS[config]
    s = ck["settings"]
    return [f"{run}: best.pt {k} = {s.get(k)!r}, expected {v!r}"
            for k, v in (("arch", arch), ("augment", augment), ("seed", int(seed))) if s.get(k) != v]


# --- steps 3-4: logits -------------------------------------------------------------------

def build_model(arch):
    from src.models import CustomCNN, resnet18
    return CustomCNN() if arch == "custom" else resnet18(pretrained=False)


def load_model(run, path, device):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    arch = CONFIGS[run.split("_seed")[0]][0]
    model = build_model(arch)
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval(), ck


def logits_of(model, loader, device):
    """Logits in loader order (index order), as float32 numpy, and the labels seen."""
    import numpy as np
    import torch
    zs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            zs.append(model(x.to(device)).squeeze(1).float().cpu())
            ys.append(y)
    return torch.cat(zs).numpy().astype(np.float32), torch.cat(ys).numpy()


# --- setup ---------------------------------------------------------------------------------

def setup_kaggle():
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
    with open(f"{repo}/results/confirmatory/weights_sha256.json") as f:
        hashes = json.load(f)["files"]
    return repo, f"{repo}/data/pneumoniamnist_224.npz", "/kaggle/input", hashes


def setup_dry():
    """Fake data (train, val, test) and fake checkpoints whose stored val_loss is
    computed by the training code (src.train.validation_loss), as in training."""
    import numpy as np
    import torch
    repo = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
    sys.path.insert(0, repo)
    from src.data import build_datasets, make_loader
    from src.train import ARCHS, validation_loss

    shutil.rmtree(DRY, ignore_errors=True)
    os.makedirs(DRY)
    data = os.path.join(DRY, "fake.npz")
    rng = np.random.default_rng(0)
    arrays = {}
    for split, n in (("train", 20), ("val", 9), ("test", 11)):
        arrays[f"{split}_images"] = rng.integers(0, 256, (n, 64, 64), dtype=np.uint8)
        labels = rng.integers(0, 2, (n, 1), dtype=np.uint8)
        labels[:2, 0] = (0, 1)
        arrays[f"{split}_labels"] = labels
    np.savez(data, **arrays)
    hashes = {}
    for k, r in enumerate(RUNS):
        arch, augment = CONFIGS[r.split("_seed")[0]]
        torch.manual_seed(k)
        model = build_model(arch).eval()
        val = build_datasets(data, ARCHS[arch][0], False, splits=("val",))["val"]
        loss = validation_loss(model, make_loader(val, BATCH, shuffle=False, seed=0), "cpu")
        path = os.path.join(DRY, "weights", r, "best.pt")
        os.makedirs(os.path.dirname(path))
        torch.save({"epoch": 0, "val_loss": loss, "model": model.state_dict(),
                    "settings": {"arch": arch, "augment": augment, "seed": int(r[-1])}}, path)
        hashes[r] = sha256(path)
    if os.environ.get("EVAL_TAMPER") == "1":      # file changed after its hash: step 2 stops
        with open(os.path.join(DRY, "weights", "R2_seed1", "best.pt"), "ab") as f:
            f.write(b"\0")
    if os.environ.get("EVAL_TAMPER") == "2":      # stored loss off by 0.1 %, hash updated: step 3 stops
        path = os.path.join(DRY, "weights", "C2_seed2", "best.pt")
        ck = torch.load(path, weights_only=True)
        ck["val_loss"] *= 1.001
        torch.save(ck, path)
        hashes["C2_seed2"] = sha256(path)
    return repo, data, DRY, hashes


# --- main ------------------------------------------------------------------------------------

def main():
    t_start = time.time()
    if not KAGGLE:
        shutil.rmtree(OUT_DIR, ignore_errors=True)   # a fresh dry run each time
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kaggle": KAGGLE,
           "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"]}
    repo, data, weights_root, hashes = setup_kaggle() if KAGGLE else setup_dry()
    commit_file = os.path.join(repo, "COMMIT")
    out["commit"] = open(commit_file).read().strip() if os.path.exists(commit_file) else None
    write(out)

    # 1. test suite (this job reads no data before it passes; the suite's own data tests do)
    log("pytest")
    res = subprocess.run([sys.executable, "-m", "pytest", "-v", "-rA", "-W", "default",
                          "-p", "no:cacheprovider"], cwd=repo, capture_output=True, text=True)
    with open(os.path.join(OUT_DIR, "test_output.txt"), "w") as f:
        f.write(res.stdout + "\n--- stderr ---\n" + res.stderr)
    ok, why = suite_ok(res.returncode, res.stdout)
    out["pytest"] = {"exit_code": res.returncode, "last_line": (res.stdout.strip().splitlines() or [""])[-1],
                     "accepted": ok, "reason": why}
    log(out["pytest"]["last_line"], "->", why)
    if not ok:
        stop(out, f"test suite not accepted: {why}")

    # 2. checkpoints
    paths = find_checkpoints(weights_root)
    problems = check_checkpoints(paths, hashes)
    out["checkpoints"] = {"sha256_checked": len(paths), "problems": problems}
    if problems:
        stop(out, "checkpoint check failed")
    log("15 checkpoints match the committed SHA-256")

    sys.path.insert(0, repo)
    import numpy as np
    import torch
    import torchvision
    from src.data import build_datasets, make_loader
    from src.metrics import nll
    from src.repro import check_strict_mode, seed_everything, set_deterministic
    from src.timing import timing_record
    from src.train import ARCHS, environment

    device = "cuda" if KAGGLE else "cpu"
    seed_everything(0)
    set_deterministic()
    check_strict_mode(device)
    out["environment"] = environment()
    out["environment"]["torchvision"] = str(torchvision.__version__)

    pipelines = {r: ARCHS[CONFIGS[r.split("_seed")[0]][0]][0] for r in RUNS}
    datasets = {p: build_datasets(data, p, False, splits=("val", "test")) for p in set(pipelines.values())}
    loaders = {p: {s: make_loader(d[s], BATCH, shuffle=False, seed=0) for s in d} for p, d in datasets.items()}
    labels = {}
    for split in ("val", "test"):
        ys = {p: datasets[p][split].labels for p in datasets}
        first = next(iter(ys.values()))
        assert all(np.array_equal(first, y) for y in ys.values()), "labels differ between pipelines"
        labels[split] = first.astype(np.int64)
    out["label_counts"] = {s: [int(np.sum(y == 0)), int(np.sum(y == 1))] for s, y in labels.items()}

    # 3. validation logits and the stored-loss check, all 15 before any test image
    arrays = {"val_labels": labels["val"], "test_labels": labels["test"]}
    out["val_check"] = {}
    problems = []
    for r in RUNS:
        model, ck = load_model(r, paths[r], device)
        problems += settings_problems(r, ck)
        z, y = logits_of(model, loaders[pipelines[r]]["val"], device)
        if not np.array_equal(y.astype(np.int64), labels["val"]):
            problems.append(f"{r}: validation labels out of order")
        recomputed = nll(labels["val"], z)
        rel = abs(recomputed - ck["val_loss"]) / ck["val_loss"]
        out["val_check"][r] = {"stored": ck["val_loss"], "recomputed": recomputed, "rel_diff": rel}
        if not rel <= VAL_LOSS_RTOL:
            problems.append(f"{r}: recomputed validation loss {recomputed} vs stored {ck['val_loss']}")
        arrays[f"{r}_val"] = z
    out["val_check_problems"] = problems
    write(out)
    if problems:
        stop(out, "validation check failed; no test image was used")
    log("validation losses reproduced for all 15 models")

    # 4. test logits
    for r in RUNS:
        model, _ = load_model(r, paths[r], device)
        z, y = logits_of(model, loaders[pipelines[r]]["test"], device)
        if not np.array_equal(y.astype(np.int64), labels["test"]):
            stop(out, f"{r}: test labels out of order")
        arrays[f"{r}_test"] = z
    np.savez(os.path.join(OUT_DIR, "logits.npz"), **arrays)
    out["logits_sha256"] = sha256(os.path.join(OUT_DIR, "logits.npz"))
    write(out)
    log("logits written")

    # 5. timing (random inputs; fresh models, the computation does not depend on the weights)
    env = {k: out["environment"].get(k) for k in ("gpu", "gpu_count", "driver", "torch", "cuda", "cudnn")}
    env.update({"device": device, "deterministic": torch.are_deterministic_algorithms_enabled(),
                "cudnn_benchmark": torch.backends.cudnn.benchmark, "threads": torch.get_num_threads()})
    timing = timing_record({"custom": build_model("custom"), "resnet18": build_model("resnet_scratch")},
                           device, env)
    with open(os.path.join(OUT_DIR, "gpu_timing.json" if KAGGLE else "cpu_timing_dry.json"), "w") as f:
        json.dump(timing, f, indent=2)

    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out["elapsed_seconds"] = round(time.time() - t_start, 1)
    out["completed"] = True
    write(out)
    print("SUMMARY", json.dumps({"commit": out["commit"], "gpu": out["environment"]["gpu"],
                                 "pytest": out["pytest"]["reason"], "completed": True}))


if __name__ == "__main__":
    main()
