"""A6 resume check on the GPU (Kaggle): does a run that is killed and resumed
continue exactly as an uninterrupted run, with src/train.py on CUDA?

Development run, not a result: 3 epochs on the training split, validation loss
after each; the test split is never read (train_run reads train and val only).
Settings as A6 except max_epochs = 3 (the schedule keeps T_max = 100).

Per model (custom CNN and ResNet18 from scratch, both with augmentation on, so
the random states matter; ResNet18 pretrained needs internet, D18, and runs the
same operations), each run a separate process with one GPU visible (D17):
  A  uninterrupted, 3 epochs (reference).
  B  killed with SIGKILL during epoch 1 (after epoch 0's checkpoint), then
     resumed in a new process to the end. Must equal A in every checkpoint and
     best.pt value except timings and session records.
  C  as B, but the resume does not restore the random states (negative
     control): must differ from A, showing the comparison can fail.
Parts: 1. full pytest suite; 2. the runs above.
Writes /kaggle/working/resume_check.json, test_output.txt and the run.json files.
Locally (no /kaggle/input) it runs a CPU dry run on a small fake data file.
"""

import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time

KAGGLE = os.path.isdir("/kaggle/input")
HERE = os.path.abspath(__file__)
OUT_DIR = "/kaggle/working" if KAGGLE else os.path.join(os.path.dirname(HERE), "dry_run")
RUNS = "/tmp/resume_check"        # checkpoints stay out of the job output
EPOCHS = 3
KILL_EPOCH = 0                    # kill after this epoch's checkpoint ...
KILL_DELAY = 5.0 if KAGGLE else 0.0   # ... this many seconds into the next epoch
                                      # (an epoch takes about 14-16 s on a T4, D17)
MODELS = ("custom", "resnet_scratch")


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


# --- child: one training session -------------------------------------------------

def child(repo, data, arch, run_dir, mode):
    """mode: full | kill | resume | resume_no_rng"""
    sys.path.insert(0, repo)
    import src.train as train

    if not KAGGLE:
        train.BATCH_SIZE = 8      # dry run on the small fake file
    if mode == "resume_no_rng":
        train.set_rng_state = lambda state: None

    def on_epoch(entry):
        if mode != "kill" or entry["epoch"] != KILL_EPOCH:
            return
        if KILL_DELAY == 0:
            os.kill(os.getpid(), signal.SIGKILL)
        threading.Timer(KILL_DELAY, os.kill, (os.getpid(), signal.SIGKILL)).start()

    device = "cuda" if KAGGLE else "cpu"
    train.train_run(run_dir, data, arch, augment=True, lr=1e-3, seed=0, device=device,
                    max_epochs=EPOCHS, on_epoch=on_epoch)


def session(repo, data, arch, run_dir, mode):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"     # one GPU per run (D17)
    t0 = time.time()
    proc = subprocess.run([sys.executable, HERE, "child", repo, data, arch, run_dir, mode],
                          capture_output=True, text=True, env=env)
    r = {"mode": mode, "returncode": proc.returncode, "seconds": round(time.time() - t0, 1)}
    if proc.returncode != 0:
        r["stderr_tail"] = proc.stderr[-1500:]
    log(arch, os.path.basename(run_dir), mode, "exit", proc.returncode)
    return r


# --- comparison -------------------------------------------------------------------

SKIP = {"sessions", "train_seconds", "val_seconds"}


def differences(a, b, path=""):
    """Paths where two loaded checkpoints differ (tensors compared exactly)."""
    import torch
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        same = (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
                and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b))
        return [] if same else [path]
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return [path + " (keys)"]
        return [d for k in a if k not in SKIP for d in differences(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [path + " (length)"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}[{i}]")]
    return [] if a == b else [path]


def compare(dir_a, dir_b):
    import torch
    out = {}
    for name in ("checkpoint.pt", "best.pt"):
        a = torch.load(os.path.join(dir_a, name), map_location="cpu", weights_only=True)
        b = torch.load(os.path.join(dir_b, name), map_location="cpu", weights_only=True)
        d = differences(a, b)
        out[name] = {"identical": not d, "n_differences": len(d), "first": d[:8]}
    out["identical"] = all(out[n]["identical"] for n in ("checkpoint.pt", "best.pt"))
    return out


def checkpoint_epoch(run_dir):
    import torch
    path = os.path.join(run_dir, "checkpoint.pt")
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location="cpu", weights_only=True)["epoch"]


# --- orchestrator -------------------------------------------------------------------

def setup_repo():
    if not KAGGLE:
        import numpy as np
        repo = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
        data = os.path.join(RUNS, "fake.npz")
        rng = np.random.default_rng(0)
        np.savez(data,
                 train_images=rng.integers(0, 256, (20, 64, 64), dtype=np.uint8),
                 train_labels=rng.integers(0, 2, (20, 1), dtype=np.uint8),
                 val_images=rng.integers(0, 256, (7, 64, 64), dtype=np.uint8),
                 val_labels=rng.integers(0, 2, (7, 1), dtype=np.uint8))
        return repo, data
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
    return repo, os.path.join(repo, "data/pneumoniamnist_224.npz")


def check_model(m, repo, data, arch):
    """Runs A, B, C for one architecture and compares them; fills m as it goes,
    so a failure keeps the sessions' stderr."""
    dirs = {k: os.path.join(RUNS, f"{arch}_{k}") for k in "ABC"}
    m["expected_met"] = False
    m["A"] = [session(repo, data, arch, dirs["A"], "full")]
    for k, resume_mode in (("B", "resume"), ("C", "resume_no_rng")):
        kill = session(repo, data, arch, dirs[k], "kill")
        kill["checkpoint_epoch_after_kill"] = checkpoint_epoch(dirs[k])
        m[k] = [kill, session(repo, data, arch, dirs[k], resume_mode)]
    for k in "ABC":
        with open(os.path.join(dirs[k], "run.json")) as f:
            run = json.load(f)
        m[k + "_start_epochs"] = [s["start_epoch"] for s in run["sessions"]]
        m[k + "_epochs_logged"] = len(run["log"])
        shutil.copy(os.path.join(dirs[k], "run.json"),
                    os.path.join(OUT_DIR, f"run_{arch}_{k}.json"))
    m["B_vs_A"] = compare(dirs["A"], dirs["B"])
    m["C_vs_A"] = compare(dirs["A"], dirs["C"])
    m["expected_met"] = (
        m["A"][0]["returncode"] == 0
        and m["B"][0]["returncode"] == -signal.SIGKILL
        and m["B"][0]["checkpoint_epoch_after_kill"] == KILL_EPOCH
        and m["B"][1]["returncode"] == 0
        and m["C"][1]["returncode"] == 0
        and m["A_start_epochs"] == [0]
        and m["B_start_epochs"] == [0, KILL_EPOCH + 1]
        and m["A_epochs_logged"] == m["B_epochs_logged"] == EPOCHS
        and m["B_vs_A"]["identical"]
        and not m["C_vs_A"]["identical"])
    log(arch, "B vs A identical:", m["B_vs_A"]["identical"],
        "| C vs A identical:", m["C_vs_A"]["identical"], "| expected:", m["expected_met"])


def main():
    import torch
    import torchvision

    shutil.rmtree(RUNS, ignore_errors=True)
    os.makedirs(RUNS)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kaggle": KAGGLE,
           "python": sys.version.split()[0], "torch": torch.__version__,
           "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "settings": {"epochs": EPOCHS, "kill_epoch": KILL_EPOCH, "kill_delay_s": KILL_DELAY,
                        "augment": True, "lr": 1e-3, "seed": 0,
                        "cuda_visible_devices": "0"}}
    repo, data = setup_repo()
    commit_file = os.path.join(repo, "COMMIT")
    out["commit"] = open(commit_file).read().strip() if os.path.exists(commit_file) else None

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

    # 2. runs
    out["models"] = {}
    for arch in MODELS:
        m = out["models"][arch] = {}
        try:
            check_model(m, repo, data, arch)
        except Exception as e:  # record and go on, so the result file is always written
            m["error"] = f"{type(e).__name__}: {e}"[:2000]
            m["expected_met"] = False
            log(arch, "ERROR", e)

    out["expected_all_met"] = (all(m["expected_met"] for m in out["models"].values())
                               and out.get("pytest_exit_code", 0) == 0)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(os.path.join(OUT_DIR, "resume_check.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("SUMMARY", json.dumps({k: out[k] for k in ("torch", "gpu", "commit",
                                                     "expected_all_met")}))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        _, _, repo, data, arch, run_dir, mode = sys.argv
        child(repo, data, arch, run_dir, mode)
    else:
        main()
