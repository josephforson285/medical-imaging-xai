"""Confirmatory runs (protocol Sections 3-4): 5 configurations x 3 seeds = 15 runs.

Configurations (protocol Section 3; src/train.py CONFIGS): C1 custom CNN, C2 custom
CNN with augmentation, R1 ResNet18 ImageNet weights, R2 the same with augmentation,
S1 ResNet18 from scratch. Seeds 0, 1, 2 (Section 4, settled 2026-12-20). Learning
rate per model as chosen from the learning-rate runs (protocol Section 10 record,
results/lr_runs/lr_choice.json): custom 3e-4, ResNet18 pretrained 3e-4, ResNet18
from scratch 1e-3; the same rate for both augmentation settings. Settings as A6.
The test split is never read (train_run loads train and val only); the test
evaluation is a separate step after all 15 runs.

Order: seed 0 for all five configurations, then seed 1, then seed 2, so that a
stop for time leaves complete seeds.

Each run is a separate process with one GPU visible (D17). Run directories are
kept outside the job output; the output holds
  confirmatory.json       one record per run, rewritten after every run
  runs/<name>.json        run.json of each run (settings, sessions, per-epoch log)
  weights/<name>/best.pt  selected weights (lowest validation loss) of each finished run
  resume/<name>/          checkpoint.pt and best.pt of runs not finished
  test_output.txt         full pytest suite (the two cached-weights tests skip: the
                          suite runs before any run downloads the weights)

Time budget, continuation in a later job and the resume rule: as in
kaggle/08_lr_runs/lr_runs.py (stop after the current epoch once BUDGET_SECONDS have
passed; list this job as a kernel source of the next; same torch, torchvision,
CUDA, cuDNN, GPU and code commit, A6).

Locally (no /kaggle/input) it runs a CPU dry run on a small fake data file with
2 epochs per run, without the pretrained model (its download needs internet), and
first checks the learning rates against results/lr_runs/lr_choice.json.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

KAGGLE = os.path.isdir("/kaggle/input")
HERE = os.path.abspath(__file__)
OUT_DIR = "/kaggle/working" if KAGGLE else os.path.join(os.path.dirname(HERE), "dry_run")
RUNS = "/tmp/confirmatory_runs"  # run directories (checkpoints) stay out of the job output

# protocol Section 3 (as src/train.py CONFIGS): configuration -> (architecture, augmentation)
CONFIGS = {"C1": ("custom", False), "C2": ("custom", True),
           "R1": ("resnet_pretrained", False), "R2": ("resnet_pretrained", True),
           "S1": ("resnet_scratch", False)}
RUN_CONFIGS = ("C1", "C2", "R1", "R2", "S1") if KAGGLE else ("C1", "C2", "S1")
SEEDS = (0, 1, 2)
# chosen in the learning-rate runs (protocol Section 10 record); checked in the dry run
LR = {"custom": 3e-4, "resnet_pretrained": 3e-4, "resnet_scratch": 1e-3}
MAX_EPOCHS = 100 if KAGGLE else 2
# Kaggle's session limit is unverified (secondary sources: about 12 h). Worst case
# without early stopping, from the D17 timings: about 6.6 h (6 custom runs x 100 x
# 14.6 s + 9 ResNet18 runs x 100 x 16.6 s, including validation).
BUDGET_SECONDS = float(os.environ.get("JOB_BUDGET_SECONDS", 8 * 3600))
PAUSED = 75                       # exit code of a run stopped by the time budget
# where an earlier job's output is looked for (a kernel source); JOB_RESTORE_ROOT is for local tests
RESTORE_ROOT = os.environ.get("JOB_RESTORE_ROOT", "/kaggle/input" if KAGGLE else None)


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def run_name(config, seed):
    return f"{config}_seed{seed}"


# --- child: one training session -------------------------------------------------

def child(repo, data, arch, augment, lr, seed, run_dir, deadline):
    sys.path.insert(0, repo)
    import src.train as train

    if not KAGGLE:
        train.BATCH_SIZE = 8      # dry run on the small fake file

    def on_epoch(entry):
        # called after the epoch's checkpoint is written, so stopping here loses nothing
        if time.time() > deadline:
            sys.exit(PAUSED)

    train.train_run(run_dir, data, arch, augment=augment, lr=lr, seed=seed,
                    device="cuda" if KAGGLE else "cpu", max_epochs=MAX_EPOCHS,
                    on_epoch=on_epoch)


def session(repo, data, arch, augment, lr, seed, run_dir, deadline):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"     # one GPU per run (D17)
    t0 = time.time()
    proc = subprocess.run([sys.executable, HERE, "child", repo, data, arch, str(augment),
                           repr(lr), str(seed), run_dir, repr(deadline)],
                          capture_output=True, text=True, env=env)
    r = {"returncode": proc.returncode, "seconds": round(time.time() - t0, 1)}
    if proc.returncode not in (0, PAUSED):
        r["stderr_tail"] = proc.stderr[-1500:]
    return r


# --- records ------------------------------------------------------------------------

def read_run(run_dir):
    path = os.path.join(run_dir, "run.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def summarise(run):
    """The fields of run.json worth listing; None if the run has not started."""
    if run is None:
        return None
    return {"stopped": run["stopped"], "epochs_logged": len(run["log"]),
            "best_epoch": run["best_epoch"], "best_val_loss": run["best_val_loss"],
            "start_epochs": [s["start_epoch"] for s in run["sessions"]],
            "train_seconds": round(sum(e["train_seconds"] for e in run["log"]), 1),
            "val_seconds": round(sum(e["val_seconds"] for e in run["log"]), 1)}


def check_finished(run, arch, augment, lr, seed):
    """Problems with a finished run, as a list of strings (empty if none)."""
    s = run["settings"]
    expected = {"arch": arch, "lr": lr, "seed": seed, "augment": augment,
                "max_epochs": MAX_EPOCHS, "patience": 10, "batch_size": 64 if KAGGLE else 8,
                "num_workers": 0, "data_file": "pneumoniamnist_224.npz" if KAGGLE else "fake.npz"}
    problems = [f"setting {k}: {s.get(k)!r} != {v!r}" for k, v in expected.items()
                if s.get(k) != v]
    if run["stopped"] not in ("early_stopping", "max_epochs"):
        problems.append(f"stopped = {run['stopped']!r}")
    if run["stopped"] == "max_epochs" and len(run["log"]) != MAX_EPOCHS:
        problems.append(f"{len(run['log'])} epochs logged, max_epochs = {MAX_EPOCHS}")
    if [e["epoch"] for e in run["log"]] != list(range(len(run["log"]))):
        problems.append("epoch numbers in the log are not 0, 1, 2, ...")
    return problems


def check_best(run, run_dir):
    """Problems with best.pt of a finished run: it must hold the run's best epoch
    and the validation loss recorded for it."""
    import torch
    best = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=True)
    problems = []
    if best["epoch"] != run["best_epoch"] or best["val_loss"] != run["best_val_loss"]:
        problems.append(f"best.pt epoch {best['epoch']} loss {best['val_loss']!r} != run "
                        f"{run['best_epoch']} {run['best_val_loss']!r}")
    if best["settings"] != run["settings"]:
        problems.append("best.pt settings differ from run.json")
    return problems


def export(name, run_dir):
    """Copy what the job output keeps: run.json always; best.pt of a finished run;
    checkpoints of an unfinished run (for a later job)."""
    run = read_run(run_dir)
    if run is None:
        return
    os.makedirs(os.path.join(OUT_DIR, "runs"), exist_ok=True)
    shutil.copy(os.path.join(run_dir, "run.json"), os.path.join(OUT_DIR, "runs", f"{name}.json"))
    keep = os.path.join(OUT_DIR, "resume", name)
    shutil.rmtree(keep, ignore_errors=True)
    if run["stopped"] is not None:
        os.makedirs(os.path.join(OUT_DIR, "weights", name), exist_ok=True)
        shutil.copy(os.path.join(run_dir, "best.pt"), os.path.join(OUT_DIR, "weights", name, "best.pt"))
    else:
        os.makedirs(keep)
        for f in ("checkpoint.pt", "best.pt"):
            if os.path.exists(os.path.join(run_dir, f)):
                shutil.copy(os.path.join(run_dir, f), keep)


def restore(search_root, names):
    """Copy checkpoints of unfinished runs from an earlier job's output (a kernel
    source) into RUNS. Returns {name: source folder}. A name found twice is an error."""
    restored = {}
    for name in names:
        found = glob.glob(os.path.join(search_root, "**", "resume", name, "checkpoint.pt"),
                          recursive=True)
        if len(found) > 1:
            raise RuntimeError(f"{name}: checkpoint found in several places: {found}")
        if found:
            src = os.path.dirname(found[0])
            dst = os.path.join(RUNS, name)
            os.makedirs(dst, exist_ok=True)
            for f in ("checkpoint.pt", "best.pt"):
                if os.path.exists(os.path.join(src, f)):
                    shutil.copy(os.path.join(src, f), dst)
            restored[name] = src
    return restored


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


def check_lr_choice():
    """Dry run only: LR must equal the committed choice (results/lr_runs/lr_choice.json)."""
    repo = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
    with open(os.path.join(repo, "results/lr_runs/lr_choice.json")) as f:
        chosen = {a: m["chosen_lr"] for a, m in json.load(f)["models"].items()}
    assert chosen == LR, (chosen, LR)
    assert all(CONFIGS[c][0] in LR for c in CONFIGS)
    log("learning rates match results/lr_runs/lr_choice.json:", LR)


def main():
    import torch
    import torchvision

    t_start = time.time()
    deadline = t_start + BUDGET_SECONDS
    # checkpoints already in RUNS (a rerun on the same machine) are kept; otherwise start empty
    os.makedirs(RUNS, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kaggle": KAGGLE,
           "python": sys.version.split()[0], "torch": torch.__version__,
           "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "settings": {"configs": {c: CONFIGS[c] for c in RUN_CONFIGS}, "seeds": SEEDS,
                        "lr": LR, "max_epochs": MAX_EPOCHS, "budget_seconds": BUDGET_SECONDS,
                        "cuda_visible_devices": "0"}}
    if not KAGGLE:
        check_lr_choice()
    repo, data = setup_repo()
    commit_file = os.path.join(repo, "COMMIT")
    out["commit"] = open(commit_file).read().strip() if os.path.exists(commit_file) else None

    plan = [(c, s) for s in SEEDS for c in RUN_CONFIGS]      # seed-major order
    names = [run_name(c, s) for c, s in plan]
    out["restored"] = restore(RESTORE_ROOT, names) if RESTORE_ROOT else {}
    log("restored:", sorted(out["restored"]))

    if KAGGLE and not out["restored"]:      # the suite once per fresh start, not per continuation
        log("pytest")
        res = subprocess.run([sys.executable, "-m", "pytest", "-v", "-rA", "-W", "default",
                              "-p", "no:cacheprovider"], cwd=repo, capture_output=True, text=True)
        with open(os.path.join(OUT_DIR, "test_output.txt"), "w") as f:
            f.write(res.stdout + "\n--- stderr ---\n" + res.stderr)
        out["pytest_exit_code"] = res.returncode
        out["pytest_last_line"] = res.stdout.strip().splitlines()[-1]
        log(out["pytest_last_line"])

    out["runs"] = {}
    for config, seed in plan:
        arch, augment = CONFIGS[config]
        lr = LR[arch]
        name = run_name(config, seed)
        run_dir = os.path.join(RUNS, name)
        rec = out["runs"][name] = {"config": config, "arch": arch, "augment": augment,
                                   "lr": lr, "seed": seed}
        existing = read_run(run_dir)
        if existing is not None and existing["stopped"] is not None:
            rec["status"] = "finished_earlier"
        elif time.time() > deadline:
            rec["status"] = "not_started" if existing is None else "paused"
        else:
            try:
                rec["session"] = session(repo, data, arch, augment, lr, seed, run_dir, deadline)
            except Exception as e:  # record and go on, so the result file is always written
                rec["session"] = {"error": f"{type(e).__name__}: {e}"[:2000]}
            code = rec["session"].get("returncode")
            run = read_run(run_dir)
            if code == 0 and run is not None and run["stopped"] is not None:
                rec["status"] = "finished"
            elif code == PAUSED:
                rec["status"] = "paused"
            else:
                rec["status"] = "failed"
        run = read_run(run_dir)
        rec["summary"] = summarise(run)
        if rec["status"] in ("finished", "finished_earlier"):
            rec["problems"] = (check_finished(run, arch, augment, lr, seed)
                           + check_best(run, run_dir))
        export(name, run_dir)
        log(name, rec["status"], rec["summary"])
        out["last_update"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with open(os.path.join(OUT_DIR, "confirmatory.json"), "w") as f:
            json.dump(out, f, indent=2)

    out["all_finished"] = all(r["status"] in ("finished", "finished_earlier")
                              and not r["problems"] for r in out["runs"].values())
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out["elapsed_seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(OUT_DIR, "confirmatory.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("SUMMARY", json.dumps({"torch": out["torch"], "gpu": out["gpu"], "commit": out["commit"],
                                 "all_finished": out["all_finished"],
                                 "status": {n: r["status"] for n, r in out["runs"].items()}}))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        _, _, repo, data, arch, augment, lr, seed, run_dir, deadline = sys.argv
        assert augment in ("True", "False"), augment
        child(repo, data, arch, augment == "True", float(lr), int(seed), run_dir, float(deadline))
    else:
        main()
