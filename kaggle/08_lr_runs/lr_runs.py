"""Learning-rate runs (protocol Section 4): 3 models x 3 learning rates.

One run per (model, learning rate): learning rate in {1e-4, 3e-4, 1e-3}, seed 100,
augmentation off, settings as A6 (100 epochs maximum, early stopping with
patience 10). Validation split only; the test split is never read
(train_run loads train and val only). The runs are reported in an appendix; the
learning rate is chosen from them by scripts/choose_lr.py, not here.

Each run is a separate process with one GPU visible (D17). Run directories are
kept outside the job output (checkpoints are large); the output holds
  lr_runs.json            one record per run, rewritten after every run
  runs/<name>.json        run.json of each run (settings, sessions, per-epoch log)
  resume/<name>/          checkpoint.pt and best.pt of runs not finished
  test_output.txt         full pytest suite (correction 2026-12-20: the two tests of the cached
                          ImageNet weights still skip, since the suite runs before any run
                          downloads the weights; this line first said they would run)

Time budget: no run starts, and a running one stops after its current epoch (its
checkpoint is already written), once BUDGET_SECONDS since the start have passed.
Unfinished runs continue in a later job: list this job as a kernel source of the
next one; resume/<name>/ is then restored before anything runs. A resume needs
the same torch, torchvision, CUDA, cuDNN, GPU and code commit (A6), so do not
push new code to the code dataset in between.

Locally (no /kaggle/input) it runs a CPU dry run on a small fake data file with
2 epochs per run and without the pretrained model (its download needs internet).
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
RUNS = "/tmp/lr_runs"             # run directories (checkpoints) stay out of the job output

LRS = (1e-4, 3e-4, 1e-3)          # protocol Section 4
ARCHS = ("custom", "resnet_scratch", "resnet_pretrained") if KAGGLE else ("custom", "resnet_scratch")
SEED = 100
AUGMENT = False
MAX_EPOCHS = 100 if KAGGLE else 2
# [assumption] Kaggle's session limit is not checked yet; the worst case is about 4 h
# (9 runs x 100 epochs x about 16 s, D17). Set from the real limit before the job runs.
BUDGET_SECONDS = float(os.environ.get("LR_BUDGET_SECONDS", 8 * 3600))
PAUSED = 75                       # exit code of a run stopped by the time budget
# where an earlier job's output is looked for (a kernel source); LR_RESTORE_ROOT is for local tests
RESTORE_ROOT = os.environ.get("LR_RESTORE_ROOT", "/kaggle/input" if KAGGLE else None)


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def run_name(arch, lr):
    return f"{arch}_lr{lr:g}"


# --- child: one training session -------------------------------------------------

def child(repo, data, arch, lr, run_dir, deadline):
    sys.path.insert(0, repo)
    import src.train as train

    if not KAGGLE:
        train.BATCH_SIZE = 8      # dry run on the small fake file

    def on_epoch(entry):
        # called after the epoch's checkpoint is written, so stopping here loses nothing
        if time.time() > deadline:
            sys.exit(PAUSED)

    train.train_run(run_dir, data, arch, augment=AUGMENT, lr=lr, seed=SEED,
                    device="cuda" if KAGGLE else "cpu", max_epochs=MAX_EPOCHS,
                    on_epoch=on_epoch)


def session(repo, data, arch, lr, run_dir, deadline):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"     # one GPU per run (D17)
    t0 = time.time()
    proc = subprocess.run([sys.executable, HERE, "child", repo, data, arch, repr(lr),
                           run_dir, repr(deadline)],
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


def check_finished(run, arch, lr):
    """Problems with a finished run, as a list of strings (empty if none)."""
    s = run["settings"]
    expected = {"arch": arch, "lr": lr, "seed": SEED, "augment": AUGMENT,
                "max_epochs": MAX_EPOCHS, "num_workers": 0}
    problems = [f"setting {k}: {s.get(k)!r} != {v!r}" for k, v in expected.items()
                if s.get(k) != v]
    if run["stopped"] not in ("early_stopping", "max_epochs"):
        problems.append(f"stopped = {run['stopped']!r}")
    if run["stopped"] == "max_epochs" and len(run["log"]) != MAX_EPOCHS:
        problems.append(f"{len(run['log'])} epochs logged, max_epochs = {MAX_EPOCHS}")
    if [e["epoch"] for e in run["log"]] != list(range(len(run["log"]))):
        problems.append("epoch numbers in the log are not 0, 1, 2, ...")
    return problems


def export(name, run_dir):
    """Copy what the job output keeps: run.json always, checkpoints only if unfinished."""
    run = read_run(run_dir)
    if run is None:
        return
    os.makedirs(os.path.join(OUT_DIR, "runs"), exist_ok=True)
    shutil.copy(os.path.join(run_dir, "run.json"), os.path.join(OUT_DIR, "runs", f"{name}.json"))
    keep = os.path.join(OUT_DIR, "resume", name)
    shutil.rmtree(keep, ignore_errors=True)
    if run["stopped"] is None:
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
           "settings": {"lrs": LRS, "archs": ARCHS, "seed": SEED, "augment": AUGMENT,
                        "max_epochs": MAX_EPOCHS, "budget_seconds": BUDGET_SECONDS,
                        "cuda_visible_devices": "0"}}
    repo, data = setup_repo()
    commit_file = os.path.join(repo, "COMMIT")
    out["commit"] = open(commit_file).read().strip() if os.path.exists(commit_file) else None

    names = [run_name(a, lr) for a in ARCHS for lr in LRS]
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
    for arch in ARCHS:
        for lr in LRS:
            name = run_name(arch, lr)
            run_dir = os.path.join(RUNS, name)
            rec = out["runs"][name] = {"arch": arch, "lr": lr}
            existing = read_run(run_dir)
            if existing is not None and existing["stopped"] is not None:
                rec["status"] = "finished_earlier"
            elif time.time() > deadline:
                rec["status"] = "not_started" if existing is None else "paused"
            else:
                try:
                    rec["session"] = session(repo, data, arch, lr, run_dir, deadline)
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
                rec["problems"] = check_finished(run, arch, lr)
            export(name, run_dir)
            log(name, rec["status"], rec["summary"])
            out["last_update"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            with open(os.path.join(OUT_DIR, "lr_runs.json"), "w") as f:
                json.dump(out, f, indent=2)

    out["all_finished"] = all(r["status"] in ("finished", "finished_earlier")
                              and not r["problems"] for r in out["runs"].values())
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out["elapsed_seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(OUT_DIR, "lr_runs.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("SUMMARY", json.dumps({"torch": out["torch"], "gpu": out["gpu"], "commit": out["commit"],
                                 "all_finished": out["all_finished"],
                                 "status": {n: r["status"] for n, r in out["runs"].items()}}))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        _, _, repo, data, arch, lr, run_dir, deadline = sys.argv
        child(repo, data, arch, float(lr), run_dir, float(deadline))
    else:
        main()
