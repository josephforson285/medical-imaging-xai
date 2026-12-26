"""Grad-CAM job (protocol Section 8, amendment A8): maps of the seed-0 model of each configuration.

Order, each step only if the previous one passed:
  1. the bundled evaluation files (results/evaluation/logits.npz and
     analysis.json) have the SHA-256 recorded when they were committed;
  2. the full test suite; it must pass, with no skips other than the two
     cached-ImageNet-weights tests (this job has no internet and needs none);
     the CUDA Grad-CAM test therefore must run, and pass;
  3. the 5 seed-0 checkpoints (best.pt, output of job 09, a kernel source)
     are found once each, match results/confirmatory/weights_sha256.json, and
     their settings match their run names;
  4. thresholds (b) from analysis.json equal Youden refitted on the stored
     validation logits; the dataset labels equal the stored labels;
  5. validation logits of the 5 models (no gradients) equal the stored ones
     within LOGIT_ATOL; if any model fails, the job stops before any test
     image is passed through a model;
  6. Grad-CAM of the trained models on all test images; each image's class is
     the one predicted by its STORED logit at t_b (A8, Implementation). The
     job stops, writing no maps, if any recomputed logit lies on the other
     side of t_b or further than LOGIT_ATOL from the stored one;
  7. cascading randomisation (A8): blocks re-initialised on the CPU
     (src.gradcam.cascade), the model then moved to the GPU; maps with the
     class held fixed; each step's state_dict SHA-256 is recorded.
No summary number is computed here: scripts/analyse_gradcam.py does that.

Models are built without ImageNet weights and every parameter and buffer is
loaded from best.pt with strict=True (as job 10). Eval mode, no augmentation,
the normalisation used in training (src.data.build_datasets), batch 64 in
index order (the batches of the evaluation job), seed 0, deterministic mode
with its self-check (A4).

Output (OUT_DIR): gradcam.npz (test_labels; per run <run>_trained,
<run>_z, <run>_step<k>, <run>_z_step<k>: float32 7 x 7 maps and logits),
gradcam.json (environment, commit, checks), test_output.txt.

Locally (no /kaggle/input) it is a CPU dry run on fake data (224 x 224) with
fake checkpoints and fake evaluation files written by the dry run itself; the
real data and weights are never used locally. GRADCAM_TAMPER selects a
planted fault, each of which must stop the job at its step:
  hash   analysis.json changed after its hash was recorded (step 1)
  ckpt   one checkpoint changed after its hash was recorded (step 3)
  tb     one stored threshold (b) moved, its file hash updated (step 4)
  val    one stored validation logit moved by 1e-3, thresholds refitted (step 5)
  side   one stored test logit moved just across t_b (step 6, side)
  dz     one stored test logit moved by 2e-4, not across t_b (step 6, tolerance)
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
DRY = "/tmp/gradcam_dry"   # dry run inputs (fake data, fake checkpoints, fake evaluation files)
TAMPER = os.environ.get("GRADCAM_TAMPER")

# SHA-256 of the committed evaluation files (results/evaluation/, commits 3f329e2 and 8c40b9c)
LOGITS_SHA256 = "dd93cd24220099bcaa59a7f15c4ab474cf32ef39999958f415633dc9e9761ac9"
ANALYSIS_SHA256 = "980883195c89734b22fd21987c89e0e9934a83d567866f1f3d6b466c9f95c71d"

CONFIGS = {"C1": ("custom", False), "C2": ("custom", True),
           "R1": ("resnet_pretrained", False), "R2": ("resnet_pretrained", True),
           "S1": ("resnet_scratch", False)}
RUNS = [f"{c}_seed0" for c in CONFIGS]   # Section 8: the seed-0 model of each configuration
BATCH = 64
LOGIT_ATOL = 1e-4                         # A8, Implementation (Joseph, 2026-12-20)
ALLOWED_SKIP = "resnet18-f37072fd.pth not present"
DRY_ALLOWED_SKIP = "needs a CUDA GPU"     # the CUDA test, skipped only in the CPU dry run


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def write(out):
    out["last_update"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(os.path.join(OUT_DIR, "gradcam.json"), "w") as f:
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


# --- step 2: the test suite -----------------------------------------------------------

def suite_ok(returncode, stdout, allowed, max_skipped):
    """(ok, reason). Exit code 0; every skip matches one of `allowed`; at most max_skipped."""
    if returncode != 0:
        return False, f"pytest exit code {returncode}"
    skips = [line for line in stdout.splitlines() if line.startswith("SKIPPED")]
    bad = [line for line in skips if not any(a in line for a in allowed)]
    if bad:
        return False, f"unexpected skips: {bad}"
    n_skipped = sum(int(m.group(1)) for line in skips
                    for m in [re.match(r"SKIPPED \[(\d+)\]", line)] if m)
    if n_skipped > max_skipped:
        return False, f"{n_skipped} skipped, at most {max_skipped} allowed"
    reasons = [line.split(": ", 1)[-1] for line in skips]
    return True, f"passed; skipped {n_skipped}: {reasons}"


# --- step 3: checkpoints ---------------------------------------------------------------

def find_checkpoints(root):
    """{run: path of weights/<run>/best.pt under root}; each must be found exactly once."""
    paths = {}
    for r in RUNS:
        found = glob.glob(os.path.join(root, "**", "weights", r, "best.pt"), recursive=True)
        if len(found) != 1:
            raise RuntimeError(f"{r}: best.pt found {len(found)} times under {root}: {found}")
        paths[r] = found[0]
    return paths


def settings_problems(run, ck):
    config, seed = run.split("_seed")
    arch, augment = CONFIGS[config]
    s = ck["settings"]
    return [f"{run}: best.pt {k} = {s.get(k)!r}, expected {v!r}"
            for k, v in (("arch", arch), ("augment", augment), ("seed", int(seed))) if s.get(k) != v]


def build_model(arch):
    from src.models import CustomCNN, resnet18
    return CustomCNN() if arch == "custom" else resnet18(pretrained=False)


def load_model(run, path):
    """The run's model on the CPU, eval mode, all weights from best.pt (strict)."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(CONFIGS[run.split("_seed")[0]][0])
    model.load_state_dict(ck["model"], strict=True)
    return model.eval(), ck


# --- steps 5-7: logits and maps --------------------------------------------------------------

def logits_of(model, loader, device):
    """Logits (no gradients) in loader order as float32 numpy, and the labels seen."""
    import numpy as np
    import torch
    zs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            zs.append(model(x.to(device)).squeeze(1).float().cpu())
            ys.append(y)
    return torch.cat(zs).numpy().astype(np.float32), torch.cat(ys).numpy()


def maps_of(model, loader, positive, device):
    """Grad-CAM maps and logits in loader order; positive[i] (bool, index
    order) chooses z or -z for image i. Returns float32 numpy and the labels."""
    import numpy as np
    import torch
    from src.gradcam import gradcam
    maps, zs, ys, start = [], [], [], 0
    for x, y in loader:
        n = len(y)
        m, z = gradcam(model, x.to(device), torch.from_numpy(positive[start:start + n]))
        maps.append(m.float().cpu())
        zs.append(z.float().cpu())
        ys.append(y)
        start += n
    if start != len(positive):
        raise RuntimeError(f"loader gave {start} images, expected {len(positive)}")
    return (torch.cat(maps).numpy().astype(np.float32), torch.cat(zs).numpy().astype(np.float32),
            torch.cat(ys).numpy())


# --- setup ---------------------------------------------------------------------------------

def setup_kaggle():
    repo = "/tmp/repo"
    bundles = glob.glob("/kaggle/input/**/code-*.tar.gz", recursive=True)
    if bundles:
        with tarfile.open(bundles[0]) as tar:
            tar.extractall(repo, filter="data")
    else:  # Kaggle unpacks archives on upload
        found = glob.glob("/kaggle/input/**/src/gradcam.py", recursive=True)
        assert len(found) == 1, found
        shutil.copytree(os.path.dirname(os.path.dirname(found[0])), repo)
    os.makedirs(f"{repo}/data", exist_ok=True)
    for name in ("pneumoniamnist.npz", "pneumoniamnist_224.npz"):
        found = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
        assert len(found) == 1, (name, found)
        os.symlink(found[0], f"{repo}/data/{name}")
    with open(f"{repo}/results/confirmatory/weights_sha256.json") as f:
        hashes = {r: h for r, h in json.load(f)["files"].items() if r in RUNS}
    counts = json.load(open(f"{repo}/results/data_checks/split_counts.json"))["splits"]
    expected = {s: (counts[s]["size_224"]["counts"]["normal"], counts[s]["size_224"]["counts"]["pneumonia"])
                for s in ("val", "test")}
    ev = f"{repo}/results/evaluation"
    return dict(repo=repo, data=f"{repo}/data/pneumoniamnist_224.npz", weights_root="/kaggle/input",
                weight_hashes=hashes, logits=f"{ev}/logits.npz", analysis=f"{ev}/analysis.json",
                logits_sha256=LOGITS_SHA256, analysis_sha256=ANALYSIS_SHA256, expected_counts=expected)


def setup_dry():
    """Fake data at 224, fake seed-0 checkpoints, and fake evaluation files
    computed from those models by the evaluation job's own code path (no
    gradients, batch 64, index order); thresholds (b) by youden_threshold.
    All 15 runs are in the fake logits file, as in the real one."""
    import numpy as np
    import torch
    repo = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
    sys.path.insert(0, repo)
    from src.analysis import RUNS as ALL_RUNS
    from src.data import build_datasets, make_loader
    from src.metrics import youden_threshold
    from src.train import ARCHS

    shutil.rmtree(DRY, ignore_errors=True)
    os.makedirs(DRY)
    data = os.path.join(DRY, "fake.npz")
    rng = np.random.default_rng(0)
    arrays = {}
    for split, n in (("train", 8), ("val", 11), ("test", 13)):
        arrays[f"{split}_images"] = rng.integers(0, 256, (n, 224, 224), dtype=np.uint8)
        labels = rng.integers(0, 2, (n, 1), dtype=np.uint8)
        labels[:2, 0] = (0, 1)
        arrays[f"{split}_labels"] = labels
    np.savez(data, **arrays)
    y = {s: arrays[f"{s}_labels"][:, 0].astype(np.int64) for s in ("val", "test")}

    weight_hashes, stored = {}, {"val_labels": y["val"], "test_labels": y["test"]}
    for k, r in enumerate(RUNS):
        arch, augment = CONFIGS[r.split("_seed")[0]]
        torch.manual_seed(k)
        model = build_model(arch)
        with torch.no_grad():   # BatchNorm statistics away from 0 / 1, so eval mode is not trivial
            for m in model.modules():
                if isinstance(m, torch.nn.BatchNorm2d):
                    m.running_mean.uniform_(-0.1, 0.1)
                    m.running_var.uniform_(0.8, 1.2)
        model.eval()
        path = os.path.join(DRY, "weights", r, "best.pt")
        os.makedirs(os.path.dirname(path))
        torch.save({"epoch": 0, "val_loss": 0.0, "model": model.state_dict(),
                    "settings": {"arch": arch, "augment": augment, "seed": 0}}, path)
        weight_hashes[r] = sha256(path)
        ds = build_datasets(data, ARCHS[arch][0], False, splits=("val", "test"))
        for s in ("val", "test"):
            stored[f"{r}_{s}"], _ = logits_of(model, make_loader(ds[s], BATCH, shuffle=False, seed=0), "cpu")
    for r in ALL_RUNS:          # the seed-1 and seed-2 runs are not used here: any finite logits
        for s in ("val", "test"):
            stored.setdefault(f"{r}_{s}", rng.normal(0, 1, len(y[s])).astype(np.float32))

    if TAMPER == "val":         # stored validation logit off by 1e-3; thresholds refitted on it
        stored["R2_seed0_val"][3] += np.float32(1e-3)
    thresholds = {r: youden_threshold(y["val"], stored[f"{r}_val"].astype(np.float64))[0] for r in ALL_RUNS}
    if TAMPER in ("side", "dz"):
        r = "C2_seed0"
        z, t = stored[f"{r}_test"], thresholds[r]
        i = int(np.argmin(np.abs(z.astype(np.float64) - t)))
        before = float(z[i]) >= t
        if TAMPER == "side":    # just across t_b: the side check must stop it
            z[i] = np.float32(t - 1e-5) if before else np.float32(t + 1e-5)
            assert (float(z[i]) >= t) != before
        else:                   # 2e-4 further from t_b: same side, beyond the tolerance
            z[i] += np.float32(2e-4 if before else -2e-4)
            assert (float(z[i]) >= t) == before
    if TAMPER == "tb":
        thresholds["S1_seed0"] += 1e-6

    logits = os.path.join(DRY, "logits.npz")
    np.savez(logits, **stored)
    analysis = os.path.join(DRY, "analysis.json")
    with open(analysis, "w") as f:
        json.dump({"runs": {r: {"fitted_on_validation": {"threshold_b": t}} for r, t in thresholds.items()}}, f)
    logits_hash, analysis_hash = sha256(logits), sha256(analysis)
    if TAMPER == "hash":        # file changed after its hash was recorded
        with open(analysis, "a") as f:
            f.write(" ")
    if TAMPER == "ckpt":
        with open(os.path.join(DRY, "weights", "R1_seed0", "best.pt"), "ab") as f:
            f.write(b"\0")
    expected = {s: (int(np.sum(y[s] == 0)), int(np.sum(y[s] == 1))) for s in ("val", "test")}
    with open(os.path.join(DRY, "split_counts.json"), "w") as f:   # for scripts/analyse_gradcam.py
        json.dump({"splits": {s: {"size_224": {"counts": {"normal": n0, "pneumonia": n1}}}
                              for s, (n0, n1) in expected.items()}}, f)
    return dict(repo=repo, data=data, weights_root=DRY, weight_hashes=weight_hashes, logits=logits,
                analysis=analysis, logits_sha256=logits_hash, analysis_sha256=analysis_hash,
                expected_counts=expected)


# --- main ------------------------------------------------------------------------------------

def main():
    t_start = time.time()
    if not KAGGLE:
        shutil.rmtree(OUT_DIR, ignore_errors=True)   # a fresh dry run each time
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kaggle": KAGGLE, "tamper": TAMPER,
           "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"], "test_images_used": False}
    cfg = setup_kaggle() if KAGGLE else setup_dry()
    repo = cfg["repo"]
    commit_file = os.path.join(repo, "COMMIT")
    out["commit"] = open(commit_file).read().strip() if os.path.exists(commit_file) else None
    write(out)

    # 1. the bundled evaluation files
    got = {"logits": sha256(cfg["logits"]), "analysis": sha256(cfg["analysis"])}
    out["evaluation_files_sha256"] = got
    if got != {"logits": cfg["logits_sha256"], "analysis": cfg["analysis_sha256"]}:
        stop(out, f"evaluation files differ from the committed ones: {got}")

    # 2. test suite (this job reads no data before it passes; the suite's own data tests do)
    log("pytest")
    res = subprocess.run([sys.executable, "-m", "pytest", "-v", "-rA", "-W", "default",
                          "-p", "no:cacheprovider"], cwd=repo, capture_output=True, text=True)
    with open(os.path.join(OUT_DIR, "test_output.txt"), "w") as f:
        f.write(res.stdout + "\n--- stderr ---\n" + res.stderr)
    allowed = [ALLOWED_SKIP] if KAGGLE else [ALLOWED_SKIP, DRY_ALLOWED_SKIP]
    ok, why = suite_ok(res.returncode, res.stdout, allowed, 2 if KAGGLE else 4)
    out["pytest"] = {"exit_code": res.returncode, "last_line": (res.stdout.strip().splitlines() or [""])[-1],
                     "accepted": ok, "reason": why}
    log(out["pytest"]["last_line"], "->", why)
    if not ok:
        stop(out, f"test suite not accepted: {why}")

    # 3. checkpoints
    paths = find_checkpoints(cfg["weights_root"])
    problems = [f"{r}: sha256 {sha256(p)} != committed {cfg['weight_hashes'].get(r)}"
                for r, p in paths.items() if sha256(p) != cfg["weight_hashes"].get(r)]
    if set(cfg["weight_hashes"]) != set(RUNS):
        problems.append(f"hash file runs {sorted(cfg['weight_hashes'])} != {RUNS}")
    out["checkpoints"] = {"sha256_checked": len(paths), "problems": problems}
    if problems:
        stop(out, "checkpoint check failed")
    log(f"{len(paths)} checkpoints match the committed SHA-256")

    sys.path.insert(0, repo)
    import numpy as np
    import scipy
    import torch
    from src.analysis import load_logits
    from src.data import build_datasets, make_loader
    from src.gradcam import cascade, randomisation_blocks, side_changes, state_dict_sha256
    from src.gradcam_analysis import gradcam_keys
    from src.metrics import youden_threshold
    from src.repro import check_strict_mode, seed_everything, set_deterministic
    from src.train import ARCHS, environment

    device = "cuda" if KAGGLE else "cpu"
    seed_everything(0)
    set_deterministic()
    check_strict_mode(device)
    out["environment"] = environment()
    out["environment"]["scipy"] = str(scipy.__version__)
    for r in RUNS:     # settings of each checkpoint
        _, ck = load_model(r, paths[r])
        out["checkpoints"]["problems"] += settings_problems(r, ck)
    if out["checkpoints"]["problems"]:
        stop(out, "checkpoint settings differ from the run names")

    # 4. thresholds and labels (no image read by a model yet)
    y_val, y_test, stored = load_logits(cfg["logits"], cfg["expected_counts"])
    with open(cfg["analysis"]) as f:
        runs_json = json.load(f)["runs"]
    t_b = {r: runs_json[r]["fitted_on_validation"]["threshold_b"] for r in RUNS}
    refit = {r: youden_threshold(y_val, stored[r]["val"])[0] for r in RUNS}
    out["threshold_b"] = t_b
    if refit != t_b:
        stop(out, f"threshold (b) differs from Youden refitted on validation: {refit} vs {t_b}")
    pipelines = {r: ARCHS[CONFIGS[r.split("_seed")[0]][0]][0] for r in RUNS}
    datasets = {p: build_datasets(cfg["data"], p, False, splits=("val", "test")) for p in set(pipelines.values())}
    loaders = {p: {s: make_loader(d[s], BATCH, shuffle=False, seed=0) for s in d} for p, d in datasets.items()}
    for p, d in datasets.items():
        if not (np.array_equal(d["val"].labels.astype(np.int64), y_val)
                and np.array_equal(d["test"].labels.astype(np.int64), y_test)):
            stop(out, f"dataset labels ({p} pipeline) differ from the stored labels")
    out["label_counts"] = {s: [int(np.sum(y == 0)), int(np.sum(y == 1))]
                           for s, y in (("val", y_val), ("test", y_test))}
    write(out)

    # 5. validation logits, all 5 models, before any test image
    out["val_check"], problems = {}, []
    for r in RUNS:
        model, _ = load_model(r, paths[r])
        z, y = logits_of(model.to(device), loaders[pipelines[r]]["val"], device)
        d = float(np.abs(z.astype(np.float64) - stored[r]["val"]).max())
        out["val_check"][r] = {"max_abs_diff": d}
        if not np.array_equal(y.astype(np.int64), y_val):
            problems.append(f"{r}: validation labels out of order")
        if not d <= LOGIT_ATOL:
            problems.append(f"{r}: validation logits differ from the stored ones by up to {d}")
    out["val_check_problems"] = problems
    write(out)
    if problems:
        stop(out, "validation check failed; no test image was used")
    log("validation logits reproduced for all 5 models")

    # 6. trained maps; classes from the stored test logits
    out["test_images_used"] = True
    arrays, positive, out["trained_check"], problems = {"test_labels": y_test}, {}, {}, []
    for r in RUNS:
        t0 = time.time()
        positive[r] = stored[r]["test"] >= np.float64(t_b[r])      # float64, as cells() (A8)
        model, _ = load_model(r, paths[r])
        maps, z, y = maps_of(model.to(device), loaders[pipelines[r]]["test"], positive[r], device)
        if not np.array_equal(y.astype(np.int64), y_test):
            problems.append(f"{r}: test labels out of order")
        crossed = side_changes(stored[r]["test"], z, t_b[r])
        d = float(np.abs(z.astype(np.float64) - stored[r]["test"]).max())
        out["trained_check"][r] = {
            "max_abs_diff": d, "side_changes": crossed.tolist(),
            "min_distance_to_threshold": float(np.abs(stored[r]["test"] - t_b[r]).min()),
            "n_zero_maps": int((maps.reshape(len(maps), -1).max(axis=1) == 0).sum()),
            "seconds": round(time.time() - t0, 2)}
        if crossed.size:
            problems.append(f"{r}: recomputed logits on the other side of t_b at {crossed.tolist()}: "
                            f"stored {stored[r]['test'][crossed].tolist()}, new {z[crossed].tolist()}")
        elif not d <= LOGIT_ATOL:
            problems.append(f"{r}: recomputed test logits differ from the stored ones by up to {d}")
        arrays[f"{r}_trained"], arrays[f"{r}_z"] = maps, z
    out["trained_check_problems"] = problems
    write(out)
    if problems:
        stop(out, "trained-model check failed; no maps written")
    log("trained maps: classes and logits agree with the stored ones")

    # 7. cascading randomisation: re-initialised on the CPU, then moved (A8, Implementation)
    out["steps"] = {}
    for r in RUNS:
        model_cpu, _ = load_model(r, paths[r])
        names = [n for n, _ in randomisation_blocks(model_cpu)]
        out["steps"][r] = []
        for step, name, randomised in cascade(model_cpu):
            t0 = time.time()
            digest = state_dict_sha256(randomised)
            maps, z, _ = maps_of(randomised.to(device).eval(), loaders[pipelines[r]]["test"], positive[r], device)
            arrays[f"{r}_step{step}"], arrays[f"{r}_z_step{step}"] = maps, z
            out["steps"][r].append({"step": step, "block": name, "state_sha256": digest,
                                    "n_zero_maps": int((maps.reshape(len(maps), -1).max(axis=1) == 0).sum()),
                                    "n_nonfinite_maps": int((~np.isfinite(maps)).any(axis=(1, 2)).sum()),
                                    "seconds": round(time.time() - t0, 2)})
        if [s["block"] for s in out["steps"][r]] != names:
            stop(out, f"{r}: steps {out['steps'][r]} differ from the blocks {names}")
        write(out)
        log(f"{r}: {len(names)} randomisation steps")

    want = gradcam_keys({r: [s["block"] for s in out["steps"][r]] for r in RUNS})
    if set(arrays) != want:
        stop(out, f"output keys differ: missing {sorted(want - set(arrays))}, extra {sorted(set(arrays) - want)}")
    path = os.path.join(OUT_DIR, "gradcam.npz")
    np.savez(path, **arrays)
    out["gradcam_sha256"] = sha256(path)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out["elapsed_seconds"] = round(time.time() - t_start, 1)
    out["completed"] = True
    write(out)
    print("SUMMARY", json.dumps({"commit": out["commit"], "gpu": out["environment"]["gpu"],
                                 "pytest": out["pytest"]["reason"], "completed": True}))


if __name__ == "__main__":
    main()
