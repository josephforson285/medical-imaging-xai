"""Learning-rate choice (protocol Section 4).

Per model, from its runs at {1e-4, 3e-4, 1e-3} (seed 100, augmentation off):
"the minimum validation loss reached over epochs; ties go to the smaller rate".

- A run's score is the minimum finite validation loss in its per-epoch log.
  It is recomputed from the log and must equal the best_val_loss that
  src/train.py recorded (two computations of the same number).
- Ties are exact equality: the protocol sets no tolerance, so none is added.
- A run with no finite validation loss (diverged) is listed but cannot be
  chosen. If no run of a model has a finite loss, no rate is chosen.
- No choice is made for a model if any of its runs is missing, has other
  settings, is unfinished, or has a log that disagrees with its record.
Reads run.json files only; never the test split.
"""

import math

LRS = (1e-4, 3e-4, 1e-3)
ARCHS = ("custom", "resnet_pretrained", "resnet_scratch")
SEED = 100
FINISHED = ("early_stopping", "max_epochs")


def run_score(run):
    """Minimum finite validation loss in the log, and its first epoch; (None, None) if none."""
    finite = [(e["val_loss"], e["epoch"]) for e in run["log"] if math.isfinite(e["val_loss"])]
    if not finite:
        return None, None
    best = min(loss for loss, _ in finite)
    return best, min(epoch for loss, epoch in finite if loss == best)


def run_problems(run, arch, lr):
    """Reasons a run cannot be used, as a list of strings (empty if none)."""
    s = run["settings"]
    expected = {"arch": arch, "lr": lr, "seed": SEED, "augment": False}
    problems = [f"setting {k}: {s.get(k)!r}, expected {v!r}" for k, v in expected.items()
                if s.get(k) != v]
    if run["stopped"] not in FINISHED:
        problems.append(f"not finished (stopped = {run['stopped']!r})")
    if [e["epoch"] for e in run["log"]] != list(range(len(run["log"]))):
        problems.append("log epochs are not 0, 1, 2, ...")
    score, epoch = run_score(run)
    if score is None:
        if run["best_epoch"] is not None:
            problems.append(f"no finite loss in the log, but best_epoch = {run['best_epoch']}")
    elif (score, epoch) != (run["best_val_loss"], run["best_epoch"]):
        problems.append(f"log minimum {score!r} at epoch {epoch} != recorded "
                        f"{run['best_val_loss']!r} at epoch {run['best_epoch']}")
    return problems


def choose(runs):
    """runs: {arch: {lr: run.json dict}}. Returns {arch: result}, where result has
    "chosen_lr" (None if no choice), "reason" when there is none, and per-rate
    "candidates" (score, best epoch, epochs logged, stop reason, problems)."""
    results = {}
    for arch in ARCHS:
        by_lr = runs.get(arch, {})
        res = results[arch] = {"chosen_lr": None, "candidates": {}}
        unexpected = sorted(set(by_lr) - set(LRS))
        missing = [lr for lr in LRS if lr not in by_lr]
        if unexpected or missing:
            res["reason"] = f"missing rates {missing}, unexpected rates {unexpected}"
            continue
        for lr in LRS:
            score, epoch = run_score(by_lr[lr])
            res["candidates"][lr] = {"min_val_loss": score, "best_epoch": epoch,
                                     "epochs_logged": len(by_lr[lr]["log"]),
                                     "stopped": by_lr[lr]["stopped"],
                                     "problems": run_problems(by_lr[lr], arch, lr)}
        if any(c["problems"] for c in res["candidates"].values()):
            res["reason"] = "a run has problems; no choice made"
            continue
        scored = [(c["min_val_loss"], lr) for lr, c in res["candidates"].items()
                  if c["min_val_loss"] is not None]
        if not scored:
            res["reason"] = "no run reached a finite validation loss"
            continue
        # lowest loss; on an exact tie the smaller rate (tuples compare loss, then lr)
        res["chosen_lr"] = min(scored)[1]
    return results
