"""Learning-rate choice (protocol Section 4; src/lr_choice.py).

Expected values are worked out by hand from the small logs below, not by the
code under test. The last test feeds a real run.json written by train_run, so
the format the choice reads is the one training writes.
"""

import copy
import json
import math

import pytest

from src.lr_choice import ARCHS, LRS, choose, run_problems, run_score
from src.train import train_run
from tests.test_train import fake_npz

NAN = float("nan")


def fake_run(arch, lr, losses, stopped="early_stopping", seed=100, augment=False):
    """A run.json as src/train.py writes it, with best_* set as EarlyStopping
    would: the first epoch with the strictly lowest finite loss."""
    best_loss, best_epoch = math.inf, None
    for epoch, loss in enumerate(losses):
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
    return {"settings": {"arch": arch, "lr": lr, "seed": seed, "augment": augment},
            "log": [{"epoch": i, "val_loss": v} for i, v in enumerate(losses)],
            "best_epoch": best_epoch, "best_val_loss": best_loss, "stopped": stopped}


def runs_for(losses_by_lr, arch="custom"):
    """All three models; `arch` gets the given losses, the others a plain winner at 3e-4."""
    plain = {1e-4: [0.5, 0.4], 3e-4: [0.5, 0.3], 1e-3: [0.5, 0.6]}
    return {a: {lr: fake_run(a, lr, (losses_by_lr if a == arch else plain)[lr]) for lr in LRS}
            for a in ARCHS}


# --- score of one run ---------------------------------------------------------------

def test_score_is_minimum_over_epochs_not_last():
    assert run_score(fake_run("custom", 1e-4, [0.6, 0.2, 0.5]))[0] == 0.2


def test_score_first_epoch_of_a_tie_within_a_run():
    assert run_score(fake_run("custom", 1e-4, [0.6, 0.2, 0.2]))[1] == 1


def test_score_ignores_non_finite_epochs():
    assert run_score(fake_run("custom", 1e-4, [NAN, 0.4, math.inf, 0.3, NAN])) == (0.3, 3)


def test_score_none_when_no_finite_loss():
    assert run_score(fake_run("custom", 1e-4, [NAN, NAN])) == (None, None)


# --- choice ---------------------------------------------------------------------------

def test_lowest_minimum_wins():
    res = choose(runs_for({1e-4: [0.5, 0.31], 3e-4: [0.5, 0.29], 1e-3: [0.5, 0.30]}))
    assert res["custom"]["chosen_lr"] == 3e-4
    assert res["custom"]["candidates"][3e-4]["min_val_loss"] == 0.29


def test_minimum_over_epochs_decides_not_final_epoch():
    # 1e-3 ends lowest (0.30 < 0.35) but 1e-4 reached the lowest value (0.25)
    res = choose(runs_for({1e-4: [0.25, 0.35], 3e-4: [0.5, 0.40], 1e-3: [0.5, 0.30]}))
    assert res["custom"]["chosen_lr"] == 1e-4


@pytest.mark.parametrize("losses, expected", [
    ({1e-4: [0.5], 3e-4: [0.2], 1e-3: [0.2]}, 3e-4),     # tie of the two larger rates
    ({1e-4: [0.2], 3e-4: [0.5], 1e-3: [0.2]}, 1e-4),     # tie of smallest and largest
    ({1e-4: [0.2], 3e-4: [0.2], 1e-3: [0.2]}, 1e-4),     # three-way tie
])
def test_exact_tie_goes_to_smaller_rate(losses, expected):
    assert choose(runs_for(losses))["custom"]["chosen_lr"] == expected


def test_no_tolerance_tiny_difference_is_not_a_tie():
    res = choose(runs_for({1e-4: [0.2 + 1e-12], 3e-4: [0.5], 1e-3: [0.2]}))
    assert res["custom"]["chosen_lr"] == 1e-3


def test_diverged_run_listed_but_not_chosen():
    res = choose(runs_for({1e-4: [0.5, 0.4], 3e-4: [0.5, 0.45], 1e-3: [NAN, NAN]}))
    assert res["custom"]["chosen_lr"] == 1e-4
    assert res["custom"]["candidates"][1e-3]["min_val_loss"] is None
    assert res["custom"]["candidates"][1e-3]["problems"] == []


def test_no_choice_when_every_run_diverged():
    res = choose(runs_for({lr: [NAN, NAN] for lr in LRS}))
    assert res["custom"]["chosen_lr"] is None
    assert "finite" in res["custom"]["reason"]


def test_models_are_chosen_independently():
    res = choose(runs_for({1e-4: [0.1], 3e-4: [0.5], 1e-3: [0.5]}, arch="resnet_scratch"))
    assert res["resnet_scratch"]["chosen_lr"] == 1e-4
    assert res["custom"]["chosen_lr"] == res["resnet_pretrained"]["chosen_lr"] == 3e-4


# --- refusals -------------------------------------------------------------------------

def test_missing_rate_gives_no_choice():
    runs = runs_for({1e-4: [0.1], 3e-4: [0.5], 1e-3: [0.5]})
    del runs["custom"][1e-4]
    res = choose(runs)
    assert res["custom"]["chosen_lr"] is None and "missing" in res["custom"]["reason"]


def test_missing_model_gives_no_choice_for_it_only():
    runs = runs_for({1e-4: [0.1], 3e-4: [0.5], 1e-3: [0.5]})
    del runs["resnet_pretrained"]
    res = choose(runs)
    assert res["resnet_pretrained"]["chosen_lr"] is None
    assert res["custom"]["chosen_lr"] == 1e-4


def test_unexpected_rate_gives_no_choice():
    runs = runs_for({1e-4: [0.1], 3e-4: [0.5], 1e-3: [0.5]})
    runs["custom"][1e-2] = fake_run("custom", 1e-2, [0.01])
    assert choose(runs)["custom"]["chosen_lr"] is None


@pytest.mark.parametrize("change, words", [
    (lambda r: r["settings"].update(seed=0), "seed"),
    (lambda r: r["settings"].update(augment=True), "augment"),
    (lambda r: r["settings"].update(lr=3e-4), "lr"),
    (lambda r: r["settings"].update(arch="resnet_scratch"), "arch"),
    (lambda r: r.update(stopped=None), "not finished"),
    (lambda r: r["log"][1].update(epoch=7), "log epochs"),
    (lambda r: r.update(best_val_loss=0.05), "recorded"),
    (lambda r: r.update(best_epoch=0), "recorded"),
])
def test_bad_run_blocks_the_choice(change, words):
    runs = runs_for({1e-4: [0.5, 0.1], 3e-4: [0.5, 0.4], 1e-3: [0.5, 0.4]})
    change(runs["custom"][1e-4])
    res = choose(runs)
    assert res["custom"]["chosen_lr"] is None
    assert any(words in p for p in res["custom"]["candidates"][1e-4]["problems"])


def test_diverged_run_with_a_recorded_best_epoch_is_a_problem():
    run = fake_run("custom", 1e-3, [NAN, NAN])
    run["best_epoch"] = 0
    assert run_problems(run, "custom", 1e-3)


def test_input_is_not_modified():
    runs = runs_for({1e-4: [0.5, 0.1], 3e-4: [0.5, 0.4], 1e-3: [NAN, 0.4]})
    before = copy.deepcopy(runs)
    choose(runs)
    assert json.dumps(runs, sort_keys=True) == json.dumps(before, sort_keys=True)


# --- the format train_run writes --------------------------------------------------------

def test_real_run_json_has_no_problems(tmp_path, monkeypatch):
    import src.train as train
    data = fake_npz(tmp_path / "fake.npz")
    monkeypatch.setattr(train, "BATCH_SIZE", 8)
    train_run(tmp_path / "run", data, "custom", augment=False, lr=1e-4, seed=100,
              device="cpu", max_epochs=2)
    run = json.loads((tmp_path / "run" / "run.json").read_text())   # as read from disk
    assert run_problems(run, "custom", 1e-4) == []
    assert run_score(run) == (run["best_val_loss"], run["best_epoch"])
