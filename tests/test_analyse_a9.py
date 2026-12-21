"""Tests for scripts/analyse_a9.py, checked by scripts/check_a9_analysis.py (independent of
src.agreement and src.a9_sheet) and by hand-worked cases. Simulated forms on a dry-run sheet
(fake images, temporary folders). Scripts are loaded by file path."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NEEDED = [ROOT / p for p in (
    "results/gradcam/gradcam.npz", "results/gradcam/summary.json", "results/evaluation/logits.npz",
    "results/evaluation/analysis.json", "results/data_checks/duplicates.json", "results/data_checks/md5.json",
    "docs/a9_rater_instructions.md", "scripts/make_a9_sheet.py", "scripts/check_a9_sheet.py",
    "scripts/analyse_a9.py", "scripts/check_a9_analysis.py", "scripts/a9_check_form.py")]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="committed results not present")
QS = ("marker", "device")


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sheet(tmp_path_factory):
    with np.load(ROOT / "results/evaluation/logits.npz") as d:
        y = d["test_labels"]
    d = tmp_path_factory.mktemp("a9")
    rng = np.random.default_rng(12)
    np.savez(d / "fake.npz", test_images=rng.integers(0, 256, (624, 224, 224), dtype=np.uint8),
             test_labels=y.reshape(-1, 1).astype(np.uint8))
    load("make_a9_sheet").main(["--out", str(d / "sheet"), "--key", str(d / "key.json"),
                                "--manifest", str(d / "manifest.json"), "--data", str(d / "fake.npz"), "--dry-run"])
    return d


def rows():
    return [(p, k, q) for p, n in ((1, 80), (2, 131)) for k in range(1, n + 1) for q in QS]


def write_form(path, answer):
    """answer(part, item, question) -> str."""
    text = "part,item,question,answer\n" + "".join(f"{p},{k},{q},{answer(p, k, q)}\n" for p, k, q in rows())
    path.write_text(text)
    return [str(path), hashlib.sha256(text.encode()).hexdigest()]


def random_answers(seed, p=(0.12, 0.83, 0.05), copy_of=None, agree=0.8):
    rng = np.random.default_rng(seed)
    own = dict(zip(rows(), rng.choice(["yes", "no", "unclear"], len(rows()), p=p)))
    if copy_of is not None:
        keep = dict(zip(rows(), rng.random(len(rows())) < agree))
        own = {r: (copy_of[r] if keep[r] else own[r]) for r in rows()}
    return own


def run(sheet, out, forms, extra=()):
    argv = ["--key", str(sheet / "key.json"), "--manifest", str(sheet / "manifest.json"), "--out", str(out), "--dry-run"]
    for name, (path, h) in forms.items():
        argv += ["--form", name, path, h]
    load("analyse_a9").main(argv + list(extra))
    return json.loads((out / "agreement.json").read_text())


def independent(sheet, out, forms):
    return load("check_a9_analysis").check(out, sheet / "key.json", sheet / "manifest.json",
                                           [(n, p) for n, (p, _) in forms.items()], allow_dry_run=True)


def test_two_raters_agree_with_the_independent_check(sheet, tmp_path):
    a = random_answers(1)
    b = random_answers(2, copy_of=a)
    forms = {"joseph": write_form(tmp_path / "j.csv", lambda *r: a[r]), "claude": write_form(tmp_path / "c.csv", lambda *r: b[r])}
    res = run(sheet, tmp_path / "out", forms)
    assert independent(sheet, tmp_path / "out", forms) == []
    assert list(res["pairs"]) == ["joseph|claude"] and res["raters"] == ["joseph", "claude"]
    assert sum(res["part2_by_model_cell"][r][c]["n_maps"] for r in res["part2_by_model_cell"]
               for c in res["part2_by_model_cell"][r]) == 131


def test_undefined_kappa_and_undefined_resamples(sheet, tmp_path):
    key = json.loads((sheet / "key.json").read_text())
    special = key["part2"][0]["test_index"]                      # one X-ray; all its maps answered "yes"
    items = {e["item"] for e in key["part2"] if e["test_index"] == special}

    def ans(p, k, q):
        if q == "device" and p == 2:
            return "yes" if k in items else "no"
        return "no" if q == "device" else ("yes" if k % 3 == 0 else "no")

    forms = {"joseph": write_form(tmp_path / "j.csv", ans), "claude": write_form(tmp_path / "c.csv", ans)}
    res = run(sheet, tmp_path / "out", forms)
    assert independent(sheet, tmp_path / "out", forms) == []
    p1 = res["pairs"]["joseph|claude"]["part1"]["device"]        # both all "no": p_e = 1
    assert p1["kappa"] is None and p1["kappa_interval"] is None and p1["p_o"] == 1.0
    assert p1["boot_kappa_undefined"] == 2000 and p1["p_o_interval"] == [1.0, 1.0]
    p2 = res["pairs"]["joseph|claude"]["part2"]["device"]        # defined (two categories), kappa 1
    pos = sorted(e["test_index"] for e in key["part1"]).index(special)
    idx = np.random.default_rng(20261223).integers(0, 80, (2000, 80))
    assert p2["kappa"] == 1.0 and p2["boot_kappa_undefined"] == int((~(idx == pos).any(axis=1)).sum())
    assert 0 < p2["boot_kappa_undefined"] < 2000 and p2["kappa_interval"] == [1.0, 1.0]
    assert p2["table"] == [[len(items), 0, 0], [0, 131 - len(items), 0], [0, 0, 0]]


def test_identical_forms_both_yes_equals_yes_counts(sheet, tmp_path):
    a = random_answers(5)
    forms = {"joseph": write_form(tmp_path / "j.csv", lambda *r: a[r]), "claude": write_form(tmp_path / "c.csv", lambda *r: a[r])}
    res = run(sheet, tmp_path / "out", forms)
    for p in ("part1", "part2"):
        for q in QS:
            v = res["pairs"]["joseph|claude"][p][q]
            assert v["p_o"] == 1.0 and v["kappa"] == 1.0
    for cells in res["part2_by_model_cell"].values():
        for c in cells.values():
            for q in QS:
                assert c["both_yes"]["joseph|claude"][q] == c["answers"]["joseph"][q]["yes"]


def test_three_raters_give_three_pairs_and_one_rater_none(sheet, tmp_path):
    a = random_answers(6)
    forms = {n: write_form(tmp_path / f"{n}.csv", lambda *r, s=s: random_answers(s, copy_of=a)[r])
             for n, s in (("joseph", 7), ("claude", 8), ("radiologist_1", 9))}
    res = run(sheet, tmp_path / "out3", forms)
    assert list(res["pairs"]) == ["joseph|claude", "joseph|radiologist_1", "claude|radiologist_1"]
    assert independent(sheet, tmp_path / "out3", forms) == []
    one = {"joseph": forms["joseph"]}
    res1 = run(sheet, tmp_path / "out1", one)
    assert res1["pairs"] == {} and independent(sheet, tmp_path / "out1", one) == []


REASONS = {"form_sha": "recorded", "invalid_form": "invalid form", "key_changed": "key SHA-256",
           "key_rehashed": "rebuilt", "names": "rater names", "duplicate_names": "rater names", "overwrite": "exists",
           "not_dry": "commit|dry run"}


@pytest.mark.parametrize("case", list(REASONS))
def test_refusals(sheet, tmp_path, case):
    a = random_answers(10)
    good = write_form(tmp_path / "j.csv", lambda *r: a[r])
    forms = {"joseph": good, "claude": write_form(tmp_path / "c.csv", lambda *r: a[r])}
    key, manifest, extra = sheet / "key.json", sheet / "manifest.json", []
    if case == "form_sha":
        forms["claude"] = [forms["claude"][0], "0" * 64]
    elif case == "invalid_form":
        lines = (tmp_path / "c.csv").read_text().split("\n")
        lines[1] = "1,1,marker,Yes"                              # not spelled as the instructions say
        bad = tmp_path / "bad.csv"
        bad.write_text("\n".join(lines))
        forms["claude"] = [str(bad), hashlib.sha256(bad.read_bytes()).hexdigest()]
    elif case in ("key_changed", "key_rehashed"):
        k = json.loads(key.read_text())
        k["part2"][0], k["part2"][1] = k["part2"][1], k["part2"][0]
        key = tmp_path / "key.json"
        key.write_text(json.dumps(k))
        if case == "key_rehashed":                 # hash consistent, mapping wrong: only the rebuilt key finds it
            m = json.loads(manifest.read_text())
            m["key_sha256"] = hashlib.sha256(key.read_bytes()).hexdigest()
            manifest = tmp_path / "manifest.json"
            manifest.write_text(json.dumps(m))
    elif case == "names":
        forms = {"Joseph": good}
    elif case == "duplicate_names":
        extra = ["--form", "joseph", *good]
    elif case == "overwrite":
        (tmp_path / "out").mkdir()
        (tmp_path / "out/per_map.csv").write_text("x")
    argv = ["--key", str(key), "--manifest", str(manifest), "--out", str(tmp_path / "out")]
    argv += [] if case == "not_dry" else ["--dry-run"]
    for name, (path, h) in forms.items():
        argv += ["--form", name, path, h]
    with pytest.raises(SystemExit, match=REASONS[case]):
        load("analyse_a9").main(argv + extra)
    assert not (tmp_path / "out/agreement.json").exists()


def test_dry_run_manifest_refused_even_from_a_clean_tree(sheet, tmp_path):
    a = random_answers(11)
    analyse = load("analyse_a9")
    analyse.code_commit = lambda: "0" * 40
    with pytest.raises(SystemExit, match="dry run"):
        analyse.main(["--key", str(sheet / "key.json"), "--manifest", str(sheet / "manifest.json"),
                      "--out", str(tmp_path / "out"), "--form", "joseph", *write_form(tmp_path / "j.csv", lambda *r: a[r])])
