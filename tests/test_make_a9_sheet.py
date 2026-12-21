"""Tests for scripts/make_a9_sheet.py, checked by scripts/check_a9_sheet.py (independent of
src.a9_sheet). Fake images with the real test labels; the stored maps are committed results.
Scripts are loaded by file path (a `scripts` package elsewhere could shadow ours)."""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NEEDED = [ROOT / p for p in (
    "results/gradcam/gradcam.npz", "results/gradcam/summary.json", "results/evaluation/logits.npz",
    "results/evaluation/analysis.json", "results/data_checks/duplicates.json", "results/data_checks/md5.json",
    "docs/a9_rater_instructions.md", "scripts/make_a9_sheet.py", "scripts/check_a9_sheet.py",
    "scripts/a9_check_form.py")]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="committed results not present")


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fake_data(tmp_path_factory):
    with np.load(ROOT / "results/evaluation/logits.npz") as d:
        y = d["test_labels"]
    path = tmp_path_factory.mktemp("data") / "fake.npz"
    rng = np.random.default_rng(11)
    np.savez(path, test_images=rng.integers(0, 256, (624, 224, 224), dtype=np.uint8),
             test_labels=y.reshape(-1, 1).astype(np.uint8))
    return path


@pytest.fixture(scope="module")
def dry(tmp_path_factory, fake_data):
    d = tmp_path_factory.mktemp("dry")
    load("make_a9_sheet").main(["--out", str(d / "sheet"), "--key", str(d / "private/key.json"),
                                "--manifest", str(d / "manifest.json"), "--data", str(fake_data), "--dry-run"])
    return d


def args(d, data, **over):
    a = {"--out": str(d / "sheet"), "--key": str(d / "key.json"), "--manifest": str(d / "manifest.json"),
         "--data": str(data)}
    a.update(over)
    return [x for k, v in a.items() for x in (k, v)]


def test_dry_run_passes_the_independent_check(dry, fake_data):
    check = load("check_a9_sheet").check
    assert check(dry / "sheet", dry / "private/key.json", dry / "manifest.json", fake_data, allow_dry_run=True) == []
    strict = check(dry / "sheet", dry / "private/key.json", dry / "manifest.json", fake_data)
    assert any("dry run" in p for p in strict)


def test_dry_run_writes_exactly_the_listed_files(dry):
    files = {str(p.relative_to(dry / "sheet")) for p in (dry / "sheet").rglob("*") if p.is_file()}
    assert len(files) == 211 + 4
    assert {"form_blank.csv", "rater_record.txt", "rater_instructions.md", "check_form.py"} <= files
    assert (dry / "private/key.json").exists() and not (dry / "sheet/key.json").exists()


def test_manifest_does_not_link_items_to_models_or_x_rays(dry):
    text = (dry / "manifest.json").read_text()
    for word in ('"run"', '"cell"', '"test_index"', '"TP"', '"FN"'):
        assert word not in text


@pytest.mark.parametrize("where", ["--out", "--key"])
def test_refuses_sheet_or_key_inside_the_repository(tmp_path, fake_data, where):
    inside = ROOT / "results" / "a9_should_not_exist"
    assert not inside.exists()
    try:
        with pytest.raises(SystemExit, match="inside the repository"):
            load("make_a9_sheet").main(args(tmp_path, fake_data, **{where: str(inside)}) + ["--dry-run"])
        assert not inside.exists()
    finally:                                   # if the guard were missing, leave nothing in the repository
        if inside.is_dir():
            shutil.rmtree(inside)
        elif inside.exists():
            inside.unlink()


def test_refuses_to_overwrite(tmp_path, fake_data):
    make = load("make_a9_sheet").main
    (tmp_path / "sheet").mkdir()
    (tmp_path / "sheet/x").write_text("x")
    with pytest.raises(SystemExit, match="not empty"):
        make(args(tmp_path, fake_data) + ["--dry-run"])
    (tmp_path / "sheet/x").unlink()
    for name in ("key.json", "manifest.json"):
        (tmp_path / name).write_text("{}")
        with pytest.raises(SystemExit, match="exists"):
            make(args(tmp_path, fake_data) + ["--dry-run"])
        (tmp_path / name).unlink()
    assert not any((tmp_path / "sheet").iterdir())


def test_real_run_refuses_fake_data_or_a_dirty_tree(tmp_path, fake_data):
    with pytest.raises(SystemExit, match="commit|MD5"):
        load("make_a9_sheet").main(args(tmp_path, fake_data))
    assert not (tmp_path / "sheet").exists() and not (tmp_path / "key.json").exists()


def test_real_run_from_a_clean_tree_still_refuses_fake_data(tmp_path, fake_data):
    make = load("make_a9_sheet")
    make.code_commit = lambda: "0" * 40                    # as if the tree were clean
    with pytest.raises(SystemExit, match="MD5"):
        make.main(args(tmp_path, fake_data))
    assert not (tmp_path / "sheet").exists()


def test_stops_if_displayed_indices_differ_from_summary(tmp_path, fake_data):
    make = load("make_a9_sheet")
    real = make.select_display
    make.select_display = lambda c: {**real(c), "FN": real(c)["FN"][:0]}
    with pytest.raises(SystemExit, match="displayed indices differ"):
        make.main(args(tmp_path, fake_data) + ["--dry-run"])


def test_stops_before_writing_if_r_measures_differ_from_a9(tmp_path, fake_data):
    make = load("make_a9_sheet")
    make.EXPECTED_R = {**make.EXPECTED_R, "touches_edge": 122}
    with pytest.raises(SystemExit, match="Implementation bullet"):
        make.main(args(tmp_path, fake_data) + ["--dry-run"])
    assert not (tmp_path / "sheet").exists() and not (tmp_path / "key.json").exists()


def test_stops_if_labels_differ(tmp_path, fake_data):
    with np.load(fake_data) as d:
        x, y = d["test_images"], d["test_labels"].copy()
    y[0] = 1 - y[0]
    bad = tmp_path / "bad.npz"
    np.savez(bad, test_images=x, test_labels=y)
    with pytest.raises(SystemExit, match="labels differ"):
        load("make_a9_sheet").main(args(tmp_path, bad) + ["--dry-run"])
