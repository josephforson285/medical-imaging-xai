"""Tests for scripts/a9_check_form.py, the raters' stand-alone form check (protocol A9).

Reference: src.a9_sheet.read_form, which the analysis uses. The two are written separately;
on every valid form, every invalid case and random edits they must give the same verdict and
the same number of problems. The check must use the standard library only."""

import ast
import csv
import hashlib
import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest

from src.a9_sheet import FormError, form_rows, read_form

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("a9_check_form", ROOT / "scripts/a9_check_form.py")
check_form = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_form)


def filled(seed=0):
    rng = np.random.default_rng(seed)
    rows = form_rows(80, 131)
    ans = rng.choice(["yes", "no", "unclear"], len(rows)).tolist()
    return "part,item,question,answer\n" + "".join(f"{p},{i},{q},{a}\n" for (p, i, q), a in zip(rows, ans))


def verdicts(data):
    mine = check_form.problems(data)
    try:
        read_form(data, 80, 131)
        ref = []
    except FormError as e:
        ref = e.problems
    return mine, ref


def test_uses_the_standard_library_only():
    tree = ast.parse((ROOT / "scripts/a9_check_form.py").read_text())
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert names <= set(sys.stdlib_module_names) and names == {"csv", "hashlib", "io", "sys"}


def test_form_size_matches_the_sheet():
    assert (check_form.N1, check_form.N2) == (80, 131) and check_form.ANSWERS == ("yes", "no", "unclear")


@pytest.mark.parametrize("seed", range(5))
def test_valid_forms_pass_both(seed):
    data = filled(seed).encode()
    assert verdicts(data) == ([], [])
    assert verdicts(filled(seed).replace("\n", "\r\n").encode()) == ([], [])


def edits(text, rng):
    """One random realistic edit of a valid form."""
    lines = text.split("\n")
    k = int(rng.integers(1, len(lines) - 1))
    kind = int(rng.integers(0, 9))
    if kind == 0:
        lines[k] = lines[k] + " "
    elif kind == 1:
        lines[k] = lines[k].rsplit(",", 1)[0] + "," + str(rng.choice(["Yes", "NO", "", " no", "maybe", "unclear ", "y"]))
    elif kind == 2:
        del lines[k]
    elif kind == 3:
        lines.insert(k, lines[k])
    elif kind == 4:
        j = min(k + 1, len(lines) - 2)
        lines[k], lines[j] = lines[j], lines[k]
    elif kind == 5:
        lines.insert(k, "")
    elif kind == 6:
        lines[k] = lines[k] + ",extra"
    elif kind == 7:
        lines[k] = '"' + lines[k]
    else:
        pos = int(rng.integers(0, len(lines[k])))
        lines[k] = lines[k][:pos] + str(rng.choice(list(";,\t\"x0"))) + lines[k][pos + 1:]
    return "\n".join(lines)


@pytest.mark.parametrize("seed", range(400))
def test_random_edits_give_the_same_verdict_and_number_of_problems(seed):
    rng = np.random.default_rng(seed)
    data = edits(filled(seed % 7), rng).encode()
    mine, ref = verdicts(data)
    assert (mine == []) == (ref == []) and len(mine) == len(ref)


@pytest.mark.parametrize("data", [b"\xef\xbb\xbf" + filled().encode(), filled().encode() + b"\xff",
                                  filled().replace("answer", "Answer").encode(), b"", b"part,item\n",
                                  filled().replace(",no\n", ",No\n").encode()])
def test_invalid_forms_fail_both(data):
    mine, ref = verdicts(data)
    assert mine and ref and len(mine) == len(ref)


def test_main_prints_the_sha256_of_a_valid_form(tmp_path, capsys):
    p = tmp_path / "form.csv"
    p.write_text(filled(3))
    assert check_form.main([str(p)]) == 0
    assert hashlib.sha256(p.read_bytes()).hexdigest() in capsys.readouterr().out
    p.write_text(filled(3).replace(",no\n", ",nope\n", 1))
    assert check_form.main([str(p)]) == 1
    assert "NOT valid" in capsys.readouterr().out
    assert check_form.main([]) == 1


def test_byte_order_mark_is_named_so_the_rater_knows_what_to_fix():
    assert "byte-order mark" in check_form.problems(b"\xef\xbb\xbf" + filled().encode())[0]
