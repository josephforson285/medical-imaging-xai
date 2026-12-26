"""Check the format of a finished A9 rating form before handing it in.

Reads only the form given; Python standard library only, so it runs from the sheet folder.
Lists every problem; for a valid form, prints its SHA-256 (recorded when the form is handed in).
The rules are those of the rater instructions (and src.a9_sheet.read_form): UTF-8 without a
byte-order mark; header part,item,question,answer; one row per part, item and question in the
blank form's order (80 Part 1 items, 131 Part 2 items, marker then device); every answer exactly
yes, no or unclear.

Usage: python check_form.py FORM
Exit code 0 if the form is valid, 1 otherwise.
"""

import csv
import hashlib
import io
import sys

N1, N2 = 80, 131
ANSWERS = ("yes", "no", "unclear")


def problems(data):
    if data.startswith(b"\xef\xbb\xbf"):
        return ["the file starts with a byte-order mark (save as UTF-8 without BOM)"]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return ["the file is not UTF-8 text"]
    try:
        rows = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error as e:
        return [f"the file is not readable as CSV: {e}"]
    if not rows or rows[0] != ["part", "item", "question", "answer"]:
        return ["the first line must be: part,item,question,answer"]
    want = [(str(p), str(k), q) for p, n in ((1, N1), (2, N2)) for k in range(1, n + 1) for q in ("marker", "device")]
    found = []
    if len(rows) - 1 != len(want):
        found.append(f"{len(rows) - 1} rows after the header; the form has {len(want)}")
    for line, (w, r) in enumerate(zip(want, rows[1:]), start=2):
        if len(r) != 4:
            found.append(f"line {line}: {len(r)} fields instead of 4")
        elif tuple(r[:3]) != w:
            found.append(f"line {line}: {','.join(r[:3])} where {','.join(w)} was expected")
        elif r[3] not in ANSWERS:
            found.append(f"line {line} ({','.join(w)}): answer {r[3]!r} is not yes, no or unclear")
    return found


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 1
    with open(argv[0], "rb") as f:
        data = f.read()
    found = problems(data)
    for p in found:
        print(p)
    if found:
        print(f"form NOT valid: {len(found)} problem(s); correct only these and check again")
        return 1
    print(f"form valid; SHA-256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
