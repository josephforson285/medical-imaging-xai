"""Run the repository's test suite on Kaggle (torch 2.11 and its torchvision).

Inputs (private Kaggle datasets, no internet):
- code: code-<commit>.tar.gz, a `git archive` of one commit (src, tests, ...)
  plus a COMMIT file; Kaggle unpacks the archive on upload
- data: pneumoniamnist.npz and pneumoniamnist_224.npz

Writes test_output.txt (full pytest output, warnings shown) and
kaggle_tests.json (versions, commit, pytest exit code).
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

out = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

import torch  # noqa: E402
import torchvision  # noqa: E402

out["python"] = sys.version.split()[0]
out["torch"] = torch.__version__
out["torchvision"] = torchvision.__version__
out["cuda_available"] = torch.cuda.is_available()
for _name in ("numpy", "scipy", "sklearn"):   # libraries the tests compare against
    try:
        out[_name] = __import__(_name).__version__
    except ImportError:
        out[_name] = None
try:
    import pytest
    out["pytest"] = pytest.__version__
except ImportError:
    out["pytest"] = None

repo = "/tmp/repo"  # outside /kaggle/working, so it is not saved as output
out["input_listing"] = sorted(glob.glob("/kaggle/input/**", recursive=True))[:200]
bundles = glob.glob("/kaggle/input/**/code-*.tar.gz", recursive=True)
if bundles:
    assert len(bundles) == 1, bundles
    out["bundle"] = bundles[0]
    out["commit"] = os.path.basename(bundles[0])[len("code-"):-len(".tar.gz")]
    with tarfile.open(bundles[0]) as tar:
        tar.extractall(repo, filter="data")
else:
    # Kaggle may have unpacked the archive on upload (not documented).
    found = glob.glob("/kaggle/input/**/src/data.py", recursive=True)
    assert len(found) == 1, found
    root = os.path.dirname(os.path.dirname(found[0]))
    out["bundle"] = root
    shutil.copytree(root, repo)
    # Kaggle unpacked the archive (seen 2026-12-20), so the file name is lost;
    # bundles carry a COMMIT file instead.
    commit_file = os.path.join(root, "COMMIT")
    out["commit"] = open(commit_file).read().strip() if os.path.exists(commit_file) else None

os.makedirs(f"{repo}/data", exist_ok=True)
for name in ("pneumoniamnist.npz", "pneumoniamnist_224.npz"):
    found = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert len(found) == 1, (name, found)
    os.symlink(found[0], f"{repo}/data/{name}")

# Which package does `import tests` find with the repo first on sys.path, as
# pytest.ini's pythonpath sets it? The repo's tests/ has no __init__.py, so a
# regular package named `tests` anywhere on the path wins (found 2026-12-20:
# job 09's collection error). Recorded, not acted on.
probe = subprocess.run(
    [sys.executable, "-c",
     "import importlib.util, sys; sys.path.insert(0, sys.argv[1]); "
     "s = importlib.util.find_spec('tests'); "
     "print(s.origin, list(s.submodule_search_locations or []))", repo],
    capture_output=True, text=True)
out["tests_package_found"] = (probe.stdout + probe.stderr).strip()

if out["pytest"] is not None:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "-rA", "-W", "default", "-p", "no:cacheprovider"],
        cwd=repo, capture_output=True, text=True)
    out["pytest_exit_code"] = result.returncode
    with open("/kaggle/working/test_output.txt", "w") as f:
        f.write(result.stdout + "\n--- stderr ---\n" + result.stderr)
    out["pytest_last_line"] = result.stdout.strip().splitlines()[-1]

out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
with open("/kaggle/working/kaggle_tests.json", "w") as f:
    json.dump(out, f, indent=2)
print("SUMMARY", json.dumps(out))
