"""Check the local data files against the MD5s published on Zenodo.

Published values: Zenodo record 10519652 (MedMNIST+), read from
https://zenodo.org/api/records/10519652 on 2026-12-20 (files[].checksum).
Writes results/data_checks/md5.json (decision D2).
Usage: python scripts/check_md5.py (from any directory)
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = {
    "pneumoniamnist.npz": "28209eda62fecd6e6a2d98b1501bb15f",
    "pneumoniamnist_224.npz": "d6a3c71de1b945ea11211b03746c1fe1",
}

result = {"source": "https://zenodo.org/api/records/10519652", "files": {}}
for name, expected in PUBLISHED.items():
    md5 = hashlib.md5()
    with open(ROOT / "data" / name, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
    result["files"][name] = {"published": expected, "local": md5.hexdigest(),
                             "match": md5.hexdigest() == expected}
(ROOT / "results/data_checks/md5.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
