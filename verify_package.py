from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CHECKSUM_FILE = ROOT / "checksums.sha256"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


failures: list[str] = []
for line in CHECKSUM_FILE.read_text(encoding="utf-8").splitlines():
    expected, relative = line.split("  ", 1)
    path = ROOT / relative
    if not path.is_file():
        failures.append(f"missing: {relative}")
    elif digest(path) != expected:
        failures.append(f"changed: {relative}")

if failures:
    print("FAIL")
    for failure in failures:
        print(f"  {failure}")
    raise SystemExit(1)

print("PASS - checkpoints and demo model files are intact")

