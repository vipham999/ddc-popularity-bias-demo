from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "checksums.sha256"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


files = sorted(path for path in ROOT.rglob("*") if path.is_file() and path != OUTPUT)
OUTPUT.write_text(
    "\n".join(f"{digest(path)}  {path.relative_to(ROOT).as_posix()}" for path in files) + "\n",
    encoding="utf-8",
)
print(f"Generated {len(files)} checksums")

