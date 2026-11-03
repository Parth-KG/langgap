"""Check the inputs against data/CHECKSUMS.txt.

    python scripts/verify_checksums.py [--file data/CHECKSUMS.txt] [--only data/results]

Prints one line per listed file (ok / MISMATCH / missing) and a summary. Exits with status 1 if any file present
on disk differs from its listed SHA-256; missing files are reported but are not errors, because most users
have only part of the inputs (for example the released result files, without the raw downloads).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def read_list(path: Path) -> list[tuple[str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, name = line.split(None, 1)
        rows.append((digest, name.strip()))
    return rows


def verify(listing: Path, root: Path = ROOT, only: str | None = None, log=print) -> dict:
    counts = {"ok": 0, "mismatch": 0, "missing": 0}
    for digest, name in read_list(listing):
        if only and not name.startswith(only):
            continue
        p = root / name
        if not p.exists():
            counts["missing"] += 1
            log(f"missing   {name}")
        elif sha256(p) == digest:
            counts["ok"] += 1
            log(f"ok        {name}")
        else:
            counts["mismatch"] += 1
            log(f"MISMATCH  {name}")
    log(f"{counts['ok']} ok, {counts['mismatch']} mismatched, {counts['missing']} missing")
    return counts


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--file", default=str(ROOT / "data" / "CHECKSUMS.txt"))
    p.add_argument("--only", default=None, help="check only paths starting with this prefix, e.g. data/results")
    a = p.parse_args(argv)
    return 1 if verify(Path(a.file), only=a.only)["mismatch"] else 0


if __name__ == "__main__":
    sys.exit(main())
