"""Build docs/lab/ew_toolbox.zip: the package's source and data, for the browser lab (Pyodide) to unpack.

    python tools/build_lab.py

The zip is reproducible: files in sorted order, a fixed date, no caches. It is rebuilt with each release, not with
every change, so the git history does not grow by a megabyte a commit: the lab runs the latest release (or what was
on main when the zip was last built). tests/test_lab.py fails when its version is not the package's.
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "ew_toolbox"
OUT = ROOT / "docs" / "lab" / "ew_toolbox.zip"
META = ROOT / "docs" / "lab" / "bundle.json"
SKIP_DIRS = {"__pycache__"}
SKIP_SUFFIXES = {".pyc", ".pyo"}


def files():
    out = []
    for p in sorted(PKG.rglob("*")):
        if p.is_dir() or any(part in SKIP_DIRS for part in p.parts) or p.suffix in SKIP_SUFFIXES:
            continue
        out.append(p)
    return out


def build(path: Path = OUT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files():
            info = zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, p.read_bytes(), compresslevel=9)
    return path


def version() -> str:
    return re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)


if __name__ == "__main__":
    p = build()
    META.write_text(json.dumps({"version": version(), "files": len(files())}) + "\n")
    print(f"wrote {p.relative_to(ROOT)}: {len(files())} files, {p.stat().st_size / 1e6:.2f} MB")
    sys.exit(0)
