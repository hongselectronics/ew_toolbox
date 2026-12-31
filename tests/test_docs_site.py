"""The docs site's data (docs/guide/) must list every guide and every public module."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_docs_site as site  # noqa: E402


def test_navigation_is_current():
    committed = json.loads((ROOT / "docs" / "guide" / "site.json").read_text(encoding="utf-8"))
    assert committed == {"nav": site.nav()}, "run python tools/build_docs_site.py"


def test_every_guide_is_in_the_navigation():
    listed = {p["page"] for g in site.nav() for p in g["pages"]}
    assert listed == {p.stem for p in (ROOT / "docs").glob("*.md")}


def test_api_reference_lists_every_public_module():
    lines = (ROOT / "docs" / "guide" / "api.json").read_text(encoding="utf-8")
    committed = {m["module"] for m in json.loads(lines)["modules"]}
    assert committed == {m["module"] for m in site.api()}, "run python tools/build_docs_site.py"


def test_api_reference_reads_signatures_from_source():
    rcs = next(m for m in site.api() if m["module"] == "ew_toolbox.array.rcs")
    sig = next(x["sig"] for x in rcs["members"] if x["name"] == "array_rcs")
    assert "freq_hz: float = 10e9" in sig and sig.endswith("-> dict")
