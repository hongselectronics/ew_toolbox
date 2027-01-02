"""docs/examples/ must show the scripts in examples/ as they are (python tools/build_examples.py remakes it)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "examples"
spec = importlib.util.spec_from_file_location("build_examples", ROOT / "tools" / "build_examples.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
SCRIPTS = sorted((ROOT / "examples").glob("[0-9][0-9]_*.py"))


def test_index_lists_every_script():
    idx = json.loads((OUT / "data" / "index.json").read_text())
    assert [e["file"] for e in idx] == [p.name for p in SCRIPTS]
    assert set(B.NOT_IN_BROWSER) <= {p.name for p in SCRIPTS}


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_page_and_notebook_show_the_script_as_it_is(path):
    ex = B.parse(path)
    page = json.loads((OUT / "data" / f"{path.stem}.json").read_text())
    msg = "docs/examples is stale: run python tools/build_examples.py"
    assert [c["code"] for c in page["cells"]] == [c["code"] for c in ex["cells"]], msg
    assert [c["key"] for c in page["cells"]] == [c["key"] for c in ex["cells"]], msg
    nb = json.loads((OUT / "notebooks" / f"{path.stem}.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert code[0].startswith("%pip install") and code[1:] == [c["code"] for c in ex["cells"]], msg
    for c in page["cells"]:
        for f in c.get("figs", []):
            assert (OUT / "img" / f).exists(), f


def test_no_picture_is_left_over():
    shown = set()
    for f in (OUT / "data").glob("[0-9][0-9]_*.json"):
        for c in json.loads(f.read_text())["cells"]:
            shown.update(c.get("figs", []))
    assert {p.name for p in (OUT / "img").glob("*.webp")} == shown


def test_cells_split_on_the_markers():
    ex = B.parse(ROOT / "examples" / "01_calculators.py")
    assert ex["title"].startswith("EW calculators") and "Spyder" not in ex["about"]
    assert all(c["code"] and not c["code"].startswith("# %%") for c in ex["cells"])
    assert len(ex["cells"]) == (ROOT / "examples" / "01_calculators.py").read_text().count("# %%")
