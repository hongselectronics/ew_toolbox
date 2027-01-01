"""docs/recognition/data.json must be what the mode namer says today (tools/build_recognition.py remakes it)."""
import json
from pathlib import Path

import numpy as np
import pytest

from ew_toolbox.modclass import modes as M

DATA = Path(__file__).resolve().parents[1] / "docs" / "recognition" / "data.json"


@pytest.fixture(scope="module")
def data():
    return json.loads(DATA.read_text())


def test_shape(data):
    assert [m["key"] for m in data["modes"]] == [m.key for m in M.LIBRARY]
    n = len(M.LIBRARY) * len(data["snrs"]) * len(data["channels"]) * data["trials"]
    assert len(data["rows"]) == n


def test_calibration_table_is_the_one_in_modes(data):
    assert data["calibration"]["table"] == M.CHANCE_RIGHT
    assert data["calibration"]["weak_below"] == M.PROBABLE_WEAK
    ho = data["calibration"]["held_out"]
    assert ho["calibrated"]["ece"] < ho["raw"]["ece"]


def test_chance_right():
    assert M.chance_right("proved", 0.99) == M.CHANCE_RIGHT["proved"]
    assert M.chance_right("probable", 0.75) == M.CHANCE_RIGHT["probable"]
    assert M.chance_right("probable", 0.45) == M.CHANCE_RIGHT["probable_weak"]
    assert M.chance_right("unknown", 0.0) is None


@pytest.mark.parametrize("pick", [(0, 4, "awgn", 3), (7, 5, "awgn", 0), (10, 3, "awgn", 6), (2, 4, "poor", 1)])
def test_records_are_current(data, pick):
    """A few records, remade from their seeds: if the namer changed, rebuild the page's data."""
    mi, si, ch, t = pick
    ci = data["channels"].index(ch)
    row = next(r for r in data["rows"] if r[0] == mi and r[1] == si and r[2] == ci and r[3] == t)
    key = M.LIBRARY[mi].key
    x, fs, _ = M.make(key, data["snrs"][si], np.random.default_rng([1, mi, si, t]),
                      channel=None if ch == "awgn" else ch)
    r = M.name(x, fs)
    named = -1 if r.key is None else [m.key for m in M.LIBRARY].index(r.key)
    assert (row[4], row[5]) == (named, {"unknown": 0, "probable": 1, "proved": 2}[r.status]), \
        "docs/recognition/data.json is stale: run python tools/build_recognition.py"
