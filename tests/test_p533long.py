"""P.533's long-distance method against ITU-R Study Group 3's reference program (ITURHFProp) sample outputs."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from ew_toolbox.hf import link
from ew_toolbox.hf import p533long as L

REF = json.loads((Path(__file__).parent / "data" / "p533_long_reference.json").read_text())


def test_sydney_birmingham_hour_12():
    r = REF["sydney_birmingham"]
    lp = L.long_path(tuple(r["tx"]), tuple(r["rx"]), datetime(r["year"], r["month"], 15), r["ssn"])
    assert lp.distance_km == pytest.approx(r["distance_km"], abs=0.5)
    assert lp.slant_km == pytest.approx(r["slant_km"], abs=0.5)
    assert lp.e0 == pytest.approx(r["e0"], abs=0.01)
    assert lp.g_ap == pytest.approx(r["g_ap"], abs=0.01)
    h = r["hour"]
    assert lp.f_m[h] == pytest.approx(r["f_m"], rel=0.02)
    assert lp.f_bm[h] == pytest.approx(r["basic_muf"], rel=0.02)
    assert lp.f_l[h] == pytest.approx(r["f_l"], abs=0.2)
    assert lp.f_h == pytest.approx(r["f_h"], rel=0.05)
    assert lp.field([r["freq_mhz"]], r["pt_dbkw"], r["g_tl_dbi"], hour=h)[0] == pytest.approx(r["field"], abs=0.5)


def test_caracas_birmingham_through_the_day():
    """Twelve hours of a 7405 km path. The fixed terms match to the printed digits; the reference frequencies
    follow the reference program's foF2 grid less closely than the formulas do, so they get a looser bound."""
    r = REF["caracas_birmingham"]
    lp = L.long_path(tuple(r["tx"]), tuple(r["rx"]), datetime(r["year"], r["month"], 15), r["ssn"])
    assert lp.e0 == pytest.approx(r["e0"], abs=0.01) and lp.g_ap == pytest.approx(r["g_ap"], abs=0.01)
    assert lp.f_h == pytest.approx(r["f_h"], rel=0.10)
    e = lp.field([r["freq_mhz"]], r["pt_dbkw"], r["g_tl_dbi"])[:, 0]
    fm_err, e_err = [], []
    for row in r["hours"]:
        h = row["hour"] % 24
        assert lp.f_l[h] == pytest.approx(row["f_l"], abs=0.25)
        fm_err.append(lp.f_m[h] / row["f_m"] - 1.0)
        if r["freq_mhz"] < 0.75 * row["f_m"]:               # away from f_M, where the field is steep in it
            e_err.append(e[h] - row["field"])
    assert np.median(np.abs(fm_err)) < 0.04 and np.max(np.abs(fm_err)) < 0.16
    assert len(e_err) >= 7 and np.max(np.abs(e_err)) < 1.5


def test_long_path_points():
    tx, rx = (39.78, -84.08), (-31.95, 115.86)
    a = L.long_path(tx, rx, datetime(2026, 12, 1), 70.0, long_way=True)
    assert a.distance_km == pytest.approx(2 * np.pi * link.RE_KM - link.great_circle_km(*tx, *rx), abs=1.0)
    m_long = link.path_point(tx, rx, 0.5, long_path=True)
    m_short = link.path_point(tx, rx, 0.5)
    assert m_long[0] == pytest.approx(-m_short[0], abs=0.01)                  # antipodes
    assert abs(((m_long[1] - m_short[1]) % 360.0) - 180.0) < 0.01
    end = link.path_point(tx, rx, 1.0, long_path=True)
    assert end == pytest.approx(rx, abs=0.01)


def test_blend():
    assert L.blend_field(-20.0, -30.0, 6000.0) == -20.0
    assert L.blend_field(-20.0, -30.0, 9500.0) == -30.0
    mid = L.blend_field(-20.0, -30.0, 8000.0)
    assert -30.0 < mid < -20.0


def test_predict_uses_it_beyond_9000_km():
    p = link.predict((39.78, -84.08), (-31.95, 115.86), datetime(2026, 12, 21), 70.0,
                     freqs=np.arange(5.0, 30.1, 1.0), hours=np.arange(0.0, 24.0, 3.0))
    assert p.composite is not None and set(p.mode.ravel()) <= {"long", ""}
    assert np.nanmax(p.snr_db) > -10.0                      # open at some hour
    lines = p.budget_lines(15.0, 14.0)
    assert "long-distance" in lines[0] and any("focusing" in x for x in lines)
    lp = link.predict((39.78, -84.08), (-31.95, 115.86), datetime(2026, 12, 21), 70.0,
                      freqs=np.arange(5.0, 30.1, 1.0), hours=np.arange(0.0, 24.0, 3.0), long_path=True)
    assert lp.long_path and lp.distance_km > p.distance_km and "long path" in lp.lines()[0]
