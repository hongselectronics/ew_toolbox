"""Point-to-point HF circuit prediction."""

from datetime import datetime

import numpy as np
import pytest

from ew_toolbox.hf import ccir, link

DAYTON = (39.78, -84.08)
DAY = datetime(2026, 12, 21)
FREQS = np.arange(2.0, 30.01, 1.0)


def test_great_circle_helpers():
    assert link.great_circle_km(0, 0, 0, 90) == pytest.approx(np.pi / 2 * link.RE_KM)
    assert link.bearing_deg(0, 0, 10, 0) == pytest.approx(0.0, abs=1e-9)
    assert link.bearing_deg(0, 0, 0, 10) == pytest.approx(90.0)
    lat, lon = link.intermediate(0, 0, 0, 90, 0.5)
    assert (lat, lon) == pytest.approx((0.0, 45.0))
    assert link.intermediate(*DAYTON, 51.5, -0.1, 0.5) == pytest.approx(ccir.midpoint(*DAYTON, 51.5, -0.1), abs=1e-6)


def test_one_hop_muf_matches_the_maps():
    """A 3000 km path is one hop: its MUF is the control point's foF2 x M(3000)F2, to the ray tracer's
    agreement with the map."""
    rx = link.intermediate(*DAYTON, 39.5, -40.0, 1.0)
    d = link.great_circle_km(*DAYTON, *rx)
    frac = 3000.0 / d
    rx = link.intermediate(*DAYTON, 39.5, -40.0, frac)
    p = link.predict(DAYTON, rx, DAY, 70, freqs=FREQS, hours=[18.0], max_hops=1)
    mid = ccir.peak(*link.intermediate(*DAYTON, *rx, 0.5), datetime(2026, 12, 21, 18), 70)
    assert p.distance_km == pytest.approx(3000.0, rel=1e-3)
    assert p.muf[0] == pytest.approx(mid.muf3000, rel=0.06)


def test_short_path_day_and_night():
    p = link.predict(DAYTON, (38.9, -77.04), DAY, 70, freqs=FREQS, hours=[3.0, 17.0])
    night, day = 0, 1
    assert p.muf[day] > 1.8 * p.muf[night]
    assert p.luf[day] < p.fot[day] < p.muf[day]
    assert np.nanmax(p.snr_db[day]) > 20.0
    assert np.all(np.isnan(p.snr_db[day][FREQS > p.muf[day] + 1.0]))


def test_budget_adds_up():
    p = link.predict(DAYTON, (51.5, -0.1), DAY, 70, freqs=FREQS, hours=[15.0], bounce_ground="sea")
    j = int(np.nanargmax(p.snr_db[0]))
    t = {k: v[0, j] for k, v in p.terms.items()}
    sig = t["power_dbw"] + t["g_tx"] + t["g_rx"] - t["spreading"] - t["absorption"] - t["bounces"] - t["excess"]
    assert sig == pytest.approx(t["signal_dbw"])
    assert p.snr_db[0, j] >= t["signal_dbw"] - t["noise_dbw"] - 1e-9     # other modes only add
    assert p.mode[0, j][0] in "234"
    lines = p.budget_lines(15.0, float(p.freqs[j]))
    assert any("spreading" in ln for ln in lines)


def test_more_power_raises_snr_one_for_one():
    a = link.predict(DAYTON, (38.9, -77.04), DAY, 70, freqs=FREQS, hours=[17.0])
    b = link.predict(DAYTON, (38.9, -77.04), DAY, 70, freqs=FREQS, hours=[17.0], power_w=1000.0)
    ok = np.isfinite(a.snr_db)
    assert np.allclose(b.snr_db[ok] - a.snr_db[ok], 10.0)


def test_cli(tmp_path, capsys, monkeypatch):
    from ew_toolbox.cli import main

    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-link", "--rx", "38.9,-77.04", "--date", "2026-12-21",
                                     "--budget", "17,7", "--out", str(tmp_path / "l.png")])
    main()
    out = capsys.readouterr().out
    assert "MUF" in out and "spreading" in out and (tmp_path / "l.png").exists()


def test_reliability_view_and_best_frequency():
    from datetime import datetime

    import matplotlib
    matplotlib.use("Agg")
    import numpy as np

    from ew_toolbox.hf import link

    p = link.predict((39.78, -84.08), (51.5, -0.1), datetime(2026, 12, 21), 70.0, freqs=np.arange(5.0, 26.0, 1.0),
                     hours=np.array([3.0, 15.0]), bounce_ground="sea")
    b = link.best_reliable(p)
    assert b.shape == (2, 2) and np.all((b[:, 1] >= 0) & (b[:, 1] <= 1))
    i = int(np.argmax(p.rel[1]))
    assert b[1, 0] == p.freqs[i] and b[1, 1] > b[0, 1]         # the afternoon path is the reliable one
    link.plot(p, view="rel")
    try:
        link.plot(p, view="nope")
    except ValueError:
        pass
    else:
        raise AssertionError("bad view accepted")
