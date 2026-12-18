"""Received power as a measurement of range: the path-loss model, the one-site ellipse, and the fixes."""

import numpy as np
import pytest

from ew_toolbox.geoloc import (
    DRSS,
    locate,
    monte_carlo_coverage,
    path_loss_db,
    power_scene,
    range_band_km,
    range_from_power_m,
    range_sigma_fraction,
)
from ew_toolbox.geoloc.rss import watts_to_dbm


def test_path_loss_model():
    assert float(path_loss_db(1000.0, 150e6)) == pytest.approx(32.45 + 20 * np.log10(150.0), abs=0.01)   # free space at 1 km
    assert float(path_loss_db(10e3, 150e6, 2.0) - path_loss_db(1e3, 150e6, 2.0)) == pytest.approx(20.0)
    assert float(path_loss_db(10e3, 150e6, 3.5) - path_loss_db(1e3, 150e6, 3.5)) == pytest.approx(35.0)
    p = 37.0 - float(path_loss_db(19.2e3, 150e6, 3.0))
    assert float(range_from_power_m(p, 150e6, 37.0, 3.0)) == pytest.approx(19.2e3, rel=1e-9)             # and back
    assert float(watts_to_dbm(5.0)) == pytest.approx(36.99, abs=0.01)
    assert range_sigma_fraction(6.0, 3.0) == pytest.approx(0.4605, abs=1e-4)      # ln(10) / (10 n) x sigma


def test_range_band():
    lo, mid, hi = range_band_km(-77.5, 150e6, float(watts_to_dbm(1.0)), float(watts_to_dbm(20.0)), 3.0)
    assert hi / lo == pytest.approx(20.0 ** (1 / 3), rel=1e-6)                    # 13 dB of doubt, at 30 dB per decade
    assert mid == pytest.approx(np.sqrt(lo * hi), rel=1e-6)
    wide = range_band_km(-77.5, 150e6, float(watts_to_dbm(1.0)), float(watts_to_dbm(20.0)), 3.0, sigma_db=6.0)
    assert wide[0] == pytest.approx(lo * 10 ** (-12 / 30), rel=1e-6) and wide[2] == pytest.approx(hi * 10 ** (12 / 30), rel=1e-6)


def test_one_site_ellipse_matches_the_formula():
    """A bearing and a power reading from one site: the ellipse is the range error by the cross-range error."""
    sc = power_scene(sites_km=((0, 0),), eirp_w=5.0)
    site = sc.problem.problems[1].S[0]
    d = float(np.linalg.norm(site - sc.x_true))
    fix = locate(sc.problem, sc.problem.model(sc.x_true), sc.frame)
    major, minor, az = fix.summary(conf=1 - np.exp(-0.5))                # the one-sigma ellipse
    assert major == pytest.approx(range_sigma_fraction(6.0, 3.0) * d, rel=2e-3)
    assert minor == pytest.approx(np.radians(2.0) * d, rel=2e-3)
    assert az == pytest.approx(np.degrees(np.arctan2(15.0, 12.0)), abs=0.3)       # long axis along the bearing
    assert float(np.hypot(*fix.offset_en(sc.x_true))) < 1.0


def test_power_differences_cancel_the_transmitter():
    sc = power_scene(sigma_deg=None)
    assert isinstance(sc.problem, DRSS)
    rng = np.random.default_rng(5)
    e = np.array([sc.problem.measure(sc.x_true, rng) - sc.problem.model(sc.x_true) for _ in range(3000)])
    assert np.cov(e.T) / 36.0 == pytest.approx(np.array([[2.0, 1.0], [1.0, 2.0]]), abs=0.15)   # they share site 0
    x2 = sc.frame.ground(-10.0, 20.0)
    for watts in (0.5, 500.0):                                           # whatever the power, the differences are the same
        powers = power_scene(sigma_deg=None, eirp_w=watts).problem.model(x2)
        assert sc.problem.model(x2) == pytest.approx(powers[1:] - powers[0])


def test_what_power_adds_to_bearings():
    from ew_toolbox.geoloc import aoa_scene

    rng = np.random.default_rng(1)
    x0 = aoa_scene().frame.ground(11.0, 10.7)
    axes = {}
    for name, sc in (("bearings", aoa_scene()), ("power", power_scene(sigma_deg=None)), ("both", power_scene())):
        fix = locate(sc.problem, sc.problem.model(sc.x_true), sc.frame, x0=x0)
        axes[name] = fix.summary()[0]
    assert axes["power"] > 10 * axes["bearings"]                         # power alone: kilometres
    assert 0.95 * axes["bearings"] < axes["both"] <= axes["bearings"]    # with three bearings it adds almost nothing
    sc = power_scene()
    ok, _ = monte_carlo_coverage(sc.problem, sc.x_true, sc.frame, trials=250, rng=rng)
    assert 0.91 <= ok <= 0.985


def test_command(tmp_path, monkeypatch, capsys):
    import sys

    from ew_toolbox.cli import main

    out = tmp_path / "p.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "geo-power", "--trials", "0", "--out", str(out)])
    main()
    text = capsys.readouterr().out
    assert "one power reading gives range to 46 %" in text and "power differences only" in text
    assert out.stat().st_size > 20_000
