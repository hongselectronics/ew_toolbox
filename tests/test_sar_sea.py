"""Ships in SAR images: along-track interferometry, azimuth ghosts and refocusing."""

import numpy as np
import pytest

from ew_toolbox.sar import maritime as mt
from ew_toolbox.sar import model


def test_pass_geometry_and_rules():
    p = mt.Pass()
    assert p.slant_m == pytest.approx(np.hypot(600e3, 450e3), rel=2e-3)    # curved Earth adds a little
    assert p.beam_rad == pytest.approx(0.0555 / 10)
    assert p.prf_hz == pytest.approx(1.25 * 2 * 7500 / 10)
    # ghost offset lambda R PRF / 2V and blind speed lambda V / B
    assert p.ghost_offset_m() == pytest.approx(0.0555 * p.slant_m * p.prf_hz / (2 * 7500))
    assert p.blind_speed_ms(5.0) == pytest.approx(0.0555 * 7500 / 5.0)
    # phase 2 pi B v_r / (lambda V) wraps once at the blind speed
    assert p.ati_phase(p.blind_speed_ms(5.0), 5.0) == pytest.approx(2 * np.pi)
    # a ship heading straight across the track has all of its speed in range, along the track none
    assert abs(p.range_rate([0.0, 5.0, 0.0])) == pytest.approx(5.0 * np.sin(p.incidence_rad), rel=1e-6)
    assert p.range_rate([5.0, 0.0, 0.0]) == pytest.approx(0.0, abs=1e-9)


def test_aasr_falls_as_the_prf_rises():
    p = mt.Pass()
    band = 2 * p.speed_ms / p.antenna_m
    values = [mt.aasr_db(f * band, p.speed_ms, p.antenna_m, band) for f in (1.0, 1.25, 1.5, 2.0)]
    assert all(a > b for a, b in zip(values, values[1:]))
    assert -35 < values[1] < -15


def test_renyi_entropy_and_discriminator_on_known_profiles():
    y = np.arange(-80.0, 80.0, 1.0)
    assert mt.renyi_entropy(np.ones(64)) == pytest.approx(np.log(64))
    assert mt.renyi_entropy(np.eye(1, 64, 5)[0]) == pytest.approx(0.0, abs=1e-12)

    def blob(c):
        return np.exp(-0.5 * ((y - c) / 3.0) ** 2) + 0.01

    still = mt.discriminate([blob(0.0)] * 5, y)
    assert abs(still["drift_m"]) < 0.5 and abs(still["entropy_drop"]) < 1e-6
    moving = mt.discriminate([blob(c) for c in np.linspace(-20, 20, 5)], y)
    assert moving["drift_m"] == pytest.approx(40.0, abs=1.5)
    assert moving["entropy_drop"] > 0.5      # lining the looks up sharpens the sum


def test_antenna_weighting_and_moving_pixel_backprojection():
    p = mt.Pass(antenna_m=4.0)
    pos, times = p.positions(0.0, 12000.0)                  # longer than the beam (half-beam 5.2 km)
    point = np.array([[0.0, p.ground_range_m, 0.0]])
    hist = model.echoes(point, np.ones(1), pos, p.wavelength_m, p.bandwidth_hz, margin_m=100.0, antenna_m=p.antenna_m)
    # the echo fades away from broadside as the two-way pattern
    peak = np.abs(hist.pulses).max(axis=1)
    centre = np.argmin(np.abs(pos[:, 0]))
    edge = np.argmin(np.abs(pos[:, 0] - 0.5 * p.beam_rad * p.slant_m))
    assert peak[edge] / peak[centre] == pytest.approx(np.sinc(0.5) ** 2, rel=0.05)
    # a still point is focused by the still grid; asking for a moving grid defocuses it
    gx = np.arange(-30.0, 30.0, 1.0)
    still = model.backproject(hist, gx, np.array([p.ground_range_m]))
    moving = model.backproject(hist, gx, np.array([p.ground_range_m]), velocity=[8.0, 0.0, 0.0], times=times)
    assert np.abs(still).max() > 2 * np.abs(moving).max()


def test_along_track_interferometry_puts_the_ship_back():
    r = mt.ati(chip_m=(520.0, 200.0), spacing_m=8.0)
    assert r["rate_found"] == pytest.approx(r["rate_true"], rel=0.03)
    assert r["phase_found"] == pytest.approx(r["phase_expected"], rel=0.03)
    drawn = np.hypot(*(r["drawn"] - r["truth"]))
    back = np.hypot(*(r["back"] - r["truth"]))
    assert drawn == pytest.approx(abs(r["shift_m"]), abs=40.0)      # azimuth shift R v_r / V
    assert back < 40.0                                                 # within the 120 m ship
    assert r["mdv_ms"] < r["rate_true"]                                # the ship is detectable over the sea


def test_azimuth_ghosts_are_told_from_the_ship():
    g = mt.ghosts(clutter=False, chip_m=(120.0, 120.0))
    assert g["ghost_db"] == pytest.approx(g["aasr_db"], abs=2.0)
    assert not g["tests"]["ship"]["ghost"]
    assert g["tests"]["ghost+"]["ghost"] and g["tests"]["ghost-"]["ghost"]
    # the ghosts drift opposite ways, by about the expected amount
    assert g["tests"]["ghost+"]["drift_m"] * g["tests"]["ghost-"]["drift_m"] < 0
    for name in ("ghost+", "ghost-"):
        assert abs(g["tests"][name]["drift_m"]) == pytest.approx(g["expected_drift_m"], rel=0.3)


def test_refocusing_finds_the_along_track_speed():
    r = mt.refocus(aperture_m=12000.0, steps=7)
    assert r["vx_found"] == pytest.approx(r["velocity"][0], abs=0.4)
    assert r["entropy_still"] - r["entropy_sharp"] > 0.5
