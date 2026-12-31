import math
import sys

import numpy as np
import pytest

from ew_toolbox.array import nearfield as N


def test_regions_match_the_book_and_the_phase_rule():
    pos = N.line(8)
    d = N.aperture(pos)
    assert d == pytest.approx(3.5)
    assert N.fraunhofer_distance(d) == pytest.approx(24.5)              # Chen and Schmiedel: 24.5 wavelengths
    assert N.quadratic_phase_error(d, N.fraunhofer_distance(d)) == pytest.approx(math.pi / 8)


def test_focusing_puts_every_element_in_step_at_the_point():
    pos = N.line(16)
    f = N.point(6.0, 25.0)
    e = N.field(f[None, :], pos, np.ones(16), N.focus_phases(pos, f), q=0)[0]
    r = np.linalg.norm(f[None, :] - pos, axis=1)
    assert abs(e) == pytest.approx(np.sum(1 / r), rel=1e-9)            # all in phase: the sum of the magnitudes


def test_far_field_phases_lose_at_near_points_and_not_far():
    pos = N.line(32)
    rf = N.fraunhofer_distance(N.aperture(pos))
    assert N.focus_gain_db(pos, np.ones(32), N.point(0.05 * rf, 0.0)) < -3
    assert N.focus_gain_db(pos, np.ones(32), N.point(2 * rf, 0.0)) > -0.1


def test_focal_spot_width_and_shift():
    pos = N.line(32)
    near = N.focal_spot(pos, np.ones(32), N.point(16.0, 0.0))
    assert abs(near["shift"]) < 0.1
    assert near["width_wl"] == pytest.approx(near["width_theory_wl"], rel=0.15)
    far = N.focal_spot(pos, np.ones(32), N.point(256.0, 0.0))
    assert far["shift"] < -0.5                                             # aimed far, the brightest point falls short


def test_near_field_pattern_peaks_where_focused():
    pos = N.line(8)
    for r in (5.6, 10.0):
        f = N.point(r, 30.0)
        ang, p = N.arc_pattern(pos, N.taper("chebyshev", 8), N.focus_phases(pos, f), r)
        pk, sl = N.peak_and_sidelobe(ang, p, 30.0)
        assert abs(pk - 30.0) < 2.5 and sl < -18


def test_binomial_and_asymmetric_weights():
    assert np.allclose(N.binomial(5), np.array([1, 4, 6, 4, 1]) / 6)
    a = N.asymmetric(10, 0.0, 0.3)
    assert np.argmax(a) == 4 and a.max() == 1.0                           # broadside: the ramp peaks mid-array
    assert np.argmax(N.asymmetric(10, 40.0, 0.3)) > 4


def test_planar_steering_lands_in_uv():
    pos = N.grid(12, 10)
    amps = N.planar_weights(12, 10)
    u = np.linspace(-1, 1, 401)
    af = N.far_pattern_uv(pos, amps, N.steer_planar(pos, 25.0, -15.0), u, u)
    iy, ix = np.unravel_index(int(np.nanargmax(np.abs(af))), af.shape)
    assert u[ix] == pytest.approx(math.cos(math.radians(15)) * math.sin(math.radians(25)), abs=0.01)
    assert u[iy] == pytest.approx(math.sin(math.radians(-15)), abs=0.01)


@pytest.mark.parametrize("part", ["focus", "planar"])
def test_command(part, tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli
    out = tmp_path / f"{part}.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "array", "--part", part, "--out", str(out)])
    cli.main()
    assert out.exists() and "wavelengths" in capsys.readouterr().out
