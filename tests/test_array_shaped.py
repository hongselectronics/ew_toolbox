import functools
import sys

import numpy as np
import pytest

from ew_toolbox.array import shaped as S


def test_arc_geometry_spacing_and_normals():
    for kind, sign in (("convex", -1), ("concave", 1)):
        pos, nrm = S.arc_array(9, 0.5, 4.0, kind)
        centre = np.array([0.0, sign * 4.0, 0.0])
        assert np.allclose(np.linalg.norm(pos - centre, axis=1), 4.0)
        assert np.allclose(np.linalg.norm(nrm, axis=1), 1.0)
        assert np.allclose(4.0 * np.diff(np.unwrap(np.arctan2(pos[:, 0], sign * (centre[1] - pos[:, 1])))), 0.5)
        assert np.allclose(nrm, -sign * (pos - centre) / 4.0)                # outward on a convex arc, inward on a concave


def test_concave_arc_focuses_at_its_centre_with_equal_phases():
    pos, nrm = S.arc_array(16, 0.5, 5.0, "concave")
    e = S.near_field_normals(np.array([[0.0, 5.0, 0.0]]), pos, nrm, np.ones(16), np.zeros(16), q=0)[0]
    assert abs(e) == pytest.approx(16 / 5.0, rel=1e-9)                     # every element in step, 1/r each
    off = S.near_field_normals(np.array([[0.0, 3.5, 0.0]]), pos, nrm, np.ones(16), np.zeros(16), q=0)[0]
    assert abs(off) < abs(e)


def test_steering_any_shape_points_the_beam():
    az = np.linspace(-90, 90, 3601)
    for kind in ("flat", "convex", "concave"):
        pos, nrm = S.arc_array(12, 0.5, 3.0, kind)
        p = np.abs(S.far_pattern(pos, nrm, np.ones(12), S.steer(pos, 25.0), az, q=0))
        assert az[np.argmax(p)] == pytest.approx(25.0, abs=0.5)


def test_convex_and_concave_far_patterns_have_the_same_magnitude():
    az = np.linspace(-90, 90, 721)
    w = S.chebyshev(8, 25.0)
    pats = []
    for kind in ("convex", "concave"):
        pos, nrm = S.arc_array(8, 0.5, 2.5, kind)
        pats.append(np.abs(S.far_pattern(pos, nrm, w, S.steer(pos, 40.0), az)))
    assert np.allclose(pats[0], pats[1])


def test_ring_keeps_its_gain_where_flat_faces_lose_it():
    cov = S.ring_coverage(48, az_step=5.0)
    assert cov["ring_ripple_db"] < 0.5
    assert cov["face_loss_db"] > 1.0


def test_sector_weights_switch_on_the_facing_elements():
    pos, nrm = S.ring(36, 3.0)
    amps, _ = S.sector_weights(pos, nrm, 90.0, half_sector_deg=60.0)
    on = amps > 0
    assert on.sum() == 13                                                    # 10 degrees apart within +-60
    facing = np.degrees(np.arctan2(nrm[on, 0], nrm[on, 1]))
    assert np.all(np.abs((facing - 90 + 180) % 360 - 180) <= 60 + 1e-9)


def test_isotropic_directivity_is_n_at_half_and_whole_wavelengths():
    for d in (0.5, 1.0):
        x = (np.arange(8) - 3.5) * d
        assert S.linear_directivity_db(x, q=0) == pytest.approx(10 * np.log10(8), abs=0.05)


def test_book_layouts_and_grating_lobes():
    lay = S.book_layouts()
    assert np.ptp(lay["8 uneven"]) == pytest.approx(6.5) and np.ptp(lay["15 at lambda/2"]) == pytest.approx(7.0)
    assert S.peak_sidelobe(lay["8 at lambda"], np.ones(8)) > -0.5             # isotropic: a full grating lobe at endfire
    assert S.peak_sidelobe(lay["8 at lambda/2"], np.ones(8)) == pytest.approx(-12.8, abs=0.3)


def test_random_thinning_average_sidelobe_follows_theory():
    st = S.thinning_statistics(n=100, fills=(0.5,), trials=40, seed=2)
    assert st["average_db"][0] == pytest.approx(st["average_theory_db"][0], abs=1.0)
    assert st["density"][0][0] < st["random"][0][0]                          # density tapering lowers the peak sidelobe


def test_thinning_keeps_the_ends_and_about_the_fill():
    rng = np.random.default_rng(0)
    keep = S.thin_density(400, 0.5, rng)
    assert keep[0] and keep[-1]
    assert keep.mean() == pytest.approx(0.5, abs=0.06)
    mid, edge = keep[150:250].mean(), np.r_[keep[:50], keep[-50:]].mean()
    assert mid > edge                                                        # denser in the middle


@pytest.mark.parametrize("part", ["conformal", "thinned"])
def test_command(part, tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli
    from ew_toolbox.array import demos
    monkeypatch.setattr(demos, "run_thinned", functools.partial(S.run_thinned, trials=8))
    out = tmp_path / f"{part}.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "array", "--part", part, "--out", str(out)])
    cli.main()
    assert out.exists() and "wavelengths" in capsys.readouterr().out.replace("wl", "wavelengths")
