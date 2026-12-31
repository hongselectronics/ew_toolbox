import math
import sys

import numpy as np
import pytest

from ew_toolbox.array import rcs as R


def test_reflection_of_standard_loads():
    assert complex(R.reflection(50.0)) == pytest.approx(0)
    assert complex(R.reflection(0.0)) == pytest.approx(-1)
    assert complex(R.reflection(np.inf)) == pytest.approx(1)
    assert complex(R.reflection(75.0)) == pytest.approx(0.2)


def test_antenna_mode_is_gain_squared():
    lam = 0.03
    assert R.antenna_mode_rcs(0.0, lam) == pytest.approx(lam ** 2 / (4 * math.pi))
    assert R.dbsm(R.antenna_mode_rcs(10.0, lam)) - R.dbsm(R.antenna_mode_rcs(0.0, lam)) == pytest.approx(20.0)


def test_matched_load_leaves_the_structural_mode_and_a_load_can_cancel_it():
    lam = 0.03
    sa = R.antenna_mode_rcs(7.0, lam)
    assert float(R.load_rcs(0.0, 0.5 * sa, 40.0, 7.0, lam)) == pytest.approx(0.5 * sa)
    g = -math.sqrt(0.5) * np.exp(1j * math.radians(40.0))
    assert float(R.load_rcs(g, 0.5 * sa, 40.0, 7.0, lam)) < 1e-12 * sa
    # with the antenna mismatched, multiple reflections: Gamma / (1 - Gamma Gamma_a)
    s = float(R.load_rcs(0.5, 0.0, 0.0, 7.0, lam, gamma_a=0.4))
    assert s == pytest.approx(sa * (0.5 / (1 - 0.2)) ** 2)


def test_split_modes_recovers_both():
    s, a = 0.3 - 0.1j, 0.5 + 0.2j
    out = R.split_modes(s, s - a, s + a)
    assert out["structural"] == s and out["antenna"] == pytest.approx(a) and abs(out["residual"]) < 1e-15


def test_plate_term_matches_physical_optics():
    r = R.array_rcs(np.array([0.0]), n=20, m=20, gamma_const=0.0, gamma_phased=0.0)
    assert r["structural"][0] == pytest.approx(r["plate_peak"], rel=1e-9)
    lam = r["wavelength"]
    assert r["plate_peak"] == pytest.approx(4 * math.pi * (20 * lam / 2) ** 4 / lam ** 2)


def test_plate_has_no_bragg_lobes_but_the_antenna_mode_does():
    d = 0.8
    th = np.array(R.bragg_angles(d, 0.0))
    r = R.array_rcs(th, d_wl=d, gamma_phased=0.0)
    i0 = int(np.argmin(np.abs(th)))
    off = [i for i in range(len(th)) if i != i0]
    assert np.all(R.dbsm(r["structural"][off]) < R.dbsm(r["structural"][i0]) - 40)
    assert np.all(R.dbsm(r["reflection"][off]) > R.dbsm(r["reflection"][i0]) - 6)


def test_phased_term_follows_the_beam_and_the_reflection_term_does_not():
    th = np.linspace(-80, 80, 3201)
    for scan in (-25.0, 10.0, 20.0):
        r = R.array_rcs(th, scan_deg=scan, structural=0.0)
        assert th[np.argmax(r["phased"])] == pytest.approx(scan, abs=0.2)
        assert th[np.argmax(r["reflection"])] == pytest.approx(0.0, abs=0.2)
    nonrecip = R.array_rcs(th, scan_deg=30.0, structural=0.0, gamma_const=0.0, t=-1)
    assert th[np.argmax(nonrecip["phased"])] == pytest.approx(0.0, abs=0.2)   # t = -1: the phases cancel


def test_half_wavelength_echo_bragg_lobe_can_outgrow_the_beam():
    th = np.linspace(-80, 80, 3201)
    r = R.array_rcs(th, scan_deg=40.0, structural=0.0, gamma_const=0.0)
    assert th[np.argmax(r["phased"])] == pytest.approx(R.bragg_angles(0.5, 40.0)[0], abs=0.3)   # about -21 deg


def test_bragg_angles():
    assert R.bragg_angles(0.8, 0.0) == pytest.approx([-38.682, 0.0, 38.682], abs=1e-3)
    assert -41.2 < R.bragg_angles(0.5, 20.0)[0] < -41.0


def test_quantization_raises_echo_lobes():
    th = np.linspace(-89, 89, 3561)
    side = np.ones(th.size, bool)
    for a in R.bragg_angles(0.5, 20.0):
        side &= np.abs(th - a) > 6
    worst = {}
    for bits in (None, 3):
        r = R.array_rcs(th, scan_deg=20.0, structural=0.0, gamma_const=0.0, bits=bits)
        worst[bits] = R.dbsm(r["phased"][side].max()) - R.dbsm(r["phased"].max())
    assert worst[3] > worst[None] + 6


def test_checkerboard_window_and_prrs():
    w = R.phase_window_deg(10.0)
    assert w == pytest.approx(36.87, abs=0.01)
    assert float(R.checkerboard_reduction_db(1, 0, 1, 180 + w)) == pytest.approx(-10.0, abs=1e-6)
    assert float(R.prrs_reduction_db(0.9)) == pytest.approx(-10.0)


def test_amc_phase_and_checkerboard_band():
    g = R.amc_reflection(np.array([1e9, 10e9, 100e9]), 10e9, 0.5)
    assert np.allclose(np.abs(g), 1.0)
    assert np.degrees(np.angle(g[1])) == pytest.approx(0.0, abs=1e-6)
    assert abs(np.degrees(np.angle(g[0]))) > 160 and abs(np.degrees(np.angle(g[2]))) > 160
    f = np.linspace(3e9, 20e9, 1701)
    pair = R.checkerboard_band(f, 7e9, 13e9, 0.5)
    single = R.checkerboard_band(f, 10e9, None, 0.5, metal=True)
    assert pair["fractional"] > 2 * single["fractional"] > 0.2


def test_albersheim_matches_known_values():
    assert R.albersheim_snr_db(0.9, 1e-6, 1) == pytest.approx(13.1, abs=0.2)     # Robertson's curve: about 13.2 dB
    assert R.albersheim_snr_db(0.9, 1e-6, 16) < R.albersheim_snr_db(0.9, 1e-6, 1) - 8


def test_radar_range_goes_as_the_fourth_root():
    r1 = R.radar_range_m(1.0, snr_db=13.0)
    assert float(R.radar_range_m(16.0, snr_db=13.0)) == pytest.approx(2 * r1)
    lam = R.C / 10e9                                                          # by hand
    noise = R.K_BOLTZMANN * 290 * 10 ** 0.4 * 1e6
    r4 = 1e4 * 10 ** 7 * lam ** 2 / ((4 * math.pi) ** 3 * noise * 10 ** 1.9)
    assert float(r1) == pytest.approx(r4 ** 0.25)


def test_horizon_four_thirds_earth():
    assert R.horizon_m(25.0, 0.0) == pytest.approx(4120 * math.sqrt(25.0), rel=0.01)   # 4.12 sqrt(h) km rule


@pytest.mark.parametrize("part", ["load", "array", "checkerboard", "range"])
def test_command(part, tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli
    out = tmp_path / f"{part}.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "antenna-rcs", "--part", part, "--out", str(out)])
    cli.main()
    assert out.exists() and "wrote" in capsys.readouterr().out
