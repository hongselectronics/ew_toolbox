"""Ground wave over a spherical Earth: the residue series, its roots, and the plane-Earth limit."""
import numpy as np
import pytest

from ew_toolbox.hf.hfswr import HFSWR, NMI_KM, norton_factor_db, ship_rcs_m2
from ew_toolbox.hf.surface import (
    DRY_GROUND,
    EARTH_RADIUS_KM,
    SEA,
    WET_GROUND,
    airy,
    airy_zeros,
    basic_transmission_loss_db,
    faddeeva,
    fock_roots,
    ground_wave_attenuation,
    ground_wave_field_dbuv,
    norton_attenuation,
    numerical_distance,
    residue_attenuation,
    sommerfeld_attenuation,
    surface_impedance,
)


def db(w):
    return 20 * np.log10(np.abs(w))


@pytest.mark.parametrize("f_mhz, d_km, n_s, published_db", [(1.0, 5000.0, 301.0, 536.5), (0.45, 3000.0, 315.0, 264.3)])
def test_published_ntia_cases(f_mhz, d_km, n_s, published_db):
    # NTIA/ITS LF/MF model test data (github.com/NTIA/LFMF-test-data, LFMF_Examples.csv): the vertically polarized
    # cases at ground level (the second has both ends 1 m up, which changes nothing at 0.45 MHz), eps_r 15,
    # sigma 0.005 S/m. That model takes its effective Earth radius from the surface refractivity N_s.
    radius_km = 6370.0 / (1.0 - 0.04665 * np.exp(0.005577 * n_s))
    loss = basic_transmission_loss_db(d_km, f_mhz, 15.0, 0.005, k_factor=radius_km / EARTH_RADIUS_KM)
    assert float(loss) == pytest.approx(published_db, abs=0.06)


def test_sphere_tends_to_the_plane_at_short_range():
    for ground in (SEA, WET_GROUND, DRY_GROUND):
        for f in (3.0, 10.0, 30.0):
            scale = (np.pi * f * 1e6 / 299_792_458.0 * 4 / 3 * EARTH_RADIUS_KM * 1e3) ** (1 / 3)
            d = np.array([0.1, 0.2, 0.42]) * 4 / 3 * EARTH_RADIUS_KM / scale       # x = 0.1, 0.2, 0.42
            gap = db(sommerfeld_attenuation(d, f, **ground)) - db(residue_attenuation(d, f, **ground))
            assert 0.0 < gap[0] < 0.16 and gap[0] < gap[1] < 0.45 and 0.4 < gap[2] < 1.5     # curvature only adds loss
            # and the join between the two is smooth: no kink where one hands over to the other
            near = np.linspace(0.04, 0.11, 40) * 4 / 3 * EARTH_RADIUS_KM / scale
            assert np.abs(np.diff(db(ground_wave_attenuation(near, f, **ground)), 2)).max() < 0.03
    assert abs(ground_wave_attenuation(0.0, 5.0, **SEA)) == pytest.approx(1.0)


def test_series_has_converged_and_decays_at_a_fixed_rate_far_out():
    d = np.array([10.0, 30.0, 100.0, 300.0])
    assert db(residue_attenuation(d, 10.0, **SEA, terms=200)) == pytest.approx(
        db(residue_attenuation(d, 10.0, **SEA, terms=800)), abs=0.01)
    # far beyond the horizon only the first term is left: a fixed number of dB per km, set by its root
    scale = (np.pi * 10e6 / 299_792_458.0 * 4 / 3 * EARTH_RADIUS_KM * 1e3) ** (1 / 3)
    q = -1j * scale * surface_impedance(10.0, **SEA)
    rate = -20 / np.log(10) * fock_roots(q, 4)[0].imag * scale / (4 / 3 * EARTH_RADIUS_KM)     # dB per km
    far = db(ground_wave_attenuation(np.array([1500.0, 1600.0]), 10.0, **SEA)) - 10 * np.log10([1500.0, 1600.0])
    assert (far[0] - far[1]) / 100.0 == pytest.approx(rate, rel=1e-3) and 0.1 < rate < 0.3


def test_roots_run_from_the_zeros_of_the_airy_derivative_to_the_zeros_of_airy():
    a, ap = airy_zeros(5)
    assert a == pytest.approx([-2.33810741, -4.08794944, -5.52055983, -6.78670809, -7.94413359], abs=1e-8)
    assert ap == pytest.approx([-1.01879297, -3.24819758, -4.82009921, -6.16330736, -7.37217726], abs=1e-8)
    turn = np.exp(-1j * np.pi / 3)
    assert fock_roots(0.0, 5) == pytest.approx(-ap * turn, abs=1e-9)             # perfectly conducting ground
    assert fock_roots(1e6, 5) == pytest.approx(-a * turn, abs=1e-5)              # a very poor one
    # each root satisfies its equation, on both sides of the switch between the two starting points
    for q in (0.57 * np.exp(-0.25j * np.pi), 2.9 * np.exp(-0.3j * np.pi), 3.1 * np.exp(-0.3j * np.pi),
              24.0 * np.exp(-0.48j * np.pi)):
        t = fock_roots(q, 120)
        z = t * np.exp(-2j * np.pi / 3)
        ai, aip = airy(z)
        big = q * np.exp(2j * np.pi / 3)
        assert np.max(np.abs(aip - big * ai) / (np.abs(aip) + np.abs(big * ai))) < 1e-8
        assert np.all(np.diff(np.abs(t)) > 0.2)                                   # none found twice
    assert fock_roots(2.9 * np.exp(-0.3j * np.pi), 6) == pytest.approx(fock_roots(3.1 * np.exp(-0.3j * np.pi), 6),
                                                                       abs=0.05)


def test_special_functions_against_scipy():
    special = pytest.importorskip("scipy.special")
    rng = np.random.default_rng(1)
    z = -rng.uniform(0, 160, 4000) + 1j * rng.uniform(-3, 3, 4000)
    ai, aip = airy(z)
    ref_ai, ref_aip = special.airy(z)[:2]
    size = np.sqrt(np.abs(ref_ai) ** 2 + np.abs(ref_aip) ** 2 / np.maximum(np.abs(z), 1))
    assert np.max(np.abs(ai - ref_ai) / size) < 2e-9
    assert np.max(np.abs(aip - ref_aip) / (size * np.maximum(np.abs(z), 1) ** 0.5)) < 2e-9
    a, ap = airy_zeros(300)
    assert a == pytest.approx(special.ai_zeros(300)[0], abs=1e-9) and ap == pytest.approx(special.ai_zeros(300)[1], abs=1e-9)
    w = rng.normal(size=2000) * 6 + 1j * np.abs(rng.normal(size=2000) * 6)
    assert np.max(np.abs(faddeeva(w) - special.wofz(w))) < 1e-12


def test_plane_earth_function_limits():
    assert faddeeva(0.0) == pytest.approx(1.0)
    assert faddeeva(2.0j) == pytest.approx(0.2553956763105057)                   # exp(4) erfc(2)
    assert abs(sommerfeld_attenuation(0.0, 5.0, **SEA)) == pytest.approx(1.0)
    # large numerical distance: |F| -> 1 / (2 p), and Norton's fit follows the exact function there
    p = float(numerical_distance(300.0, 25.0, **DRY_GROUND))
    assert abs(sommerfeld_attenuation(300.0, 25.0, **DRY_GROUND)) == pytest.approx(1 / (2 * p), rel=0.02)
    assert db(norton_attenuation(p)) == pytest.approx(db(sommerfeld_attenuation(300.0, 25.0, **DRY_GROUND)), abs=0.2)
    d = np.array([10.0, 100.0])
    assert ground_wave_field_dbuv(d, 5.0, **SEA, curved=False) == pytest.approx(
        109.5 + db(norton_attenuation(numerical_distance(d, 5.0, **SEA))) - 20 * np.log10(d))


def test_curvature_loss_over_the_sea():
    # the Earth's curvature costs little inside 50 km and many dB beyond 200 km, more at higher frequency
    for f, at_50, at_200 in ((3.0, 0.6, 4.5), (5.0, 0.7, 5.4), (13.0, 1.0, 7.1), (25.0, 1.2, 15.8)):
        d = np.array([50.0, 200.0])
        extra = db(sommerfeld_attenuation(d, f, **SEA)) - db(ground_wave_attenuation(d, f, **SEA))
        assert extra == pytest.approx([at_50, at_200], abs=0.06)
    # Fabrizio (2013), sec. 5.1.2: at 5 MHz and 200 km over a smooth sea the two-way path term
    # L_b^2 lambda^2 / 4 pi is "approximately 230 dB", read from curves for 4 S/m
    lam = 299.792458 / 5.0
    term = lambda k: 2 * float(basic_transmission_loss_db(200.0, 5.0, 80.0, 4.0, k)) + 10 * np.log10(lam ** 2 / (4 * np.pi))
    assert term(4 / 3) == pytest.approx(225.5, abs=0.1) and term(1.0) == pytest.approx(229.0, abs=0.1)
    plane = 2 * (32.45 + 20 * np.log10(5.0 * 200.0) - float(db(sommerfeld_attenuation(200.0, 5.0, 80.0, 4.0))))
    assert plane + 10 * np.log10(lam ** 2 / (4 * np.pi)) == pytest.approx(214.9, abs=0.1)


def test_radar_carries_the_path_loss_once_each_way():
    radar = HFSWR(f_mhz=4.5)
    rcs = ship_rcs_m2(4.5, 4.2)
    near, far = 100.0, 300.0
    drop = float(radar.target_snr_db(rcs, near) - radar.target_snr_db(rcs, far))
    one_way = float(norton_factor_db(near, 4.5) - norton_factor_db(far, 4.5))
    assert drop == pytest.approx(40 * np.log10(far / near) + 2 * one_way, abs=1e-6)
    assert float(norton_factor_db(150 * NMI_KM, 3.6)) == pytest.approx(-9.28, abs=0.05)      # at the calibration point
    assert float(norton_factor_db(150 * NMI_KM, 3.6, curved=False)) == pytest.approx(-1.5, abs=0.1)
    # by day at 3.6 MHz the calibrated radar holds a 4.2 kt ship to about the 200 nmi economic-zone limit
    assert HFSWR(f_mhz=3.6).detection_range_km(ship_rcs_m2(3.6, 4.2)) == pytest.approx(200 * NMI_KM, rel=0.06)


def test_groundwave_command(tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli

    out = tmp_path / "gw.png"
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-groundwave", "--freqs", "5", "--distances-km", "50,200",
                                     "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert "spherical Earth" in text and "Loss added by the Earth's curvature" in text and out.stat().st_size > 20_000
    row = [line for line in text.splitlines() if line.split()[:2] == ["5", "sea"]]
    assert [float(v) for v in row[0].split()[2:]] == pytest.approx([74.2, 55.9], abs=0.05)       # field, dBuV/m
    assert [float(v) for v in row[1].split()[2:]] == pytest.approx([0.7, 5.4], abs=0.05)         # curvature loss, dB
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "hf-groundwave", "--freqs", "5", "--distances-km", "50,200",
                                     "--flat-earth", "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert "plane Earth" in text and "curvature" not in text
    row = [line for line in text.splitlines() if line.split()[:2] == ["5", "sea"]]
    assert [float(v) for v in row[0].split()[2:]] == pytest.approx([75.0, 61.3], abs=0.05)
