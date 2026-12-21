"""Over-sea propagation: the sea surface, two and three rays on a curved Earth, smooth-earth diffraction,
the parabolic equation, and small-scale fading, checked against measurements and against each other."""

import sys

import numpy as np
import pytest

from ew_toolbox.sea import demos, pe, rays, refractivity, surface
from ew_toolbox.terrain import radio_horizon_km


def pe_at(cov, range_m, height_m):
    """Propagation factor at the grid range nearest ``range_m`` (no interpolation in range)."""
    i = int(np.argmin(np.abs(cov.range_m - range_m)))
    return float(np.interp(height_m, cov.height_m, cov.factor_db[i])), float(cov.range_m[i])


# ---------------------------------------------------------------------------------------------------- surface
def test_sea_water_permittivity_follows_itu_r_p527():
    eps = surface.sea_permittivity(np.array([0.1e9, 1e9, 10e9, 30e9]))
    assert 66 < eps[0].real < 75 and 66 < eps[1].real < 75          # about 70 below a few GHz
    assert 48 < eps[2].real < 62 and 15 < eps[3].real < 30           # relaxation brings it down above
    sigma = -eps.imag * 2 * np.pi * np.array([0.1e9, 1e9, 10e9, 30e9]) * surface.EPS0
    assert sigma[0] == pytest.approx(5.0, rel=0.02) and np.all(np.diff(sigma) > 0)


def test_reflection_is_minus_one_at_grazing_and_vertical_has_a_pseudo_brewster_dip():
    psi = np.radians(np.linspace(0.01, 30, 3000))
    h = surface.reflection(psi, 5.8e9, "H")
    v = surface.reflection(psi, 5.8e9, "V")
    assert h[0] == pytest.approx(-1.0, abs=0.01) and v[0] == pytest.approx(-1.0, abs=0.05)
    assert np.all(np.abs(h) <= 1) and np.all(np.abs(v) <= 1) and np.all(np.abs(h) > 0.85)
    brewster = np.degrees(psi[np.argmin(np.abs(v))])
    assert 4 < brewster < 12 and np.abs(v).min() < 0.3                # a few degrees over sea water
    with pytest.raises(ValueError):
        surface.reflection(psi, 5.8e9, "X")


def test_roughness_shadowing_and_the_rayleigh_criterion():
    psi = np.radians(1.0)
    assert surface.roughness(psi, 5.8e9, 0.0) == pytest.approx(1.0)
    sig = surface.wave_height_m(np.array([2.0, 5.0, 7.7, 10.0, 20.0]))
    mb, am = surface.roughness(psi, 5.8e9, sig), surface.roughness(psi, 5.8e9, sig, "ament")
    assert np.all(np.diff(mb) < 0) and np.all(mb >= am - 1e-12)      # Miller-Brown falls more slowly than Ament
    assert np.isfinite(surface.roughness(np.radians(30), 30e9, 5.0))   # no overflow when very rough
    lam = surface.C / 5.8e9
    assert surface.is_rough(psi, 5.8e9, 1.01 * lam / (8 * np.sin(psi))) and not surface.is_rough(psi, 5.8e9, 0.99 * lam / (8 * np.sin(psi)))
    s = surface.shadowing(np.radians([0.01, 0.3, 3.0, 20.0, 60.0]), surface.slope_rms(7.7))
    assert np.all(np.diff(s) > 0) and s[0] < 0.01 and s[-1] > 0.95
    with pytest.raises(ValueError):
        surface.roughness(psi, 5.8e9, 0.1, "other")


# ---------------------------------------------------------------------------------------------------- geometry
def test_curved_earth_geometry_is_specular_and_matches_the_textbook_approximation():
    d, h1, h2 = 37.2e3, 190.0, 25.0
    g = rays.geometry(d, h1, h2)
    ae = 4 / 3 * rays.EARTH_RADIUS_M
    h1p, h2p = h1 - float(g.d1) ** 2 / (2 * ae), h2 - float(g.d2) ** 2 / (2 * ae)
    assert float(g.delta) == pytest.approx(2 * h1p * h2p / d, rel=0.01)                  # 2 h1' h2' / d
    assert float(g.grazing) == pytest.approx(np.arctan((h1p + h2p) / d), rel=0.02)
    assert float(rays.geometry(d, h1, h2, k_factor=1e9).delta) == pytest.approx(2 * h1 * h2 / d, rel=1e-3)
    swapped = rays.geometry(d, h2, h1)
    assert float(swapped.delta) == pytest.approx(float(g.delta), rel=1e-6) and float(swapped.d1) == pytest.approx(float(g.d2), rel=1e-6)
    assert 0.8 < float(g.divergence) < 1.0
    far = rays.geometry(60e3, 10.0, 10.0)
    assert not bool(far.visible) and np.isnan(far.delta)                                  # past the horizon
    assert rays.horizon_m(10.0, 10.0) / 1e3 == pytest.approx(radio_horizon_km(10.0, 10.0), rel=1e-3)


def test_path_difference_grows_with_the_earth_radius_factor_as_on_the_japanese_over_sea_path():
    # Inoue and Akiyama (1974): 37.2 km, antennas about 190 m and 25 m, measured median path differences
    # 21, 22.5 and 24 cm at K = 1.2, 1.4 and 1.6. The model shows the same climb (but 5 to 6 cm shorter;
    # see docs/sea.md) and reaches the flat-Earth 25.5 cm as K grows without bound.
    deltas = [100 * float(rays.geometry(37.2e3, 190.0, 25.0, k).delta) for k in (1.2, 1.4, 1.6)]
    assert np.all(np.diff(deltas) > 0) and 1.5 < deltas[2] - deltas[0] < 4.0
    assert 14 < deltas[0] < deltas[2] < 19
    assert 100 * float(rays.geometry(37.2e3, 190.0, 25.0, 1e9).delta) == pytest.approx(25.5, abs=0.1)


def test_land_to_ship_null_and_break_distances():
    # Sun et al. (2026), 5.8 GHz, Tx 25 m, Rx 4 m: received power "drops substantially around 4 km"
    path = rays.SeaPath(5.8e9, 25.0, 4.0, wind_ms=7.7)
    d = np.linspace(1e3, 10e3, 9001)
    pf = rays.propagation_factor_db(path, d)
    assert 3.5e3 < d[np.argmin(pf)] < 4.0e3 and pf.min() < -12
    assert rays.first_null_m(25, 4, 5.8e9) == pytest.approx(3.87e3, rel=0.01)
    assert rays.break_distance_m(25, 4, 5.8e9) == pytest.approx(7.74e3, rel=0.01)
    assert rays.d06_p1546_m(25, 4, 5.8e9) == pytest.approx(12.6e3, rel=0.01)                 # the paper's formula
    assert path.d06 == pytest.approx(rays.d06_p1546_m(25, 4, 5.8e9), rel=0.15)                # exact clearance search
    assert path.d06 < path.horizon == pytest.approx(28.85e3, rel=0.01)


# ---------------------------------------------------------------------------------------------------- PE
def test_parabolic_equation_reproduces_the_two_ray_lobes_inside_the_horizon():
    f = 3e9
    cov = pe.solve(f, 20.0, 15e3, 120.0, n_out_range=300, n_out_height=400)
    path = rays.SeaPath(f, 20.0, 10.0, wind_ms=0.0)
    h = np.linspace(2, 110, 300)
    for target in (6e3, 12e3):
        i = int(np.argmin(np.abs(cov.range_m - target)))
        p = np.interp(h, cov.height_m, cov.factor_db[i])
        r = rays.propagation_factor_db(path, cov.range_m[i], h)
        ok = (p > -10) & (r > -10)
        assert np.corrcoef(p[ok], r[ok])[0, 1] > 0.97 and np.mean(np.abs(p[ok] - r[ok])) < 1.5
        assert p.max() == pytest.approx(6.0, abs=1.0)                                       # lobes up to twice the field


def test_parabolic_equation_and_p526_agree_in_the_shadow():
    f = 1e9
    cov = pe.solve(f, 5.0, 60e3, 60.0)
    for r in (30e3, 45e3, 60e3):
        got, at = pe_at(cov, r, 5.0)
        assert got == pytest.approx(float(rays.smooth_earth_db(at, 5.0, 5.0, f)), abs=2.0)
    path = rays.SeaPath(f, 5.0, 5.0, wind_ms=0.0)
    assert float(rays.propagation_factor_db(path, 45e3)) == pytest.approx(float(rays.smooth_earth_db(45e3, 5.0, 5.0, f)))
    free = pe.solve(f, 5.0, 60e3, 60.0)
    assert free.loss_db().shape == free.factor_db.shape and np.all(np.diff(free.range_m) > 0)


def test_an_evaporation_duct_traps_high_frequencies_and_leaks_low_ones():
    duct = lambda z: refractivity.evaporation(z, 15.0)                                       # noqa: E731
    gain = {}
    for f in (1e9, 10e9):
        std = pe.solve(f, 5.0, 40e3, 40.0)
        dct = pe.solve(f, 5.0, 40e3, 40.0, profile=duct)
        gain[f] = pe_at(dct, 40e3, 5.0)[0] - pe_at(std, 40e3, 5.0)[0]
    assert gain[10e9] > 30 and gain[10e9] - gain[1e9] > 20
    assert pe_at(pe.solve(10e9, 5.0, 40e3, 40.0, profile=duct), 40e3, 5.0)[0] > 0             # above free space
    cut = [refractivity.trapped_cutoff_hz(lambda z, h=h: refractivity.evaporation(z, h)) for h in (5, 10, 15, 20, 40)]
    assert np.all(np.diff(cut) < 0) and 2.5e9 < cut[1] < 4.5e9 and 1e9 < 10e9
    assert refractivity.trapped_cutoff_hz(refractivity.standard) == float("inf")
    top, deficit = refractivity.duct_deficit(lambda z: refractivity.surface_duct(z, 150, 50, 40))
    assert deficit > 20 and top > 150


def test_three_ray_duct_model_leaks_more_at_low_frequency():
    assert rays.duct_leakage_exponent(1e9) == pytest.approx(2.1)
    assert rays.duct_leakage_exponent(5.8e9) == pytest.approx(2.1 * 5.8**-1.021)
    assert float(rays.duct_effective_height_m(11.0, 3.0, 3.0)) == pytest.approx(11 + 0.157 * 17)
    far = 60e3
    with_duct = {f: float(rays.propagation_factor_db(rays.SeaPath(f, 15, 5, duct_m=12.0), far)) for f in (2e9, 9.4e9)}
    without = float(rays.propagation_factor_db(rays.SeaPath(9.4e9, 15, 5), far))
    assert with_duct[9.4e9] > without + 50 and with_duct[9.4e9] > with_duct[2e9] + 3
    d = np.linspace(8e3, 25e3, 2000)
    curve = rays.propagation_factor_db(rays.SeaPath(9.4e9, 15, 5, duct_m=12.0), d)
    assert np.max(np.abs(np.diff(curve))) < 1.0                                             # no jump at the hand-over


# ---------------------------------------------------------------------------------------------------- fading
def test_jittered_two_rays_reproduce_the_measured_small_scale_fading():
    # Dahman et al. (2019): within 1 / 2 / 5 dB of the local mean 83 / 96 / 99 % of the time at 1.39 GHz
    # and 32 / 61 / 93 % at 4.5 GHz, fitted with a jitter of about 0.39 cm. Over eight seeds the model gives
    # 89 / 98 / 100 % and 52 / 73 / 95 % (spread about 3 points): right at 1.39 GHz and at 5 dB, too narrow
    # within 1 to 2 dB at 4.5 GHz (docs/sea.md)
    _, _, data = demos.run_fading(plots=False)
    low, high = (np.abs(data["ssf"][f]) for f in (1.39e9, 4.5e9))
    frac = lambda a, t: 100 * np.mean(a <= t)                                                # noqa: E731
    assert frac(low, 1) == pytest.approx(83, abs=10) and frac(low, 2) == pytest.approx(96, abs=4) and frac(low, 5) > 97
    assert frac(high, 5) == pytest.approx(93, abs=5) and frac(high, 2) == pytest.approx(61, abs=20)
    assert frac(high, 1) < frac(low, 1) - 15 and np.std(data["ssf"][4.5e9]) > 2 * np.std(data["ssf"][1.39e9])
    lam = surface.C / 4.5e9
    rng = np.random.default_rng(0)
    # at a null of a perfect -1 reflection the power swings as a chi-squared variable with variance
    # 2 (2 pi sigma / lambda)^4; a flat calm sea at a grazing angle of 0.1 degree is within 0.5 % of that
    flat = rays.SeaPath(4.5e9, 30, 18.5, wind_ms=0.0, k_factor=1e9)
    p = rays.fading_series(flat, 25e3, np.full(200_000, -float(rays.geometry(25e3, 30, 18.5, 1e9).delta)), 0.0039, rng=rng)
    lin = 10 ** (p / 10)
    assert np.var(lin) == pytest.approx(2 * (2 * np.pi * 0.0039 / lam) ** 4, rel=0.25)


# ---------------------------------------------------------------------------------------------------- commands
def test_sea_commands(tmp_path, monkeypatch, capsys):
    from ew_toolbox.cli import main

    runs = [["sea-link", "--max-km", "20", "--no-pe"],
            ["sea-link", "--freq-mhz", "3000", "--h1-m", "15", "--h2-m", "5", "--max-km", "30", "--duct-m", "12"],
            ["sea-coverage", "--freq-mhz", "3000", "--max-km", "30", "--max-height-m", "60", "--ducts", "0,20"],
            ["sea-fading", "--hours", "0.5"]]
    for k, argv in enumerate(runs):
        out = tmp_path / f"s{k}.png"
        monkeypatch.setattr(sys, "argv", ["ew-toolbox", *argv, "--out", str(out)])
        main()
        assert out.stat().st_size > 20_000
    text = capsys.readouterr().out
    assert "outermost null" in text and "duct 20 m" in text and "1.39 GHz" in text and "traps frequencies above" in text


def test_spectrum_paths_carry_the_sea_reflection_only_over_water():
    from ew_toolbox.web.spectrum import _sea_db

    d = np.linspace(0, 80, 400)                                                              # km along the path
    sea = np.zeros_like(d)
    land = np.where(d < 30, 50.0, 0.0)                                                       # a coast under the reflection point
    vals = [_sea_db(np.linspace(0, r, 400), np.zeros(400), 25.0, 8000.0, 1e9) for r in np.linspace(20, 80, 300)]
    assert min(vals) > -6.1 and max(vals) > 10 and np.ptp(vals) > 15                         # lobes: up to +6 dB, deep nulls
    g = rays.geometry(80e3, 25.0, 8000.0)
    assert float(g.d1) < 30e3                                                                # the point is near the low antenna
    assert _sea_db(d, land, 25.0, 8000.0, 1e9) == 0.0 and _sea_db(d, sea, 25.0, 8000.0, 1e9) != 0.0
    assert _sea_db(np.array([0.0]), np.array([0.0]), 25.0, 8000.0, 1e9) == 0.0
