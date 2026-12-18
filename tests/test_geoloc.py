import numpy as np
import pytest

from ew_toolbox.geoloc import (
    LocalFrame,
    aoa_scene,
    caf_peak,
    cross_ambiguity,
    ecef2lla,
    enu_basis,
    fdoa_scene,
    frac_delay,
    gdop_map,
    lla2ecef,
    locate,
    monte_carlo_coverage,
    tdoa_crlb_s,
    tdoa_scene,
    wrap_angle,
    xcorr_delay,
)
from ew_toolbox.geoloc.dsp import bandlimited_noise, tdoa_accuracy_vs_snr
from ew_toolbox.geoloc.scenarios import simulate_caf_recordings
from ew_toolbox.geoloc.solver import chi2_2dof_ppf


def test_geodesy_round_trip_and_curvature():
    lat, lon, h = 35.0, -106.5, 1600.0
    out = ecef2lla(lla2ecef(lat, lon, h))
    assert np.allclose(out, (lat, lon, h), atol=1e-6)
    e, n, u = enu_basis(lat, lon)
    B = np.stack([e, n, u])
    assert np.allclose(B @ B.T, np.eye(3), atol=1e-12)
    fr = LocalFrame(lat, lon, h)
    rise = ecef2lla(fr.enu2ecef(50e3, 0.0))[2] - h       # tangent plane leaves the ellipsoid: d^2 / 2R
    assert rise == pytest.approx(50e3 ** 2 / (2 * 6371e3), rel=0.02)
    assert ecef2lla(fr.ground(30.0, -20.0))[2] == pytest.approx(h, abs=1e-6)


def test_chi2_two_dof_quantile():
    assert chi2_2dof_ppf(0.95) == pytest.approx(5.991464547, rel=1e-9)
    assert wrap_angle(np.radians(359.0) - np.radians(1.0)) == pytest.approx(np.radians(-2.0))


@pytest.mark.parametrize("make, kwargs", [
    (tdoa_scene, {}),
    (fdoa_scene, {"times_s": (0.0, 6.0, 12.0)}),
    (aoa_scene, {}),
])
def test_noise_free_measurements_recover_the_truth(make, kwargs):
    sc = make(**kwargs)
    z = sc.problem.model(sc.x_true)
    x0 = sc.frame.ground(*sc.sensors_en_km.mean(0)) if make is aoa_scene else None
    fix = locate(sc.problem, z, sc.frame, x0=x0)
    assert np.hypot(*fix.offset_en(sc.x_true)) < 0.5
    assert fix.chi2 < 1e-6


def test_tdoa_ellipse_is_honest_only_with_the_correlated_covariance():
    sc = tdoa_scene()
    rng = np.random.default_rng(11)
    ok, errs = monte_carlo_coverage(sc.problem, sc.x_true, sc.frame, trials=300, rng=rng)
    bad, _ = monte_carlo_coverage(sc.problem, sc.x_true, sc.frame, trials=300, rng=rng,
                                  assumed=tdoa_scene(correlated=False).problem)
    assert 0.91 <= ok <= 0.99
    assert bad < 0.86
    assert np.allclose(errs.mean(0), 0.0, atol=2.0)        # unbiased to ~metres


def test_clock_bias_moves_the_fix_and_chi2_flags_it():
    sc = tdoa_scene()
    rng = np.random.default_rng(5)
    z = sc.problem.measure(sc.x_true, rng, bias_s=[0, 1e-6, 0, 0])
    fix = locate(sc.problem, z, sc.frame)
    assert np.hypot(*fix.offset_en(sc.x_true)) > 100.0
    assert fix.chi2 > 20.0                                   # 1 dof: noise alone gives > 20 with p ~ 1e-5


def test_more_fdoa_snapshots_shrink_the_ellipse():
    rng = np.random.default_rng(2)
    majors = []
    for k in (1, 3, 10):
        sc = fdoa_scene(times_s=np.arange(k) * 6.0)
        fix = locate(sc.problem, sc.problem.measure(sc.x_true, rng), sc.frame)
        majors.append(fix.summary()[0])
    assert majors[0] > majors[1] > majors[2]


def test_aoa_handles_bearings_across_north():
    # emitter almost due north of site 0: bearings near 0 / 360 deg must wrap, not jump
    sc = aoa_scene(emitter_km=(-0.05, 20.0))
    z = sc.problem.model(sc.x_true)
    assert np.any(np.abs(z) < np.radians(1.0))
    z = z.copy()
    z[0] += 2 * np.pi                                        # the same bearing, written as ~360 deg
    fix = locate(sc.problem, z, sc.frame, x0=sc.frame.ground(5.0, 15.0))
    assert np.hypot(*fix.offset_en(sc.x_true)) < 1.0


def test_gdop_is_best_inside_the_array_and_scales_with_timing_error():
    sc = tdoa_scene()
    g, m = gdop_map(sc.problem, sc.frame, half_km=60, n=61)
    centre = m[np.argmin(np.abs(g - 2)), np.argmin(np.abs(g - 5))]
    assert centre < 60.0 and m[0, 0] > 10 * centre
    _, m2 = gdop_map(tdoa_scene(sigma_ns=60.0).problem, sc.frame, half_km=60, n=61)
    assert np.allclose(m2 / m, 2.0, rtol=1e-3)


def test_xcorr_fractional_delay_and_crlb():
    rng = np.random.default_rng(0)
    s = bandlimited_noise(4096, 10e6, 2e6, rng)
    assert xcorr_delay(frac_delay(s, 7.3), s) == pytest.approx(7.3, abs=0.05)
    assert xcorr_delay(s, frac_delay(s, 4.0)) == pytest.approx(-4.0, abs=0.05)
    assert tdoa_crlb_s(1e6, 1000, 1e6, 1e6) == pytest.approx(1 / (2 * np.pi * 1e6 * np.sqrt(1000 * 1e12 / (1 + 2e6))))
    res = tdoa_accuracy_vs_snr(snrs_db=[10, 20], trials=60, rng=rng)
    assert np.all(res["rms_s"] < 1.6 * res["crlb_s"]) and np.all(res["rms_s"] > 0.6 * res["crlb_s"])


def test_cross_ambiguity_recovers_tdoa_and_fdoa():
    sc = fdoa_scene()
    fs = 200e3
    r0, r1, tau, nu = simulate_caf_recordings(sc, fs_hz=fs, duration_s=0.25, rng=np.random.default_rng(4))
    L, D, P = cross_ambiguity(r0, r1, fs, max_lag=60, max_doppler_hz=1500.0)
    th, nh = caf_peak(L, D, P, fs)
    assert abs(th - tau) < 0.2 / fs
    assert abs(nh - nu) < 0.05


def test_tdoa_animation(tmp_path):
    from PIL import Image

    from ew_toolbox.geoloc import demos
    from ew_toolbox.geoloc.plots import animate_tdoa

    _, _, run = demos.run_tdoa(trials=0, plots=False)
    out = tmp_path / "tdoa.gif"
    frames = animate_tdoa(run["scene"], run["z"], run["fix"], out, dpi=40)
    assert frames == 48 + 3 * 12 + 12 + 30                          # the pulse, three hyperbolas, the fix, a hold
    with Image.open(out) as im:
        assert abs(im.size[0] - 264) <= 1 and abs(im.size[1] - 256) <= 1
        assert 40 < im.n_frames <= frames                           # identical frames of the hold are merged
        im.seek(im.n_frames - 1)
        last = np.asarray(im.convert("RGB")).astype(int)
    # the three hyperbolas are drawn in three colours by the end
    for colour in ((31, 119, 180), (214, 39, 40), (44, 160, 44)):
        assert (np.abs(last - np.array(colour)).max(axis=2) < 60).sum() > 30

