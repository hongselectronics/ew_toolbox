"""Direction finding: arrays, estimators against the bound and textbook errors, recordings, a mobile fix."""

import numpy as np
import pytest

from ew_toolbox import df
from ew_toolbox.df import demos

F = 446e6
LAM = df.C / F


def _err(a, b):
    return float(np.angle(np.exp(1j * (a - b))))


def test_steering_follows_compass_convention():
    arr = df.Array([[0.0, LAM / 4], [LAM / 4, 0.0]])          # one element north, one east of the origin
    a = arr.steering(np.radians([0.0, 90.0]), F)
    assert np.angle(a[0, 0]) == pytest.approx(np.pi / 2)        # a wave from the north reaches the north element first
    assert np.angle(a[1, 1]) == pytest.approx(np.pi / 2)        # ... and one from the east, the east element
    assert np.angle(a[1, 0]) == pytest.approx(0.0, abs=1e-12)
    d = arr.steering_derivative(0.3, F)
    num = (arr.steering(0.3 + 1e-6, F) - arr.steering(0.3 - 1e-6, F)) / 2e-6
    assert np.allclose(d, num, atol=1e-5)


def test_circle_radius_and_ambiguity():
    r = df.uca_radius_for(F)
    arr = df.uca(5, r)
    gaps = np.linalg.norm(np.diff(np.r_[arr.positions, arr.positions[:1]], axis=0), axis=1)
    assert np.allclose(gaps, LAM / 2)
    assert arr.worst_ambiguity(F) < 0.5                         # half-wavelength neighbours: no lookalike bearings
    assert df.uca(5, df.uca_radius_for(F, spacing_wavelengths=1.0)).worst_ambiguity(F) > 0.8


@pytest.mark.parametrize("method", ["music", "capon", "bartlett"])
def test_single_source_is_found_all_round(method):
    arr = df.uca(5, df.uca_radius_for(F))
    for az in (3.0, 97.5, 181.2, 266.0, 351.9):
        x = df.snapshots(arr, F, [df.Source(az, 15.0)], 512, seed=int(az))
        b = df.bearing(x, arr, F, method)[0][0]
        assert abs(np.degrees(_err(b, np.radians(az)))) < 0.5


def test_music_meets_the_cramer_rao_bound():
    arr = df.uca(5, df.uca_radius_for(F))
    true = np.radians(73.37)
    for snr in (0.0, 20.0):
        e = [_err(df.bearing(df.snapshots(arr, F, [df.Source(73.37, snr)], 256, seed=t), arr, F, grid_deg=1.0)[0][0], true)
             for t in range(120)]
        rmse = np.sqrt(np.mean(np.square(e)))
        crb = df.crb_rad(arr, F, true, snr, 256)
        assert 0.85 * crb < rmse < 1.35 * crb


def test_crb_matches_the_line_array_formula():
    n, d = 8, LAM / 2
    arr = df.ula(n, d, axis_az_deg=90.0)                         # along east: broadside is north
    snr, samples = 10.0, 100
    k = 2 * np.pi / LAM
    # var(theta) = 6 / (N snr M (M^2 - 1) (k d cos(theta))^2) for one source on a line array
    expect = np.sqrt(6 / (samples * 10 ** (snr / 10) * n * (n ** 2 - 1) * (k * d) ** 2))
    assert df.crb_rad(arr, F, 0.0, snr, samples) == pytest.approx(expect, rel=1e-9)


def test_two_close_sources_need_music():
    lines, _, data = demos.run_spectra(plots=False)
    assert data["count"] == 2
    music = np.sort(data["found"]["MUSIC"])
    assert music == pytest.approx([95.0, 115.0], abs=1.5)
    for other in ("Bartlett", "Capon"):                          # both merge the pair into one lobe
        assert np.sum(np.abs(data["found"][other][:, None] - np.array([95.0, 115.0])) < 2.0) < 2
    assert abs(np.degrees(_err(data["cal"][0], np.radians(240.0)))) < 0.5
    assert np.max(np.abs(data["cal_gains"] / data["gains"] - 1)) < 0.02


def test_watson_watt_octantal_and_mismatch_errors():
    for s in (0.1, 0.2):
        az = np.linspace(0, 2 * np.pi, 3601)
        err = df.octantal_error_rad(az, s)
        assert np.abs(err).max() == pytest.approx((np.pi * s) ** 2 / 24, rel=0.05)    # small-spacing approximation
        peak = np.degrees(az[np.argmax(np.abs(err))]) % 45
        assert peak == pytest.approx(22.5, abs=1.0)
        assert abs(df.octantal_error_rad(np.radians(45.0), s)) < 1e-12
    ad = df.adcock(0.1 * LAM)
    for az in (10.0, 135.0, 250.0, 330.0):                     # sense antenna resolves the whole compass
        x = df.snapshots(ad, F, [df.Source(az, 40.0)], 4096, seed=3)
        oct_ = np.degrees(df.octantal_error_rad(np.radians(az), 0.1))
        assert np.degrees(_err(df.watson_watt(x), np.radians(az))) == pytest.approx(oct_, abs=0.1)
    rho = np.sqrt(2.0)                                           # 3 dB more gain on the E-W pair (Poisel eq. 20.34)
    g = np.array([1, rho, 1, rho, 1], complex)
    for az in (20.0, 45.0, 70.0):
        x = df.snapshots(ad, F, [df.Source(az, 40.0)], 4096, gains=g, seed=4)
        expect = np.degrees(np.arctan(rho * np.tan(np.radians(az)))) - az
        oct_ = np.degrees(df.octantal_error_rad(np.radians(az), 0.1))
        assert np.degrees(_err(df.watson_watt(x), np.radians(az))) == pytest.approx(expect + oct_, abs=0.5)


def test_interferometer_lists_every_consistent_angle():
    arr = df.ula(2, 0.4 * LAM)
    x = df.snapshots(arr, F, [df.Source(30.0, 30.0)], 2048, seed=5)
    # the line runs east-west, so the angle from its broadside (north) is the bearing itself
    found = df.interferometer(x[0], x[1], 0.4 * LAM, F)
    assert len(found) == 1 and np.degrees(found[0]) == pytest.approx(30.0, abs=0.5)
    arr = df.ula(2, 1.5 * LAM)
    x = df.snapshots(arr, F, [df.Source(30.0, 30.0)], 2048, seed=5)
    found = df.interferometer(x[0], x[1], 1.5 * LAM, F)
    assert len(found) == 3
    assert np.min(np.abs(np.degrees(found) - 30.0)) < 0.5


def test_spatial_smoothing_separates_a_coherent_reflection():
    lines, _, data = demos.run_multipath(plots=False)
    assert data["eig"][1] < 0.02 * data["eig"][0]              # rank one: the reflection is coherent
    assert np.sort(data["smooth"]) == pytest.approx([20.0, 55.0], abs=1.0)


def test_mobile_fix_contains_the_transmitter():
    lines, _, data = demos.run_fix(plots=False)
    assert data["miss_m"] < 200.0 and data["inside"]


def test_recordings_round_trip(tmp_path):
    arr = df.uca(5, df.uca_radius_for(F))
    gains = df.random_gains(5, 1.0, 40.0, seed=7)
    cal = df.snapshots(arr, F, [df.Source(0.0, 25.0)], 4096, gains=gains, seed=1)
    x = df.snapshots(arr, F, [df.Source(211.0, 12.0)], 4096, gains=gains, seed=2)
    np.save(tmp_path / "rec.npy", x.T.astype(np.complex64))              # samples first: transposed on load
    y = df.load_npy(tmp_path / "rec.npy", channels=5)
    assert y.shape == (5, 4096)
    g = df.calibrate(cal, arr, F, 0.0)
    b = df.bearing(df.apply_calibration(y, g), arr, F)[0][0]
    assert abs(np.degrees(_err(b, np.radians(211.0)))) < 0.5
    paths = df.save_rtl_u8(x / np.abs(x).max() * 0.9, tmp_path / "rec")
    z = df.load_rtl_u8(paths)
    assert z.shape == (5, 4096)
    b = df.bearing(df.apply_calibration(z, g), arr, F)[0][0]
    assert abs(np.degrees(_err(b, np.radians(211.0)))) < 1.0           # 8 bits are enough


def test_commands_draw_to_files_without_a_window(tmp_path):
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k != "MPLBACKEND"}
    out = tmp_path / "mp.png"
    code = ("import sys, matplotlib; from ew_toolbox import cli; "
            f"sys.argv = ['ew-toolbox', 'df-multipath', '--out', r'{out}']; cli.main(); "
            "print('backend', matplotlib.get_backend().lower())")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert run.returncode == 0, run.stderr
    assert "backend agg" in run.stdout and out.exists()


def test_command_line_leaves_an_ipython_console_backend_alone(monkeypatch):
    import types

    import matplotlib

    from ew_toolbox import cli

    calls = []
    monkeypatch.setattr(matplotlib, "use", lambda *a, **k: calls.append(a))
    monkeypatch.delenv("MPLBACKEND", raising=False)
    fake = types.SimpleNamespace(get_ipython=lambda: object())
    monkeypatch.setitem(__import__("sys").modules, "IPython", fake)
    cli._file_backend()
    assert calls == []
    monkeypatch.setitem(__import__("sys").modules, "IPython", types.SimpleNamespace(get_ipython=lambda: None))
    cli._file_backend()
    assert calls == [("Agg",)]


def test_web_scene_fixes_the_transmitter_on_a_coast():
    from ew_toolbox.web import STRAIT
    from ew_toolbox.web.dfscene import df as df_scene

    cols, rows = STRAIT.size
    e = STRAIT.e0 + (np.arange(cols) + 0.5) * STRAIT.step
    n = STRAIT.n1 - (np.arange(rows) + 0.5) * STRAIT.step
    E, N = np.meshgrid(e, n)
    z = np.where(E < 60.0, -50.0, 5.0)                                             # sea to the west, a plain to the east
    z = z + 700.0 * np.exp(-(((E - 105.0) / 6.0) ** 2 + ((N + 61.0) / 6.0) ** 2))   # one hill
    d = df_scene(STRAIT, z)
    stops, s = d["stops"], d["summary"]
    assert d["id"] == "df" and len(stops) == s["stops"] > 30
    assert all(abs(p["e"] - 67.0) < 0.5 for p in stops)                            # the road runs 7 km inland of the coast
    assert s["bearings"] == len(stops) and s["blocked"] == 0                       # nothing between the plain and the hill
    assert 1.5 < s["rms_error_deg"] < 6.0                                          # 2 deg compass and 3 deg site error
    fix = s["fix"]
    assert fix["inside"] and fix["miss_km"] < 3.0 and fix["major_km"] < 5.0
    majors = [p["fix"]["major_km"] for p in stops if "fix" in p]
    assert majors[-1] < 0.3 * majors[2]                                             # the ellipse tightens as bearings cross
    assert all(len(p["spectrum_db"]) == 180 and max(p["spectrum_db"]) == 0 for p in stops)
