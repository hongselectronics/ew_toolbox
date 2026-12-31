import math
import sys

import numpy as np
import pytest

from ew_toolbox.hf import fading as F


def test_presets_follow_f1487():
    assert F.CHANNELS["mid-moderate"] == (1e-3, 0.5)
    assert F.CHANNELS["high-disturbed"] == (7e-3, 30.0)
    assert F.channel("poor") == (2e-3, 1.0) and F.channel((3e-3, 2.0)) == (3e-3, 2.0)
    with pytest.raises(ValueError):
        F.channel("nowhere")


def test_tap_is_unit_power_rayleigh_with_gaussian_doppler():
    g = F.tap(int(400 * 500), 500.0, 1.0, rng=0)
    assert np.mean(np.abs(g) ** 2) == pytest.approx(1.0, abs=0.08)
    assert np.mean(np.abs(g) ** 2 < 0.1) == pytest.approx(1 - math.exp(-0.1), abs=0.02)
    f, p = F.doppler_spectrum(g, 500.0)
    assert math.sqrt(np.sum(f ** 2 * p) * (f[1] - f[0])) == pytest.approx(0.5, rel=0.08)   # 2 sigma = spread
    k = int(0.3 * 500)                                       # autocorrelation exp(-2 pi^2 sigma^2 tau^2)
    r = np.mean(g[k:] * np.conj(g[:-k])).real / np.mean(np.abs(g) ** 2)
    assert r == pytest.approx(math.exp(-2 * math.pi ** 2 * 0.25 * 0.3 ** 2), abs=0.08)


def test_tap_shift_and_zero_spread():
    g = F.tap(4000, 1000.0, 0.0, rng=1, shift_hz=5.0)
    assert np.allclose(np.abs(g), 1.0)
    assert np.angle(g[1] / g[0]) == pytest.approx(2 * np.pi * 5.0 / 1000.0)


def test_delay_is_exact_for_fractions_of_a_sample():
    fs = 8000.0
    x = np.exp(2j * np.pi * 300 * np.arange(4000) / fs)
    y = F.delay(x, 0.123e-3, fs)
    assert np.angle(y[2000] / x[2000]) == pytest.approx(-2 * np.pi * 300 * 0.123e-3, abs=1e-6)


def test_two_paths_notch_every_inverse_delay():
    t, f, H = F.response(8000.0, (1e-3, 0.0), seconds=1.0, band_hz=3000.0, n_freq=3001, rng=4)
    row = H[0]
    nulls = f[1:-1][(row[1:-1] < row[:-2]) & (row[1:-1] < row[2:])]
    assert np.allclose(np.diff(nulls), 1000.0, atol=2.0)


def test_signals_take_a_channel():
    from ew_toolbox.modclass import signals as S
    x, fs, truth = S.make("QPSK", 20, np.random.default_rng(0), channel="poor")
    assert truth["channel"] == "poor" and np.isfinite(x).all()


def test_slow_agc_flattens_slow_fading_only():
    from ew_toolbox.modclass import identify as I
    fs = 8000.0
    t = np.arange(int(4 * fs)) / fs
    slow = (1 + 0.8 * np.sin(2 * np.pi * 0.25 * t)) * np.exp(2j * np.pi * 500 * t)   # 4 s fade
    keyed = (np.sin(2 * np.pi * 8 * t) > 0) * np.exp(2j * np.pi * 500 * t)          # 16 keys a second
    a = np.abs(I._agc(slow, fs))
    assert np.std(a[4000:-4000]) / np.mean(a[4000:-4000]) < 0.05
    b = np.abs(I._agc(keyed, fs))
    assert np.mean(b[b > 0.5 * b.max()]) / max(np.mean(b[b < 0.5 * b.max()]), 1e-9) > 10


def test_command(tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli
    out = tmp_path / "f.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "hf-fading", "--no-curves", "--out", str(out)])
    cli.main()
    assert out.exists() and "Doppler spectrum" in capsys.readouterr().out
