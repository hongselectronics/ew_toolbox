import math
import sys

import numpy as np

from ew_toolbox.geoloc import hf_tdoa as H
from ew_toolbox.hfradar.locate import great_circle_km, skywave_delay_s
from ew_toolbox.sources.base import Receiver


def _noise(n, fs, bw, rng):
    spec = np.fft.fft(rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return np.fft.ifft(spec * (np.abs(np.fft.fftfreq(n, 1 / fs)) < bw / 2))


def test_interpolation_matches_a_band_limited_signal():
    rng = np.random.default_rng(0)
    fs = 12000.0
    x = _noise(1 << 14, fs, 0.6 * fs, rng)
    idx = np.arange(200, 16000) + 0.37
    exact = np.fft.ifft(np.fft.fft(x) * np.exp(2j * np.pi * np.fft.fftfreq(len(x)) * 0.37))[200:16000]
    err = np.abs(H._interp(x, idx) - exact)
    assert np.sqrt(np.mean(err ** 2) / np.mean(np.abs(exact) ** 2)) < 0.02


def test_search_finds_delay_and_frequency_that_one_correlation_misses():
    rng = np.random.default_rng(1)
    fs, n = 12000.0, 12000 * 8
    s = _noise(n + 400, fs, 8000, rng)
    d = 37.3                                            # samples: a lags b by 3.1 ms
    sb = s[200:200 + n]
    sa = H._interp(s, np.arange(n) + 200 - d)
    t = np.arange(n) / fs
    xa = sa * np.exp(2j * np.pi * 0.6 * t) + 0.5 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    xb = sb + 0.5 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    tau, nu, snr, sig, _ = H.pair_delay(xa, xb, fs, 0.01, search=True)
    assert abs(tau * fs - d) < 0.05
    assert abs(nu - 0.6) < 0.03
    assert sig < 2e-5
    _, _, snr1, _, _ = H.pair_delay(xa, xb, fs, 0.01, search=False)
    assert snr - snr1 > 10                              # the whole-recording sum cancels over 4.8 turns


def test_pair_check_drops_the_pair_that_breaks_the_sums():
    rng = np.random.default_rng(2)
    a = rng.uniform(0, 5e-3, 6)
    pairs = [H.Pair(i, j, a[i] - a[j] + rng.normal(0, 5e-6), 0.0, 30.0, 1e-5) for i in range(6) for j in range(i + 1, 6)]
    pairs[4].tau_s += 1.2e-3                            # locked on a second mode
    H.check_pairs(pairs, 6)
    assert [p.kept for p in pairs].count(False) == 1 and not pairs[4].kept


def test_exact_delays_give_the_transmitter():
    rx = [Receiver(n, lat=la, lon=lo) for n, la, lo in H.DEMO_RECEIVERS[:8]]
    lat, lon = 48.0, 6.0
    d = [float(skywave_delay_s(great_circle_km(lat, lon, r.lat, r.lon))) for r in rx]
    pairs = [H.Pair(i, j, d[i] - d[j], 0.0, 30.0, 1e-5) for i in range(8) for j in range(i + 1, 8)]
    fx = H.locate(pairs, rx, "searched")
    assert fx.miss_km(lat, lon) < 5
    assert fx.cep90_km > fx.cep50_km > 0


def test_alignment_undoes_clock_rates_and_start_times():
    sc = H.scene(44.0, -1.0, n_rx=5, bad_clock=0, second_mode=False, doppler_sigma_hz=0, tuning_sigma_hz=0, seed=4,
                 seconds=4)
    X, _, fs = H.align(sc.captures)
    rx = [c.receiver for c in sc.captures]
    truth = [sc.truth[r.name]["delay_s"] for r in rx]
    for p in H.all_pairs(X, fs, rx, True):
        assert abs(p.tau_s - (truth[p.i] - truth[p.j])) < 3e-5


def test_searched_drops_the_stale_clock_and_beats_one_correlation():
    sc = H.scene(50.0, 8.0, seed=2)
    stale = [n for n, t in sc.truth.items() if t["stamp_error_s"]]
    fs_ = H.locate_captures(sc.captures, "searched")
    f1 = H.locate_captures(sc.captures, "single")
    rx = [c.receiver.name for c in sc.captures]
    assert [rx[k] for k in fs_.dropped_rx] == stale
    assert fs_.miss_km(50.0, 8.0) < 80
    assert f1.miss_km(50.0, 8.0) > 3 * fs_.miss_km(50.0, 8.0)
    assert fs_.miss_km(50.0, 8.0) < fs_.cep90_km


def test_command_runs(tmp_path, monkeypatch, capsys):
    from ew_toolbox import cli
    out = tmp_path / "kt.png"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "kiwi-tdoa", "--receivers", "6", "--out", str(out)])
    cli.main()
    text = capsys.readouterr().out
    assert "searched" in text and out.exists()
    assert math.isfinite(float(text.split("searched")[1].split("km from")[0].split(",")[-1]))
