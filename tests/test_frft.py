"""Fractional Fourier transform and the FrFT chirp detector."""

import numpy as np
import pytest

from ew_toolbox.lpi import frft as F

N, FS = 1024, 1024e6


def test_known_transforms():
    x = (np.arange(N) - N // 2) / np.sqrt(N)
    g = np.exp(-np.pi * x ** 2)                          # its own transform at every order
    for a in (0.3, 0.7, 1.0, 1.3, 1.8, -0.6):
        assert np.abs(F.frft(g, a) - g).max() < 1e-6
    r = np.random.default_rng(0).standard_normal(N) + 1j * np.random.default_rng(1).standard_normal(N)
    assert np.abs(F._core(r, 1.0, False) - F._cdft(r)).max() < 1e-9 * np.abs(r).max()
    assert np.allclose(F.frft(r, 0.0), r)
    with pytest.raises(ValueError):
        F.frft(np.ones(7), 0.9)


def test_matched_order_and_position():
    beta = 50e12
    s = F.lfm(N, FS, beta, 100e6)
    orders = np.linspace(0.95, 1.1, 301)
    best = orders[np.argmax([np.abs(F.frft(s, a)).max() for a in orders])]
    assert best == pytest.approx(F.matched_order(beta, N, FS), abs=1e-3)
    z = np.abs(F.frft(s, F.matched_order(beta, N, FS)))
    assert (np.argmax(z) - N // 2) / np.sqrt(N) == pytest.approx(F.projected_u(100e6, beta, N, FS), abs=1 / np.sqrt(N))


def test_peak_loss_model_and_oversampling():
    beta = 50e12
    a0 = F.matched_order(beta, N, FS)
    for fc in np.linspace(100e6, 103e6, 13):
        z = np.abs(F.frft(F.lfm(N, FS, beta, fc), a0)).max() / np.sqrt(N)
        z2 = np.abs(F.frft(F.lfm(N, FS, beta, fc), a0, True)).max() / np.sqrt(N)
        assert z == pytest.approx(F.peak_loss(fc, beta, N, FS)[0], abs=0.01)
        assert z2 == pytest.approx(F.peak_loss(fc, beta, N, FS, True)[0], abs=0.01)
    w = F.worst_centre(beta, N, FS, False, near_hz=100e6)
    assert F.peak_loss(w, beta, N, FS)[0] == pytest.approx(np.sinc(0.5), abs=1e-6)
    assert F.peak_loss(F.worst_centre(beta, N, FS, True, 100e6), beta, N, FS, True)[0] == pytest.approx(np.sinc(0.25),
                                                                                                         abs=1e-6)


def test_false_alarms_and_worst_case_gain():
    rates = tuple(r * 1e12 for r in range(-64, 65, 16))
    det = F.Detector(N, FS, rates, True, pfa=0.02)
    thr = det.threshold()
    rng = np.random.default_rng(3)
    fa = sum(det.statistic((rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2))[0] > thr
             for _ in range(250)) / 250
    assert 0.0 <= fa <= 0.06
    b = 64e12
    plain, over = F.Detector(N, FS, rates, False, 1e-4), F.Detector(N, FS, rates, True, 1e-4)
    w = F.worst_centre(b, N, FS, False, near_hz=257e6)
    pd_plain = F.pd_curve(plain, [-14], 80, b, w, seed=1)[0]
    pd_over = F.pd_curve(over, [-14], 80, b, w, seed=1)[0]
    assert pd_over > pd_plain + 0.2


def test_scan_finds_a_chirp_in_a_recording():
    rng = np.random.default_rng(7)
    x = (rng.standard_normal(8 * N) + 1j * rng.standard_normal(8 * N)) / np.sqrt(2)
    x[3 * N:4 * N] += F.lfm(N, FS, 32e12, 80e6, 10 ** (-8 / 20))
    det = F.Detector(N, FS, tuple(r * 1e12 for r in range(-64, 65, 8)), True, 1e-4)
    hits = F.scan(x, FS, det)
    assert [h.start for h in hits] == [3 * N]
    assert hits[0].rate_hz_s == pytest.approx(32e12) and hits[0].fc_hz == pytest.approx(80e6, abs=1.5e6)


def test_command(tmp_path, monkeypatch, capsys):
    import sys

    import matplotlib
    matplotlib.use("Agg")
    from ew_toolbox import cli
    x = np.zeros(4 * N, complex)
    x[N:2 * N] = F.lfm(N, FS, -24e12, -50e6)
    x += (np.random.default_rng(0).standard_normal(4 * N) + 1j * np.random.default_rng(1).standard_normal(4 * N)) * 0.1
    path = tmp_path / "chirp.cf32"
    x.astype(np.complex64).tofile(path)
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "frft-detect", "--input", str(path), "--fs-mhz", "1024",
                                      "--fmt", "cf32"])
    cli.main()
    out = capsys.readouterr().out
    assert "1 detections" in out and "-24.0 MHz/us" in out
