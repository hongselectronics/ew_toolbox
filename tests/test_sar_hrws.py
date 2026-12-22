"""Multichannel high-resolution wide-swath SAR."""

import numpy as np
import pytest

from ew_toolbox.sar import hrws as H


@pytest.fixture(scope="module")
def radar():
    return H.Hrws()


def test_geometry(radar):
    assert radar.uniform_prf_hz == pytest.approx(1500.0)
    assert radar.doppler_band_hz == pytest.approx(radar.channels * radar.uniform_prf_hz)
    assert np.allclose(radar.coincident_prfs_hz(), [7500.0, 3750.0, 2500.0, 1875.0])
    assert radar.resolution_m == pytest.approx(0.886 * 7500 / 6000)
    assert H.swath_km(radar.uniform_prf_hz) > 5 * H.swath_km(radar.doppler_band_hz)


def test_uniform_prf_is_interleaving(radar):
    """At the uniform PRF the reconstruction costs nothing and leaves nothing at the one-channel ghosts."""
    assert H.snr_scaling_db(radar, radar.uniform_prf_hz) == pytest.approx(0.0, abs=0.05)
    lk = H.look(radar, radar.uniform_prf_hz)
    assert lk.ghost_single_db > -3.0                     # one channel alone: ghosts nearly as bright as the target
    assert lk.ghost_multi_db < -80.0
    # the ghosts N PRF apart remain; a focused ghost's peak sits below the energy ratio, which counts all of it
    assert lk.ghost_far_db < H.aasr_db(radar, radar.uniform_prf_hz) < -10.0


def test_uneven_prf_costs_noise_and_peaks_near_coincidence(radar):
    assert 0.3 < H.snr_scaling_db(radar, 1700.0) < 2.0
    assert H.snr_scaling_db(radar, 1870.0) > 15.0
    assert H.snr_scaling_db(radar, 1700.0) < H.snr_scaling_db(radar, 1800.0) < H.snr_scaling_db(radar, 1850.0)


def test_reconstruction_removes_ghosts_and_keeps_targets(radar):
    lk = H.look(radar, 1700.0, targets_m=(0.0, 1500.0), amplitudes=(1.0, 0.1))
    assert lk.ghost_single_db > -3.0 and lk.ghost_multi_db < -25.0
    a = np.abs(lk.multi)
    peak = a[np.abs(lk.x_multi) < 5].max()
    second = a[np.abs(lk.x_multi - 1500.0) < 5].max()
    assert 20 * np.log10(second / peak) == pytest.approx(-20.0, abs=0.5)


def test_resolution(radar):
    lk = H.look(radar, radar.uniform_prf_hz, targets_m=(0.0,), amplitudes=(1.0,))
    a = np.abs(lk.multi)
    x = lk.x_multi
    half = x[a >= a.max() / np.sqrt(2)]
    width = half.max() - half.min()
    assert width == pytest.approx(radar.resolution_m * 1.30, rel=0.25)     # Hamming widens 0.886 to about 1.30 V/B


def test_channel_phase_errors_bring_ghosts_back(radar):
    clean = H.look(radar, radar.uniform_prf_hz).ghost_multi_db
    rng = np.random.default_rng(1)
    err = H.look(radar, radar.uniform_prf_hz, phase_err_rad=np.radians(5.0) * rng.standard_normal(5)).ghost_multi_db
    assert err > clean + 40.0 and err > -45.0


def test_noise_level_follows_scaling(radar):
    """White noise through the reconstruction: output power rises by the predicted scaling."""
    def noise_power(prf):
        t, s = H.simulate(radar, [0.0], [0.0], prf, span_m=60e3, noise=1.0, seed=3)
        _, u = H.reconstruct(radar, t, s, prf)
        spec = np.abs(np.fft.fft(u)) ** 2 / u.size
        f = np.fft.fftfreq(u.size, 1.0 / (radar.channels * prf))
        return spec[np.abs(f) <= radar.processed_hz / 2].mean()
    ratio = 10 * np.log10(noise_power(1800.0) / noise_power(radar.uniform_prf_hz))
    assert ratio == pytest.approx(H.snr_scaling_db(radar, 1800.0), abs=0.3)


def test_cli(monkeypatch, tmp_path, capsys):
    import matplotlib
    matplotlib.use("Agg")
    from ew_toolbox import cli

    out = tmp_path / "h.png"
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "sar-hrws", "--prf", "1600", "--out", str(out)])
    cli.main()
    assert out.exists() and "uniform PRF 1500 Hz" in capsys.readouterr().out
