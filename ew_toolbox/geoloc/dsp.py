"""Where the measurements come from: cross-correlation TDOA, its Cramer-Rao bound, and the
cross-ambiguity function (CAF) for joint TDOA/FDOA.

* Cross-correlation peak + parabolic interpolation gives a fractional-sample delay.
  The best possible accuracy is
  sigma_tau >= 1 / (2 pi B_rms sqrt(N SNR_eff)), SNR_eff = SNR1 SNR2 / (1 + SNR1 + SNR2):
  wide bandwidth buys timing accuracy.
* The CAF, A(tau, nu) = sum_n r1[n] r0*[n - tau] exp(-j 2 pi nu n / fs): for each lag,
  multiply one recording by the lagged conjugate of the other, then FFT; the peak of
  |A| is (TDOA, FDOA). Lag resolution ~ 1/B, Doppler resolution ~ 1/T, so long
  integration buys FDOA accuracy.

Reference: S. Stein, "Algorithms for ambiguity function processing," IEEE TASSP 29(3), 1981.
"""

from __future__ import annotations

import numpy as np


def parabolic_offset(y0, y1, y2) -> float:
    """Sub-sample offset of a peak from three samples around it (in (-0.5, 0.5) for a true peak)."""
    den = y0 - 2 * y1 + y2
    return 0.0 if den == 0 else float(0.5 * (y0 - y2) / den)


def frac_delay(x, delay_samples: float):
    """Delay x by a (fractional) number of samples via an FFT phase ramp (circular)."""
    f = np.fft.fftfreq(len(x))
    return np.fft.ifft(np.fft.fft(x) * np.exp(-2j * np.pi * f * delay_samples))


def xcorr_delay(a, b) -> float:
    """Delay of ``a`` relative to ``b`` in samples (positive: a lags b), cross-correlation + parabola."""
    n = 2 * len(a)
    r = np.abs(np.fft.ifft(np.fft.fft(a, n) * np.conj(np.fft.fft(b, n))))
    k = int(np.argmax(r))
    frac = parabolic_offset(r[k - 1], r[k], r[(k + 1) % n])
    lag = k if k < n // 2 else k - n
    return lag + frac


def rms_bandwidth_hz(x, fs_hz: float) -> float:
    """RMS (Gabor) bandwidth of a complex baseband signal."""
    S = np.abs(np.fft.fft(x)) ** 2
    f = np.fft.fftfreq(len(x), 1 / fs_hz)
    return float(np.sqrt(np.sum(f ** 2 * S) / np.sum(S)))


def tdoa_crlb_s(b_rms_hz: float, n_samples: int, snr1: float, snr2: float | None = None) -> float:
    """Cramer-Rao bound on TDOA standard deviation (s); SNRs are linear, per sample."""
    snr2 = snr1 if snr2 is None else snr2
    snr_eff = snr1 * snr2 / (1 + snr1 + snr2)
    return float(1.0 / (2 * np.pi * b_rms_hz * np.sqrt(n_samples * snr_eff)))


def cross_ambiguity(r0, r1, fs_hz: float, max_lag: int, max_doppler_hz: float, nfft: int | None = None):
    """|CAF|^2 over integer lags -max_lag..max_lag and Doppler |nu| < max_doppler_hz.

    Returns (lags_samples, doppler_hz, power[lag, doppler]). A positive lag/Doppler means
    r1 arrives later / higher in frequency than r0.
    """
    n = len(r0)
    nfft = nfft or 1 << int(np.ceil(np.log2(4 * n)))
    lags = np.arange(-max_lag, max_lag + 1)
    fb = np.fft.fftfreq(nfft, 1 / fs_hz)
    keep = np.abs(fb) < max_doppler_hz
    order = np.argsort(fb[keep])
    out = np.empty((len(lags), keep.sum()))
    for i, lag in enumerate(lags):
        out[i] = (np.abs(np.fft.fft(r1 * np.conj(np.roll(r0, lag)), nfft)) ** 2)[keep][order]
    return lags, fb[keep][order], out


def caf_peak(lags, dopplers, power, fs_hz: float):
    """Interpolated (TDOA s, FDOA Hz) at the CAF maximum."""
    i, j = np.unravel_index(int(np.argmax(power)), power.shape)
    i = int(np.clip(i, 1, len(lags) - 2))
    j = int(np.clip(j, 1, len(dopplers) - 2))
    tau = (lags[i] + parabolic_offset(power[i - 1, j], power[i, j], power[i + 1, j])) / fs_hz
    nu = dopplers[j] + parabolic_offset(power[i, j - 1], power[i, j], power[i, j + 1]) * (dopplers[1] - dopplers[0])
    return float(tau), float(nu)


def bandlimited_noise(n: int, fs_hz: float, bandwidth_hz: float, rng=None, ntaps: int = 255):
    """Unit-power complex noise-like signal, low-pass to +/- bandwidth/2 (FIR windowed sinc)."""
    rng = np.random.default_rng() if rng is None else rng
    k = np.arange(ntaps) - (ntaps - 1) / 2
    fc = bandwidth_hz / 2 / fs_hz
    h = 2 * fc * np.sinc(2 * fc * k) * np.hamming(ntaps)
    w = rng.standard_normal(n + 2 * ntaps) + 1j * rng.standard_normal(n + 2 * ntaps)
    x = np.convolve(w, h, mode="same")[ntaps:ntaps + n]
    return x / np.sqrt(np.mean(np.abs(x) ** 2))


def awgn(n: int, snr_linear: float, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2 * snr_linear)


def tdoa_accuracy_vs_snr(snrs_db=(-15, -10, -5, 0, 5, 10, 15, 20), n_samples: int = 8192, fs_hz: float = 10e6,
                         bandwidth_hz: float = 2e6, delay_samples: float = 7.3, trials: int = 100, rng=None):
    """Monte Carlo RMS TDOA error of :func:`xcorr_delay` vs per-receiver SNR, with the CRLB.

    Returns dict(snr_db, rms_s, crlb_s, b_rms_hz, sample_s). At high SNR the estimator flattens
    out: parabolic interpolation has a bias of its own that does not shrink with SNR.
    """
    rng = np.random.default_rng(3) if rng is None else rng
    s = bandlimited_noise(n_samples, fs_hz, bandwidth_hz, rng)
    b = rms_bandwidth_hz(s, fs_hz)
    delayed = frac_delay(s, delay_samples)
    rms, crlb = [], []
    for snr_db in snrs_db:
        snr = 10 ** (snr_db / 10)
        e = [xcorr_delay(delayed + awgn(n_samples, snr, rng), s + awgn(n_samples, snr, rng)) - delay_samples
             for _ in range(trials)]
        rms.append(np.sqrt(np.mean(np.square(e))) / fs_hz)
        crlb.append(tdoa_crlb_s(b, n_samples, snr))
    return dict(snr_db=np.asarray(snrs_db), rms_s=np.array(rms), crlb_s=np.array(crlb), b_rms_hz=b,
                sample_s=1 / fs_hz)
