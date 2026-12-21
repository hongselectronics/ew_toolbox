"""Low-probability-of-intercept radar waveforms, and finding them with time-frequency and cyclic analysis.

Waveforms, as complex baseband at a sampling rate ``fs_hz``: a triangular FMCW sweep, and the Frank and P4
polyphase codes (Levanon and Mozeson, chapter 6). Detection: the pseudo-Wigner-Ville distribution (Pace,
section 8.3), whose ridge gives an FMCW sweep's bandwidth and period; and the cyclic autocorrelation (Pace,
section 8.6), whose features give a phase code's chip rate and its length. The intercept budget is Schleher's
intercept factor: how far an intercept receiver hears the radar against how far the radar sees its target.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C = 299_792_458.0
K_BOLTZMANN = 1.380649e-23


# ------------------------------------------------------------------------------------------------ waveforms
def fmcw(fs_hz: float, bandwidth_hz: float, period_s: float, periods: float = 2.0, f0_hz: float = 0.0) -> np.ndarray:
    """A triangular FMCW sweep: up across ``bandwidth_hz`` in half of ``period_s``, then down, centred on ``f0_hz``."""
    n = int(round(periods * period_s * fs_hz))
    t = np.arange(n) / fs_hz
    u = np.mod(t, period_s) / period_s                                    # 0..1 through each triangle
    f = f0_hz + bandwidth_hz * (np.where(u < 0.5, 2 * u, 2 - 2 * u) - 0.5)
    return np.exp(2j * np.pi * np.cumsum(f) / fs_hz)


def frank_phases(m: int) -> np.ndarray:
    """The Frank code of ``m * m`` chips: phase ``2 pi (i)(j) / m`` for row ``i`` and column ``j`` (both from 0)."""
    i, j = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    return (2 * np.pi * i * j / m).ravel()


def p4_phases(n: int) -> np.ndarray:
    """The P4 code of ``n`` chips: phase ``pi k^2 / n - pi k`` (k from 0): a sampled linear-FM chirp."""
    k = np.arange(n)
    return np.pi * k ** 2 / n - np.pi * k


def phase_code(phases, fs_hz: float, chip_s: float, repeats: int = 4, f0_hz: float = 0.0) -> np.ndarray:
    """A phase code, each chip ``chip_s`` long, repeated ``repeats`` times on a carrier offset ``f0_hz``."""
    per = int(round(chip_s * fs_hz))
    ph = np.repeat(np.tile(np.asarray(phases, float), repeats), per)
    t = np.arange(len(ph)) / fs_hz
    return np.exp(1j * (ph + 2 * np.pi * f0_hz * t))


def awgn(x, snr_db: float, seed: int = 0) -> np.ndarray:
    """Add complex white noise so that the signal is ``snr_db`` over it per sample."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, complex)
    p = np.mean(np.abs(x) ** 2) / 10 ** (snr_db / 10)
    return x + np.sqrt(p / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))


# ------------------------------------------------------------------------------------------------ time-frequency
def pwvd(x, fs_hz: float, window: int = 127, step: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pseudo-Wigner-Ville distribution: for each time, the FFT over lag of ``x(t + m) x*(t - m)``, lags windowed.

    Returns (times s, frequencies Hz, power) with power shaped (frequency, time). The lag product makes the
    frequency axis half-scaled; it is mapped back here, so a tone at f shows at f. A linear-FM sweep is a
    straight ridge, concentrated better than any other distribution manages; cross terms sit between
    components, which is why it is windowed.
    """
    x = np.asarray(x, complex)
    half = window // 2
    lags = np.arange(-half, half + 1)
    w = np.hanning(len(lags) + 2)[1:-1]
    nfft = 1 << int(np.ceil(np.log2(2 * len(lags))))
    centres = np.arange(half, len(x) - half, step)
    out = np.empty((nfft, len(centres)))
    for k, c in enumerate(centres):
        prod = x[c + lags] * np.conj(x[c - lags]) * w
        buf = np.zeros(nfft, complex)
        buf[lags % nfft] = prod
        out[:, k] = np.abs(np.fft.fft(buf))
    f = np.fft.fftfreq(nfft, d=2.0 / fs_hz)                               # the lag product turns at twice the frequency
    order = np.argsort(f)
    return centres / fs_hz, f[order], out[order]


def ridge(tfd_f, tfd_p) -> np.ndarray:
    """The frequency of the strongest cell in each time column."""
    return tfd_f[np.argmax(tfd_p, axis=0)]


@dataclass
class FmcwEstimate:
    bandwidth_hz: float
    period_s: float
    rate_hz_s: float


def estimate_fmcw(x, fs_hz: float, window: int = 255, step: int = 4, smooth: int = 5) -> FmcwEstimate:
    """Bandwidth, period and chirp rate of a triangular FMCW sweep from the ridge of its pseudo-Wigner-Ville distribution.

    The distribution is averaged over ``smooth`` neighbouring times before the ridge is taken, and the ridge
    through a running median of the same length. The bandwidth is the spread of the ridge between its 5th and
    95th percentiles, stretched by 1/0.9 to the full sweep; the period, from the autocorrelation of the ridge;
    the chirp rate, ``2 B / T`` for a triangle.
    """
    t, f, p = pwvd(x, fs_hz, window, step)
    if smooth > 1:
        k = np.ones(smooth) / smooth
        p = np.apply_along_axis(lambda row: np.convolve(row, k, mode="same"), 1, p)
    r = ridge(f, p)
    if smooth > 1:
        h = smooth // 2
        pad = np.r_[np.full(h, r[0]), r, np.full(h, r[-1])]
        r = np.array([np.median(pad[i:i + smooth]) for i in range(len(r))])
    lo, hi = np.percentile(r, [5, 95])
    bw = (hi - lo) / 0.9
    rr = r - r.mean()
    ac = np.correlate(rr, rr, "full")[len(rr) - 1:]
    neg = np.where(ac < 0)[0]
    first = neg[0] if neg.size else 1
    k = first + int(np.argmax(ac[first:])) if first < len(ac) - 1 else 1
    dt = t[1] - t[0]
    period = float(k * dt)
    return FmcwEstimate(float(bw), period, float(2 * bw / period))


# ------------------------------------------------------------------------------------------------ cyclostationary
def cyclic_profile(x, fs_hz: float, max_lag: int | None = None, lags=None) -> tuple[np.ndarray, np.ndarray]:
    """How strongly the signal is cyclostationary at each cycle frequency alpha (Hz): mean over lags of
    ``|R_x^alpha(tau)|``, the FFT over time of the lag product ``x(t + tau) x*(t)``, normalised by ``R_x^0(tau)``.

    Phase-coded pulses show lines at multiples of the chip rate; a repeated code, at multiples of the code
    repetition rate too. Noise shows none. The zero cycle frequency is set to 0 (every signal has it).
    """
    x = np.asarray(x, complex)
    x = x - x.mean()
    lags = np.arange(1, (max_lag or 16) + 1) if lags is None else np.asarray(lags, int)
    n = len(x) - int(lags.max())
    acc = np.zeros(n)
    for tau in lags:
        prod = x[tau:tau + n] * np.conj(x[:n])
        spec = np.abs(np.fft.fft(prod)) / max(np.sqrt(len(prod) * np.sum(np.abs(prod) ** 2)), 1e-30)   # noise alone: about 1 / sqrt(n)
        acc += spec
    alpha = np.fft.fftfreq(n, d=1.0 / fs_hz)
    acc /= len(lags)
    acc[0] = 0.0
    keep = alpha >= 0
    return alpha[keep], acc[keep]


def strongest_cycles(alpha, profile, count: int = 5, min_hz: float = 0.0) -> np.ndarray:
    """The ``count`` strongest cycle frequencies above ``min_hz``, as local peaks of the profile."""
    a, p = np.asarray(alpha), np.asarray(profile)
    peak = (p > np.roll(p, 1)) & (p >= np.roll(p, -1)) & (a > min_hz)
    idx = np.where(peak)[0]
    idx = idx[np.argsort(p[idx])[::-1][:count]]
    return a[idx]


@dataclass
class CodeEstimate:
    chip_rate_hz: float
    code_rate_hz: float
    chips: int


def estimate_code(x, fs_hz: float, max_lag: int = 16, max_chips: int = 1024) -> CodeEstimate:
    """Chip rate and length of a repeated phase code from its cycle frequencies.

    A code of ``N`` chips repeated every ``N Tc`` puts lines at multiples of the repetition rate ``r = 1 / (N Tc)``;
    the chip boundaries make the lines near the chip rate ``N r`` the strongest of the rest. So ``r`` is the
    strongest line, and the chip rate is the multiple ``k r`` (``k`` from 4 to ``max_chips``) with the strongest
    line, which also gives ``N = k``. A code sent once has no repetition lines: then the strongest line is the
    chip rate and ``chips`` is 0.
    """
    a, p = cyclic_profile(x, fs_hz, max_lag)
    df = a[1] - a[0]
    lo = int(np.ceil(4 * fs_hz / len(x) / df))
    r_i = lo + int(np.argmax(p[lo:]))
    r = float(a[r_i])
    floor = float(np.median(p[lo:]))
    if p[r_i] < 8 * floor:                                                # nothing stands out: noise
        return CodeEstimate(0.0, 0.0, 0)
    ks = np.arange(4, max_chips + 1)
    ks = ks[ks * r < a[-1] - df]
    if ks.size == 0:
        return CodeEstimate(r, 0.0, 0)

    def near(f):
        i = int(round(f / df))
        return float(p[max(i - 1, 0):i + 2].max()) if i + 1 < len(p) else 0.0

    score = [near(k * r) + near(2 * k * r) for k in ks]                   # the chip rate's harmonic at 2 N r; its sideband has none
    k = int(ks[int(np.argmax(score))])
    if near(k * r) < 3 * floor:                                           # no comb: a code sent once
        return CodeEstimate(r, 0.0, 0)
    return CodeEstimate(k * r, r, k)


def estimate_chip_rate(x, fs_hz: float, max_lag: int = 16) -> float:
    """The chip rate of a phase code, from :func:`estimate_code`."""
    return estimate_code(x, fs_hz, max_lag).chip_rate_hz


# ------------------------------------------------------------------------------------------------ intercept
def detection_range_m(power_w: float, gain_db: float, freq_hz: float, rcs_m2: float, bandwidth_hz: float,
                      noise_figure_db: float, snr_db: float, integration_gain_db: float = 0.0, loss_db: float = 0.0) -> float:
    """Radar range at which a target gives ``snr_db``: ``R^4 = P G^2 lambda^2 sigma Gi / ((4 pi)^3 k T0 B F SNR L)``."""
    lam = C / freq_hz
    g = 10 ** (gain_db / 10)
    num = power_w * g ** 2 * lam ** 2 * rcs_m2 * 10 ** (integration_gain_db / 10)
    den = (4 * np.pi) ** 3 * K_BOLTZMANN * 290.0 * bandwidth_hz * 10 ** ((noise_figure_db + snr_db + loss_db) / 10)
    return float((num / den) ** 0.25)


def intercept_range_m(power_w: float, radar_gain_db: float, freq_hz: float, rx_gain_db: float, rx_bandwidth_hz: float,
                      rx_noise_figure_db: float, rx_snr_db: float, loss_db: float = 0.0) -> float:
    """One-way range at which an intercept receiver sees the radar with ``rx_snr_db``:
    ``R^2 = P Gt Gi lambda^2 / ((4 pi)^2 k T0 Bi Fi SNRi L)``."""
    lam = C / freq_hz
    num = power_w * 10 ** ((radar_gain_db + rx_gain_db) / 10) * lam ** 2
    den = (4 * np.pi) ** 2 * K_BOLTZMANN * 290.0 * rx_bandwidth_hz * 10 ** ((rx_noise_figure_db + rx_snr_db + loss_db) / 10)
    return float(np.sqrt(num / den))


def intercept_factor(intercept_m: float, detection_m: float) -> float:
    """Schleher's intercept factor: intercept range over detection range. Below 1 the radar sees the target first."""
    return intercept_m / detection_m
