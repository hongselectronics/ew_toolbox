"""Seeing the band: windowed-FFT power spectra, a robust noise floor, and the CFAR threshold.

* **RBW.** Resolution bandwidth = ENBW x fs / N, where ENBW is the window's equivalent
  noise bandwidth in bins (2.00 for Blackman-Harris).
* **Averaging.** An exponential average with gain alpha behaves like about (2 - alpha)/alpha
  independent frames.
* **False alarms.** Noise power in one bin, averaged over K frames with equal weights and
  divided by its mean, follows Gamma(K, 1/K). A threshold T dB above the true floor gives
  P_fa = Q(K, K 10^(T/10)), the regularized upper incomplete gamma function. An exponential
  average has unequal weights and a heavier tail; ``pfa_ema`` gives its exact law.
* **The floor is estimated from data that also holds signals**, so it uses a low percentile
  per block of bins and a running median across blocks. The percentile reads low by a known
  amount, which is calibrated on noise alone and added back.
"""

from __future__ import annotations

import math

import numpy as np


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def blackmanharris(n: int) -> np.ndarray:
    """4-term Blackman-Harris window (92 dB sidelobes)."""
    k = 2 * np.pi * np.arange(n) / (n - 1)
    return 0.35875 - 0.48829 * np.cos(k) + 0.14128 * np.cos(2 * k) - 0.01168 * np.cos(3 * k)


def enbw_bins(w) -> float:
    """Equivalent noise bandwidth of a window, in FFT bins."""
    w = np.asarray(w, dtype=float)
    return float(len(w) * np.sum(w ** 2) / np.sum(w) ** 2)


def stft_psd(x, fs: float, n: int, hop: int, win, batch: int = 256):
    """(frame times, frequencies, PSD [frames x n] in power/Hz, fftshifted). Batched to bound memory."""
    nfr = 1 + (len(x) - n) // hop
    scale = 1.0 / (fs * np.sum(np.asarray(win, float) ** 2))
    out = np.empty((nfr, n), np.float32)
    w = np.asarray(win, np.float32)
    for i0 in range(0, nfr, batch):
        i1 = min(nfr, i0 + batch)
        idx = (np.arange(i0, i1)[:, None] * hop) + np.arange(n)[None, :]
        out[i0:i1] = np.fft.fftshift(np.abs(np.fft.fft(x[idx] * w, axis=1)) ** 2 * scale, axes=1)
    return (np.arange(nfr) * hop + n / 2) / fs, np.fft.fftshift(np.fft.fftfreq(n, 1 / fs)), out


def ema_frames(p: np.ndarray, alpha: float, inplace: bool = False) -> np.ndarray:
    """Exponential average along time (axis 0), starting from zero like a one-pole filter."""
    out = p if inplace else np.empty_like(p)
    acc = np.zeros(p.shape[1], p.dtype)
    for k in range(p.shape[0]):
        acc = (1 - alpha) * acc + alpha * p[k]
        out[k] = acc
    return out


def db_inplace(p: np.ndarray) -> np.ndarray:
    """Convert a power array to dB without making a copy (wide recordings hold millions of bins)."""
    np.maximum(p, 1e-30, out=p)
    np.log10(p, out=p)
    p *= 10
    return p


def running_median(a: np.ndarray, size: int) -> np.ndarray:
    """Median over a sliding window along the last axis; the ends are mirrored so every window is full."""
    pad = min(size // 2, a.shape[-1] - 1)
    ap = np.concatenate([a[..., pad:0:-1], a, a[..., -2:-pad - 2:-1]], axis=-1) if pad else a
    size = 2 * pad + 1
    return np.median(np.lib.stride_tricks.sliding_window_view(ap, size, axis=-1), axis=-1)


def floor_estimate(p_db: np.ndarray, block: int = 64, pct: float = 25.0, med_blocks: int = 15) -> np.ndarray:
    """Robust per-frame noise floor (dB), same shape as the input.

    The running median must span more bins than the widest signal expected, or the floor
    climbs up underneath it.
    """
    nfr, nb = p_db.shape
    nblk = nb // block
    centers = np.arange(nblk) * block + block / 2
    bins = np.arange(nb)
    out = np.empty((nfr, nb), np.float32)
    for k0 in range(0, nfr, 256):                                # in batches: percentile works on a copy
        chunk = p_db[k0:k0 + 256, :nblk * block].reshape(-1, nblk, block)
        low = running_median(np.percentile(chunk, pct, axis=2), med_blocks)
        for j, row in enumerate(low):
            out[k0 + j] = np.interp(bins, centers, row)
    return out


def calibrate_bias(fs: float, n: int, hop: int, win, alpha: float, seconds: float = 0.5, seed: int = 0, **kw) -> float:
    """How far the percentile floor reads below the true mean on noise alone (dB), for these settings."""
    rng = np.random.default_rng(seed)
    m = max(int(fs * seconds), 60 * hop + n)
    nz = ((rng.standard_normal(m) + 1j * rng.standard_normal(m)) / np.sqrt(2)).astype(np.complex64)
    pn = ema_frames(stft_psd(nz, fs, n, hop, win)[2], alpha)[int(np.ceil(5 / alpha)):]
    return float(np.mean(db(pn.mean(0))) - np.mean(floor_estimate(db(pn), **kw)))


def pfa_gamma(threshold_db: float, k: int) -> float:
    """False-alarm probability of a K-frame average against a threshold T dB above the true floor."""
    x = k * 10 ** (threshold_db / 10)
    return float(sum(math.exp(j * math.log(x) - math.lgamma(j + 1) - x) for j in range(int(k))))


def pfa_ema(threshold_db: float, alpha: float, terms: int | None = None) -> float:
    """False-alarm probability of an exponential average (gain ``alpha``) of independent frames.

    The average is a weighted sum of exponential variates with weights alpha (1 - alpha)^i.
    Its tail is a sum of exponentials, one per weight (the hypoexponential law), dominated at
    high thresholds by the largest weight: P_fa ~ exp(-x / alpha). That tail is much heavier
    than a gamma law of the same variance, K = (2 - alpha) / alpha. The terms alternate in
    sign and nearly cancel, so the sum is done in high-precision decimal arithmetic.
    """
    from decimal import Decimal, getcontext

    if alpha >= 1:                                               # no averaging: one exponential variate
        return math.exp(-(10 ** (threshold_db / 10)))
    if terms is None:                                            # keep weights down to 1e-6 of the first
        terms = int(min(5000, max(3, math.ceil(math.log(1e-6) / math.log(1 - alpha)))))
    # The largest coefficient is about exp(pi^2 / (6 alpha)); carry that many digits plus a wide margin.
    getcontext().prec = int(0.72 / alpha) + 80
    a, r = Decimal(str(alpha)), 1 - Decimal(str(alpha))
    rk = [Decimal(1)]
    for _ in range(terms):
        rk.append(rk[-1] * r)                                    # r^k
    w = [a * rk[i] for i in range(terms)]
    x = Decimal(10) ** (Decimal(str(threshold_db)) / 10) * sum(w)       # threshold relative to the mean
    # Coefficient of term i is prod_{j != i} w_i / (w_i - w_j) = prod 1 / (1 - r^(j - i)): two running products.
    up, down = [Decimal(1)], [Decimal(1)]
    for k in range(1, terms):
        up.append(up[-1] * (1 - rk[k]))                          # j > i
        down.append(down[-1] * (1 - 1 / rk[k]))                  # j < i
    total = sum((-(x / wi)).exp() / (down[i] * up[terms - 1 - i]) for i, wi in enumerate(w))
    return float(total)


def threshold_for_pfa_ema(pfa: float, alpha: float) -> float:
    """Threshold (dB above the floor) that gives the wanted false-alarm probability with an exponential average."""
    lo, hi = 0.0, 30.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if pfa_ema(mid, alpha) > pfa else (lo, mid)
    return 0.5 * (lo + hi)


def threshold_for_pfa(pfa: float, k: int) -> float:
    """Threshold (dB above the floor) that gives the wanted false-alarm probability."""
    lo, hi = 0.0, 30.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if pfa_gamma(mid, k) > pfa else (lo, mid)
    return 0.5 * (lo + hi)
