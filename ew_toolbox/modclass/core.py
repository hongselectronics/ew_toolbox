"""Telling digital modulations apart from their higher-order cumulants.

A receiver that intercepts an unknown digital signal can often say which constellation it carries without
demodulating it. The fourth-order cumulants of the symbols, normalised by the power, are fixed numbers for each
constellation (Swami and Sadler, 2000):

==========  ======  ======
              C40     C42
==========  ======  ======
BPSK         -2      -2
4-PAM        -1.36   -1.36
QPSK          1      -1
8-PSK         0      -1
16-QAM       -0.68   -0.68
64-QAM       -0.619  -0.619
==========  ======  ======

Gaussian noise has none, so the estimates are corrected only for the noise's share of the power. The classifier
picks the constellation whose (|C40|, C42) is nearest; the tests check every theoretical value against a long
noise-free sample, and the demos measure how many symbols each decision needs at each SNR.

``C40`` is ``E[x^4] - 3 E[x^2]^2``, ``C42`` is ``E[|x|^4] - |E[x^2]|^2 - 2 E[|x|^2]^2``, each over ``C21^2``
with ``C21 = E[|x|^2]``. An unknown carrier phase rotates ``C40`` by ``4 phi``, so its magnitude is used.

References
----------
* A. Swami and B. M. Sadler, "Hierarchical digital modulation classification using cumulants," *IEEE Trans.
  Commun.*, 48(3), 416-429, 2000.
* O. A. Dobre, A. Abdi, Y. Bar-Ness and W. Su, "Survey of automatic modulation classification techniques:
  classical approaches and new trends," *IET Commun.*, 1(2), 137-156, 2007.
"""

from __future__ import annotations

import numpy as np


def constellation(name: str) -> np.ndarray:
    """Unit-power points of ``BPSK``, ``4PAM``, ``QPSK``, ``8PSK``, ``16QAM`` or ``64QAM``."""
    n = name.upper()
    if n == "BPSK":
        p = np.array([1.0, -1.0], complex)
    elif n == "4PAM":
        p = np.array([-3.0, -1.0, 1.0, 3.0], complex)
    elif n.endswith("PSK"):
        m = {"QPSK": 4, "8PSK": 8}[n]
        p = np.exp(1j * (2 * np.pi * np.arange(m) / m + (np.pi / 4 if m == 4 else 0)))
    elif n.endswith("QAM"):
        m = int(round(np.sqrt(int(n[:-3]))))
        a = np.arange(-(m - 1), m, 2, dtype=float)
        p = (a[:, None] + 1j * a[None, :]).ravel()
    else:
        raise ValueError(f"unknown constellation {name}")
    return p / np.sqrt(np.mean(np.abs(p) ** 2))


NAMES = ("BPSK", "4PAM", "QPSK", "8PSK", "16QAM", "64QAM")


def cumulants(x, noise_power: float = 0.0) -> dict:
    """Normalised fourth-order cumulants of samples ``x``: C40 (complex), C42, and C21.

    ``noise_power`` (if known) is taken off C21 before normalising; circular Gaussian noise adds nothing to the
    fourth-order cumulants themselves.
    """
    x = np.asarray(x, complex).ravel()
    x = x - x.mean()
    m20 = np.mean(x ** 2)
    m21 = np.mean(np.abs(x) ** 2)
    m40 = np.mean(x ** 4)
    m42 = np.mean(np.abs(x) ** 4)
    c40 = m40 - 3 * m20 ** 2
    c42 = m42 - abs(m20) ** 2 - 2 * m21 ** 2
    c21 = max(m21 - noise_power, 1e-12 * m21)
    return dict(c40=c40 / c21 ** 2, c42=float(np.real(c42)) / c21 ** 2, c21=float(c21))


def theory() -> dict:
    """(|C40|, C42) of each constellation, computed exactly from its points."""
    out = {}
    for n in NAMES:
        p = constellation(n)
        m20, m21 = np.mean(p ** 2), np.mean(np.abs(p) ** 2)
        c40 = np.mean(p ** 4) - 3 * m20 ** 2
        c42 = np.mean(np.abs(p) ** 4) - abs(m20) ** 2 - 2 * m21 ** 2
        out[n] = (float(abs(c40)) / m21 ** 2, float(np.real(c42)) / m21 ** 2)
    return out


THEORY = theory()


def derotate(x, nfft: int | None = None) -> tuple[np.ndarray, float]:
    """Remove a residual carrier offset: (corrected samples, offset in cycles a symbol).

    Raising the symbols to the power ``k`` wipes out a ``k``-fold symmetric modulation and leaves a line at ``k``
    times the offset (``k = 2`` for BPSK and PAM, 4 for QPSK and square QAM). The stronger line, measured against the
    spectrum's median, decides ``k``. 8-PSK needs ``k = 8`` and is left alone; a residual offset hides its zero C40
    anyway.
    """
    x = np.asarray(x, complex)
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(4 * n))) if nfft is None else nfft
    best = (0.0, 0.0)
    for k in (2, 4):
        xk = x ** k
        spec = np.abs(np.fft.fft(xk, nfft))
        i = int(np.argmax(spec))
        score = spec[i] / np.median(spec)
        if score > best[0]:
            f0 = np.fft.fftfreq(nfft)[i]                      # refine the line to a hundredth of a bin
            grid = f0 + np.linspace(-1.0, 1.0, 201) / nfft
            dtft = np.abs(np.exp(-2j * np.pi * grid[:, None] * np.arange(n)[None, :]) @ xk)
            best = (score, float(grid[int(np.argmax(dtft))]) / k)
    f = best[1] if best[0] > 8 else 0.0                       # noise alone peaks near 4 times its median
    return x * np.exp(-2j * np.pi * f * np.arange(n)), float(f)


def classify(x, noise_power: float = 0.0, names=NAMES, correct_offset: bool = False) -> str:
    """The constellation whose (|C40|, C42) is nearest the sample's; optionally :func:`derotate` first."""
    if correct_offset:
        x = derotate(x)[0]
    c = cumulants(x, noise_power)
    point = np.array([abs(c["c40"]), c["c42"]])
    d = {n: float(np.hypot(*(point - np.array(THEORY[n])))) for n in names}
    return min(d, key=d.get)


def symbols(name: str, n: int, snr_db: float = np.inf, phase: float | None = None, freq_offset: float = 0.0,
            rng=None) -> np.ndarray:
    """``n`` random symbols of a constellation at one sample a symbol, with an unknown carrier phase, an optional
    residual frequency offset (cycles a symbol) and circular Gaussian noise at ``snr_db``."""
    rng = np.random.default_rng(rng)
    p = constellation(name)
    s = p[rng.integers(0, len(p), n)]
    ph = rng.uniform(0, 2 * np.pi) if phase is None else phase
    s = s * np.exp(1j * (ph + 2 * np.pi * freq_offset * np.arange(n)))
    if np.isfinite(snr_db):
        sigma = 10 ** (-snr_db / 20)
        s = s + sigma / np.sqrt(2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    return s


def confusion(snr_db: float, n_symbols: int, trials: int = 200, names=NAMES, noise_known: bool = True, rng=None,
              freq_offset: float = 0.0, correct_offset: bool = False) -> np.ndarray:
    """Fraction of ``trials`` of each true constellation (rows) classified as each (columns)."""
    rng = np.random.default_rng(rng)
    out = np.zeros((len(names), len(names)))
    npow = 10 ** (-snr_db / 10) if (noise_known and np.isfinite(snr_db)) else 0.0
    for i, n in enumerate(names):
        for _ in range(trials):
            x = symbols(n, n_symbols, snr_db, freq_offset=freq_offset, rng=rng)
            out[i, names.index(classify(x, npow, names, correct_offset))] += 1
    return out / trials
