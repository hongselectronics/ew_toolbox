"""Phased arrays and what they do to jammers: patterns, tapers, errors, bandwidth, and adaptive nulling.

Patterns are computed directly from the element weights, so every result below is the array's own, not a
formula's: a linear or planar array of isotropic or cosine-power elements, steered by phase (or by true time
delay), tapered by Taylor or Dolph-Chebyshev weights. The rules the results are checked against are the
textbook ones (Mailloux; Hansen; Van Trees):

- grating lobes stay out of real space while ``d / lambda < 1 / (1 + |sin(theta_0)|)``;
- random amplitude and phase errors leave an average sidelobe floor of ``(sigma_a^2 + sigma_phi^2) / (N eta)``
  of the peak, with ``eta`` the taper efficiency;
- ``k``-bit phase shifters, rounded without randomising, leave quantisation lobes about ``6 k`` dB down;
- a phase-steered array squints by ``(delta f / f) tan(theta_0)`` across a band; true time delay does not;
- an adaptive array with weights from ``K`` snapshots of an ``N``-element covariance loses on average
  ``(K + 2 - N) / (K + 1)`` of the optimum SINR (Reed, Mallett and Brennan): ``K = 2N`` is within 3 dB.
"""

from __future__ import annotations

import numpy as np

C = 299_792_458.0


# ------------------------------------------------------------------------------------------------ tapers
def taylor(n: int, sll_db: float = 30.0, nbar: int = 5) -> np.ndarray:
    """Taylor weights for ``n`` elements: ``nbar - 1`` near sidelobes at ``-sll_db``, the rest falling away. Peak 1."""
    a = np.arccosh(10 ** (sll_db / 20)) / np.pi
    s2 = nbar ** 2 / (a ** 2 + (nbar - 0.5) ** 2)
    m = np.arange(1, nbar)
    f = np.ones(nbar - 1)
    for i, mi in enumerate(m):
        num = np.prod(1 - mi ** 2 / (s2 * (a ** 2 + (m - 0.5) ** 2)))
        den = np.prod([1 - mi ** 2 / mj ** 2 for mj in m if mj != mi])
        f[i] = (-1) ** (mi + 1) * num / (2 * den)
    x = (np.arange(n) - (n - 1) / 2) / n
    w = 1 + 2 * np.sum(f[:, None] * np.cos(2 * np.pi * m[:, None] * x[None, :]), axis=0)
    return w / w.max()


def chebyshev(n: int, sll_db: float = 30.0) -> np.ndarray:
    """Dolph-Chebyshev weights for ``n`` elements: every sidelobe at ``-sll_db``, the narrowest beam for it. Peak 1.

    The pattern is the Chebyshev polynomial ``T_{n-1}(x0 cos(psi / 2))``, sampled at ``n`` points and taken back
    to the elements by a DFT.
    """
    order = n - 1
    x0 = np.cosh(np.arccosh(10 ** (sll_db / 20)) / order)
    x = x0 * np.cos(np.pi * np.arange(n) / n)
    with np.errstate(invalid="ignore"):
        p = np.where(x > 1, np.cosh(order * np.arccosh(np.maximum(x, 1))),
                     np.where(x < -1, (2 * (n % 2) - 1) * np.cosh(order * np.arccosh(np.maximum(-x, 1))),
                              np.cos(order * np.arccos(np.clip(x, -1, 1)))))
    if n % 2:
        w = np.real(np.fft.fft(p))
        h = (n + 1) // 2
        w = np.r_[w[h - 1:0:-1], w[:h]]
    else:
        w = np.real(np.fft.fft(p * np.exp(1j * np.pi / n * np.arange(n))))
        h = n // 2 + 1
        w = np.r_[w[h - 1:0:-1], w[1:h]]
    return w / w.max()


def taper_efficiency(w) -> float:
    """``|sum w|^2 / (N sum |w|^2)``: the share of a uniform array's gain the taper keeps."""
    w = np.asarray(w)
    return float(np.abs(w.sum()) ** 2 / (len(w) * np.sum(np.abs(w) ** 2)))


# ------------------------------------------------------------------------------------------------ patterns
def positions_linear(n: int, spacing_wavelengths: float = 0.5) -> np.ndarray:
    """Element positions in wavelengths along a line, centred."""
    return (np.arange(n) - (n - 1) / 2) * spacing_wavelengths


def steering(pos_wl, theta_rad, freq_ratio: float = 1.0) -> np.ndarray:
    """Element phases for a plane wave from ``theta`` off broadside: ``exp(j 2 pi x sin(theta) f / f0)``, (n, ...)."""
    th = np.asarray(theta_rad, float)
    return np.exp(2j * np.pi * freq_ratio * np.multiply.outer(np.asarray(pos_wl, float), np.sin(th)))


def weights(pos_wl, scan_rad: float = 0.0, taper=None, delay: bool = False, freq_ratio: float = 1.0) -> np.ndarray:
    """Weights that steer to ``scan_rad``: phase shifters set for the centre frequency, or true time delays
    (``delay=True``), which steer correctly at every frequency. ``taper`` multiplies them."""
    a = np.ones(len(pos_wl)) if taper is None else np.asarray(taper, float)
    ratio = freq_ratio if delay else 1.0
    return a * np.conj(steering(pos_wl, scan_rad, ratio))


def pattern(w, pos_wl, theta_rad, freq_ratio: float = 1.0, element_q: float = 0.0) -> np.ndarray:
    """Array factor times a ``cos^q`` element pattern, as complex field normalised to a uniform broadside peak."""
    af = np.tensordot(np.asarray(w), steering(pos_wl, theta_rad, freq_ratio), axes=(0, 0)) / len(w)
    return af * np.cos(np.asarray(theta_rad)) ** element_q


def db(field, ref: float | None = None) -> np.ndarray:
    p = np.abs(field) ** 2
    return 10 * np.log10(p / (p.max() if ref is None else ref) + 1e-300)


def beamwidth_deg(w, pos_wl, scan_rad: float = 0.0, n: int = 20001) -> float:
    """Half-power beamwidth around the scan angle, measured on the pattern."""
    th = scan_rad + np.radians(np.linspace(-30, 30, n))
    p = db(pattern(w, pos_wl, th))
    i0 = int(np.argmax(p))
    left = i0 - int(np.argmax(p[i0::-1] < -3.0103))
    right = i0 + int(np.argmax(p[i0:] < -3.0103))
    return float(np.degrees(th[right] - th[left]))


def peak_sidelobe_db(w, pos_wl, scan_rad: float = 0.0, n: int = 20001) -> float:
    """Highest sidelobe relative to the main beam: the largest local maximum outside the main lobe."""
    th = np.radians(np.linspace(-90, 90, n))
    p = db(pattern(w, pos_wl, th))
    i0 = int(np.argmax(p))
    lo = i0
    while lo > 0 and p[lo - 1] < p[lo]:
        lo -= 1
    hi = i0
    while hi < n - 1 and p[hi + 1] < p[hi]:
        hi += 1
    out = np.r_[p[:lo], p[hi + 1:]]
    return float(out.max()) if out.size else -np.inf


def grating_lobe_free_spacing(scan_rad: float) -> float:
    """Largest spacing (wavelengths) that keeps grating lobes out of real space when scanned to ``scan_rad``."""
    return 1.0 / (1.0 + abs(np.sin(scan_rad)))


def grating_lobes_deg(spacing_wl: float, scan_rad: float) -> list:
    """Directions of the grating lobes in real space: ``sin(theta) = sin(theta_0) + m / d``."""
    out = []
    for m in range(-10, 11):
        if m:
            s = np.sin(scan_rad) + m / spacing_wl
            if abs(s) <= 1:
                out.append(float(np.degrees(np.arcsin(s))))
    return sorted(out)


def squint_deg(scan_rad: float, freq_ratio: float) -> float:
    """Where a phase-steered beam points at ``freq_ratio`` times the design frequency: ``sin(theta) = sin(theta_0) / ratio``."""
    return float(np.degrees(np.arcsin(np.clip(np.sin(scan_rad) / freq_ratio, -1, 1))))


# ------------------------------------------------------------------------------------------------ errors
def with_errors(w, amp_db_rms: float = 0.0, phase_deg_rms: float = 0.0, fail_frac: float = 0.0, seed: int = 0) -> np.ndarray:
    """Weights with random amplitude (dB rms) and phase (degrees rms) errors, and a share of failed elements."""
    rng = np.random.default_rng(seed)
    w = np.asarray(w, complex)
    a = 10 ** (amp_db_rms * rng.standard_normal(len(w)) / 20)
    ph = np.exp(1j * np.radians(phase_deg_rms) * rng.standard_normal(len(w)))
    alive = rng.random(len(w)) >= fail_frac
    return w * a * ph * alive


def error_floor_db(n: int, taper, amp_db_rms: float = 0.0, phase_deg_rms: float = 0.0) -> float:
    """Average sidelobe floor from random errors, relative to the peak: ``(sigma_a^2 + sigma_phi^2) / (N eta)``."""
    sa = np.log(10) / 20 * amp_db_rms                                  # dB rms to fractional amplitude rms
    sp = np.radians(phase_deg_rms)
    return float(10 * np.log10((sa ** 2 + sp ** 2) / (n * taper_efficiency(taper))))


def quantise_phase(w, bits: int, randomise: bool = False, seed: int = 0) -> np.ndarray:
    """Weights through ``bits``-bit phase shifters: phases rounded to ``2 pi / 2^bits``, optionally with a random
    offset per element (dithering) that turns quantisation lobes into a lower, spread floor."""
    w = np.asarray(w, complex)
    step = 2 * np.pi / 2 ** bits
    ph = np.angle(w)
    off = np.random.default_rng(seed).uniform(-step / 2, step / 2, len(w)) if randomise else 0.0
    q = np.round((ph + off) / step) * step - off
    return np.abs(w) * np.exp(1j * q)


# ------------------------------------------------------------------------------------------------ adaptive
def snapshots(pos_wl, sources, k: int, seed: int = 0) -> np.ndarray:
    """``k`` snapshots of unit noise per element plus sources given as (theta_rad, power over noise per element dB)."""
    rng = np.random.default_rng(seed)
    n = len(pos_wl)
    x = (rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k))) / np.sqrt(2)
    for th, p_db in sources:
        s = (rng.standard_normal(k) + 1j * rng.standard_normal(k)) / np.sqrt(2) * 10 ** (p_db / 20)
        x = x + np.outer(steering(pos_wl, th), s)
    return x


def covariance(pos_wl, sources) -> np.ndarray:
    """The true covariance: identity noise plus each source's ``p v v^H``."""
    n = len(pos_wl)
    r = np.eye(n, dtype=complex)
    for th, p_db in sources:
        v = steering(pos_wl, th)
        r += 10 ** (p_db / 10) * np.outer(v, v.conj())
    return r


def mvdr(r, v, loading: float = 0.0) -> np.ndarray:
    """Minimum-variance distortionless weights ``R^-1 v / (v^H R^-1 v)``, with diagonal loading (times noise)."""
    r = np.asarray(r) + loading * np.eye(len(r))
    u = np.linalg.solve(r, v)
    return u / (v.conj() @ u)


def sinr(w, v, r_interference_noise, signal_power: float = 1.0) -> float:
    """Output SINR of weights ``w`` for a signal from ``v``: ``P |w^H v|^2 / (w^H R w)``."""
    w = np.asarray(w)
    return float(signal_power * np.abs(w.conj() @ v) ** 2 / np.real(w.conj() @ r_interference_noise @ w))


def rmb_loss(n: int, k: int) -> float:
    """Reed-Mallett-Brennan: expected SINR of sample-matrix-inversion weights from ``k`` snapshots, over the optimum."""
    return (k + 2 - n) / (k + 1)


def sidelobe_canceller(main, aux) -> tuple[np.ndarray, np.ndarray]:
    """Sidelobe canceller: subtract ``w^H aux`` from the main channel with ``w = R_aux^-1 r_aux,main``.

    ``main`` is (k,), ``aux`` (m, k). Returns the output and the weights.
    """
    main, aux = np.asarray(main), np.atleast_2d(aux)
    k = main.size
    r = aux @ aux.conj().T / k
    rho = aux @ main.conj() / k
    w = np.linalg.solve(r, rho)
    return main - w.conj() @ aux, w


# ------------------------------------------------------------------------------------------------ monopulse
def monopulse(pos_wl, taper=None):
    """Sum and difference weights for a line array: the difference flips the sign of one half."""
    n = len(pos_wl)
    a = np.ones(n) if taper is None else np.asarray(taper, float)
    return a.astype(complex), a * np.sign(np.asarray(pos_wl, float) + 1e-12) * 1j


def monopulse_ratio(sum_w, diff_w, pos_wl, theta_rad) -> np.ndarray:
    """``Re(Delta / Sigma)`` against angle: near boresight a straight line whose slope gives the angle."""
    s = pattern(sum_w, pos_wl, theta_rad)
    d = pattern(diff_w, pos_wl, theta_rad)
    return np.real(d / s)
