"""Bearings from multichannel samples: Bartlett, Capon, MUSIC, Watson-Watt, two-element interferometry.

Every estimator takes snapshots ``x`` (channels, samples), complex. Spectra are returned over an azimuth
grid in radians (compass: from north, clockwise) and :func:`peaks` picks bearings from them.
"""

from __future__ import annotations

import numpy as np

from .arrays import Array, C


def covariance(x, forward_backward: bool = False) -> np.ndarray:
    """Sample covariance ``x x^H / N``; with ``forward_backward`` averaged with its exchanged conjugate.

    Forward-backward averaging suits arrays symmetric about their centre (a line, an Adcock); it
    decorrelates two coherent arrivals a little and halves the samples needed for the same variance.
    """
    x = np.asarray(x, complex)
    r = x @ x.conj().T / x.shape[1]
    if forward_backward:
        j = np.eye(len(r))[::-1]
        r = 0.5 * (r + j @ r.conj() @ j)
    return r


def smoothed_covariance(x, sub: int) -> np.ndarray:
    """Forward spatial smoothing for a line array: average the covariances of its ``sub``-element subarrays.

    Restores the rank that coherent arrivals (a direct path and its reflection) take away, at the cost
    of aperture: up to ``n - sub + 1`` coherent arrivals can then be told apart (Shan, Wax and Kailath).
    """
    r = covariance(x)
    n = len(r)
    return sum(r[i:i + sub, i:i + sub] for i in range(n - sub + 1)) / (n - sub + 1)


def bartlett(r, array: Array, freq_hz: float, az_rad) -> np.ndarray:
    """Delay-and-sum power ``a^H R a / M^2`` over ``az_rad``."""
    a = array.steering(az_rad, freq_hz)
    return np.real(np.einsum("mk,mn,nk->k", a.conj(), r, a)) / array.size ** 2


def capon(r, array: Array, freq_hz: float, az_rad, loading: float = 1e-3) -> np.ndarray:
    """Minimum-variance (Capon) power ``1 / a^H R^-1 a``, with diagonal loading of ``loading`` times the mean power."""
    m = len(r)
    ri = np.linalg.inv(r + loading * np.real(np.trace(r)) / m * np.eye(m))
    a = array.steering(az_rad, freq_hz)
    return 1.0 / np.real(np.einsum("mk,mn,nk->k", a.conj(), ri, a))


def noise_subspace(r, sources: int) -> np.ndarray:
    w, v = np.linalg.eigh(r)                    # ascending
    return v[:, : len(r) - sources]


def music(r, array: Array, freq_hz: float, az_rad, sources: int = 1) -> np.ndarray:
    """MUSIC pseudo-spectrum ``1 / |E_n^H a|^2`` (Schmidt), with ``sources`` arrivals assumed."""
    en = noise_subspace(r, sources)
    a = array.steering(az_rad, freq_hz)
    return 1.0 / np.maximum(np.sum(np.abs(en.conj().T @ a) ** 2, axis=0), 1e-30)


def count_sources(r, samples: int) -> int:
    """Number of arrivals by the minimum description length rule (Wax and Kailath)."""
    w = np.sort(np.maximum(np.linalg.eigvalsh(r), 1e-30))[::-1]
    m = len(w)
    best, k_best = np.inf, 0
    for k in range(m):
        tail = w[k:]
        ratio = np.exp(np.mean(np.log(tail))) / np.mean(tail)
        mdl = -samples * (m - k) * np.log(ratio) + 0.5 * k * (2 * m - k) * np.log(samples)
        if mdl < best:
            best, k_best = mdl, k
    return k_best


def peaks(spectrum, az_rad, count: int = 1, min_separation_rad: float = np.radians(3.0)) -> np.ndarray:
    """The ``count`` highest local maxima of a spectrum over a circular azimuth grid, refined by a parabola."""
    s = np.asarray(spectrum, float)
    az = np.asarray(az_rad, float)
    step = az[1] - az[0]
    left, right = np.roll(s, 1), np.roll(s, -1)
    idx = np.where((s >= left) & (s > right))[0]
    idx = idx[np.argsort(s[idx])[::-1]]
    out = []
    for i in idx:
        y0, y1, y2 = np.log(max(left[i], 1e-300)), np.log(s[i]), np.log(max(right[i], 1e-300))
        den = y0 - 2 * y1 + y2
        frac = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        a = (az[i] + frac * step) % (2 * np.pi)
        if all(abs(np.angle(np.exp(1j * (a - b)))) >= min_separation_rad for b in out):
            out.append(a)
        if len(out) == count:
            break
    return np.array(out)


def bearing(x, array: Array, freq_hz: float, method: str = "music", sources: int = 1, grid_deg: float = 0.5,
            forward_backward: bool = False, refine: bool = True):
    """Bearings (radians) of the ``sources`` strongest arrivals, with the spectrum and its grid.

    Each peak on the grid is refined by evaluating the spectrum again on a grid a hundred times finer
    across one grid step either side, so the answer is not drawn toward the grid points.
    """
    az = np.radians(np.arange(0.0, 360.0, grid_deg))
    r = covariance(x, forward_backward)
    if method == "music":
        en = noise_subspace(r, sources)

        def spectrum(g):
            a = array.steering(g, freq_hz)
            return 1.0 / np.maximum(np.sum(np.abs(en.conj().T @ a) ** 2, axis=0), 1e-30)
    elif method == "capon":
        def spectrum(g):
            return capon(r, array, freq_hz, g)
    elif method == "bartlett":
        def spectrum(g):
            return bartlett(r, array, freq_hz, g)
    else:
        raise ValueError(f"unknown method {method!r}")
    s = spectrum(az)
    found = peaks(s, az, sources)
    if refine:
        step = np.radians(grid_deg)
        fine_out = []
        for b in found:
            fine = b + np.linspace(-step, step, 201)
            fine_out.append(fine[np.argmax(spectrum(fine))] % (2 * np.pi))
        found = np.array(fine_out)
    return found, az, s


def watson_watt(x) -> float:
    """Bearing from a four-element Adcock and its sense antenna (channels N, E, S, W, sense), Watson-Watt.

    The N-S and E-W differences are ``2j m sin(beta R cos(phi))`` and ``2j m sin(beta R sin(phi))``
    (Poisel, eqs. 20.1 and 20.2); correlating each with the sense channel removes the modulation
    ``m`` and keeps the sign, so ``phi = atan2(EW, NS)`` holds all round the compass. The small-spacing
    approximation in that ratio leaves the octantal error of :func:`octantal_error_rad`.
    """
    x = np.asarray(x, complex)
    n, e, s, w, c = x
    ns = np.mean((n - s) * c.conj())
    ew = np.mean((e - w) * c.conj())
    return float(np.arctan2(np.imag(ew), np.imag(ns)) % (2 * np.pi))


def octantal_error_rad(az_rad, spacing_wavelengths: float, el_rad: float = 0.0):
    """Watson-Watt bearing error of an Adcock from its finite spacing (Jenkins, eq. 5.47).

    ``tan(phi_ind) = sin(pi d sin(phi) cos(el) / lambda) / sin(pi d cos(phi) cos(el) / lambda)``. For small
    spacing the error is ``(pi d / lambda)^2 cos^2(el) sin(4 phi) / 24``: zero on the baselines and
    halfway between them, largest at odd multiples of 22.5 degrees.
    """
    a = np.pi * spacing_wavelengths * np.cos(el_rad)
    az = np.asarray(az_rad, float)
    ind = np.arctan2(np.sin(a * np.sin(az)), np.sin(a * np.cos(az)))
    return np.angle(np.exp(1j * (ind - az)))


def interferometer(x1, x2, baseline_m: float, freq_hz: float):
    """Angles from broadside (radians) consistent with the phase between two channels a baseline apart.

    The phase is ``2 pi d sin(theta) / lambda``; a baseline longer than half a wavelength gives more than
    one ``theta`` for the same phase, and all of them are returned, nearest broadside first.
    """
    lam = C / freq_hz
    dphi = float(np.angle(np.mean(np.asarray(x2) * np.conj(np.asarray(x1)))))
    span = int(np.ceil(baseline_m / lam)) + 1
    out = []
    for k in range(-span, span + 1):
        s = (dphi + 2 * np.pi * k) * lam / (2 * np.pi * baseline_m)
        if abs(s) <= 1:
            out.append(np.arcsin(s))
    return np.array(sorted(out, key=abs))


def calibrate(x, array: Array, freq_hz: float, known_az_rad: float) -> np.ndarray:
    """Channel gains (complex, first channel 1) from a source at a known bearing.

    The covariance's principal eigenvector is the true response ``g * a(az)``; divided by the ideal
    ``a(az)`` it leaves the gains, which :func:`apply_calibration` then removes.
    """
    w, v = np.linalg.eigh(covariance(x))
    g = v[:, -1] / array.steering(known_az_rad, freq_hz)
    return g / g[0]


def apply_calibration(x, gains) -> np.ndarray:
    return np.asarray(x, complex) / np.asarray(gains)[:, None]


def crb_rad(array: Array, freq_hz: float, az_rad: float, snr_db: float, samples: int) -> float:
    """Cramer-Rao bound on the bearing's standard deviation, one source, deterministic signal (Stoica and Nehorai).

    ``var >= 1 / (2 N snr  d^H P d)``, with ``d`` the derivative of the steering vector, ``P`` the projection
    away from the steering vector and ``snr`` per element per sample.
    """
    a = array.steering(az_rad, freq_hz)
    d = array.steering_derivative(az_rad, freq_hz)
    pd = d - a * (a.conj() @ d) / (a.conj() @ a)
    h = float(np.real(d.conj() @ pd))
    return float(np.sqrt(1.0 / (2 * samples * 10 ** (snr_db / 10) * h)))
