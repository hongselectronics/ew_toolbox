"""HF surface-wave propagation and HF surface-wave radar (HFSWR) sea echo.

Ground wave
-----------
The attenuation function W of a vertically polarized ground wave, relative to
the field over a perfectly conducting plane, for both ends on the ground:

* **Spherical Earth.** The residue series of van der Pol and Bremmer, in
  Fock's and Wait's form (Wait, 1964; Hill & Wait, 1980):

      W = exp(-i pi/4) sqrt(pi x) * sum_s exp(-i x t_s) / (t_s - q^2)
      x = (k a / 2)^(1/3) d / a,   q = -i (k a / 2)^(1/3) Delta

  where a is the effective Earth radius (4/3 of the true one by default, for
  refraction in the lower atmosphere), Delta = sqrt(eps - 1) / eps is the
  normalized surface impedance of the ground with complex permittivity
  eps = eps_r - i sigma / (omega eps0), and the t_s are the roots of
  w1'(t) - q w1(t) = 0 with w1 = sqrt(pi) (Bi - i Ai). Far out, the first
  term alone remains and the field falls by a fixed number of dB per km.
* **Plane Earth.** Sommerfeld's attenuation function
  F = 1 - i sqrt(pi p) exp(-p) erfc(i sqrt(p)), with the complex numerical
  distance p = -i k d Delta^2 / 2. The sphere's series tends to it at short
  range: at x = 0.05 (3 to 7 km at HF) the two differ by under 0.05 dB, and
  ``ground_wave_attenuation`` joins them there. By x = 0.42, the classical
  limit of 80 / f_MHz^(1/3) km for plane-Earth theory, they are 0.6 to 1.2 dB
  apart, and at 200 km over the sea at 5 MHz, 5 dB.

Checks (``tests/test_groundwave.py``): the two ground-level, vertically
polarized cases in NTIA's published test data for its LF/MF model (5000 km
at 1 MHz, 536.5 dB; 3000 km at 0.45 MHz, 264.3 dB) are reproduced to the
0.1 dB they are printed to; the roots, the Airy functions and the complex
error function are checked against SciPy where it is installed.

``norton_attenuation`` is the older quick form: Norton's real numerical
distance and a rational fit to |F|, plane Earth only.

Sea water's conductivity (about 5 S/m) keeps |q| and p small, so HF surface
waves travel far over the ocean but die quickly over dry land.

Sea echo (Bragg scatter)
------------------------
First-order HF sea echo comes from ocean waves of half the radar wavelength,
which travel at the deep-water phase speed. They produce two Doppler lines
(Crombie, 1955; Barrick, 1972):

    f_B = sqrt(g * f / (pi * c))        (approaching and receding waves)

A radial surface current v shifts both lines by 2 v / lambda. That shift is
how coastal ocean radars map currents. The spectrum generator here is
illustrative: two Bragg lines with a set approaching/receding ratio, a smooth
second-order continuum and receiver noise.

References
----------
Wait, J. R., "Electromagnetic surface waves," in Advances in Radio Research,
vol. 1, Academic Press, 1964.

Hill, D. A., Wait, J. R., "Ground wave attenuation function for a spherical
earth with arbitrary surface impedance," Radio Science, 15(3), 637-643, 1980.

Fabrizio, G. A., High Frequency Over-the-Horizon Radar, McGraw-Hill, 2013,
sec. 5.2.1 (plane and spherical surface; the effective Earth radius).

Weideman, J. A. C., "Computation of the complex error function," SIAM J.
Numer. Anal., 31(5), 1497-1518, 1994.

NTIA/ITS, LF/MF propagation model test data,
https://github.com/NTIA/LFMF-test-data.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .ionosphere import EARTH_RADIUS_KM

C = 299_792_458.0
G = 9.80665
EPS0 = 8.8541878128e-12

SEA = {"eps_r": 80.0, "sigma": 5.0}
WET_GROUND = {"eps_r": 30.0, "sigma": 0.02}
DRY_GROUND = {"eps_r": 15.0, "sigma": 0.001}


def numerical_distance(d_km, f_mhz: float, eps_r: float, sigma: float):
    lam = C / (f_mhz * 1e6)
    x = 1.8e4 * sigma / f_mhz
    b = np.arctan((eps_r + 1.0) / x)
    return np.pi * (np.asarray(d_km, dtype=float) * 1e3) / (lam * x) * np.cos(b)


def norton_attenuation(p):
    p = np.asarray(p, dtype=float)
    return (2.0 + 0.3 * p) / (2.0 + p + 0.6 * p ** 2)


# ---------------------------------------------------------------------------
# Spherical Earth: the residue series
# ---------------------------------------------------------------------------

_AI0, _AIP0 = 0.355028053887817239, -0.258819403792806798       # Ai(0), Ai'(0)


def _asymptotic_coefficients(n: int = 16):
    u = [1.0]
    for k in range(1, n):
        u.append(u[-1] * (6 * k - 5) * (6 * k - 3) * (6 * k - 1) / ((2 * k - 1) * 216.0 * k))
    return np.array(u), np.array([(6 * k + 1) / (1 - 6 * k) * u[k] for k in range(n)])


_U, _V = _asymptotic_coefficients()


def airy(z):
    """Ai(z) and Ai'(z) for complex z near the negative real axis, where the roots below lie.

    Maclaurin series for |z| < 6, and beyond that the asymptotic forms for a negative argument (DLMF 9.7.9 and
    9.7.10). Good to 4e-10 of the local size for |z| up to 160 and |Im z| up to 3; not for use near the positive
    real axis.
    """
    z = np.atleast_1d(np.asarray(z, dtype=complex))
    ai, aip = np.empty_like(z), np.empty_like(z)
    small = np.abs(z) < 6.0
    if small.any():
        s = z[small]
        cube = s ** 3
        tf, tg = np.ones_like(s), np.ones_like(s)
        f, g, fp, gp = tf.copy(), tg.copy(), np.zeros_like(s), tg.copy()
        for k in range(1, 70):
            tf = tf * cube / ((3 * k - 1) * (3 * k))
            tg = tg * cube / ((3 * k) * (3 * k + 1))
            f, g = f + tf, g + tg
            fp, gp = fp + 3 * k * tf, gp + (3 * k + 1) * tg
        ai[small] = _AI0 * f + _AIP0 * s * g
        aip[small] = _AI0 * np.where(s == 0, 0.0, fp / np.where(s == 0, 1.0, s)) + _AIP0 * gp
    if (~small).any():
        x = -z[~small]
        zeta = 2.0 / 3.0 * x ** 1.5
        k = np.arange(_U.size)
        powers = (1.0 / zeta)[:, None] ** k[None, :] * np.where((k // 2) % 2 == 0, 1.0, -1.0)
        even, odd = k % 2 == 0, k % 2 == 1
        cos, sin = np.cos(zeta - np.pi / 4), np.sin(zeta - np.pi / 4)
        ai[~small] = (cos * (powers[:, even] * _U[even]).sum(1) + sin * (powers[:, odd] * _U[odd]).sum(1)) \
            / (np.sqrt(np.pi) * x ** 0.25)
        aip[~small] = x ** 0.25 / np.sqrt(np.pi) \
            * (sin * (powers[:, even] * _V[even]).sum(1) - cos * (powers[:, odd] * _V[odd]).sum(1))
    return ai, aip


@lru_cache(maxsize=None)
def airy_zeros(n: int) -> tuple[np.ndarray, np.ndarray]:
    """The first ``n`` zeros of Ai and of Ai' (all negative), by Newton's rule from their asymptotic forms."""
    s = np.arange(1, n + 1)
    t = 3 * np.pi * (4 * s - 1) / 8
    a = (-(t ** (2 / 3)) * (1 + 5 / 48 / t ** 2 - 5 / 36 / t ** 4)).astype(complex)
    t = 3 * np.pi * (4 * s - 3) / 8
    ap = (-(t ** (2 / 3)) * (1 - 7 / 48 / t ** 2 + 35 / 288 / t ** 4)).astype(complex)
    for _ in range(6):
        f, fp = airy(a)
        a = a - f / fp
        f, fp = airy(ap)
        ap = ap - fp / (ap * f)
    return a.real, ap.real


def fock_roots(q: complex, n: int = 200) -> np.ndarray:
    """The first ``n`` roots t_s of w1'(t) - q w1(t) = 0, where w1(t) = sqrt(pi) (Bi(t) - i Ai(t)).

    With z = t exp(-2 pi i / 3) the equation is Ai'(z) = Q Ai(z), Q = q exp(2 pi i / 3), and its roots stay
    close to the negative real axis. They are followed from the zeros of Ai' (Q = 0) for small |Q|, or from the
    zeros of Ai (Q infinite) for large, in small steps of Q or 1/Q with Newton's rule at each: the roots move
    at dz/dQ = 1 / (z - Q^2), which stays bounded for a homogeneous Earth.
    """
    big = complex(q) * np.exp(2j * np.pi / 3)
    a, ap = airy_zeros(n)
    if abs(big) <= 3.0:
        z = ap.astype(complex)
        steps = int(np.ceil(abs(big) / 0.05)) + 1
        for m in range(1, steps + 1):
            z = z + (big / steps) / (z - (big * (m - 1) / steps) ** 2)
            now = big * m / steps
            for _ in range(3):
                f, fp = airy(z)
                z = z - (fp - now * f) / (z * f - now * fp)
    else:
        z = a.astype(complex)
        inv = 1.0 / big
        steps = int(np.ceil(abs(inv) / 0.01)) + 1
        for m in range(1, steps + 1):
            z = z + (inv / steps) / (1.0 - (inv * (m - 1) / steps) ** 2 * z)
            now = inv * m / steps
            for _ in range(3):
                f, fp = airy(z)
                z = z - (now * fp - f) / (now * z * f - fp)
    return z * np.exp(2j * np.pi / 3)


def faddeeva(z, n: int = 32):
    """w(z) = exp(-z^2) erfc(-i z) for Im z >= 0, by Weideman's (1994) rational expansion; good to 1e-13."""
    z = np.asarray(z, dtype=complex)
    m = 2 * n
    k = np.arange(-m + 1, m)
    ell = np.sqrt(n / np.sqrt(2.0))
    t = ell * np.tan(k * np.pi / (2 * m))
    f = np.concatenate([[0.0], np.exp(-t ** 2) * (ell ** 2 + t ** 2)])
    a = (np.real(np.fft.fft(np.fft.fftshift(f))) / (2 * m))[1:n + 1][::-1]
    ratio = (ell + 1j * z) / (ell - 1j * z)
    return 2 * np.polyval(a, ratio) / (ell - 1j * z) ** 2 + (1 / np.sqrt(np.pi)) / (ell - 1j * z)


def surface_impedance(f_mhz: float, eps_r: float, sigma: float) -> complex:
    """Normalized surface impedance of the ground for a vertically polarized wave at grazing incidence."""
    eps = eps_r - 1j * sigma / (2 * np.pi * f_mhz * 1e6 * EPS0)
    return complex(np.sqrt(eps - 1.0) / eps)


def sommerfeld_attenuation(d_km, f_mhz: float, eps_r: float, sigma: float):
    """Sommerfeld's attenuation function F over a plane Earth (complex), both ends on the ground."""
    k = 2 * np.pi * f_mhz * 1e6 / C
    p = -0.5j * k * np.asarray(d_km, dtype=float) * 1e3 * surface_impedance(f_mhz, eps_r, sigma) ** 2
    root = np.sqrt(p)
    return 1.0 - 1j * np.sqrt(np.pi) * root * faddeeva(-root)


@lru_cache(maxsize=512)
def _sphere(f_mhz: float, eps_r: float, sigma: float, k_factor: float, terms: int):
    scale = (np.pi * f_mhz * 1e6 / C * k_factor * EARTH_RADIUS_KM * 1e3) ** (1 / 3)        # (k a / 2)^(1/3)
    q = -1j * scale * surface_impedance(f_mhz, eps_r, sigma)
    return scale, q, fock_roots(q, terms)


def residue_attenuation(d_km, f_mhz: float, eps_r: float, sigma: float, k_factor: float = 4 / 3, terms: int = 200):
    """The residue series W over a spherical Earth (complex), both ends on the ground.

    With 200 terms it has converged to 0.003 dB for x >= 0.08, a few km at HF; it is not for shorter ranges.
    """
    scale, q, t = _sphere(float(f_mhz), float(eps_r), float(sigma), float(k_factor), int(terms))
    x = scale * np.asarray(d_km, dtype=float) / (k_factor * EARTH_RADIUS_KM)
    series = (np.exp(-1j * x[..., None] * t) / (t - q ** 2)).sum(axis=-1)
    return np.exp(-0.25j * np.pi) * np.sqrt(np.pi * x) * series


def ground_wave_attenuation(d_km, f_mhz: float, eps_r: float, sigma: float, k_factor: float = 4 / 3):
    """Attenuation function of the ground wave (complex) relative to the field over a perfectly conducting plane.

    Sommerfeld's plane-Earth function for x < 0.05 and the residue series for x > 0.1, where
    x = (k a / 2)^(1/3) d / a; between them the two, which differ by under 0.1 dB there, are blended.
    """
    d = np.asarray(d_km, dtype=float)
    scale = _sphere(float(f_mhz), float(eps_r), float(sigma), float(k_factor), 200)[0]
    x = scale * d / (k_factor * EARTH_RADIUS_KM)
    w = np.clip((x - 0.05) / 0.05, 0.0, 1.0)
    w = w * w * (3 - 2 * w)
    far = residue_attenuation(np.where(x > 0.05, d, 1.0), f_mhz, eps_r, sigma, k_factor)
    return (1 - w) * sommerfeld_attenuation(d, f_mhz, eps_r, sigma) + w * far


def basic_transmission_loss_db(d_km, f_mhz: float, eps_r: float, sigma: float, k_factor: float = 4 / 3):
    """Basic transmission loss between two points on the ground: (4 pi d / lambda)^2 / |W|^2, in dB."""
    d = np.asarray(d_km, dtype=float)
    return 32.45 + 20 * np.log10(f_mhz) + 20 * np.log10(d) \
        - 20 * np.log10(np.abs(ground_wave_attenuation(d, f_mhz, eps_r, sigma, k_factor)))


def ground_wave_field_dbuv(d_km, f_mhz: float, eps_r: float, sigma: float, e0_dbuv_at_1km: float = 109.5,
                           curved: bool = True, k_factor: float = 4 / 3):
    """Field strength (dBuV/m) vs distance. 109.5 dBuV/m at 1 km = 1 kW short monopole (cymomotive 300 V).

    ``curved=False`` gives the plane-Earth field from Norton's rational fit, as this function did before the
    spherical Earth was added.
    """
    d = np.maximum(np.asarray(d_km, dtype=float), 1e-3)
    if curved:
        a = np.abs(ground_wave_attenuation(d, f_mhz, eps_r, sigma, k_factor))
    else:
        a = norton_attenuation(numerical_distance(d, f_mhz, eps_r, sigma))
    return e0_dbuv_at_1km + 20 * np.log10(a) - 20 * np.log10(d)


def bragg_frequency_hz(f_mhz: float) -> float:
    return float(np.sqrt(G * f_mhz * 1e6 / (np.pi * C)))


def bragg_wavelength_m(f_mhz: float) -> float:
    """Resonant ocean wavelength = half the radar wavelength."""
    return C / (f_mhz * 1e6) / 2.0


def current_from_shift(delta_f_hz: float, f_mhz: float) -> float:
    """Radial surface current (m/s, positive toward the radar) from a Bragg-line shift."""
    return delta_f_hz * C / (f_mhz * 1e6) / 2.0


def sea_echo_spectrum(f_mhz: float, radial_current_ms: float = 0.0, adv_rec_db: float = 6.0,
                      snr_db: float = 40.0, continuum_db: float = -25.0, coherent_s: float = 256.0,
                      seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Illustrative Doppler power spectrum (dB) of HF sea echo for one range cell.

    Returns (doppler_hz, power_db). ``adv_rec_db`` is the ratio between the
    approaching (positive Doppler) and receding Bragg lines, which depends
    on wind direction relative to the beam.
    """
    rng = np.random.default_rng(seed)
    fb = bragg_frequency_hz(f_mhz)
    shift = 2.0 * radial_current_ms * f_mhz * 1e6 / C
    df = 1.0 / coherent_s
    fd = np.arange(-3 * fb, 3 * fb, df)
    width = 1.5 * df
    line = lambda f0: np.exp(-0.5 * ((fd - f0) / width) ** 2)  # noqa: E731
    adv = 10 ** (adv_rec_db / 20)
    p = adv * line(fb + shift) + (1 / adv) * line(-fb + shift)
    # second-order continuum: broad shoulders around the Bragg lines, strongest near sqrt(2) f_B
    for sgn in (+1, -1):
        for f0 in (np.sqrt(2) * fb, 0.6 * fb):
            p += 10 ** (continuum_db / 10) * np.exp(-0.5 * ((fd - sgn * f0 - shift) / (0.25 * fb)) ** 2)
    noise = 10 ** (-snr_db / 10) * rng.exponential(1.0, fd.size)
    speckle = rng.exponential(1.0, fd.size)  # Rayleigh-fading sea clutter
    return fd, 10 * np.log10(p * speckle + noise)
