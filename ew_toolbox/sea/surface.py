"""The sea as a reflector: permittivity of sea water, Fresnel reflection, roughness and shadowing.

Over water the strongest signal after the direct one is the reflection from the sea. How much of
it arrives depends on four things, each a factor between 0 and 1 in magnitude:

* **Fresnel reflection** from a flat sea, :func:`reflection`. Sea water is a good conductor at
  low frequencies and a lossy dielectric above a few GHz; its complex permittivity is
  :func:`sea_permittivity`, a single Debye relaxation plus ionic conductivity. At grazing angles the
  coefficient is close to -1 for both polarizations, except that vertical polarization dips near
  its pseudo-Brewster angle (a few degrees over sea water).
* **Roughness**, :func:`roughness`. Waves of standard deviation ``sigma_h`` scatter energy out of
  the specular direction. With ``g = 2 (k sigma_h sin psi)^2`` the specular part keeps
  ``exp(-g) I0(g)`` of its amplitude (Miller and Brown, 1984), or ``exp(-g)`` in Ament's older form.
  The sea counts as rough when ``sigma_h > lambda / (8 sin psi)`` (the Rayleigh criterion).
* **Wave height and slope from the wind**, :func:`wave_height_m` and :func:`slope_rms`:
  ``sigma_h = 0.0051 v^2`` m and a mean-square slope ``0.003 + 0.00512 v`` (Cox and Munk) for a wind
  of ``v`` m/s, the relations Sun et al. (2026) use for their 5.8 GHz land-to-ship model.
* **Shadowing**, :func:`shadowing`: at very low grazing angles wave crests hide the troughs from
  one antenna or the other. Smith's (1967) function of the grazing angle and the rms slope.

References
----------
* A. R. Miller, R. M. Brown and E. Vegh, "New derivation for the rough-surface reflection
  coefficient and for the distribution of sea-wave elevations", IEE Proc. H, 1984.
* B. G. Smith, "Geometrical shadowing of a random rough surface", IEEE Trans. Antennas Propag.,
  vol. 15, no. 5, 1967.
* C. Cox and W. Munk, "Measurement of the roughness of the sea surface from photographs of the
  sun's glitter", J. Opt. Soc. Am., 1954.
* B. Sun et al., "Modeling and analysis of land-to-ship maritime wireless channels at 5.8 GHz",
  IEEE Trans. Wireless Commun., vol. 25, 2026, doi:10.1109/TWC.2025.3634176.
* Recommendation ITU-R P.527, electrical characteristics of the surface of the Earth.
"""

from __future__ import annotations

import math

import numpy as np

C = 299_792_458.0
EPS0 = 8.8541878128e-12


def sea_permittivity(freq_hz, eps_static: float = 70.4, eps_inf: float = 4.9, tau_s: float = 9.0e-12,
                     sigma_s_m: float = 5.0):
    """Complex relative permittivity ``eps' - j eps''`` of sea water.

    One Debye relaxation for the water molecule (static ``eps_static``, high-frequency ``eps_inf``,
    relaxation time ``tau_s``) plus the salt's ionic conductivity ``sigma_s_m``. The defaults are for
    sea water of average salinity near 20 C and give ``eps' ~ 70`` and a conductivity of about
    5 S/m up to 1 GHz, about 55 near 10 GHz, falling to about 20 at 30 GHz, in line with the curves of
    Recommendation ITU-R P.527.
    """
    f = np.asarray(freq_hz, dtype=float)
    w = 2 * np.pi * f
    debye = eps_inf + (eps_static - eps_inf) / (1 + 1j * w * tau_s)
    return debye - 1j * sigma_s_m / (w * EPS0)


def reflection(grazing_rad, freq_hz, pol: str = "H", eps=None):
    """Fresnel reflection coefficient of a flat sea at grazing angle ``psi`` (radians above the surface).

    ``pol`` is ``"H"`` (horizontal: electric field parallel to the sea) or ``"V"`` (vertical).
    ``eps`` overrides :func:`sea_permittivity`. The convention is the one under which a perfect
    conductor gives -1 for horizontal polarization.
    """
    psi = np.asarray(grazing_rad, dtype=float)
    e = sea_permittivity(freq_hz) if eps is None else np.asarray(eps, dtype=complex)
    s, c2 = np.sin(psi), np.cos(psi) ** 2
    root = np.sqrt(e - c2)
    pol = pol.upper()
    if pol == "H":
        return (s - root) / (s + root)
    if pol == "V":
        return (e * s - root) / (e * s + root)
    raise ValueError("pol must be 'H' or 'V'")


def wave_height_m(wind_ms):
    """Standard deviation of the sea's height (m) for a wind of ``wind_ms`` m/s: ``0.0051 v^2``."""
    return 0.0051 * np.asarray(wind_ms, dtype=float) ** 2


def slope_rms(wind_ms):
    """Rms slope of the sea for a wind of ``wind_ms`` m/s: the square root of Cox and Munk's mean-square
    slope ``0.003 + 0.00512 v``."""
    return np.sqrt(0.003 + 0.00512 * np.asarray(wind_ms, dtype=float))


def _i0e(x):
    """``exp(-x) I0(x)`` for ``x >= 0``, without overflow."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = x < 50.0
    out[small] = np.exp(-x[small]) * np.i0(x[small])
    big = x[~small]
    out[~small] = (1 + 1 / (8 * big) + 9 / (128 * big**2)) / np.sqrt(2 * np.pi * big)
    return out


def roughness(grazing_rad, freq_hz, sigma_h_m, model: str = "miller-brown"):
    """Fraction of the specular reflection's amplitude that survives a rough sea.

    ``g = 2 (k sigma_h sin psi)^2``; Miller-Brown gives ``exp(-g) I0(g)`` and Ament ``exp(-g)``.
    Both are 1 for a flat sea; Miller-Brown falls more slowly once the sea is rough.
    """
    k = 2 * np.pi * np.asarray(freq_hz, dtype=float) / C
    g = 2 * (k * np.asarray(sigma_h_m, dtype=float) * np.sin(np.asarray(grazing_rad, dtype=float))) ** 2
    g = np.broadcast_to(g, np.broadcast(g).shape).astype(float)
    if model == "miller-brown":
        return _i0e(g)
    if model == "ament":
        return np.exp(-g)
    raise ValueError("model must be 'miller-brown' or 'ament'")


def is_rough(grazing_rad, freq_hz, sigma_h_m) -> np.ndarray:
    """The Rayleigh criterion: the sea is rough when ``sigma_h > lambda / (8 sin psi)``."""
    lam = C / np.asarray(freq_hz, dtype=float)
    return np.asarray(sigma_h_m, dtype=float) > lam / (8 * np.sin(np.asarray(grazing_rad, dtype=float)))


_erfc = np.vectorize(math.erfc, otypes=[float])


def shadowing(grazing_rad, slope):
    """Smith's shadowing function: the fraction of a rough surface lit at grazing angle ``psi``.

    ``slope`` is the rms slope of the surface (:func:`slope_rms`). With ``mu = tan psi``,
    ``Lambda = (s / mu / sqrt(2 pi)) exp(-mu^2 / (2 s^2)) - erfc(mu / (sqrt 2 s)) / 2`` and
    ``S = (1 - erfc(mu / (sqrt 2 s)) / 2) / (1 + Lambda)``. It tends to 1 well above grazing and to 0 at
    grazing.
    """
    mu = np.tan(np.asarray(grazing_rad, dtype=float))
    s = np.asarray(slope, dtype=float)
    mu, s = np.broadcast_arrays(mu, s)
    mu = np.maximum(mu, 1e-12)
    a = mu / (np.sqrt(2) * s)
    lam = (s / (mu * np.sqrt(2 * np.pi))) * np.exp(-(a**2)) - 0.5 * _erfc(a)
    return (1 - 0.5 * _erfc(a)) / (1 + lam)
