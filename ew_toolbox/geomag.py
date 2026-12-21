"""The Earth's main magnetic field from IGRF-14, with no dependencies beyond NumPy.

The International Geomagnetic Reference Field (IAGA, 14th generation, 2024) gives the field as spherical
harmonics to degree 13, every five years from 1900 to 2025, with a secular variation for 2025-2030.
Coefficients are interpolated linearly between epochs, as the IGRF itself prescribes, and the field is
evaluated in geocentric spherical coordinates, then turned to the local geodetic frame (WGS84).

What it is used for here:

* the **dip** (inclination) and the **modified dip latitude** (modip, Rawer 1963) that the CCIR and URSI
  maps of the F2 layer are written in (``ew_toolbox.hf.ccir``);
* the field along a path through the ionosphere, for **Faraday rotation** of a trans-ionospheric signal.

The coefficient table ``data/IGRF14.shc`` is the file IAGA distributes (Alken et al., 2025,
doi:10.5281/zenodo.14012302).

References: Alken, P. et al. (2021) "International Geomagnetic Reference Field: the thirteenth generation",
Earth Planets Space 73, 49 (the method; IGRF-14 is the same model with new coefficients). Rawer, K. (1963)
"Propagation of decameter waves (HF band)", in Meteorological and Astronomical Influences on Radio Wave
Propagation, Pergamon, 221-250 (modip).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

REFERENCE_RADIUS_KM = 6371.2
WGS84_A_KM = 6378.137
WGS84_B_KM = 6356.752314245
_DATA = Path(__file__).with_name("data") / "IGRF14.shc"


@lru_cache(maxsize=1)
def _table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(epochs, n/m index rows, coefficients [row, epoch]) from the .shc file."""
    rows, coefs, epochs = [], [], None
    with open(_DATA) as fh:
        header = None
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            if header is None:
                header = line.split()
                continue
            if epochs is None:
                epochs = np.array([float(x) for x in line.split()])
                continue
            v = line.split()
            rows.append((int(v[0]), int(v[1])))
            coefs.append([float(x) for x in v[2:]])
    return epochs, np.array(rows), np.array(coefs)


def decimal_year(when) -> float:
    """A float year from a number, a ``date`` or a ``datetime``."""
    if isinstance(when, (int, float, np.floating)):
        return float(when)
    if isinstance(when, datetime):
        start = datetime(when.year, 1, 1, tzinfo=when.tzinfo)
        end = datetime(when.year + 1, 1, 1, tzinfo=when.tzinfo)
        return when.year + (when - start).total_seconds() / (end - start).total_seconds()
    if isinstance(when, date):
        return decimal_year(datetime(when.year, when.month, when.day))
    raise TypeError("give a year as a number, a date or a datetime")


@lru_cache(maxsize=64)
def coefficients(year: float) -> tuple[np.ndarray, np.ndarray]:
    """Schmidt semi-normalised g[n, m] and h[n, m] in nT for a decimal year (1900 to 2030)."""
    epochs, nm, c = _table()
    if not epochs[0] <= year <= epochs[-1]:
        raise ValueError(f"IGRF-14 covers {epochs[0]:.0f} to {epochs[-1]:.0f}; {year:.2f} is outside it")
    k = min(int(np.searchsorted(epochs, year, side="right")) - 1, len(epochs) - 2)
    w = (year - epochs[k]) / (epochs[k + 1] - epochs[k])
    val = c[:, k] * (1 - w) + c[:, k + 1] * w
    nmax = int(nm[:, 0].max())
    g = np.zeros((nmax + 1, nmax + 1))
    h = np.zeros((nmax + 1, nmax + 1))
    for (n, m), x in zip(nm, val):
        if m >= 0:
            g[n, m] = x
        else:
            h[n, -m] = x
    return g, h


def geodetic_to_geocentric(lat_deg, alt_km):
    """Geocentric radius (km) and colatitude (rad) of a point at geodetic latitude and height above WGS84,
    with the angle (rad) from the geodetic to the geocentric vertical, for turning field components."""
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    h = np.asarray(alt_km, dtype=float)
    a2, b2 = WGS84_A_KM ** 2, WGS84_B_KM ** 2
    s, c = np.sin(lat), np.cos(lat)
    rho = np.sqrt(a2 * c ** 2 + b2 * s ** 2)
    x = (h + a2 / rho) * c          # distance from the axis
    z = (h + b2 / rho) * s          # height above the equator plane
    r = np.hypot(x, z)
    theta = np.arctan2(x, z)        # colatitude
    psi = lat - (np.pi / 2 - theta)
    return r, theta, psi


def _legendre(theta: np.ndarray, nmax: int):
    """Schmidt semi-normalised P[n, m](cos theta) and dP/dtheta, shape (nmax+1, nmax+1, len(theta))."""
    ct, st = np.cos(theta), np.sin(theta)
    p = np.zeros((nmax + 1, nmax + 1) + theta.shape)
    dp = np.zeros_like(p)
    p[0, 0] = 1.0
    for n in range(1, nmax + 1):
        for m in range(n + 1):
            if n == m:
                p[n, m] = st * p[n - 1, m - 1]
                dp[n, m] = st * dp[n - 1, m - 1] + ct * p[n - 1, m - 1]
            elif n == 1:
                p[n, m] = ct * p[n - 1, m]
                dp[n, m] = ct * dp[n - 1, m] - st * p[n - 1, m]
            else:
                k = ((n - 1) ** 2 - m ** 2) / ((2 * n - 1) * (2 * n - 3))
                p[n, m] = ct * p[n - 1, m] - k * p[n - 2, m]
                dp[n, m] = ct * dp[n - 1, m] - st * p[n - 1, m] - k * dp[n - 2, m]
    # Gauss-normalised so far; scale to Schmidt semi-normalised
    s = np.zeros((nmax + 1, nmax + 1))
    s[0, 0] = 1.0
    for n in range(1, nmax + 1):
        s[n, 0] = s[n - 1, 0] * (2 * n - 1) / n
        for m in range(1, n + 1):
            s[n, m] = s[n, m - 1] * np.sqrt((n - m + 1) * (2 if m == 1 else 1) / (n + m))
    sh = s.reshape(s.shape + (1,) * theta.ndim)
    return p * sh, dp * sh


def field(lat_deg, lon_deg, alt_km, when) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """North, east and down components of the main field in nT, in the geodetic frame.

    ``lat_deg``/``lon_deg`` are geodetic, ``alt_km`` is height above the WGS84 ellipsoid, ``when`` a decimal
    year, date or datetime. Arrays broadcast.
    """
    g, hc = coefficients(decimal_year(when))
    nmax = g.shape[0] - 1
    lat, lon, alt = np.broadcast_arrays(np.asarray(lat_deg, dtype=float), np.asarray(lon_deg, dtype=float),
                                        np.asarray(alt_km, dtype=float))
    shape = lat.shape
    lat, lon, alt = lat.ravel(), lon.ravel(), alt.ravel()
    r, theta, psi = geodetic_to_geocentric(lat, alt)
    theta = np.clip(theta, 1e-9, np.pi - 1e-9)
    phi = np.radians(lon)
    p, dp = _legendre(theta, nmax)
    m = np.arange(nmax + 1)
    cm, sm = np.cos(m[:, None] * phi), np.sin(m[:, None] * phi)
    br = np.zeros_like(r)
    bt = np.zeros_like(r)
    bp = np.zeros_like(r)
    ratio = REFERENCE_RADIUS_KM / r
    for n in range(1, nmax + 1):
        f = ratio ** (n + 2)
        gc = g[n, :n + 1, None] * cm[:n + 1] + hc[n, :n + 1, None] * sm[:n + 1]
        gs = g[n, :n + 1, None] * sm[:n + 1] - hc[n, :n + 1, None] * cm[:n + 1]
        br += f * (n + 1) * (gc * p[n, :n + 1]).sum(axis=0)
        bt -= f * (gc * dp[n, :n + 1]).sum(axis=0)
        bp += f * (m[:n + 1, None] * gs * p[n, :n + 1]).sum(axis=0) / np.sin(theta)
    x, y, z = -bt, bp, -br                     # geocentric north, east, down
    north = x * np.cos(psi) + z * np.sin(psi)  # turn to the geodetic vertical
    down = -x * np.sin(psi) + z * np.cos(psi)
    return north.reshape(shape), y.reshape(shape), down.reshape(shape)


@dataclass
class Dip:
    """Field direction at a point, all angles in degrees."""

    inclination: np.ndarray   # dip I, positive downward (north magnetic hemisphere)
    declination: np.ndarray   # D, east of geographic north
    dip_latitude: np.ndarray  # atan(tan(I) / 2), the latitude of a dipole field with this dip
    modip: np.ndarray         # modified dip latitude, atan(I / sqrt(cos(lat))) with I in radians
    total_nT: np.ndarray


def dip(lat_deg, lon_deg, alt_km=300.0, when=2025.0) -> Dip:
    """Dip, declination, dip latitude and modip, as IRI computes them (at 300 km for the F2 maps)."""
    bn, be, bd = field(lat_deg, lon_deg, alt_km, when)
    babs = np.sqrt(bn ** 2 + be ** 2 + bd ** 2)
    inc = np.arcsin(np.clip(bd / babs, -1, 1))
    dec = np.arcsin(np.clip(be / np.hypot(be, bn), -1, 1))
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    mod = np.arcsin(np.clip(inc / np.sqrt(inc ** 2 + np.cos(lat)), -1, 1))
    dipl = np.arctan(bd / 2.0 / np.hypot(bn, be))
    return Dip(np.degrees(inc), np.degrees(dec), np.degrees(dipl), np.degrees(mod), babs)
