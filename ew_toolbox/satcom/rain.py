"""Rain on a satellite path: Recommendations ITU-R P.838-3 and P.618-13.

* :func:`specific_attenuation` is P.838-3: ``gamma = k R^alpha`` dB/km for rain rate ``R`` mm/h. The
  coefficients ``k`` and ``alpha`` come from the Recommendation's fitted curves for horizontal and
  vertical polarization (valid 1 to 1000 GHz) and are combined for the path's elevation and
  polarization tilt.
* :func:`rain_attenuation_db` is the prediction method of P.618-13, section 2.2.1.1: the
  attenuation exceeded for 0.01 % of an average year from the rain rate exceeded for 0.01 %
  (``R_001``, from local data or the maps of P.837), the rain height (P.839) and the path
  geometry, then scaled to other percentages between 0.001 % and 5 %.

Both are checked in the tests against the ITU's own software validation examples.
"""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 8500.0          # effective radius used by P.618

_KH = ((-5.33980, -0.10008, 1.13098), (-0.35351, 1.26970, 0.45400), (-0.23789, 0.86036, 0.15354),
       (-0.94158, 0.64552, 0.16817)), -0.18961, 0.71147
_KV = ((-3.80595, 0.56934, 0.81061), (-3.44965, -0.22911, 0.51059), (-0.39902, 0.73042, 0.11899),
       (0.50167, 1.07319, 0.27195)), -0.16398, 0.63297
_AH = ((-0.14318, 1.82442, -0.55187), (0.29591, 0.77564, 0.19822), (0.32177, 0.63773, 0.13164),
       (-5.37610, -0.96230, 1.47828), (16.1721, -3.29980, 3.43990)), 0.67849, -1.95537
_AV = ((-0.07771, 2.33840, -0.76284), (0.56727, 0.95545, 0.54039), (-0.20238, 1.14520, 0.26809),
       (-48.2991, 0.791669, 0.116226), (48.5833, 0.791459, 0.116479)), -0.053739, 0.83433


def _curve(table, f_ghz):
    terms, m, c = table
    x = np.log10(np.asarray(f_ghz, dtype=float))
    return sum(a * np.exp(-((x - b) / cc) ** 2) for a, b, cc in terms) + m * x + c


def rain_coefficients(f_ghz, elevation_deg: float = 90.0, tilt_deg: float = 45.0):
    """(k, alpha) of P.838-3 for a path at ``elevation_deg`` and polarization tilt ``tilt_deg``.

    Tilt is from the horizontal: 0 for horizontal, 90 for vertical, 45 for circular polarization.
    """
    kh, kv = 10 ** _curve(_KH, f_ghz), 10 ** _curve(_KV, f_ghz)
    ah, av = _curve(_AH, f_ghz), _curve(_AV, f_ghz)
    g = np.cos(np.radians(elevation_deg)) ** 2 * np.cos(np.radians(2 * tilt_deg))
    k = (kh + kv + (kh - kv) * g) / 2
    alpha = (kh * ah + kv * av + (kh * ah - kv * av) * g) / (2 * k)
    return k, alpha


def specific_attenuation(rain_mm_h, f_ghz, elevation_deg: float = 90.0, tilt_deg: float = 45.0):
    """Attenuation of rain, dB per km (P.838-3)."""
    k, alpha = rain_coefficients(f_ghz, elevation_deg, tilt_deg)
    return k * np.asarray(rain_mm_h, dtype=float) ** alpha


def rain_attenuation_db(f_ghz: float, elevation_deg: float, r001_mm_h: float, lat_deg: float, p_percent=0.01,
                        station_km: float = 0.0, rain_height_km: float = 4.0, tilt_deg: float = 45.0):
    """Rain attenuation exceeded for ``p_percent`` of an average year on an Earth-space path (P.618-13).

    ``r001_mm_h`` is the rain rate exceeded for 0.01 % of the year at the station, ``station_km`` the
    station's height above sea level and ``rain_height_km`` the mean annual rain height above sea
    level (P.839: the 0 degree isotherm plus 0.36 km; 3 to 5 km at most latitudes).
    """
    theta = np.radians(elevation_deg)
    drop = rain_height_km - station_km
    if drop <= 0 or r001_mm_h <= 0:
        return np.zeros_like(np.asarray(p_percent, dtype=float))
    if elevation_deg >= 5.0:
        ls = drop / np.sin(theta)
    else:
        ls = 2 * drop / (np.sqrt(np.sin(theta) ** 2 + 2 * drop / EARTH_RADIUS_KM) + np.sin(theta))
    lg = ls * np.cos(theta)
    gamma = float(specific_attenuation(r001_mm_h, f_ghz, elevation_deg, tilt_deg))
    r = 1.0 / (1 + 0.78 * np.sqrt(lg * gamma / f_ghz) - 0.38 * (1 - np.exp(-2 * lg)))
    zeta = np.arctan2(drop, lg * r)
    lr = lg * r / np.cos(theta) if zeta > theta else drop / np.sin(theta)
    chi = 36.0 - abs(lat_deg) if abs(lat_deg) < 36.0 else 0.0
    v = 1.0 / (1 + np.sqrt(np.sin(theta)) * (31 * (1 - np.exp(-elevation_deg / (1 + chi))) * np.sqrt(lr * gamma) / f_ghz ** 2
                                             - 0.45))
    a001 = gamma * lr * v
    p = np.asarray(p_percent, dtype=float)
    beta = np.where((p >= 1.0) | (abs(lat_deg) >= 36.0), 0.0,
                    np.where(elevation_deg >= 25.0, -0.005 * (abs(lat_deg) - 36.0),
                             -0.005 * (abs(lat_deg) - 36.0) + 1.8 - 4.25 * np.sin(theta)))
    expo = -(0.655 + 0.033 * np.log(p) - 0.045 * np.log(a001) - beta * (1 - p) * np.sin(theta))
    return a001 * (p / 0.01) ** expo
