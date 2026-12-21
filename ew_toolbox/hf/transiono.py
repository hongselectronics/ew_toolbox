"""What the ionosphere does to a signal that goes through it: satellite links, space radars, GNSS.

Above a few tens of MHz a signal passes through the ionosphere instead of being reflected, but it is still
slowed, dispersed and its polarisation turned. To first order in 1/f^2 (the "first-order" ionospheric terms,
good to a fraction of a percent above about 100 MHz):

* **Group delay** ``tau = 40.3 TEC / (c f^2)`` and the matching **range error** ``40.3 TEC / f^2`` metres,
  where TEC is the electron content along the path in electrons per square metre (1 TECU = 1e16 m^-2). The
  carrier phase *advances* by the same amount.
* **Dispersion**: the delay changes across a band, ``d tau / d f = -2 * 40.3 TEC / (c f^3)``, which spreads a
  wideband pulse or chirp.
* **Faraday rotation** of a linearly polarised wave, ``Omega = 2.365e4 / f^2 * integral(N B cos(theta) ds)`` rad
  with N in m^-3, B in tesla and theta the angle between the field and the path. It is why UHF satellite links
  use circular polarisation.
* A slant path crosses more ionosphere than a vertical one: with all the electrons in a thin shell at height
  ``h_shell`` the slant TEC is the vertical TEC times ``1 / sqrt(1 - (Re cos(el) / (Re + h_shell))^2)``.

The electron density comes from :mod:`ew_toolbox.hf.ccir` (IRI's maps), taken over the point where the path
crosses 350 km, and the field from IGRF-14 along the path. The path is a straight line: refraction bends it by
well under a milliradian above 100 MHz.

References: ITU-R P.531-15 (2022) "Ionospheric propagation data and prediction methods required for the design
of satellite networks and systems", sections 2-4 and Table 1. Davies, K. (1990) "Ionospheric Radio", Peter
Peregrinus, chapter 12. Klobuchar, J. A. (1996) "Ionospheric effects on GPS", in Global Positioning System:
Theory and Applications, AIAA, vol. 1, 485-515.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from .. import geomag
from . import ccir

C = 299_792_458.0
K_IONO = 40.3          # m^3 s^-2: range error = K TEC / f^2
K_FARADAY = 2.365e4    # e^3 / (8 pi^2 eps0 m^2 c), SI
RE_KM = 6371.0
SHELL_KM = 350.0


def slant_factor(elev_deg, shell_km: float = SHELL_KM, re_km: float = RE_KM):
    """Thin-shell obliquity factor: slant TEC over vertical TEC."""
    c = re_km * np.cos(np.radians(np.asarray(elev_deg, dtype=float))) / (re_km + shell_km)
    return 1.0 / np.sqrt(1.0 - c ** 2)


def group_delay_s(tec_el_m2, f_hz):
    """Extra one-way group delay in seconds (TEC in electrons / m^2)."""
    return K_IONO * np.asarray(tec_el_m2) / (C * np.asarray(f_hz, dtype=float) ** 2)


def range_error_m(tec_el_m2, f_hz):
    """Extra one-way group path in metres (the carrier phase path is shorter by the same amount)."""
    return K_IONO * np.asarray(tec_el_m2) / np.asarray(f_hz, dtype=float) ** 2


def dispersion_s(tec_el_m2, f_hz, bandwidth_hz):
    """Difference in group delay between the bottom and the top of a band centred on ``f_hz``."""
    f = np.asarray(f_hz, dtype=float)
    b = np.asarray(bandwidth_hz, dtype=float)
    return group_delay_s(tec_el_m2, f - b / 2) - group_delay_s(tec_el_m2, f + b / 2)


def _ecef(lat, lon, h):
    la, lo = np.radians(lat), np.radians(lon)
    r = RE_KM + h
    return np.stack([r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la)], axis=-1)


def _ned_basis(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    north = np.stack([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)], axis=-1)
    east = np.stack([-np.sin(lo), np.cos(lo), np.zeros_like(lo)], axis=-1)
    down = -np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)
    return north, east, down


def path_points(lat_deg, lon_deg, az_deg, elev_deg, top_km: float = 2000.0, step_km: float = 2.0):
    """Points along a straight path from a ground site: (lat, lon, height, distance from the site in km)
    and the path's unit direction in Earth-centred coordinates."""
    n, e, d = _ned_basis(np.asarray(lat_deg, dtype=float), np.asarray(lon_deg, dtype=float))
    az, el = np.radians(az_deg), np.radians(elev_deg)
    u = np.cos(el) * (np.cos(az) * n + np.sin(az) * e) - np.sin(el) * d
    p0 = _ecef(lat_deg, lon_deg, 0.0)
    # distance at which the path reaches top_km above a spherical Earth
    b = 2 * np.dot(p0, u)
    cc = np.dot(p0, p0) - (RE_KM + top_km) ** 2
    s_end = (-b + np.sqrt(b * b - 4 * cc)) / 2
    s = np.arange(0.0, s_end + step_km, step_km)
    p = p0 + s[:, None] * u
    r = np.linalg.norm(p, axis=1)
    lat = np.degrees(np.arcsin(p[:, 2] / r))
    lon = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    return lat, lon, r - RE_KM, s, u


@dataclass
class LinkEffects:
    f_hz: float
    elev_deg: float
    vtec_tecu: float           # vertical TEC over the pierce point
    stec_tecu: float           # TEC integrated along the path
    pierce_lat: float
    pierce_lon: float
    delay_s: float
    range_error_m: float
    faraday_rad: float
    peak: ccir.F2Peak

    def dispersion_s(self, bandwidth_hz: float) -> float:
        return float(dispersion_s(self.stec_tecu * 1e16, self.f_hz, bandwidth_hz))

    def lines(self, bandwidth_hz: float | None = None) -> list[str]:
        out = [f"{self.f_hz / 1e6:g} MHz at {self.elev_deg:g} deg elevation; path crosses 350 km at "
               f"{self.pierce_lat:.1f}, {self.pierce_lon:.1f}",
               f"  vertical TEC {self.vtec_tecu:.1f} TECU there, {self.stec_tecu:.1f} TECU along the path",
               f"  group delay {self.delay_s * 1e9:.1f} ns, range error {self.range_error_m:.2f} m "
               "(the carrier phase leads by the same)",
               f"  Faraday rotation {np.degrees(self.faraday_rad):.0f} deg "
               f"({np.degrees(self.faraday_rad) % 360:.0f} deg modulo a turn)"]
        if bandwidth_hz:
            out.append(f"  across {bandwidth_hz / 1e6:g} MHz the delay changes by "
                       f"{self.dispersion_s(bandwidth_hz) * 1e9:.2f} ns")
        return out


def link(lat_deg: float, lon_deg: float, az_deg: float, elev_deg: float, f_hz: float, when: datetime, ssn,
         top_km: float = 2000.0, step_km: float = 2.0, **peak_kw) -> LinkEffects:
    """Ionospheric delay, dispersion and Faraday rotation on a path from a ground site at azimuth/elevation
    to ``top_km`` (2000 km covers what matters; GNSS and geostationary orbits add only the thin plasmasphere)."""
    lat, lon, h, s, u = path_points(lat_deg, lon_deg, az_deg, elev_deg, top_km, step_km)
    k = int(np.argmin(np.abs(h - SHELL_KM)))
    p = ccir.peak(float(lat[k]), float(lon[k]), when, ssn, **peak_kw)
    ne = p.electron_density(h)
    ds = step_km * 1e3
    stec = float(np.sum((ne[1:] + ne[:-1]) * 0.5) * ds)
    bn, be, bd = geomag.field(lat, lon, h, when)
    nb, eb, db = _ned_basis(lat, lon)
    bvec = (bn[:, None] * nb + be[:, None] * eb + bd[:, None] * db) * 1e-9   # tesla, Earth-centred
    bpar = bvec @ u
    integrand = ne * bpar
    omega = K_FARADAY / f_hz ** 2 * float(np.sum((integrand[1:] + integrand[:-1]) * 0.5) * ds)
    return LinkEffects(f_hz=f_hz, elev_deg=elev_deg, vtec_tecu=p.tec(top_km), stec_tecu=stec / 1e16,
                       pierce_lat=float(lat[k]), pierce_lon=float(lon[k]), delay_s=float(group_delay_s(stec, f_hz)),
                       range_error_m=float(range_error_m(stec, f_hz)), faraday_rad=abs(omega), peak=p)


def faraday_loss_db(faraday_rad):
    """Polarisation mismatch loss when a linearly polarised wave arrives turned by ``faraday_rad`` from the
    receiving antenna's polarisation: -20 log10 |cos(Omega)|, capped at 40 dB. A circularly polarised link has
    none."""
    c = np.abs(np.cos(np.asarray(faraday_rad, dtype=float)))
    return np.minimum(-20.0 * np.log10(np.maximum(c, 1e-12)), 40.0)


def to_target(lat_deg: float, lon_deg: float, target_ecef_m, f_hz: float, when: datetime, ssn, **kw) -> LinkEffects:
    """:func:`link` from a ground site towards a point given in Earth-fixed metres (a satellite)."""
    from ..geoloc.geodesy import enu_basis, lla2ecef

    site = lla2ecef(lat_deg, lon_deg, 0.0)
    e, n, u = enu_basis(lat_deg, lon_deg)
    d = np.asarray(target_ecef_m, dtype=float) - site
    rng = float(np.linalg.norm(d))
    az = float(np.degrees(np.arctan2(d @ e, d @ n)) % 360.0)
    el = float(np.degrees(np.arcsin(d @ u / rng)))
    if el <= 0.0:
        raise ValueError("the target is below the horizon")
    return link(lat_deg, lon_deg, az, el, f_hz, when, ssn, **kw)


def stec_rate(lat_deg: float, lon_deg: float, target_ecef_m, when: datetime, ssn, dt_s: float = 600.0,
              **kw) -> tuple[float, float]:
    """Slant TEC towards a target (electrons / m^2) and its rate of change (per second), by a difference over
    ``dt_s`` centred on ``when``."""
    from datetime import timedelta

    a = to_target(lat_deg, lon_deg, target_ecef_m, 1e9, when - timedelta(seconds=dt_s / 2), ssn, **kw)
    b = to_target(lat_deg, lon_deg, target_ecef_m, 1e9, when + timedelta(seconds=dt_s / 2), ssn, **kw)
    mid = to_target(lat_deg, lon_deg, target_ecef_m, 1e9, when, ssn, **kw)
    return mid.stec_tecu * 1e16, (b.stec_tecu - a.stec_tecu) * 1e16 / dt_s
