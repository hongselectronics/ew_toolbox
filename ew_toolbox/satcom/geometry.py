"""Geostationary geometry: where the satellite is, how it looks from the ground, and how it drifts.

A geostationary satellite sits 42 164 km from the Earth's centre over the equator. None is
perfectly still: a small orbital inclination makes it swing north and south once a day, by the
inclination in angle and by a few metres per second in speed. :class:`GeoSatellite` models
that swing, in the Earth-fixed frame, and is what the two-satellite geolocation in
:mod:`.locate` relies on: the frequency difference it measures exists only because the two
satellites move differently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geoloc.geodesy import enu_basis, lla2ecef

GEO_RADIUS_M = 42_164_170.0
SIDEREAL_DAY_S = 86_164.0905
EARTH_EQUATOR_M = 6_378_137.0


def geo_ecef(lon_deg: float, lat_deg: float = 0.0) -> np.ndarray:
    """Earth-fixed position of a point on the geostationary shell."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return GEO_RADIUS_M * np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def look_angles(lat_deg: float, lon_deg: float, h_m: float, sat_ecef) -> tuple[float, float, float]:
    """(azimuth deg from north, elevation deg, slant range m) of a satellite from a ground station."""
    site = lla2ecef(lat_deg, lon_deg, h_m)
    e, n, u = enu_basis(lat_deg, lon_deg)
    d = np.asarray(sat_ecef, dtype=float) - site
    rng = float(np.linalg.norm(d))
    return float(np.degrees(np.arctan2(d @ e, d @ n)) % 360.0), float(np.degrees(np.arcsin(d @ u / rng))), rng


@dataclass(frozen=True)
class GeoSatellite:
    """A geosynchronous satellite with a slightly inclined orbit.

    Its latitude swings as ``inclination x sin(2 pi t / day + phase)`` while its longitude stays put
    (the small figure-of-eight in longitude is left out). ``state(t)`` gives Earth-fixed position
    and velocity, the interface the geolocation observables use for any moving platform.
    """

    lon_deg: float
    inclination_deg: float = 0.05
    phase_deg: float = 0.0
    name: str = ""

    def state(self, t: float):
        w = 2 * np.pi / SIDEREAL_DAY_S
        arg = w * float(t) + np.radians(self.phase_deg)
        inc = np.radians(self.inclination_deg)
        lat, rate = inc * np.sin(arg), inc * w * np.cos(arg)
        lon = np.radians(self.lon_deg)
        pos = GEO_RADIUS_M * np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
        vel = GEO_RADIUS_M * rate * np.array([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
        return pos, vel
