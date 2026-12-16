"""WGS-84 geodesy: ECEF, geodetic (LLA) and local east-north-up (ENU) frames.

ECEF does the physics (ranges are just vector norms), LLA carries the
"the emitter sits on the ground at a known height" constraint, and ENU is the
local tangent frame for plotting and for the two directions a surface solver
may move in.
"""

from __future__ import annotations

import numpy as np

A_WGS84 = 6378137.0
F_WGS84 = 1 / 298.257223563
E2_WGS84 = F_WGS84 * (2 - F_WGS84)
C = 299_792_458.0


def lla2ecef(lat_deg, lon_deg, h_m):
    """Geodetic latitude/longitude (deg) and ellipsoidal height (m) to ECEF (m), shape (..., 3)."""
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    n = A_WGS84 / np.sqrt(1 - E2_WGS84 * np.sin(la) ** 2)
    h = np.asarray(h_m, dtype=float)
    return np.stack([(n + h) * np.cos(la) * np.cos(lo),
                     (n + h) * np.cos(la) * np.sin(lo),
                     (n * (1 - E2_WGS84) + h) * np.sin(la)], -1)


def ecef2lla(x):
    """ECEF (m) to (lat_deg, lon_deg, h_m). Fixed-point iteration, converged to < 1e-12 rad."""
    x = np.asarray(x, dtype=float)
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    lon = np.arctan2(Y, X)
    p = np.hypot(X, Y)
    lat = np.arctan2(Z, p * (1 - E2_WGS84))
    for _ in range(6):
        n = A_WGS84 / np.sqrt(1 - E2_WGS84 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        lat = np.arctan2(Z, p * (1 - E2_WGS84 * n / (n + h)))
    n = A_WGS84 / np.sqrt(1 - E2_WGS84 * np.sin(lat) ** 2)
    return np.degrees(lat), np.degrees(lon), p / np.cos(lat) - n


def enu_basis(lat_deg, lon_deg):
    """Unit east, north and up vectors (ECEF) at a geodetic point."""
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    e = np.array([-np.sin(lo), np.cos(lo), 0.0])
    n = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    u = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    return e, n, u


def azimuth(x, s):
    """Azimuth (rad, clockwise from north) of point(s) ``s`` seen from point(s) ``x``.

    Measured in the horizontal plane at ``x``, which is the plane an antenna at ``x`` turns in.
    ECEF in, shapes broadcast.
    """
    x = np.asarray(x, dtype=float)
    lat, lon, _ = ecef2lla(x)
    la, lo = np.radians(lat), np.radians(lon)
    d = np.asarray(s, dtype=float) - x
    east = -np.sin(lo) * d[..., 0] + np.cos(lo) * d[..., 1]
    north = -np.sin(la) * (np.cos(lo) * d[..., 0] + np.sin(lo) * d[..., 1]) + np.cos(la) * d[..., 2]
    return np.arctan2(east, north)


def project_to_surface(x, h_m):
    """Move ECEF point(s) along the ellipsoid normal to height ``h_m``: ECEF -> LLA -> set h -> ECEF."""
    lat, lon, _ = ecef2lla(x)
    return lla2ecef(lat, lon, np.broadcast_to(h_m, np.shape(lat)))


class LocalFrame:
    """A local ENU tangent frame anchored at a reference point."""

    def __init__(self, lat_deg: float, lon_deg: float, h_m: float = 0.0):
        self.lat, self.lon, self.h = float(lat_deg), float(lon_deg), float(h_m)
        self.origin = lla2ecef(self.lat, self.lon, self.h)
        self.e, self.n, self.u = enu_basis(self.lat, self.lon)

    def __repr__(self) -> str:
        return f"LocalFrame(lat={self.lat}, lon={self.lon}, h={self.h})"

    def enu2ecef(self, e_m, n_m, u_m=0.0):
        e, n, u = np.broadcast_arrays(np.asarray(e_m, float), np.asarray(n_m, float), np.asarray(u_m, float))
        return self.origin + e[..., None] * self.e + n[..., None] * self.n + u[..., None] * self.u

    def ecef2enu(self, x):
        d = np.asarray(x, dtype=float) - self.origin
        return d @ self.e, d @ self.n, d @ self.u

    def ground(self, e_km, n_km, h_m: float | None = None):
        """ECEF of the surface point (at height ``h_m``, default the frame's) below local (east, north) km."""
        h = self.h if h_m is None else h_m
        return project_to_surface(self.enu2ecef(np.asarray(e_km) * 1e3, np.asarray(n_km) * 1e3), h)

    def en_km(self, x):
        e, n, _ = self.ecef2enu(x)
        return e / 1e3, n / 1e3
