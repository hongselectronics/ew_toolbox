"""Terrain between two antennas: elevation grids, path profiles, line of sight and diffraction over a ridge.

A sensor on a hill hears further than the same sensor in a valley, and a line of bearing that
crosses a ridge may point at ground the sensor cannot see. This module answers the two questions
that follow: is there a line of sight, and if not, how much does the ridge cost?

* :class:`Terrain` is a regular latitude/longitude grid of heights with bilinear lookup.
  :func:`load_hgt` reads an SRTM ``.hgt`` tile (public data from the Shuttle Radar Topography
  Mission; none is shipped here) and :func:`synthetic` makes seeded fractal hills for demos and tests.
* :func:`profile` samples the ground along the great circle between two points.
* :func:`clearance` draws the straight ray between the two antennas over an Earth of 4/3 radius
  (so that the ray's bending in a standard atmosphere is accounted for) and finds the point of the
  ground that comes closest to it or rises furthest above it.
* The loss of that one obstacle is the single knife-edge loss of Recommendation ITU-R P.526:
  ``nu = h sqrt(2 (d1 + d2) / (lambda d1 d2))`` with ``h`` the height of the edge above the ray, and
  ``J(nu) = 6.9 + 20 log10(sqrt((nu - 0.1)^2 + 1) + nu - 0.1)`` dB for ``nu > -0.78``, else zero.
  At grazing (``nu = 0``) that is 6 dB; clearing the ray by 0.6 of the first Fresnel zone
  (``nu = -0.85``) costs nothing.
* :func:`viewshed` does the same along every bearing from a site and returns a map.

Limits: one dominant edge (real paths with several ridges lose more), bare-earth heights (no
trees or buildings), no reflection from the ground, and a spherical Earth for the distances.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np

EARTH_RADIUS_M = 6371.0e3
C = 299_792_458.0


# ---------------------------------------------------------------------------------------------------- geometry
def destination(lat_deg, lon_deg, bearing_deg, range_km):
    """Latitude and longitude ``range_km`` along a bearing from a point (great circle on a sphere)."""
    lat, lon, brg = np.radians(lat_deg), np.radians(lon_deg), np.radians(bearing_deg)
    d = np.asarray(range_km, dtype=float) * 1e3 / EARTH_RADIUS_M
    lat2 = np.arcsin(np.sin(lat) * np.cos(d) + np.cos(lat) * np.sin(d) * np.cos(brg))
    lon2 = lon + np.arctan2(np.sin(brg) * np.sin(d) * np.cos(lat), np.cos(d) - np.sin(lat) * np.sin(lat2))
    return np.degrees(lat2), (np.degrees(lon2) + 180.0) % 360.0 - 180.0


def distance_bearing(lat1, lon1, lat2, lon2) -> tuple[float, float]:
    """Great-circle distance (km) and initial bearing (deg from north) from point 1 to point 2."""
    d, brg = _distance_bearing_arrays(lat1, lon1, lat2, lon2)
    return float(d), float(brg)


def _distance_bearing_arrays(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    d = 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a)) / 1e3
    brg = np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)))
    return d, brg % 360.0


def radio_horizon_km(h1_m: float, h2_m: float = 0.0, k_factor: float = 4.0 / 3.0) -> float:
    """Distance at which two antennas of the given heights lose sight of each other over smooth ground."""
    a = k_factor * EARTH_RADIUS_M
    return float((np.sqrt(2 * a * h1_m) + np.sqrt(2 * a * h2_m)) / 1e3)


# ---------------------------------------------------------------------------------------------------- grids
@dataclass
class Terrain:
    """Heights (m) on a regular grid: ``z[i, j]`` is at latitude ``lat0 + i dlat``, longitude ``lon0 + j dlon``."""

    lat0: float
    lon0: float
    dlat: float
    dlon: float
    z: np.ndarray
    name: str = ""

    def height(self, lat, lon):
        """Height at the given points by bilinear interpolation. Points off the grid take the nearest edge."""
        lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
        fi = np.clip((lat - self.lat0) / self.dlat, 0, self.z.shape[0] - 1)
        fj = np.clip((lon - self.lon0) / self.dlon, 0, self.z.shape[1] - 1)
        i0 = np.minimum(fi.astype(int), self.z.shape[0] - 2)
        j0 = np.minimum(fj.astype(int), self.z.shape[1] - 2)
        a, b = fi - i0, fj - j0
        z = self.z
        return ((1 - a) * (1 - b) * z[i0, j0] + (1 - a) * b * z[i0, j0 + 1]
                + a * (1 - b) * z[i0 + 1, j0] + a * b * z[i0 + 1, j0 + 1])

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(west, east, south, north) in degrees."""
        return (self.lon0, self.lon0 + self.dlon * (self.z.shape[1] - 1), self.lat0,
                self.lat0 + self.dlat * (self.z.shape[0] - 1))

    @property
    def centre(self) -> tuple[float, float]:
        w, e, s, n = self.extent
        return (s + n) / 2, (w + e) / 2

    def summit(self, middle: float = 0.4) -> tuple[float, float]:
        """Latitude and longitude of the highest point in the middle ``middle`` fraction of the grid."""
        ni, nj = self.z.shape
        i0, j0 = int(ni * (1 - middle) / 2), int(nj * (1 - middle) / 2)
        sub = self.z[i0:ni - i0, j0:nj - j0]
        i, j = np.unravel_index(int(np.argmax(sub)), sub.shape)
        return float(self.lat0 + (i0 + i) * self.dlat), float(self.lon0 + (j0 + j) * self.dlon)


def load_hgt(path) -> Terrain:
    """Read one SRTM ``.hgt`` tile. The file name gives its south-west corner, as in ``N35W107.hgt``.

    A tile is a square of big-endian 16-bit heights in metres, rows from north to south: 1201
    samples a side at 3 arc-seconds, 3601 at 1 arc-second. Voids (-32768) are filled with the
    tile's lowest height.
    """
    m = re.search(r"([NS])(\d{1,2})([EW])(\d{1,3})", os.path.basename(str(path)).upper())
    if not m:
        raise ValueError(f"{path}: an SRTM tile is named after its south-west corner, as in N35W107.hgt")
    lat0 = int(m.group(2)) * (1 if m.group(1) == "N" else -1)
    lon0 = int(m.group(4)) * (1 if m.group(3) == "E" else -1)
    raw = np.fromfile(path, dtype=">i2")
    n = int(round(np.sqrt(raw.size)))
    if n * n != raw.size or n < 2:
        raise ValueError(f"{path}: {raw.size} samples is not a square tile")
    z = raw.reshape(n, n)[::-1].astype(float)
    void = z <= -32000
    if void.any():
        z[void] = z[~void].min() if (~void).any() else 0.0
    return Terrain(float(lat0), float(lon0), 1.0 / (n - 1), 1.0 / (n - 1), z, os.path.basename(str(path)))


def save_hgt(terrain: Terrain, path) -> None:
    """Write a square grid as an SRTM-style tile (for tests and for sharing a synthetic terrain)."""
    np.round(terrain.z[::-1]).astype(">i2").tofile(path)


def synthetic(lat: float = 35.0, lon: float = -106.5, span_km: float = 80.0, n: int = 257, relief_m: float = 900.0,
              base_m: float = 1600.0, roughness: float = 2.2, seed: int = 4) -> Terrain:
    """Fractal hills on a square ``span_km`` wide centred on (lat, lon): seeded, so the same every time.

    Random phases with a power spectrum falling as ``1 / wavenumber^roughness`` (per amplitude), scaled
    so that the heights span ``relief_m`` above ``base_m``.
    """
    rng = np.random.default_rng(seed)
    kx = np.fft.fftfreq(n)[:, None]
    ky = np.fft.rfftfreq(n)[None, :]
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    amp = k ** (-roughness)
    amp[0, 0] = 0.0
    amp[k < 1.5 / n] = 0.0                                   # no tilt across the whole map
    spec = amp * np.exp(2j * np.pi * rng.random(k.shape))
    z = np.fft.irfft2(spec, s=(n, n))
    z = (z - z.min()) / (z.max() - z.min()) * relief_m + base_m
    dlat = span_km / 111.195 / (n - 1)
    dlon = dlat / np.cos(np.radians(lat))
    return Terrain(lat - dlat * (n - 1) / 2, lon - dlon * (n - 1) / 2, dlat, dlon, z, f"synthetic hills (seed {seed})")


# ---------------------------------------------------------------------------------------------------- paths
def profile(terrain: Terrain, lat1: float, lon1: float, lat2: float, lon2: float, n: int = 400):
    """Distance along the path (km) and ground height (m) at ``n`` points from point 1 to point 2."""
    d, brg = distance_bearing(lat1, lon1, lat2, lon2)
    s = np.linspace(0.0, d, n)
    lat, lon = destination(lat1, lon1, brg, s)
    return s, terrain.height(lat, lon)


def knife_edge_loss_db(nu):
    """Loss over a single knife edge, ITU-R P.526 (the approximation good to about 0.1 dB for nu > -0.78)."""
    nu = np.asarray(nu, dtype=float)
    v = np.maximum(nu, -0.78) - 0.1
    return np.where(nu > -0.78, 6.9 + 20 * np.log10(np.sqrt(v * v + 1.0) + v), 0.0)


@dataclass
class Clearance:
    """The straight ray between two antennas against the ground in between."""

    d_km: np.ndarray             # along the path
    ground_m: np.ndarray         # height above sea level
    bulge_m: np.ndarray          # the Earth's curvature, as seen from the chord between the ends
    ray_m: np.ndarray            # height of the ray, in the same sense as ground + bulge
    fresnel_m: np.ndarray        # radius of the first Fresnel zone
    index: int                   # sample of the dominant obstacle (largest nu)
    nu: float                    # its diffraction parameter; positive when it blocks the ray
    loss_db: float               # knife-edge loss of that obstacle
    f_mhz: float

    @property
    def visible(self) -> bool:
        """True when nothing rises above the straight ray."""
        return self.nu <= 0.0

    @property
    def clearance_m(self) -> float:
        """Height of the ray above the dominant obstacle (negative when blocked)."""
        return float(self.ray_m[self.index] - self.ground_m[self.index] - self.bulge_m[self.index])

    @property
    def fresnel_fraction(self) -> float:
        """Clearance over the first Fresnel zone radius at the obstacle. At 0.6 or more the path is as good as free space."""
        return self.clearance_m / float(self.fresnel_m[self.index])


def clearance(d_km, ground_m, h_tx_m: float, h_rx_m: float, f_mhz: float, k_factor: float = 4.0 / 3.0) -> Clearance:
    """Line of sight over a profile: antennas ``h_tx_m`` and ``h_rx_m`` above the ground at the two ends."""
    d = np.asarray(d_km, dtype=float) * 1e3
    z = np.asarray(ground_m, dtype=float)
    lam = C / (f_mhz * 1e6)
    total = d[-1] - d[0]
    d1, d2 = d - d[0], d[-1] - d
    bulge = d1 * d2 / (2 * k_factor * EARTH_RADIUS_M)
    ray = (z[0] + h_tx_m) + (z[-1] + h_rx_m - z[0] - h_tx_m) * d1 / total
    with np.errstate(divide="ignore", invalid="ignore"):
        fres = np.sqrt(lam * d1 * d2 / total)
        nu = (z + bulge - ray) * np.sqrt(2 * total / (lam * d1 * d2))
    nu[[0, -1]] = -np.inf
    i = int(np.argmax(nu))
    return Clearance(np.asarray(d_km, dtype=float), z, bulge, ray, fres, i, float(nu[i]), float(knife_edge_loss_db(nu[i])), f_mhz)


def line_of_sight(terrain: Terrain, lat1, lon1, h1_m, lat2, lon2, h2_m, f_mhz: float, n: int = 400,
                  k_factor: float = 4.0 / 3.0) -> Clearance:
    """:func:`clearance` along the great circle between two points on a terrain."""
    d, z = profile(terrain, lat1, lon1, lat2, lon2, n)
    return clearance(d, z, h1_m, h2_m, f_mhz, k_factor)


@dataclass
class Viewshed:
    lat: np.ndarray              # (n_az, n_r) of the cells
    lon: np.ndarray
    az_deg: np.ndarray
    r_km: np.ndarray
    visible: np.ndarray          # bool: a target at the stated height is above every ridge in the way
    loss_db: np.ndarray          # knife-edge loss of the dominant ridge (0 with clearance to spare)
    site: tuple

    @property
    def visible_fraction(self) -> float:
        """Share of the circle's area in view (each cell weighted by its range)."""
        w = np.broadcast_to(self.r_km, self.visible.shape)
        return float((self.visible * w).sum() / w.sum())

    def lookup(self, lat, lon):
        """(inside the circle, visible, loss dB) at the given points, from the nearest cell."""
        shape = np.shape(lat)
        d, brg = _distance_bearing_arrays(self.site[0], self.site[1], np.ravel(lat), np.ravel(lon))
        i = np.round(brg / (360.0 / len(self.az_deg))).astype(int) % len(self.az_deg)
        step = self.r_km[1] - self.r_km[0]
        j = np.clip(np.round(d / step).astype(int) - 1, 0, len(self.r_km) - 1)
        inside = d <= self.r_km[-1] + step / 2
        return inside.reshape(shape), (self.visible[i, j] | (d < step)).reshape(shape), self.loss_db[i, j].reshape(shape)


def viewshed(terrain: Terrain, lat: float, lon: float, h_m: float, target_h_m: float = 2.0, f_mhz: float = 300.0,
             radius_km: float = 40.0, n_az: int = 360, n_r: int = 240, k_factor: float = 4.0 / 3.0) -> Viewshed:
    """What an antenna ``h_m`` above the ground at (lat, lon) can see of targets ``target_h_m`` above the ground.

    Along each bearing the ground is flattened by the Earth's (4/3) curvature and a target is in view
    when its slope from the antenna is above the steepest ground slope before it. The loss is the
    knife-edge loss of that steepest point.
    """
    az = np.arange(n_az) * 360.0 / n_az
    r = np.linspace(radius_km / n_r, radius_km, n_r)
    la, lo = destination(lat, lon, az[:, None], r[None, :])
    d = r[None, :] * 1e3
    z_eff = terrain.height(la, lo) - d * d / (2 * k_factor * EARTH_RADIUS_M)
    z_site = float(terrain.height(lat, lon)) + h_m
    ground = (z_eff - z_site) / d
    target = (z_eff + target_h_m - z_site) / d
    lam = C / (f_mhz * 1e6)
    best = np.full(n_az, -np.inf)                           # steepest ground slope so far, and where
    best_d = np.full(n_az, 1.0)
    visible = np.ones((n_az, n_r), bool)
    loss = np.zeros((n_az, n_r))
    for j in range(n_r):
        if j:
            dj = d[0, j]
            h = best_d * (best - target[:, j])              # ridge above the ray, at the ridge
            with np.errstate(divide="ignore", invalid="ignore"):
                nu = h * np.sqrt(2 * dj / (lam * best_d * (dj - best_d)))
            visible[:, j] = h <= 0
            loss[:, j] = knife_edge_loss_db(np.where(np.isfinite(nu), nu, -np.inf))
        better = ground[:, j] > best
        best = np.where(better, ground[:, j], best)
        best_d = np.where(better, d[0, j], best_d)
    return Viewshed(la, lo, az, r, visible, loss, (lat, lon, h_m))
