"""A wide chart sheet on a round Earth, for scenes that span thousands of kilometres.

The strait's sheet is a few hundred kilometres across and can be laid flat. A sheet that reaches from a
radar to an island chain 3,500 km away cannot: over that distance the surface falls a thousand kilometres
below the tangent plane, which is the whole reason a radar there has to go by way of the ionosphere.

:class:`WideSheet` is an azimuthal equidistant map about one point on a sphere. Every point's distance and
bearing from the centre are true, so the page can wrap the sheet back onto a sphere exactly: a point
``d`` km away on bearing ``b`` goes ``d / R`` radians round the globe from the centre.

The relief comes from two public files that the caller supplies (see :func:`read_topography` and
:func:`read_land`): a coarse global grid of heights and depths, and coastline polygons that keep the
shore sharp where the grid is too coarse to place it. The demo's sheet was baked from ETOPO1 (NOAA NCEI,
public domain) at 10 arc-minutes as packaged by Fatiando a Terra (earth-topography-10arcmin, CC BY 4.0,
doi:10.5281/zenodo.5882203) and Natural Earth's 1:10m land and minor islands (public domain).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from .chart import OFFSET_M

R_KM = 6371.0088
ATTRIBUTION = ("Relief: ETOPO1 (NOAA NCEI) at 10 arc-minutes, from Fatiando a Terra's earth-topography-10arcmin. "
               "Coastlines: Natural Earth.")


@dataclass
class WideSheet:
    """A rectangle of east/north kilometres about (``lat``, ``lon``), azimuthal equidistant on a sphere."""

    lat: float
    lon: float
    e0: float
    e1: float
    n0: float
    n1: float
    step: float = 5.0                                 # grid spacing of the baked relief, km
    name: str = "pacific"
    places: list = field(default_factory=list)        # (text, lat, lon, "sea" or "land")

    @property
    def size(self) -> tuple[int, int]:
        return int(round((self.e1 - self.e0) / self.step)), int(round((self.n1 - self.n0) / self.step))

    def to_en(self, lat, lon):
        """East and north km of a latitude and longitude: true distance and bearing from the centre."""
        p1, p, dl = math.radians(self.lat), np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float) - self.lon)
        cos_c = np.clip(math.sin(p1) * np.sin(p) + math.cos(p1) * np.cos(p) * np.cos(dl), -1.0, 1.0)
        c = np.arccos(cos_c)
        k = np.where(c > 1e-9, c / np.maximum(np.sin(c), 1e-12), 1.0)
        return R_KM * k * np.cos(p) * np.sin(dl), R_KM * k * (math.cos(p1) * np.sin(p) - math.sin(p1) * np.cos(p) * np.cos(dl))

    def to_latlon(self, e_km, n_km):
        """The inverse of :meth:`to_en`."""
        e, n = np.asarray(e_km, float), np.asarray(n_km, float)
        rho = np.hypot(e, n)
        c, p1 = rho / R_KM, math.radians(self.lat)
        safe = np.maximum(rho, 1e-9)
        lat = np.arcsin(np.clip(np.cos(c) * math.sin(p1) + n * np.sin(c) * math.cos(p1) / safe, -1.0, 1.0))
        lon = self.lon + np.degrees(np.arctan2(e * np.sin(c), safe * math.cos(p1) * np.cos(c) - n * math.sin(p1) * np.sin(c)))
        return np.degrees(lat), lon

    def range_bearing(self, lat, lon) -> tuple:
        """Ground range (km) and bearing (degrees from north) of a point from the sheet's centre."""
        e, n = self.to_en(lat, lon)
        return np.hypot(e, n), np.degrees(np.arctan2(e, n)) % 360.0

    def cells(self):
        """Latitude and longitude of every cell centre; row 0 is the north edge."""
        w, h = self.size
        e = self.e0 + (np.arange(w) + 0.5) * self.step
        n = self.n1 - (np.arange(h) + 0.5) * self.step
        return self.to_latlon(*np.meshgrid(e, n))

    def land_mask(self, rings) -> np.ndarray:
        """Cells whose centre is on land, from coastline rings ``(lat, lon, is_hole)``."""
        from PIL import Image, ImageDraw

        w, h = self.size
        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        reach = max(math.hypot(e, n) for e in (self.e0, self.e1) for n in (self.n0, self.n1)) + 50.0
        for hole in (False, True):                                            # the land first, then the lakes cut out of it
            for lat, lon, is_hole in rings:
                if is_hole != hole:
                    continue
                e, n = self.to_en(lat, lon)
                if e.max() < self.e0 or e.min() > self.e1 or n.max() < self.n0 or n.min() > self.n1 or len(e) < 3:
                    continue
                if np.hypot(e, n).min() > reach:                              # a continent round the far side: on this map its outline can enclose the whole sheet
                    continue
                pts = list(zip(((e - self.e0) / self.step - 0.5).tolist(), ((self.n1 - n) / self.step - 0.5).tolist()))
                draw.polygon(pts, fill=0 if hole else 1)
        return np.asarray(img, bool)

    def heights(self, grid_lat, grid_lon, grid_m, rings=None) -> np.ndarray:
        """Heights in metres on the sheet's grid, sea floor negative, from a global grid and (optionally) coastlines.

        The grid is sampled bilinearly. Where coastlines are given they decide what is land: a land cell is at
        least 2 m up and a sea cell at least 2 m down, whatever the coarse grid says.
        """
        lat, lon = self.cells()
        glat, glon, g = np.asarray(grid_lat, float), np.asarray(grid_lon, float), np.asarray(grid_m, np.float32)
        y = np.clip((lat - glat[0]) / (glat[1] - glat[0]), 0, len(glat) - 1.001)
        x = np.clip(((lon - glon[0]) % 360.0) / (glon[1] - glon[0]), 0, len(glon) - 1.001)
        iy, ix = np.floor(y).astype(int), np.floor(x).astype(int)
        fy, fx = (y - iy).astype(np.float32), (x - ix).astype(np.float32)
        z = g[iy, ix] * (1 - fx) * (1 - fy) + g[iy, ix + 1] * fx * (1 - fy) + g[iy + 1, ix] * (1 - fx) * fy + g[iy + 1, ix + 1] * fx * fy
        if rings is not None:
            land = self.land_mask(rings)
            z = np.where(land, np.maximum(z, 2.0), np.minimum(z, -2.0))
        return z.astype(np.float32)

    def describe(self, heights: np.ndarray | None = None, every_deg: int = 10) -> dict:
        """What the page needs: the window, the radius to wrap it on, a graticule and the names of places."""
        lat, lon = self.cells()
        w, h = self.size

        def line(lats, lons):
            e, n = self.to_en(lats, lons)
            keep = (e >= self.e0) & (e <= self.e1) & (n >= self.n0) & (n <= self.n1)
            return [[round(float(a), 1), round(float(b), 1)] for a, b in zip(e[keep], n[keep])]

        lo0, lo1 = math.floor(lon.min() / every_deg) * every_deg, math.ceil(lon.max() / every_deg) * every_deg
        la0, la1 = math.floor(lat.min() / every_deg) * every_deg, math.ceil(lat.max() / every_deg) * every_deg
        meridians = [{"deg": lo, "pts": line(np.linspace(la0, la1, 161), np.full(161, float(lo)))} for lo in range(lo0, lo1 + 1, every_deg)]
        parallels = [{"deg": la, "pts": line(np.full(241, float(la)), np.linspace(lo0, lo1, 241))} for la in range(la0, la1 + 1, every_deg)]
        places = []
        for text, la, lo, kind in self.places:
            e, n = self.to_en(la, lo)
            places.append({"text": text, "e": round(float(e), 1), "n": round(float(n), 1), "kind": kind})
        out = {"frame": {"lat": self.lat, "lon": self.lon}, "curve_km": R_KM, "terrain": f"{self.name}.png",
               "window": {"e0": self.e0, "e1": self.e1, "n0": self.n0, "n1": self.n1, "step": self.step, "w": w, "h": h},
               "offset_m": OFFSET_M, "meridians": [m for m in meridians if len(m["pts"]) > 1],
               "parallels": [p for p in parallels if len(p["pts"]) > 1], "labels": [], "places": places, "attribution": ATTRIBUTION}
        if heights is not None:
            out["highest_m"], out["deepest_m"] = int(round(float(heights.max()))), int(round(float(heights.min())))
        return out

    def bake(self, out_dir: str, grid_lat, grid_lon, grid_m, rings=None) -> dict:
        """Write ``<name>.png`` (heights packed into red and green, as the strait's sheet is) and ``<name>_geo.json``."""
        from PIL import Image

        z = self.heights(grid_lat, grid_lon, grid_m, rings)
        v = np.clip(np.round(z + OFFSET_M), 0, 65535).astype(np.uint16)
        rgb = np.dstack([(v >> 8).astype(np.uint8), (v & 255).astype(np.uint8), np.zeros(v.shape, np.uint8)])
        os.makedirs(out_dir, exist_ok=True)
        Image.fromarray(rgb, "RGB").save(os.path.join(out_dir, f"{self.name}.png"))
        meta = self.describe(z)
        with open(os.path.join(out_dir, f"{self.name}_geo.json"), "w") as f:
            json.dump(meta, f, separators=(",", ":"))
        return meta


def read_land(*geojson_paths) -> list:
    """Coastline rings ``(lat, lon, is_hole)`` from GeoJSON files of land polygons (Natural Earth's, for one)."""
    rings = []
    for path in geojson_paths:
        with open(path) as f:
            for feature in json.load(f)["features"]:
                geom = feature["geometry"]
                polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]] if geom["type"] == "Polygon" else []
                for poly in polys:
                    for k, ring in enumerate(poly):
                        a = np.asarray(ring, float)
                        rings.append((a[:, 1], a[:, 0], k > 0))
    return rings


def read_topography(path: str) -> tuple:
    """(latitudes, longitudes, heights in metres) from a ``.npz`` with ``lat``, ``lon`` and ``topo``, or from the
    NetCDF file of Fatiando a Terra's ``earth-topography-10arcmin`` (needs ``h5py``)."""
    if path.endswith(".npz"):
        d = np.load(path)
        return d["lat"], d["lon"], d["topo"]
    import h5py

    with h5py.File(path, "r") as f:
        return f["latitude"][:], f["longitude"][:], f["topography"][:]


# The western Pacific about an invented radar site well inland: far enough back that the first island chain
# lies beyond its skip distance, and near enough that one hop reaches the second.
PACIFIC = WideSheet(27.0, 113.0, -700.0, 4500.0, -3300.0, 1700.0, 5.0, "pacific", places=[
    ("Philippine Sea", 19.0, 132.0, "sea"), ("South China Sea", 14.0, 114.5, "sea"), ("East China Sea", 29.5, 125.0, "sea"),
    ("Pacific Ocean", 24.0, 152.0, "sea"), ("Taiwan", 23.7, 121.0, "land"), ("Luzon", 16.5, 121.2, "land"), ("Okinawa", 26.5, 128.0, "land"),
    ("Kyushu", 32.6, 131.0, "land"), ("Honshu", 36.2, 138.5, "land"), ("Bonin Islands", 27.1, 142.2, "land"), ("Guam", 13.45, 144.8, "land"),
    ("Palau", 7.5, 134.6, "land"), ("Mindanao", 7.8, 125.0, "land"), ("Borneo", 1.5, 114.5, "land")])

# The two island chains, as reference lines through the places usually named.
CHAINS = (("First island chain", ((33.0, 130.5), (30.3, 130.5), (28.3, 129.5), (26.5, 128.0), (24.4, 124.0), (23.7, 121.0), (20.5, 121.9), (16.5, 121.2), (12.5, 121.0), (9.5, 118.5), (5.5, 116.0), (2.0, 113.5))),
          ("Second island chain", ((35.4, 139.8), (33.1, 139.8), (30.5, 140.3), (27.1, 142.2), (24.8, 141.3), (20.5, 144.9), (15.2, 145.7), (13.45, 144.8), (9.5, 138.1), (7.5, 134.6), (2.0, 132.0), (-1.5, 131.0))))
