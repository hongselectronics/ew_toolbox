"""The demo's chart sheet: a local east/north frame over a real place, its relief, graticule and water names.

Scene positions are kilometres east and north of the sheet's centre, the same local frame the
geolocation scenes use, so a ship the toolbox puts at (5, 20) km is drawn on the relief exactly
where the toolbox thinks it is. Elevation comes from the public Terrain Tiles on AWS Open Data
(Mapzen/Tilezen "terrarium" tiles: land from SRTM and GMTED, sea floor from ETOPO1 and GEBCO),
which need no account; :func:`fetch_terrain` downloads the tiles for a sheet into one ``.npz`` file
and :meth:`Chart.bake` resamples that onto the sheet's grid and packs it into a PNG for the page.

Only the map is real. Whatever is drawn on it is a notional scenario with invented positions and
generic parameters.
"""

from __future__ import annotations

import io
import json
import math
import os
import time
import urllib.request
from dataclasses import dataclass, field

import numpy as np

from ..geoloc.geodesy import LocalFrame, ecef2lla, lla2ecef

TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
ATTRIBUTION = "Elevation: Terrain Tiles on AWS Open Data (Mapzen/Tilezen), from SRTM, GMTED, ETOPO1 and GEBCO."
OFFSET_M = 11000                                    # metres added before a height is packed into 16 bits


@dataclass
class Chart:
    """A rectangular sheet in local east/north kilometres about (``lat``, ``lon``)."""

    lat: float
    lon: float
    e0: float
    e1: float
    n0: float
    n1: float
    step: float = 0.5                               # grid spacing of the baked relief, km
    labels: list = field(default_factory=list)      # (text, lat, lon, rotation deg, "sea" or "land", size)

    def __post_init__(self) -> None:
        self.frame = LocalFrame(self.lat, self.lon, 0.0)

    @property
    def size(self) -> tuple[int, int]:
        return int(round((self.e1 - self.e0) / self.step)), int(round((self.n1 - self.n0) / self.step))

    def en_to_latlon(self, e_km, n_km):
        """Latitude and longitude of the surface point the toolbox puts at local (east, north)."""
        lat, lon, _ = ecef2lla(self.frame.ground(np.asarray(e_km, float), np.asarray(n_km, float)))
        return np.asarray(lat), np.asarray(lon)

    def latlon_to_en(self, lat, lon, iterations: int = 4):
        """Local (east, north) km of a latitude and longitude: the inverse of :meth:`en_to_latlon`, by iteration."""
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        e, n, _ = self.frame.ecef2enu(lla2ecef(lat, lon, np.zeros_like(lat)))
        e, n = e / 1e3, n / 1e3
        for _ in range(iterations):
            la, lo = self.en_to_latlon(e, n)
            e = e + (lon - lo) * 111.32 * np.cos(np.radians(lat))
            n = n + (lat - la) * 110.57
        return e, n

    def en_of(self, ecef) -> tuple[float, float]:
        """Local east/north km of an ECEF point on the surface."""
        lat, lon, _ = ecef2lla(np.asarray(ecef, float))
        e, n = self.latlon_to_en(np.atleast_1d(lat), np.atleast_1d(lon))
        return float(e[0]), float(n[0])

    def bounds(self) -> tuple[float, float, float, float]:
        """(south, north, west, east) in degrees, from the sheet's corners and edge midpoints."""
        e = np.array([self.e0, self.e1, self.e0, self.e1, 0.5 * (self.e0 + self.e1), 0.5 * (self.e0 + self.e1), self.e0, self.e1])
        n = np.array([self.n0, self.n0, self.n1, self.n1, self.n0, self.n1, 0.5 * (self.n0 + self.n1), 0.5 * (self.n0 + self.n1)])
        lat, lon = self.en_to_latlon(e, n)
        return float(lat.min()), float(lat.max()), float(lon.min()), float(lon.max())

    # ------------------------------------------------------------------------------------------------ relief
    def heights(self, mosaic_npz: str) -> np.ndarray:
        """Heights in metres on the sheet's grid (row 0 is the north edge), sea floor negative."""
        w, h = self.size
        e = self.e0 + (np.arange(w) + 0.5) * self.step
        n = self.n1 - (np.arange(h) + 0.5) * self.step
        lat, lon = self.en_to_latlon(*np.meshgrid(e, n))
        return sample_mosaic(mosaic_npz, lat, lon)

    def describe(self, heights: np.ndarray | None = None) -> dict:
        """What the page needs to know about the sheet: its window, graticule and water names."""
        south, north, west, east = self.bounds()
        lat_lo, lat_hi, lon_lo, lon_hi = math.floor(south), math.ceil(north), math.floor(west), math.ceil(east)

        def line(lats, lons):
            le, ln = self.latlon_to_en(lats, lons)
            keep = (le >= self.e0) & (le <= self.e1) & (ln >= self.n0) & (ln <= self.n1)
            return [[round(float(a), 2), round(float(b), 2)] for a, b in zip(le[keep], ln[keep])]

        meridians = [{"deg": lo, "pts": line(np.linspace(lat_lo, lat_hi, 241), np.full(241, float(lo)))} for lo in range(lon_lo, lon_hi + 1)]
        parallels = [{"deg": la, "pts": line(np.full(281, float(la)), np.linspace(lon_lo, lon_hi, 281))} for la in range(lat_lo, lat_hi + 1)]
        labels = []
        for text, la, lo, rot, kind, size in self.labels:
            le, ln = self.latlon_to_en(np.array([la]), np.array([lo]))
            labels.append({"text": text, "e": round(float(le[0]), 1), "n": round(float(ln[0]), 1), "rot": rot, "kind": kind, "size": size})
        w, h = self.size
        out = {"frame": {"lat": self.lat, "lon": self.lon},
               "window": {"e0": self.e0, "e1": self.e1, "n0": self.n0, "n1": self.n1, "step": self.step, "w": w, "h": h},
               "offset_m": OFFSET_M, "meridians": [m for m in meridians if len(m["pts"]) > 1],
               "parallels": [p for p in parallels if len(p["pts"]) > 1], "labels": labels, "attribution": ATTRIBUTION}
        if heights is not None:
            out["highest_m"], out["deepest_m"] = int(round(float(heights.max()))), int(round(float(heights.min())))
        return out

    def bake(self, mosaic_npz: str, out_dir: str) -> dict:
        """Write ``terrain.png`` (heights packed into red and green) and ``geo.json`` into ``out_dir``."""
        from PIL import Image

        heights = self.heights(mosaic_npz)
        v = np.clip(np.round(heights + OFFSET_M), 0, 65535).astype(np.uint16)
        rgb = np.dstack([(v >> 8).astype(np.uint8), (v & 255).astype(np.uint8), np.zeros(v.shape, np.uint8)])
        os.makedirs(out_dir, exist_ok=True)
        Image.fromarray(rgb, "RGB").save(os.path.join(out_dir, "terrain.png"))
        meta = self.describe(heights)
        with open(os.path.join(out_dir, "geo.json"), "w") as f:
            json.dump(meta, f, separators=(",", ":"))
        return meta


def unpack_heights(png_path: str) -> np.ndarray:
    """Heights in metres read back from a baked ``terrain.png``."""
    from PIL import Image

    rgb = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.int32)
    return (rgb[..., 0] * 256 + rgb[..., 1] - OFFSET_M).astype(np.float32)


def sample_mosaic(npz_path: str, lat, lon) -> np.ndarray:
    """Bilinear samples of a tile mosaic (as :func:`fetch_terrain` writes it) at the given latitudes and longitudes."""
    d = np.load(npz_path)
    h, z, x0, y0 = d["height_m"].astype(np.float32), int(d["zoom"]), int(d["x0"]), int(d["y0"])
    n = 2 ** z * 256
    px = (np.asarray(lon) + 180.0) / 360.0 * n - x0 * 256 - 0.5
    py = (1.0 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2.0 * n - y0 * 256 - 0.5
    if px.min() < 0 or py.min() < 0 or px.max() > h.shape[1] - 1 or py.max() > h.shape[0] - 1:
        raise ValueError("the chart sheet reaches beyond the elevation mosaic: fetch a wider one")
    ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
    fx, fy = (px - ix).astype(np.float32), (py - iy).astype(np.float32)
    ix1, iy1 = np.minimum(ix + 1, h.shape[1] - 1), np.minimum(iy + 1, h.shape[0] - 1)
    return h[iy, ix] * (1 - fx) * (1 - fy) + h[iy, ix1] * fx * (1 - fy) + h[iy1, ix] * (1 - fx) * fy + h[iy1, ix1] * fx * fy


def tile_xy(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    """The slippy-map tile that holds a point."""
    n = 2 ** zoom
    return int((lon + 180.0) / 360.0 * n), int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)


def decode_terrarium(rgb: np.ndarray) -> np.ndarray:
    """Metres from a terrarium tile's red, green and blue."""
    rgb = np.asarray(rgb, dtype=np.float64)
    return rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0


def fetch_terrain(chart: Chart, out_npz: str, zoom: int = 9, margin_deg: float = 0.6, log=None, opener=None) -> tuple[int, int]:
    """Download the terrarium tiles that cover a chart and save them as one mosaic. Returns its (width, height).

    About 200 tiles and 15 MB for the Taiwan Strait sheet at zoom 9 (280 m per pixel there).
    ``opener(url)`` returns the bytes of one tile; the default fetches it over HTTPS.
    """
    from PIL import Image

    def get(url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "ew_toolbox terrain fetch"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.read()
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise AssertionError

    opener = opener or get
    south, north, west, east = chart.bounds()
    x0, y0 = tile_xy(north + margin_deg, west - margin_deg, zoom)
    x1, y1 = tile_xy(south - margin_deg, east + margin_deg, zoom)
    nx, ny = x1 - x0 + 1, y1 - y0 + 1
    mosaic = np.zeros((ny * 256, nx * 256), dtype=np.int16)
    for j in range(ny):
        for i in range(nx):
            rgb = np.asarray(Image.open(io.BytesIO(opener(TILE_URL.format(z=zoom, x=x0 + i, y=y0 + j)))).convert("RGB"))
            mosaic[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256] = np.clip(np.round(decode_terrarium(rgb)), -32000, 32000)
        if log:
            log(f"  row {j + 1} of {ny}")
    np.savez_compressed(out_npz, height_m=mosaic, zoom=zoom, x0=x0, y0=y0, attribution=ATTRIBUTION)
    return mosaic.shape[1], mosaic.shape[0]


# The sheet the demo ships with: the Taiwan Strait, centred in mid-strait.
STRAIT = Chart(24.0, 119.6, -300.0, 312.0, -272.0, 288.0, labels=[
    ("Taiwan Strait", 24.35, 119.15, 37.0, "sea", 1.0), ("East China Sea", 26.05, 121.65, 0.0, "sea", 0.8),
    ("Philippine Sea", 22.6, 122.05, -70.0, "sea", 0.8), ("South China Sea", 21.95, 118.2, 0.0, "sea", 0.8)])
