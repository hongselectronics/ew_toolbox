"""An invented coast: relief and sea floor generated from a seed, for scenarios that should not sit on a real map.

:func:`invented` builds a sheet in local east/north kilometres: a coast with a gulf, a mountain range
behind it with one pass through, islands offshore and a sea floor that falls away. Nothing on it is
a real place. The sheet answers the questions a scenario asks of terrain (height at a point, the
ground between two points, whether one antenna can see another over it) and bakes itself into the
same two files the web page reads for a real chart.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

OFFSET_M = 11000            # heights are stored as metres + this, in 16 bits, as the real chart's are
EARTH_RADIUS_M, K_FACTOR = 6_371_000.0, 4.0 / 3.0


def _fractal(rng, shape, beta: float) -> np.ndarray:
    """Noise whose power falls as 1 / f^beta, zero mean and unit spread."""
    h, w = shape
    f = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :])
    f[0, 0] = 1.0
    spec = (rng.standard_normal(f.shape) + 1j * rng.standard_normal(f.shape)) / f ** (beta / 2.0)
    spec[0, 0] = 0.0
    x = np.fft.irfft2(spec, s=shape)
    return (x - x.mean()) / x.std()


@dataclass
class Sheet:
    """Relief on a grid: ``heights_m`` has row 0 at the north edge, sea floor negative."""

    e0: float
    e1: float
    n0: float
    n1: float
    heights_m: np.ndarray
    step: float = 0.5
    labels: list = field(default_factory=list)      # {"text", "e", "n", "rot", "size", "kind"}
    name: str = "coast"

    @property
    def size(self) -> tuple[int, int]:
        return self.heights_m.shape[1], self.heights_m.shape[0]

    def height_m(self, e, n):
        """Ground height at points (sea floor negative), by bilinear interpolation."""
        w, h = self.size
        x = np.clip((np.asarray(e, float) - self.e0) / self.step - 0.5, 0, w - 1.001)
        y = np.clip((self.n1 - np.asarray(n, float)) / self.step - 0.5, 0, h - 1.001)
        i, j = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy, z = x - i, y - j, self.heights_m
        return z[j, i] * (1 - fx) * (1 - fy) + z[j, i + 1] * fx * (1 - fy) + z[j + 1, i] * (1 - fx) * fy + z[j + 1, i + 1] * fx * fy

    def ground_m(self, e, n):
        """Height of the surface an antenna or a ship stands on: the land, or the sea at zero."""
        return np.maximum(self.height_m(e, n), 0.0)

    def high_ground(self, e: float, n: float, within_km: float = 8.0) -> tuple[float, float]:
        """The highest point within ``within_km`` of a place: where a radar would be put."""
        w, h = self.size
        r = int(round(within_km / self.step))
        ci, cj = int((e - self.e0) / self.step), int((self.n1 - n) / self.step)
        i0, i1, j0, j1 = max(ci - r, 0), min(ci + r + 1, w), max(cj - r, 0), min(cj + r + 1, h)
        j, i = np.unravel_index(self.heights_m[j0:j1, i0:i1].argmax(), (j1 - j0, i1 - i0))
        return self.e0 + (i0 + i + 0.5) * self.step, self.n1 - (j0 + j + 0.5) * self.step

    def sees(self, a, b, samples: int = 48):
        """Whether a straight ray joins ``a`` and ``b``, each (east km, north km, metres above sea level).

        ``a`` and ``b`` may be arrays of points (last axis 3) that broadcast against each other; the answer has
        their common shape. The ground between comes from the sheet, and the Earth's curvature is allowed for
        with the usual 4/3 radius. An end below the ground is taken to stand two metres above it.
        """
        a, b = np.asarray(a, float), np.asarray(b, float)
        a, b = np.broadcast_arrays(a, b)
        t = np.linspace(0.0, 1.0, samples)
        e = a[..., 0, None] + (b[..., 0, None] - a[..., 0, None]) * t
        n = a[..., 1, None] + (b[..., 1, None] - a[..., 1, None]) * t
        ground = self.ground_m(e, n)
        za, zb = np.maximum(a[..., 2], ground[..., 0] + 2.0), np.maximum(b[..., 2], ground[..., -1] + 2.0)
        d = np.hypot(b[..., 0] - a[..., 0], b[..., 1] - a[..., 1])[..., None] * 1e3
        bulge = (d * t) * (d * (1 - t)) / (2 * K_FACTOR * EARTH_RADIUS_M)
        ray = za[..., None] + (zb - za)[..., None] * t
        clear = (ground + bulge <= ray)[..., 1:-1].all(axis=-1)
        return bool(clear) if clear.ndim == 0 else clear

    def floors(self, e: float, n: float, antenna_m: float, reach_km: float, bearings: int = 72, rings: int = 8, k_earth: float = 4.0 / 3.0) -> dict:
        """The lowest height a radar at (e, n) can see, on ``rings`` circles out to ``reach_km`` and along ``bearings`` compass bearings.

        On each bearing the line of sight grazes the highest ground it has met so far, over a 4/3 Earth; a target below it is
        hidden. Returns the circles' radii and, for each bearing, the floor at each circle, in km above the sea.
        """
        az = np.radians(np.arange(bearings) * 360.0 / bearings)
        r = np.arange(1, int(np.ceil(reach_km / self.step)) + 1) * self.step
        ground = self.ground_m(e + np.outer(np.sin(az), r), n + np.outer(np.cos(az), r)) / 1e3
        bulge = r ** 2 / (2 * k_earth * 6371.0)
        h0 = antenna_m / 1e3
        graze = np.maximum.accumulate((ground - bulge[None, :] - h0) / r[None, :], axis=1)      # slope of the line that just clears everything nearer
        floor = np.maximum(h0 + graze * r[None, :] + bulge[None, :], ground)
        at = np.minimum(np.round(reach_km * (np.arange(rings) + 1) / rings / self.step).astype(int) - 1, len(r) - 1)
        return {"rings_km": [round(float(x), 1) for x in r[at]], "km": np.round(floor[:, at], 2).tolist()}

    def coastline(self, every: int = 5, shortest_km: float = 12.0) -> list:
        """The shoreline as polylines of [east, north], thinned for drawing on a small map."""
        from contourpy import contour_generator

        w, h = self.size
        e, n = self.e0 + (np.arange(w) + 0.5) * self.step, self.n1 - (np.arange(h) + 0.5) * self.step
        lines = contour_generator(x=e, y=n, z=self.heights_m).lines(0.0)
        keep = [ln for ln in lines if len(ln) * self.step >= shortest_km]
        return [np.round(np.vstack([ln[::every], ln[-1:]]), 1).tolist() for ln in keep]

    def describe(self) -> dict:
        """What the web page needs to draw the sheet: its window, a kilometre grid and the names on it."""
        w, h = self.size
        every = 100.0
        es = np.arange(np.ceil(self.e0 / every) * every, self.e1 + 1e-9, every)
        ns = np.arange(np.ceil(self.n0 / every) * every, self.n1 + 1e-9, every)
        return {"window": {"e0": self.e0, "e1": self.e1, "n0": self.n0, "n1": self.n1, "step": self.step, "w": w, "h": h},
                "offset_m": OFFSET_M, "highest_m": int(self.heights_m.max()), "deepest_m": int(self.heights_m.min()),
                "meridians": [{"label": f"{e:.0f} km", "pts": [[float(e), self.n0], [float(e), self.n1]]} for e in es],
                "parallels": [{"label": f"{n:.0f} km", "pts": [[self.e0, float(n)], [self.e1, float(n)]]} for n in ns],
                "labels": self.labels, "terrain": f"{self.name}.png", "coast": self.coastline(),
                "attribution": "An invented coast: the relief is generated from a seed by ew_toolbox. It is not a real place."}

    def bake(self, out_dir: str) -> dict:
        """Write ``<name>.png`` (heights packed into red and green) and ``<name>_geo.json`` into ``out_dir``."""
        from PIL import Image

        v = np.clip(np.round(self.heights_m + OFFSET_M), 0, 65535).astype(np.uint16)
        rgb = np.dstack([(v >> 8).astype(np.uint8), (v & 255).astype(np.uint8), np.zeros(v.shape, np.uint8)])
        os.makedirs(out_dir, exist_ok=True)
        Image.fromarray(rgb, "RGB").save(os.path.join(out_dir, f"{self.name}.png"), optimize=True)
        meta = self.describe()
        with open(os.path.join(out_dir, f"{self.name}_geo.json"), "w") as f:
            json.dump(meta, f, separators=(",", ":"))
        return meta


def invented(seed: int = 11, width_km: float = 420.0, height_km: float = 340.0, step: float = 0.5) -> Sheet:
    """The invented coast: sea to the south-west, land to the north-east, a range behind the coast with one pass."""
    rng = np.random.default_rng(seed)
    w, h = int(round(width_km / step)), int(round(height_km / step))
    u, v = np.meshgrid((np.arange(w) + 0.5) / w, 1.0 - (np.arange(h) + 0.5) / h)       # v runs north
    broad, mid, fine = _fractal(rng, (h, w), 3.4), _fractal(rng, (h, w), 2.6), _fractal(rng, (h, w), 2.1)
    shore = 0.40 + 0.07 * np.sin(2 * np.pi * (1.15 * u + 0.1)) - 0.10 * u + 0.05 * broad      # the coast, as a northing for each easting
    shore += 0.11 * np.exp(-((u - 0.30) / 0.10) ** 2)                                     # a gulf
    inland = v - shore                                                                    # positive on land
    crest = np.exp(-((inland - 0.24) / 0.085) ** 2)                                       # a range parallel to the coast
    crest *= 1.0 - 0.86 * np.exp(-((u - 0.60) / 0.028) ** 2)                              # with one pass through it
    ridged = (1.0 - np.abs(mid)) ** 2 * 1.1 + 0.25 * np.abs(fine)
    land = 30.0 + 420.0 * np.clip(inland, 0, None) ** 0.7 * (1.0 + 0.5 * mid) + 2500.0 * crest * np.clip(0.35 + 0.65 * ridged, 0, None)
    land += 520.0 * np.exp(-((inland - 0.055) / 0.035) ** 2) * np.clip(mid + 0.4, 0, None)    # coastal hills
    isles = np.clip(mid + 0.55 * fine - 1.55, 0, None) * 900.0 * np.exp(-((inland + 0.13) / 0.08) ** 2)   # a scatter of islands offshore
    sea = -40.0 - 2600.0 * np.clip(-inland, 0, None) ** 0.75 * (1.0 + 0.25 * broad) + 60.0 * fine
    land = 3000.0 * np.tanh(land / 3000.0)                                                # no peak far above three kilometres
    pad = np.pad(land, 1, mode="edge")                                                      # a light blur: slopes, not single-cell spikes
    land = sum(pad[1 + dj:1 + dj + h, 1 + di:1 + di + w] for dj in (-1, 0, 1) for di in (-1, 0, 1)) / 9.0
    z = np.where(inland > 0, np.maximum(land, 4.0), np.where(isles > 6.0, isles, np.minimum(sea, -3.0)))
    z = np.round(z)                                                                       # whole metres: the same sheet on every machine
    labels = [{"text": "Gulf of Veyra", "e": 0.30 * width_km, "n": 0.33 * height_km, "rot": 8, "size": 1.0, "kind": "sea"},
              {"text": "Karn Sea", "e": 0.56 * width_km, "n": 0.12 * height_km, "rot": -6, "size": 1.25, "kind": "sea"},
              {"text": "Ostrel Sound", "e": 0.84 * width_km, "n": 0.16 * height_km, "rot": -14, "size": 0.85, "kind": "sea"}]
    return Sheet(0.0, width_km, 0.0, height_km, z.astype(np.float32), step, labels)
