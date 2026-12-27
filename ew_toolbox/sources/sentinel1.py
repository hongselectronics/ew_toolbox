"""Sentinel-1 radar images from a free cloud archive, read straight into the SAR interference tools.

**Where from.** Microsoft's Planetary Computer keeps every Sentinel-1 ground-range (GRD) image as a cloud-optimised
GeoTIFF and serves a STAC catalogue to search them, with no account: :func:`search` asks the catalogue for images
over an area and dates, and :func:`read_scene` reads one. Reading takes a short-lived access token from the
Planetary Computer's token service (anonymous) and fetches only the reduced copy of the image it needs (the 1/16
overview of a 26 000 x 17 000 image is a megabyte or two), not the whole file.

**Geolocation.** The images carry ground control points (a grid of latitude and longitude against row and column,
the same grid as the product's annotation). If an image has none, the four corners of the catalogue footprint
stand in, which is good to a kilometre or so in the middle of the image and worse at the edges; the result says
which was used.

**Etiquette.** The archive is free to read for research and non-commercial use under Copernicus's data terms; the
Planetary Computer asks for reasonable use. Reads are cached (``~/.ew_toolbox/sentinel1`` by default), so running
again doesn't download again.

Nothing here has been run against the live archive from this package's tests: the catalogue's field names and the
asset layout come from its published records, and the reads are tested on files with the same layout.
"""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ..sar import cog
from ..sar.products import Product

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
PC_TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}"
COLLECTION = "sentinel-1-grd"
USER_AGENT = "ew_toolbox (github.com/hongselectronics/ew_toolbox)"


@dataclass
class Scene:
    """One Sentinel-1 image as the catalogue lists it."""

    id: str
    datetime: str
    platform: str = ""
    orbit_state: str = ""             # ascending or descending
    relative_orbit: int | None = None
    mode: str = ""                    # IW, EW, SM
    polarizations: tuple = ()
    bbox: tuple = ()
    geometry: dict = field(default_factory=dict)
    assets: dict = field(default_factory=dict)   # asset key -> href (vv, vh, thumbnail, ...)

    @property
    def pass_dir(self) -> str:
        return self.orbit_state.capitalize()

    @property
    def when(self) -> datetime:
        return datetime.fromisoformat(self.datetime.replace("Z", "+00:00"))

    def label(self) -> str:
        return (f"{self.id[:3]} {self.when:%Y-%m-%d %H:%M}Z {self.orbit_state[:4] or '?':4s} orbit "
                f"{self.relative_orbit if self.relative_orbit is not None else '?'}")


# ------------------------------------------------------------------------------------------- searching
def area(at=None, radius_km: float = 150.0, bbox=None, n: int = 32) -> dict:
    """A GeoJSON polygon: a circle of ``radius_km`` around ``at=(lat, lon)``, or a ``bbox=(west, south, east,
    north)`` box."""
    if bbox is not None:
        w, s, e, nn = (float(v) for v in bbox)
        return {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, nn], [w, nn], [w, s]]]}
    if at is None:
        raise ValueError("give at=(lat, lon) or bbox=(west, south, east, north)")
    from ..hf.area import destination
    lat, lon = (float(v) for v in at)
    b = np.linspace(0, 360, n, endpoint=False)
    la, lo = destination(lat, lon, b, radius_km)
    ring = [[float(x), float(y)] for x, y in zip(lo, la)]
    return {"type": "Polygon", "coordinates": [ring + [ring[0]]]}


def search_body(geometry: dict, start, end, mode: str = "IW", limit: int = 100) -> dict:
    """The STAC search request for GRD images of ``mode`` over ``geometry`` between two dates (inclusive)."""
    s = _day(start).strftime("%Y-%m-%dT00:00:00Z")
    e = _day(end).strftime("%Y-%m-%dT23:59:59Z")
    body = {"collections": [COLLECTION], "intersects": geometry, "datetime": f"{s}/{e}", "limit": int(limit),
            "sortby": [{"field": "datetime", "direction": "desc"}]}
    if mode:
        body["query"] = {"sar:instrument_mode": {"eq": mode}}
    return body


def _day(d) -> datetime:
    if isinstance(d, datetime):
        return d
    return datetime.strptime(str(d)[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)


def default_dates(days: int = 12, today=None) -> tuple:
    """The last ``days`` days up to today (UTC): one repeat cycle of a Sentinel-1 satellite."""
    t = _day(today) if today else datetime.now(timezone.utc)
    return (t - timedelta(days=days)).strftime("%Y-%m-%d"), t.strftime("%Y-%m-%d")


def parse_items(fc: dict) -> list:
    """Scenes from a STAC ``FeatureCollection`` of Sentinel-1 GRD items."""
    out = []
    for f in fc.get("features", []):
        p = f.get("properties", {})
        out.append(Scene(
            id=f.get("id", ""), datetime=p.get("datetime") or p.get("start_datetime", ""),
            platform=p.get("platform", ""), orbit_state=p.get("sat:orbit_state", ""),
            relative_orbit=p.get("sat:relative_orbit"), mode=p.get("sar:instrument_mode", ""),
            polarizations=tuple(p.get("sar:polarizations", ())), bbox=tuple(f.get("bbox", ())),
            geometry=f.get("geometry") or {},
            assets={k: a.get("href", "") for k, a in f.get("assets", {}).items()}))
    return out


def _http_json(url: str, body: dict | None = None, timeout: float = 60.0) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if body is not None else "GET",
                                 headers={"Content-Type": "application/json", "Accept": "application/json",
                                          "User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2.0 * (attempt + 1))
    return {}


def search(geometry: dict, start, end, mode: str = "IW", max_items: int = 200, stac: str = PC_STAC,
           http=None) -> list:
    """Sentinel-1 GRD scenes over ``geometry`` (see :func:`area`) between ``start`` and ``end``, newest first,
    following the catalogue's pages up to ``max_items``. ``http(url, body_or_None) -> dict`` replaces the network
    for tests."""
    http = http or _http_json
    body = search_body(geometry, start, end, mode, limit=min(100, max_items))
    url = stac.rstrip("/") + "/search"
    scenes, seen_pages = [], 0
    while url and len(scenes) < max_items and seen_pages < 50:
        fc = http(url, body)
        seen_pages += 1
        scenes += parse_items(fc)
        nxt = next((ln for ln in fc.get("links", []) if ln.get("rel") == "next"), None)
        if not nxt:
            break
        url = nxt.get("href")
        if nxt.get("method", "GET").upper() == "POST":
            nb = nxt.get("body") or {}
            body = {**body, **nb} if nxt.get("merge") else (nb or body)
        else:
            body = None
    return scenes[:max_items]


def choose(scenes: list, n: int = 16) -> list:
    """Up to ``n`` scenes, newest first, taking ascending and descending in turn so both directions are there
    (stripes only cross between directions)."""
    by = {"ascending": [], "descending": [], "": []}
    for s in sorted(scenes, key=lambda s: s.datetime, reverse=True):
        by.setdefault(s.orbit_state.lower(), []).append(s)
    out, lists = [], [by["ascending"], by["descending"], by[""]]
    while len(out) < n and any(lists):
        for lst in lists:
            if lst and len(out) < n:
                out.append(lst.pop(0))
    return sorted(out, key=lambda s: s.datetime)


# ------------------------------------------------------------------------------------------- reading
class Signer:
    """Adds a Planetary Computer access token to blob URLs, fetching a fresh one before the last expires.
    ``http(url, None) -> dict`` replaces the network for tests."""

    def __init__(self, collection: str = COLLECTION, http=None):
        self.collection = collection
        self.http = http or _http_json
        self.token, self.expiry = "", 0.0

    def sign(self, href: str) -> str:
        if not href.startswith("http") or "blob.core.windows.net" not in href:
            return href
        if not self.token or time.time() > self.expiry - 300:
            got = self.http(PC_TOKEN.format(collection=self.collection), None)
            self.token = got.get("token", "")
            exp = got.get("msft:expiry", "")
            try:
                self.expiry = datetime.fromisoformat(exp.replace("Z", "+00:00")).timestamp()
            except ValueError:
                self.expiry = time.time() + 1800
        base = href.split("?")[0]
        return f"{base}?{self.token}" if self.token else base


def cache_dir(path=None) -> Path:
    p = Path(path) if path else Path.home() / ".ew_toolbox" / "sentinel1"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _corner_grid(scene: Scene, lines: int, samples: int):
    """Row/column grid from the four corners of the catalogue footprint: the first line is the southern edge of
    an ascending pass and the northern of a descending one, and the first column is the near-range edge (west of
    an ascending pass, east of a descending one, since Sentinel-1 looks right)."""
    ring = np.asarray(scene.geometry.get("coordinates", [[]])[0], float)
    if ring.ndim != 2 or len(ring) < 4:
        raise ValueError(f"{scene.id}: no ground control points and no footprint to fall back on")
    ring = ring[:-1] if np.allclose(ring[0], ring[-1]) else ring
    lon, lat = ring[:, 0], ring[:, 1]
    idx = {k: int(np.argmax(v)) for k, v in
           {"ne": lat + lon, "sw": -lat - lon, "nw": lat - lon, "se": -lat + lon}.items()}
    c = {k: (lat[i], lon[i]) for k, i in idx.items()}
    if scene.orbit_state.lower() == "descending":
        r0c0, r0cn, rnc0, rncn = c["ne"], c["nw"], c["se"], c["sw"]
    else:
        r0c0, r0cn, rnc0, rncn = c["sw"], c["se"], c["nw"], c["ne"]
    gl = np.array([0.0, lines - 1.0])
    gp = np.array([0.0, samples - 1.0])
    la = np.array([[r0c0[0], r0cn[0]], [rnc0[0], rncn[0]]])
    lo = np.array([[r0c0[1], r0cn[1]], [rnc0[1], rncn[1]]])
    return gl, gp, la, lo


def _heading(p: Product) -> float:
    mid = p.samples / 2
    (la0, la1), (lo0, lo1) = p.latlon(np.array([0.0, p.lines - 1.0]), np.array([mid, mid]))
    y = math.sin(math.radians(lo1 - lo0)) * math.cos(math.radians(la1))
    x = (math.cos(math.radians(la0)) * math.sin(math.radians(la1))
         - math.sin(math.radians(la0)) * math.cos(math.radians(la1)) * math.cos(math.radians(lo1 - lo0)))
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def read_scene(scene: Scene, pol: str = "vv", decimate: float = 16.0, cache=None, signer: Signer | None = None,
               fetch_for=None, use_cache: bool = True):
    """A :class:`ew_toolbox.sar.products.Product` for one scene (power image averaged down by about
    ``decimate``, with its geolocation grid), and a note: ``(product, note)``. ``fetch_for(url) ->
    fetch(offset, length)`` replaces the network for tests."""
    key = pol.lower()
    href = scene.assets.get(key)
    if not href:
        raise KeyError(f"{scene.id}: no {pol.upper()} image (has {', '.join(sorted(scene.assets))})")
    cdir = cache_dir(cache) if use_cache else None
    cfile = cdir / f"{scene.id}_{key}_{decimate:g}.npz" if cdir else None
    if cfile and cfile.exists():
        z = np.load(cfile, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        p = Product(scene.id, z["image"], meta["decimate"], meta["lines"], meta["samples"], z["gl"], z["gp"],
                    z["lat"], z["lon"], meta["heading"], scene.pass_dir, scene.datetime)
        return p, meta["note"] + " (cached)"
    signer = signer or Signer()
    fetch_for = fetch_for or cog.http_fetch
    url = signer.sign(href)
    r = cog.TiffReader(fetch_for(url), name=scene.id)
    amp, fr, fc = r.read_decimated(decimate)
    m = r.main
    grid = r.gcp_grid()
    note = f"{r.bytes_read / 1e6:.1f} MB read"
    if grid is None:
        grid = _corner_grid(scene, m.height, m.width)
        note += ", located from the footprint corners (no ground control points)"
    p = Product(scene.id, amp.astype(np.float32) ** 2, fr, m.height, m.width, *grid, None, scene.pass_dir,
                scene.datetime)
    p.heading_deg = _heading(p)
    if cfile:
        meta = dict(decimate=fr, lines=m.height, samples=m.width, heading=p.heading_deg, note=note)
        np.savez_compressed(cfile, image=p.image, gl=p.grid_line, gp=p.grid_pixel, lat=p.grid_lat, lon=p.grid_lon,
                            meta=json.dumps(meta))
    return p, note


def browser_link(scene: Scene) -> str:
    """A link to the scene's record in the Planetary Computer catalogue."""
    return f"{PC_STAC}/collections/{COLLECTION}/items/{urllib.parse.quote(scene.id)}"
