"""Find interference stripes in real radar satellite products and locate the emitter: ``ew-toolbox sar-rfi-detect``.

A product is an image with rows along the satellite's track and columns across it, plus a way to turn a row
and column into latitude and longitude. Read here:

* **Sentinel-1 ground-range products** (GRD): the ``.SAFE`` folder, or the ``.zip`` it comes in. The image is the
  uncompressed 16-bit GeoTIFF in ``measurement/``; the annotation XML beside it in ``annotation/`` gives a grid
  of latitude and longitude against line and pixel, the pass direction and the heading.
* **Any image with a sidecar**: a ``.npy``, ``.png`` or ``.tif`` and a ``<name>.geo.json`` beside it giving the
  latitude and longitude of its four corners (first row first column, first row last column, last row first
  column, last row last column).

The TIFF is read strip by strip from disk and averaged down as it goes, so an 800 MB image costs a few
megabytes of memory. Compressed or cloud-optimised TIFFs go through :mod:`ew_toolbox.sar.cog`, which reads the
nearest overview instead.

**Finding stripes.** The image is cut into blocks across the swath (Sentinel-1's wide-swath mode images three
sub-swaths, and a stripe can sit in one of them). In each block, each row's median brightness is compared with
the rows around it (a rolling median a few tens of kilometres long, which follows the scene but not a stripe),
and rows standing out by more than a threshold in some block are stripes. Each stripe gets the row of its
centroid, its strength and the blocks it covers.

**Locating.** The centre row of a stripe, traced across the swath on the ground, is a line the emitter lies on
(:mod:`ew_toolbox.sar.rfi` explains why). Lines from two products on different headings, ascending and
descending, cross at the emitter: :func:`cross` finds the crossing by least squares, with an error ellipse from
each stripe's width.

Caveats: wide-swath burst modes steer the beam in azimuth within each burst, which shifts and chops stripes, so
expect the crossing to be good to a few kilometres rather than the tens of metres a strip-map model gives; a
stripe from an emitter outside the swath (heard in the elevation sidelobes) still gives a valid line.
"""

from __future__ import annotations

import json
import struct
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RE_M = 6_371_000.0


# ----------------------------------------------------------------------------------------------- reading TIFF
_TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 5: ("II", 8), 6: ("b", 1), 7: ("B", 1), 8: ("h", 2),
          9: ("i", 4), 11: ("f", 4), 12: ("d", 8), 16: ("Q", 8)}


def _tiff_tags(fh):
    """The first IFD's tags of a classic TIFF: {tag: tuple of values}, and the byte order."""
    order = fh.read(2)
    end = {b"II": "<", b"MM": ">"}.get(order)
    if end is None:
        raise ValueError("not a TIFF file")
    magic = struct.unpack(end + "H", fh.read(2))[0]
    if magic == 43:
        raise ValueError("BigTIFF is not read here: convert with gdal_translate -co COMPRESS=NONE -co BIGTIFF=NO")
    if magic != 42:
        raise ValueError("not a TIFF file")
    (ifd,) = struct.unpack(end + "I", fh.read(4))
    fh.seek(ifd)
    (n,) = struct.unpack(end + "H", fh.read(2))
    tags = {}
    for _ in range(n):
        tag, typ, count, raw = struct.unpack(end + "HHI4s", fh.read(12))
        fmt, size = _TYPES.get(typ, ("B", 1))
        total = size * count
        here = fh.tell()
        if total > 4:
            (off,) = struct.unpack(end + "I", raw)
            fh.seek(off)
            data = fh.read(total)
            fh.seek(here)
        else:
            data = raw[:total]
        if typ == 2:
            tags[tag] = (data.rstrip(b"\0").decode("latin-1"),)
        else:
            tags[tag] = struct.unpack(end + fmt * count, data) if fmt not in ("II",) else \
                struct.unpack(end + "I" * (2 * count), data)
    return tags, end


def read_tiff(path, decimate: int = 1) -> np.ndarray:
    """A single-band uncompressed TIFF (strips or tiles) as float32, block-averaged by ``decimate`` in both
    directions while it is read."""
    path = Path(path)
    try:
        with open(path, "rb") as fh:
            tags, end = _tiff_tags(fh)
    except ValueError as e:                       # BigTIFF: the general reader
        if "BigTIFF" not in str(e):
            raise
        from .cog import open_tiff
        return open_tiff(path).read_decimated(decimate)[0]
    w, h = tags[256][0], tags[257][0]
    bits = tags.get(258, (8,))[0]
    comp = tags.get(259, (1,))[0]
    spp = tags.get(277, (1,))[0]
    fmt = tags.get(339, (1,))[0]                  # 1 unsigned, 2 signed, 3 float
    if comp != 1:                                 # compressed, or with overviews: the general reader
        from .cog import open_tiff
        return open_tiff(path).read_decimated(decimate)[0]
    if spp != 1:
        raise ValueError(f"{path.name}: {spp} samples per pixel; only single-band images are read here")
    kind = {1: "u", 2: "i", 3: "f"}[fmt]
    dt = np.dtype(f"{end}{kind}{bits // 8}")
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    k = max(1, int(decimate))
    ho, wo = h // k, w // k
    out = np.zeros((ho, wo), np.float32)
    if 273 in tags:                               # strips
        offs, counts, rps = tags[273], tags[279], tags.get(278, (h,))[0]
        rows_done = 0
        acc = np.zeros(wo, np.float64)
        nacc = 0
        for off, cnt in zip(offs, counts):
            block = np.frombuffer(mm[off:off + cnt], dtype=dt)
            nrow = min(rps, h - rows_done)
            block = block[: nrow * w].reshape(nrow, w)[:, : wo * k].astype(np.float64)
            for r in range(nrow):
                row = rows_done + r
                if row >= ho * k:
                    break
                acc += block[r].reshape(wo, k).mean(axis=1)
                nacc += 1
                if nacc == k:
                    out[row // k] = acc / k
                    acc[:] = 0
                    nacc = 0
            rows_done += nrow
    else:                                         # tiles
        tw, th = tags[322][0], tags[323][0]
        offs = tags[324]
        full = np.zeros((h, w), np.float32) if k == 1 else None
        tiles_x = (w + tw - 1) // tw
        tmp = np.zeros((ho * k, wo * k), np.float32) if k > 1 else None
        for t, off in enumerate(offs):
            ty, tx = divmod(t, tiles_x)
            tile = np.frombuffer(mm[off:off + tw * th * dt.itemsize], dtype=dt).reshape(th, tw)
            y0, x0 = ty * th, tx * tw
            dst = full if k == 1 else tmp
            ys, xs = slice(y0, min(y0 + th, dst.shape[0])), slice(x0, min(x0 + tw, dst.shape[1]))
            dst[ys, xs] = tile[: ys.stop - y0, : xs.stop - x0]
        if k == 1:
            return full
        out = tmp.reshape(ho, k, wo, k).mean(axis=(1, 3))
    return out


def write_tiff(path, img) -> Path:
    """Write a single-band uncompressed little-endian TIFF, one strip per row (uint16, int16 or float32): the
    layout Sentinel-1 uses, for tests and for passing images on."""
    img = np.ascontiguousarray(img)
    h, w = img.shape
    if img.dtype == np.uint16:
        bits, fmt = 16, 1
    elif img.dtype == np.int16:
        bits, fmt = 16, 2
    else:
        img = img.astype("<f4")
        bits, fmt = 32, 3
    data = img.astype(img.dtype.newbyteorder("<")).tobytes()
    rowbytes = w * bits // 8
    entries = [(256, 4, 1, w), (257, 4, 1, h), (258, 3, 1, bits), (259, 3, 1, 1), (262, 3, 1, 1),
               (273, 4, h, None), (277, 3, 1, 1), (278, 4, 1, 1), (279, 4, h, None), (339, 3, 1, fmt)]
    ifd_off = 8
    ifd_size = 2 + 12 * len(entries) + 4
    offs_pos = ifd_off + ifd_size
    counts_pos = offs_pos + 4 * h
    data_pos = counts_pos + 4 * h
    out = bytearray(b"II" + struct.pack("<HI", 42, ifd_off))
    out += struct.pack("<H", len(entries))
    for tag, typ, count, val in entries:
        if tag == 273:
            out += struct.pack("<HHII", tag, typ, count, offs_pos)
        elif tag == 279:
            out += struct.pack("<HHII", tag, typ, count, counts_pos)
        elif typ == 3:
            out += struct.pack("<HHIHH", tag, typ, count, val, 0)
        else:
            out += struct.pack("<HHII", tag, typ, count, val)
    out += struct.pack("<I", 0)
    out += struct.pack(f"<{h}I", *[data_pos + r * rowbytes for r in range(h)])
    out += struct.pack(f"<{h}I", *[rowbytes] * h)
    out += data
    Path(path).write_bytes(bytes(out))
    return Path(path)


# ------------------------------------------------------------------------------------------- products
@dataclass
class Product:
    """An image (rows along the track) at ``decimate`` of its full size, and its geolocation."""

    name: str
    image: np.ndarray                 # linear brightness, decimated
    decimate: int
    lines: int                        # full-size rows and columns
    samples: int
    grid_line: np.ndarray             # geolocation grid: full-size row and column of each node,
    grid_pixel: np.ndarray            # and its latitude and longitude, (n_lines, n_pixels)
    grid_lat: np.ndarray
    grid_lon: np.ndarray
    heading_deg: float | None = None
    pass_dir: str = ""
    start: str = ""

    def latlon(self, row, col):
        """Latitude and longitude of full-size image positions, interpolated in the geolocation grid."""
        row = np.asarray(row, float)
        col = np.asarray(col, float)
        lat = _interp2(self.grid_line, self.grid_pixel, self.grid_lat, row, col)
        lon = _interp2(self.grid_line, self.grid_pixel, np.degrees(np.unwrap(np.radians(self.grid_lon), axis=1)),
                       row, col)
        return lat, (lon + 180.0) % 360.0 - 180.0


def _interp2(gl, gp, v, row, col):
    """Bilinear interpolation (with extrapolation from the edge cells) on a grid of lines x pixels."""
    i = np.clip(np.searchsorted(gl, row) - 1, 0, len(gl) - 2)
    j = np.clip(np.searchsorted(gp, col) - 1, 0, len(gp) - 2)
    ty = (row - gl[i]) / (gl[i + 1] - gl[i])
    tx = (col - gp[j]) / (gp[j + 1] - gp[j])
    return ((1 - ty) * (1 - tx) * v[i, j] + (1 - ty) * tx * v[i, j + 1] + ty * (1 - tx) * v[i + 1, j]
            + ty * tx * v[i + 1, j + 1])


def _text(node, path, default=""):
    el = node.find(path)
    return el.text.strip() if el is not None and el.text else default


def read_annotation(xml_path) -> dict:
    """The parts of a Sentinel-1 annotation file used here."""
    root = ET.parse(xml_path).getroot()
    pts = root.findall("./geolocationGrid/geolocationGridPointList/geolocationGridPoint")
    rows = [(float(_text(p, "line")), float(_text(p, "pixel")), float(_text(p, "latitude")),
             float(_text(p, "longitude"))) for p in pts]
    gl = np.unique([r[0] for r in rows])
    gp = np.unique([r[1] for r in rows])
    lat = np.full((gl.size, gp.size), np.nan)
    lon = np.full((gl.size, gp.size), np.nan)
    for li, pi, la, lo in rows:
        lat[np.searchsorted(gl, li), np.searchsorted(gp, pi)] = la
        lon[np.searchsorted(gl, li), np.searchsorted(gp, pi)] = lo
    info = root.find("./generalAnnotation/productInformation")
    img = root.find("./imageAnnotation/imageInformation")
    head = _text(info, "platformHeading") if info is not None else ""
    return dict(grid_line=gl, grid_pixel=gp, grid_lat=lat, grid_lon=lon,
                heading_deg=float(head) if head else None,
                pass_dir=_text(info, "pass") if info is not None else "",
                lines=int(_text(img, "numberOfLines", "0")) if img is not None else 0,
                samples=int(_text(img, "numberOfSamples", "0")) if img is not None else 0,
                start=_text(root, "./adsHeader/startTime"),
                mission=_text(root, "./adsHeader/missionId"), product_type=_text(root, "./adsHeader/productType"),
                polarisation=_text(root, "./adsHeader/polarisation"))


def _safe_files(path: Path, pol: str):
    """The measurement TIFF and annotation XML of polarisation ``pol`` in a .SAFE folder."""
    tifs = sorted((path / "measurement").glob(f"*-{pol.lower()}-*.tiff")) or sorted((path / "measurement").glob("*.tif*"))
    if not tifs:
        raise FileNotFoundError(f"no measurement TIFF for {pol} in {path}")
    tif = tifs[0]
    xml = path / "annotation" / (tif.stem + ".xml")
    if not xml.exists():
        raise FileNotFoundError(f"no annotation {xml.name} beside {tif.name}")
    return tif, xml


def read_product(path, pol: str = "vv", decimate: int = 10, workdir=None) -> Product:
    """Read a Sentinel-1 ``.SAFE`` folder or ``.zip``, or an image with a ``.geo.json`` sidecar."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        work = Path(workdir or tempfile.mkdtemp(prefix="sarrfi-"))
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            want = [n for n in names if ("/measurement/" in n and f"-{pol.lower()}-" in n) or
                    ("/annotation/" in n and "/calibration/" not in n and f"-{pol.lower()}-" in n and n.endswith(".xml"))]
            if not want:
                raise FileNotFoundError(f"no {pol} measurement or annotation in {path.name}")
            for n in want:
                z.extract(n, work)
        safe = next(p for p in work.rglob("*.SAFE") if p.is_dir())
        return read_product(safe, pol, decimate)
    if path.is_dir():
        tif, xml = _safe_files(path, pol)
        ann = read_annotation(xml)
        img = read_tiff(tif, decimate).astype(np.float32) ** 2          # amplitude DN to power
        return Product(path.name, img, decimate, ann["lines"] or img.shape[0] * decimate,
                       ann["samples"] or img.shape[1] * decimate, ann["grid_line"], ann["grid_pixel"],
                       ann["grid_lat"], ann["grid_lon"], ann["heading_deg"], ann["pass_dir"], ann["start"])
    side = path.with_suffix(".geo.json") if path.suffix != ".json" else path
    if not side.exists():
        side = Path(str(path) + ".geo.json")
    if not side.exists():
        raise FileNotFoundError(f"{path.name}: not a .SAFE folder or .zip, and no {path.stem}.geo.json beside it")
    geo = json.loads(side.read_text())
    if path.suffix.lower() == ".npy":
        img = np.load(path).astype(np.float32)
    elif path.suffix.lower() in (".tif", ".tiff"):
        img = read_tiff(path, 1)
    else:
        import matplotlib.image as mpimg
        img = mpimg.imread(path).astype(np.float32)
        if img.ndim == 3:
            img = img[..., :3].mean(axis=2)
    if geo.get("scale", "linear") == "db":
        img = 10 ** (img / 10)
    k = max(1, int(decimate))
    h, w = img.shape
    small = img[: h // k * k, : w // k * k].reshape(h // k, k, w // k, k).mean(axis=(1, 3))
    c = np.asarray(geo["corners"], float)                # [[lat, lon] x 4]: r0c0, r0cN, rNc0, rNcN
    gl = np.array([0.0, h - 1.0])
    gp = np.array([0.0, w - 1.0])
    return Product(path.name, small, k, h, w, gl, gp, np.array([[c[0, 0], c[1, 0]], [c[2, 0], c[3, 0]]]),
                   np.array([[c[0, 1], c[1, 1]], [c[2, 1], c[3, 1]]]), geo.get("heading_deg"), geo.get("pass", ""),
                   geo.get("start", ""))


# ------------------------------------------------------------------------------------------- stripes
@dataclass
class Stripe:
    row: float                        # full-size row of the centroid
    rows: tuple                       # full-size first and last rows
    strength_db: float                # peak excess over the rows around it
    blocks: list                      # column blocks it shows in
    cols: tuple                       # full-size column span of those blocks
    width_m: float                    # along-track width on the ground
    line: np.ndarray = field(default=None, repr=False)     # (n, 2) lat, lon along the centre row

    def centre(self):
        m = len(self.line) // 2
        return tuple(self.line[m])


def _rolling_median(x, n: int):
    n = max(3, int(n)) | 1
    pad = np.pad(x, n // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, n), axis=1)


def _ground_m(p: Product, r0, c0, r1, c1):
    la0, lo0 = p.latlon(r0, c0)
    la1, lo1 = p.latlon(r1, c1)
    dphi = np.radians(la1 - la0)
    dl = np.radians(lo1 - lo0) * np.cos(np.radians(0.5 * (la0 + la1)))
    return float(RE_M * np.hypot(dphi, dl))


def find_stripes(p: Product, blocks: int = 6, window_km: float = 40.0, threshold_db: float = 4.0,
                 min_rows: int = 2) -> tuple[list[Stripe], np.ndarray]:
    """Stripes in a product, strongest first, and the excess (dB, rows x blocks) they were found in."""
    img = p.image
    h, w = img.shape
    valid = img > 0
    bw = w // blocks
    # metres per decimated row along the track, to size the rolling window
    row_m = _ground_m(p, 0, p.samples / 2, p.lines - 1, p.samples / 2) / max(h - 1, 1)
    win = max(5, int(window_km * 1e3 / max(row_m, 1.0)))
    excess = np.zeros((h, blocks))
    for b in range(blocks):
        blk = img[:, b * bw:(b + 1) * bw]
        ok = valid[:, b * bw:(b + 1) * bw]
        with np.errstate(divide="ignore", invalid="ignore"):
            prof = np.array([np.median(10 * np.log10(r[m])) if m.sum() > 0.3 * bw else np.nan
                             for r, m in zip(blk, ok)])
        good = np.isfinite(prof)
        if good.sum() < win // 2:
            continue
        fill = np.interp(np.arange(h), np.flatnonzero(good), prof[good])
        base = _rolling_median(fill, win)
        excess[:, b] = np.where(good, fill - base, 0.0)
    score = excess.max(axis=1)
    hot = score > threshold_db
    stripes = []
    r = 0
    while r < h:
        if not hot[r]:
            r += 1
            continue
        r1 = r
        while r1 + 1 < h and hot[r1 + 1]:
            r1 += 1
        if r1 - r + 1 >= min_rows:
            seg = slice(r, r1 + 1)
            blk = [b for b in range(blocks) if np.max(excess[seg, b]) > threshold_db]
            wts = np.maximum(excess[seg, blk].max(axis=1), 0) if blk else np.ones(r1 - r + 1)
            rows_full = (np.arange(r, r1 + 1) + 0.5) * p.decimate
            row_c = float(np.sum(rows_full * wts) / np.sum(wts))
            c0 = min(blk) * bw * p.decimate
            c1 = (max(blk) + 1) * bw * p.decimate - 1
            cols = np.linspace(0, p.samples - 1, 25)
            la, lo = p.latlon(np.full(cols.size, row_c), cols)
            width = _ground_m(p, r * p.decimate, p.samples / 2, (r1 + 1) * p.decimate, p.samples / 2)
            stripes.append(Stripe(row_c, (r * p.decimate, (r1 + 1) * p.decimate), float(score[seg].max()), blk,
                                  (c0, c1), width, np.c_[la, lo]))
        r = r1 + 1
    stripes.sort(key=lambda s: -s.strength_db)
    return stripes, excess


# ------------------------------------------------------------------------------------------- crossing
def _enu(lat, lon, lat0, lon0):
    return np.c_[RE_M * np.radians(lon - lon0) * np.cos(np.radians(lat0)), RE_M * np.radians(lat - lat0)]


def cross(stripes, sigma_frac: float = 0.25, min_sigma_m: float = 300.0):
    """Where the ground lines of two or more stripes (from different products) cross: least squares on each line's
    normal, ``n_i . p = c_i``, with each line's error ``sigma_frac`` of its stripe's width (at least
    ``min_sigma_m``). Returns ``(lat, lon, covariance in m^2 east/north, crossing angle deg)``."""
    if len(stripes) < 2:
        raise ValueError("crossing needs stripes from at least two products")
    lat0 = float(np.mean([s.centre()[0] for s in stripes]))
    lon0 = float(np.mean([s.centre()[1] for s in stripes]))
    rows, rhs, wts, dirs = [], [], [], []
    for s in stripes:
        xy = _enu(s.line[:, 0], s.line[:, 1], lat0, lon0)
        d = xy[-1] - xy[0]
        d /= np.linalg.norm(d)
        n = np.array([-d[1], d[0]])
        sig = max(sigma_frac * s.width_m, min_sigma_m)
        rows.append(n)
        rhs.append(n @ xy.mean(axis=0))
        wts.append(1.0 / sig)
        dirs.append(d)
    a = np.array(rows) * np.array(wts)[:, None]
    b = np.array(rhs) * np.array(wts)
    pos, *_ = np.linalg.lstsq(a, b, rcond=None)
    cov = np.linalg.inv(a.T @ a)
    ang = np.degrees(np.arccos(np.clip(abs(dirs[0] @ dirs[1]), 0, 1)))
    lat = lat0 + np.degrees(pos[1] / RE_M)
    lon = lon0 + np.degrees(pos[0] / (RE_M * np.cos(np.radians(lat0))))
    return float(lat), float(lon), cov, float(ang)


# ------------------------------------------------------------------------------------------- report and plot
def lines(products, found) -> list[str]:
    out = []
    for p, (st, _) in zip(products, found):
        head = f"{p.name}: {p.lines} x {p.samples}" + (f", {p.pass_dir.lower()}" if p.pass_dir else "") + \
               (f", heading {p.heading_deg:.1f} deg" if p.heading_deg is not None else "") + \
               (f", {p.start}" if p.start else "")
        out.append(head)
        if not st:
            out.append("  no stripes above the threshold")
        for k, s in enumerate(st[:8]):
            la, lo = s.centre()
            out.append(f"  stripe {k}: row {s.row:.0f}, +{s.strength_db:.1f} dB, {s.width_m / 1e3:.1f} km wide, in "
                       f"blocks {s.blocks}; mid-swath point {la:.4f}, {lo:.4f}")
    return out


def plot(products, found, located=None, picks=None):
    import matplotlib.pyplot as plt

    n = len(products)
    fig, axs = plt.subplots(1, n + (1 if located else 0), figsize=(5.2 * (n + (1 if located else 0)), 5.6))
    axs = np.atleast_1d(axs)
    for ax, p, (st, _) in zip(axs, products, found):
        db = 10 * np.log10(np.maximum(p.image, 1e-12))
        v = db[p.image > 0]
        lo_, hi_ = (np.percentile(v, 2), np.percentile(v, 99.5)) if v.size else (0, 1)
        ax.imshow(db, cmap="gray", vmin=lo_, vmax=hi_, aspect="auto", interpolation="nearest")
        for k, s in enumerate(st[:8]):
            y = s.row / p.decimate
            ax.axhline(y, xmin=0, xmax=0.05, color="#d4462f", lw=2)
            ax.text(2, y, f" {k}", color="#d4462f", va="center", fontsize=8)
        ax.set_title(p.name[:48], fontsize=8)
        ax.set_xlabel("column (decimated)")
        ax.set_ylabel("row (decimated)")
    if located:
        ax = axs[-1]
        lat, lon, cov, ang = located
        for p, s in zip(products, picks):
            ext = s.line[0] + np.outer(np.linspace(-0.6, 1.6, 23), s.line[-1] - s.line[0])   # past the swath edges
            lab = f"{p.pass_dir.lower() or p.name[:20]}, stripe at row {s.row:.0f}"
            ax.plot(ext[:, 1], ext[:, 0], lw=0.8, ls=":", color="0.3")
            ax.plot(s.line[:, 1], s.line[:, 0], lw=1.8, label=lab)
            edge = np.array([p.latlon(np.array([0, 0, p.lines - 1, p.lines - 1, 0]),
                                      np.array([0, p.samples - 1, p.samples - 1, 0, 0]))]).squeeze()
            ax.plot(edge[1], edge[0], lw=0.6, color="0.5")
        from .rfi import ellipse
        e = ellipse(cov)
        ax.fill(lon + np.degrees(e[:, 0] / (RE_M * np.cos(np.radians(lat)))), lat + np.degrees(e[:, 1] / RE_M),
                color="#d4462f", alpha=0.3, lw=0)
        ax.plot(lon, lat, "o", color="#d4462f")
        ax.set_title(f"stripes cross at {ang:.0f} deg: {lat:.4f}, {lon:.4f}", fontsize=9)
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_aspect(1 / np.cos(np.radians(lat)))
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------- try it
def synthetic_safe(folder, scenario=None, lat0: float = 50.0, lon0: float = -100.0, grid=(10, 21)) -> list[Path]:
    """Write the two passes of a :func:`ew_toolbox.sar.rfi.run` scenario as Sentinel-1-style ``.SAFE`` folders
    (measurement TIFF, annotation XML with a geolocation grid, pass direction and heading), the emitter at
    ``lat0``, ``lon0`` (an invented site). Lets the detector be tried, and tested, with no download."""
    from .rfi import run

    sc = scenario or run(seed=1)
    folder = Path(folder)
    out = []
    for k, (ps, img) in enumerate(zip(sc.passes, sc.images)):
        asc = k % 2 == 0
        name = f"S1X_IW_GRDH_1SDV_SYNTHETIC_{'ASC' if asc else 'DSC'}{k}.SAFE"
        safe = folder / name
        (safe / "measurement").mkdir(parents=True, exist_ok=True)
        (safe / "annotation").mkdir(parents=True, exist_ok=True)
        stem = f"s1x-iw-grd-vv-synthetic-{k:03d}"
        amp = np.sqrt(10 ** (img.power_db / 10)) * 300.0
        write_tiff(safe / "measurement" / f"{stem}.tiff", np.clip(amp, 1, 65535).astype(np.uint16))
        nl, npx = img.power_db.shape
        gl = np.linspace(0, nl - 1, grid[0])
        gp = np.linspace(0, npx - 1, grid[1])
        a = (gl + 0.5) * (img.a_m[1] - img.a_m[0])
        r = (gp + 0.5) * (img.r_m[1] - img.r_m[0])
        en = ps.to_ground(np.repeat(a, gp.size), np.tile(r, gl.size))
        lat = lat0 + np.degrees(en[:, 1] / RE_M)
        lon = lon0 + np.degrees(en[:, 0] / (RE_M * np.cos(np.radians(lat0))))
        pts = "".join(
            f"<geolocationGridPoint><line>{int(round(li))}</line><pixel>{int(round(pi))}</pixel>"
            f"<latitude>{la:.8f}</latitude><longitude>{lo:.8f}</longitude><height>0</height></geolocationGridPoint>"
            for (li, pi), la, lo in zip([(li, pi) for li in gl for pi in gp], lat, lon))
        xml = (f"<?xml version='1.0' encoding='UTF-8'?><product><adsHeader><missionId>S1X</missionId>"
               f"<productType>GRD</productType><polarisation>VV</polarisation>"
               f"<startTime>2026-12-0{1 + k}T05:00:00.000000</startTime></adsHeader>"
               f"<generalAnnotation><productInformation><pass>{'Ascending' if asc else 'Descending'}</pass>"
               f"<platformHeading>{ps.heading_deg:.6f}</platformHeading></productInformation></generalAnnotation>"
               f"<imageAnnotation><imageInformation><numberOfLines>{nl}</numberOfLines>"
               f"<numberOfSamples>{npx}</numberOfSamples></imageInformation></imageAnnotation>"
               f"<geolocationGrid><geolocationGridPointList count='{gl.size * gp.size}'>{pts}"
               f"</geolocationGridPointList></geolocationGrid></product>")
        (safe / "annotation" / f"{stem}.xml").write_text(xml)
        out.append(safe)
    return out
