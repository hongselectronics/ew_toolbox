"""Read TIFF images that may be tiled, compressed, BigTIFF or carry overviews, from disk or over HTTP by byte range.

This is what lets a radar satellite image be read straight from a cloud archive without downloading it: a
cloud-optimised GeoTIFF (COG) keeps its directory near the start of the file and smaller copies of the image
(overviews) beside the full one, so a reader can fetch the directory, choose the overview nearest the size it
wants, and fetch only that overview's tiles. A Sentinel-1 ground-range image is about 26 000 x 17 000 pixels (some
800 MB); its 1/16 overview is a megabyte or two.

Read here:

* classic TIFF and BigTIFF, either byte order;
* strips or tiles, one sample per pixel, 8/16/32/64-bit integers or 32/64-bit floats;
* no compression, Deflate, LZW, PackBits, and Zstandard if the ``zstandard`` package is installed;
* the horizontal and floating-point predictors;
* empty tiles (offset and length zero, as GDAL writes for blank areas) read as zeros;
* ground control points (GeoTIFF ``ModelTiepointTag`` with many points), returned as a grid of latitude and
  longitude against row and column, which is how Sentinel-1 images carry their geolocation.

:class:`TiffReader` takes any ``fetch(offset, length) -> bytes``; :func:`open_tiff` makes one for a path or an
``http(s)`` URL. :func:`write_tiled_tiff` writes test files with the same features.
"""

from __future__ import annotations

import struct
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8}
_FMT = {1: "B", 2: "B", 3: "H", 4: "I", 5: "I", 6: "b", 7: "B", 8: "h", 9: "i", 10: "i", 11: "f", 12: "d", 13: "I",
        16: "Q", 17: "q", 18: "Q"}
_COMPRESSION = {1: "none", 5: "LZW", 7: "JPEG", 8: "Deflate", 32773: "PackBits", 32946: "Deflate", 34887: "LERC",
                50000: "Zstandard", 50001: "WebP"}


@dataclass
class Image:
    """One image of a TIFF (the full one or an overview), as its directory describes it."""

    index: int
    width: int
    height: int
    bits: int
    sample_format: int                # 1 unsigned, 2 signed, 3 float
    compression: int
    predictor: int
    samples: int
    tiled: bool
    block_w: int                      # tile width, or the image width for strips
    block_h: int                      # tile height, or rows per strip
    offsets: tuple
    counts: tuple
    subfile: int                      # NewSubfileType: bit 0 overview, bit 2 mask

    @property
    def dtype(self) -> np.dtype:
        kind = {1: "u", 2: "i", 3: "f"}.get(self.sample_format, "u")
        return np.dtype(f"{kind}{self.bits // 8}")


class TiffReader:
    """The images of one TIFF, read through ``fetch(offset, length)``. ``bytes_read`` counts what was fetched."""

    def __init__(self, fetch, name: str = "", head_bytes: int = 1 << 16):
        self.name = name
        self._fetch = fetch
        self.bytes_read = 0
        self._head = self._get(0, head_bytes)
        if self._head[:2] == b"II":
            self.end = "<"
        elif self._head[:2] == b"MM":
            self.end = ">"
        else:
            raise ValueError(f"{name}: not a TIFF")
        version = struct.unpack(self.end + "H", self._head[2:4])[0]
        if version == 42:
            self.big = False
            first = struct.unpack(self.end + "I", self._head[4:8])[0]
        elif version == 43:
            self.big = True
            first = struct.unpack(self.end + "Q", self._head[8:16])[0]
        else:
            raise ValueError(f"{name}: TIFF version {version} not known")
        self.tags = []                # one dict per directory, tag -> tuple of values
        off, seen = first, set()
        while off and off not in seen and len(self.tags) < 64:
            seen.add(off)
            tags, off = self._directory(off)
            self.tags.append(tags)
        self.images = [self._image(k, t) for k, t in enumerate(self.tags)]

    # -------------------------------------------------------------------------------------------- bytes
    def _get(self, off: int, n: int) -> bytes:
        data = self._fetch(off, n)
        self.bytes_read += len(data)
        return data

    def _read(self, off: int, n: int) -> bytes:
        if off + n <= len(self._head):
            return self._head[off:off + n]
        return self._get(off, n)

    def _directory(self, off: int):
        e = self.end
        if self.big:
            n = struct.unpack(e + "Q", self._read(off, 8))[0]
            raw = self._read(off + 8, n * 20 + 8)
            entry, value_size = 20, 8
        else:
            n = struct.unpack(e + "H", self._read(off, 2))[0]
            raw = self._read(off + 2, n * 12 + 4)
            entry, value_size = 12, 4
        tags = {}
        for k in range(n):
            b = raw[k * entry:(k + 1) * entry]
            if self.big:
                tag, typ, cnt = struct.unpack(e + "HHQ", b[:12])
                val = b[12:20]
            else:
                tag, typ, cnt = struct.unpack(e + "HHI", b[:8])
                val = b[8:12]
            if typ not in _SIZES:
                continue
            size = _SIZES[typ] * cnt
            if size <= value_size:
                data = val[:size]
            else:
                data = self._read(struct.unpack(e + ("Q" if self.big else "I"), val)[0], size)
            ncomp = cnt * (2 if typ in (5, 10) else 1)
            vals = struct.unpack(f"{e}{ncomp}{_FMT[typ]}", data)
            if typ in (5, 10):
                vals = tuple(a / b if b else 0.0 for a, b in zip(vals[::2], vals[1::2]))
            elif typ == 2:
                vals = (data.split(b"\0")[0].decode("latin-1", "replace"),)
            tags[tag] = vals
        nxt = struct.unpack(e + ("Q" if self.big else "I"), raw[n * entry:n * entry + value_size])[0]
        return tags, nxt

    @staticmethod
    def _image(k: int, t: dict) -> Image:
        w, h = t[256][0], t[257][0]
        tiled = 322 in t
        return Image(k, w, h, t.get(258, (8,))[0], t.get(339, (1,))[0], t.get(259, (1,))[0], t.get(317, (1,))[0],
                     t.get(277, (1,))[0], tiled, t[322][0] if tiled else w, t[323][0] if tiled else t.get(278, (h,))[0],
                     t[324] if tiled else t.get(273, ()), t[325] if tiled else t.get(279, ()), t.get(254, (0,))[0])

    # ------------------------------------------------------------------------------------------- images
    @property
    def main(self) -> Image:
        """The full-resolution image (the first that is neither an overview nor a mask)."""
        return next((im for im in self.images if not im.subfile & 5), self.images[0])

    @property
    def overviews(self) -> list:
        """Reduced copies of the main image, largest first."""
        m = self.main
        ov = [im for im in self.images if im is not m and not im.subfile & 4 and im.width < m.width]
        return sorted(ov, key=lambda im: -im.width)

    def read(self, image: Image | None = None, max_request: int = 16 << 20, gap: int = 1 << 16) -> np.ndarray:
        """All of one image as an array of its own type. Blocks close together in the file are fetched in one
        request (at most ``max_request`` bytes, joining across gaps up to ``gap``)."""
        im = image or self.main
        if im.samples != 1:
            raise ValueError(f"{self.name}: {im.samples} samples per pixel; only single-band images are read")
        if im.compression not in (1, 5, 8, 32773, 32946, 50000):
            raise ValueError(f"{self.name}: {_COMPRESSION.get(im.compression, im.compression)} compression is not "
                             "read here")
        dt = im.dtype.newbyteorder(self.end)
        out = np.zeros((im.height, im.width), im.dtype)
        across = -(-im.width // im.block_w)
        blocks = sorted((o, c, k) for k, (o, c) in enumerate(zip(im.offsets, im.counts)) if c > 0)
        groups, cur = [], []
        for o, c, k in blocks:
            if cur and (o - (cur[-1][0] + cur[-1][1]) > gap or o + c - cur[0][0] > max_request):
                groups.append(cur)
                cur = []
            cur.append((o, c, k))
        if cur:
            groups.append(cur)
        for grp in groups:
            start = grp[0][0]
            data = self._get(start, grp[-1][0] + grp[-1][1] - start)
            for o, c, k in grp:
                by, bx = divmod(k, across) if im.tiled else (k, 0)
                y0, x0 = by * im.block_h, bx * im.block_w
                rows = im.block_h if im.tiled else min(im.block_h, im.height - y0)
                blk = _decode(data[o - start:o - start + c], im, rows, dt)
                ys, xs = min(rows, im.height - y0), min(im.block_w, im.width - x0)
                out[y0:y0 + ys, x0:x0 + xs] = blk[:ys, :xs]
        return out

    def read_decimated(self, decimate: float = 1.0) -> tuple:
        """The main image averaged down by about ``decimate``: read from the largest overview no smaller than that
        allows, then block-averaged the rest of the way. Returns ``(float32 image, rows per output row, columns
        per output column)`` in full-resolution pixels."""
        m = self.main
        pick, factor = m, 1.0
        for ov in self.overviews:
            f = m.height / ov.height
            if f <= decimate * 1.001:
                pick, factor = ov, f
        img = self.read(pick).astype(np.float32)
        extra = max(1, int(round(decimate / factor)))
        if extra > 1:
            h, w = img.shape[0] // extra, img.shape[1] // extra
            img = img[:h * extra, :w * extra].reshape(h, extra, w, extra).mean(axis=(1, 3))
        return img, m.height / pick.height * extra, m.width / pick.width * extra

    # ------------------------------------------------------------------------------------- geolocation
    def gcps(self) -> np.ndarray | None:
        """Ground control points of the main image as rows ``(column, row, lon, lat, height)``, or None."""
        t = self.tags[self.main.index]
        v = t.get(33922)
        if not v or len(v) < 12:
            return None
        a = np.asarray(v, float).reshape(-1, 6)
        return a[:, [0, 1, 3, 4, 5]]

    def gcp_grid(self, grid=(10, 21)):
        """The ground control points as a grid: ``(rows, columns, lat, lon)`` with lat and lon shaped
        (rows, columns), or None. Points already on a full grid are used as they are; scattered points are fitted
        with a cubic surface and sampled on a ``grid``."""
        g = self.gcps()
        if g is None:
            return None
        col, row, lon, lat = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
        ur, uc = np.unique(row), np.unique(col)
        if ur.size * uc.size == len(g) and ur.size >= 2 and uc.size >= 2:
            la = np.full((ur.size, uc.size), np.nan)
            lo = np.full_like(la, np.nan)
            ri, ci = np.searchsorted(ur, row), np.searchsorted(uc, col)
            la[ri, ci], lo[ri, ci] = lat, lon
            if np.isfinite(la).all():
                return ur, uc, la, lo
        m = self.main
        lon_u = np.degrees(np.unwrap(np.radians(lon)))
        rs, cs = row / max(m.height, 1), col / max(m.width, 1)
        terms = lambda r, c: np.stack([r ** i * c ** j for i in range(4) for j in range(4 - i)], axis=-1)
        a = terms(rs, cs)
        kl, *_ = np.linalg.lstsq(a, lat, rcond=None)
        ko, *_ = np.linalg.lstsq(a, lon_u, rcond=None)
        gr = np.linspace(0, m.height - 1, grid[0])
        gc = np.linspace(0, m.width - 1, grid[1])
        R, C = np.meshgrid(gr / max(m.height, 1), gc / max(m.width, 1), indexing="ij")
        t = terms(R, C)
        return gr, gc, t @ kl, (t @ ko + 180.0) % 360.0 - 180.0


def _decode(data: bytes, im: Image, rows: int, dt: np.dtype) -> np.ndarray:
    comp = im.compression
    if comp == 1:
        raw = data
    elif comp in (8, 32946):
        raw = zlib.decompress(data)
    elif comp == 5:
        raw = lzw_decode(data)
    elif comp == 32773:
        raw = _packbits_decode(data)
    elif comp == 50000:
        try:
            import zstandard
        except ImportError as e:
            raise ImportError("this TIFF is Zstandard-compressed: pip install zstandard") from e
        raw = zstandard.ZstdDecompressor().decompress(data, max_output_size=rows * im.block_w * dt.itemsize)
    else:
        raise ValueError(f"compression {comp} is not read here")
    n = rows * im.block_w
    if im.predictor == 3:                 # floating point: bytes differenced along the row, then split by byte
        nb = dt.itemsize
        b = np.frombuffer(raw, np.uint8)[: n * nb].reshape(rows, im.block_w * nb)
        b = np.cumsum(b, axis=1, dtype=np.uint8).reshape(rows, nb, im.block_w).transpose(0, 2, 1)
        return np.ascontiguousarray(b).view(dt.newbyteorder(">")).reshape(rows, im.block_w).astype(dt.newbyteorder("="))
    arr = np.frombuffer(raw, dt, count=min(n, len(raw) // dt.itemsize))
    if arr.size < n:
        arr = np.concatenate([arr, np.zeros(n - arr.size, dt)])
    arr = arr.reshape(rows, im.block_w).astype(dt.newbyteorder("="))
    if im.predictor == 2:                 # horizontal differencing: integers wrap, as they were written
        arr = np.cumsum(arr, axis=1, dtype=arr.dtype)
    return arr


def lzw_decode(data: bytes) -> bytes:
    """TIFF LZW: codes most significant bit first, 9 to 12 bits, the width growing one code early (code 256
    clears the table, 257 ends)."""
    d = data + b"\0\0\0"
    total = len(data) * 8
    out = bytearray()
    table = [bytes([i]) for i in range(256)] + [b"", b""]
    nbits, pos, prev = 9, 0, None
    while pos + nbits <= total:
        i = pos >> 3
        v = (d[i] << 16) | (d[i + 1] << 8) | d[i + 2]
        code = (v >> (24 - (pos & 7) - nbits)) & ((1 << nbits) - 1)
        pos += nbits
        if code == 256:
            del table[258:]
            nbits, prev = 9, None
            continue
        if code == 257:
            break
        if prev is None:
            entry = table[code]
        elif code < len(table):
            entry = table[code]
            table.append(prev + entry[:1])
        else:
            entry = prev + prev[:1]
            table.append(entry)
        out += entry
        prev = entry
        if len(table) >= (1 << nbits) - 1 and nbits < 12:
            nbits += 1
    return bytes(out)


def _packbits_decode(data: bytes) -> bytes:
    out, i = bytearray(), 0
    while i < len(data):
        n = data[i]
        i += 1
        if n < 128:
            out += data[i:i + n + 1]
            i += n + 1
        elif n > 128:
            out += data[i:i + 1] * (257 - n)
            i += 1
    return bytes(out)


# --------------------------------------------------------------------------------------------- opening
def http_fetch(url: str, timeout: float = 60.0, retries: int = 3, user_agent: str = "ew_toolbox"):
    """A ``fetch(offset, length)`` that asks an HTTP server for byte ranges (and refuses servers that send the
    whole file instead)."""
    def fetch(off: int, n: int) -> bytes:
        req = urllib.request.Request(url, headers={"Range": f"bytes={off}-{off + n - 1}", "User-Agent": user_agent})
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    if r.status == 200 and off > 0:
                        raise OSError(f"{url.split('?')[0]}: the server ignored the byte range")
                    data = r.read(n) if r.status == 200 else r.read()
                    return data[:n]
            except urllib.error.HTTPError as e:
                if e.code == 416:             # asked past the end: the file is shorter than the guess
                    return b""
                if e.code in (403, 404) or attempt == retries - 1:
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == retries - 1:
                    raise
            time.sleep(1.5 * (attempt + 1))
        return b""
    return fetch


def file_fetch(path):
    path = Path(path)

    def fetch(off: int, n: int) -> bytes:
        with open(path, "rb") as fh:
            fh.seek(off)
            return fh.read(n)
    return fetch


def open_tiff(src) -> TiffReader:
    """A :class:`TiffReader` for a local path or an ``http(s)://`` URL (read by byte range)."""
    s = str(src)
    if s.startswith(("http://", "https://")):
        return TiffReader(http_fetch(s), name=s.split("?")[0].rsplit("/", 1)[-1])
    return TiffReader(file_fetch(src), name=Path(src).name)


# --------------------------------------------------------------------------------------------- writing
def write_tiled_tiff(path, img, tile: int = 256, compression: str = "deflate", predictor: int = 1,
                     overviews=(), gcps=None, bigtiff: bool = False, byteorder: str = "<") -> Path:
    """Write a single-band tiled TIFF with optional Deflate compression, horizontal predictor, overviews (block
    means at each factor in ``overviews``) and ground control points (rows ``(column, row, lon, lat, height)``):
    the features :class:`TiffReader` reads, for tests."""
    img = np.asarray(img)
    e = byteorder
    dt = img.dtype.newbyteorder(e)
    fmt = {"u": 1, "i": 2, "f": 3}[img.dtype.kind]
    comp = {"none": 1, "deflate": 8}[compression]
    levels = [img] + [img[: img.shape[0] // f * f, : img.shape[1] // f * f]
                      .reshape(img.shape[0] // f, f, img.shape[1] // f, f).mean(axis=(1, 3)).astype(img.dtype)
                      for f in overviews]
    body = bytearray(b"\0" * (16 if bigtiff else 8))
    placed = []
    for lev in levels:
        h, w = lev.shape
        offs, cnts = [], []
        for y0 in range(0, h, tile):
            for x0 in range(0, w, tile):
                blk = np.zeros((tile, tile), img.dtype)
                part = lev[y0:y0 + tile, x0:x0 + tile]
                blk[:part.shape[0], :part.shape[1]] = part
                if predictor == 2:
                    blk = np.diff(blk, axis=1, prepend=np.zeros((tile, 1), img.dtype)).astype(img.dtype)
                raw = blk.astype(dt).tobytes()
                if comp == 8:
                    raw = zlib.compress(raw, 6)
                offs.append(len(body))
                cnts.append(len(raw))
                body += raw
        placed.append((lev.shape, offs, cnts))
    first_ifd = None
    prev_next_pos = None
    for k, ((h, w), offs, cnts) in enumerate(placed):
        if len(body) % 2:
            body += b"\0"
        entries = [(254, 4, [1 if k else 0]), (256, 4, [w]), (257, 4, [h]), (258, 3, [img.dtype.itemsize * 8]),
                   (259, 3, [comp]), (262, 3, [1]), (277, 3, [1]), (284, 3, [1]),
                   (322, 4, [tile]), (323, 4, [tile]),
                   (324, 16 if bigtiff else 4, offs), (325, 16 if bigtiff else 4, cnts), (339, 3, [fmt])]
        if predictor != 1:
            entries.append((317, 3, [predictor]))
        if k == 0 and gcps is not None:
            g = np.asarray(gcps, float)
            tp = np.c_[g[:, 0], g[:, 1], np.zeros(len(g)), g[:, 2], g[:, 3], g[:, 4]].ravel()
            entries.append((33922, 12, list(tp)))
            entries.append((34735, 3, [1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, 4326]))
        entries.sort()
        # values that don't fit in the entry go first, then the directory
        extern = {}
        vsize = 8 if bigtiff else 4
        for tag, typ, vals in entries:
            raw = struct.pack(f"{e}{len(vals)}{_FMT[typ]}", *vals)
            if len(raw) > vsize:
                if len(body) % 2:
                    body += b"\0"
                extern[tag] = len(body)
                body += raw
        if len(body) % 2:
            body += b"\0"
        pos = len(body)
        if bigtiff:
            body += struct.pack(e + "Q", len(entries))
        else:
            body += struct.pack(e + "H", len(entries))
        for tag, typ, vals in entries:
            raw = struct.pack(f"{e}{len(vals)}{_FMT[typ]}", *vals)
            if bigtiff:
                head = struct.pack(e + "HHQ", tag, typ, len(vals))
                val = struct.pack(e + "Q", extern[tag]) if tag in extern else raw.ljust(8, b"\0")
            else:
                head = struct.pack(e + "HHI", tag, typ, len(vals))
                val = struct.pack(e + "I", extern[tag]) if tag in extern else raw.ljust(4, b"\0")
            body += head + val
        next_pos = len(body)
        body += b"\0" * vsize
        if first_ifd is None:
            first_ifd = pos
        else:
            body[prev_next_pos:prev_next_pos + vsize] = struct.pack(e + ("Q" if bigtiff else "I"), pos)
        prev_next_pos = next_pos
    bo = b"II" if e == "<" else b"MM"
    if bigtiff:
        body[:16] = bo + struct.pack(e + "HHHQ", 43, 8, 0, first_ifd)
    else:
        body[:8] = bo + struct.pack(e + "HI", 42, first_ifd)
    path = Path(path)
    path.write_bytes(bytes(body))
    return path
