"""The TIFF reader behind cloud reads: tiles, strips, compression, overviews, ground control points, byte ranges."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from ew_toolbox.sar import cog


def _image(h=700, w=530, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.integers(0, 4000, (h, w)) + 7 * np.arange(w)[None, :]).astype(np.uint16)


def _gcps(h, w, n=(6, 9)):
    rows, cols = np.linspace(0, h - 1, n[0]), np.linspace(0, w - 1, n[1])
    return np.array([(c, r, 20 + 1e-4 * c + 2e-5 * r, 55 - 1e-4 * r + 1e-5 * c, 30.0) for r in rows for c in cols])


@pytest.mark.parametrize("kw", [dict(compression="deflate", predictor=2), dict(compression="none"),
                                dict(compression="deflate", bigtiff=True), dict(compression="deflate", predictor=2,
                                                                                byteorder=">")])
def test_tiled_overviews_and_gcps(tmp_path, kw):
    img = _image()
    g = _gcps(*img.shape)
    p = cog.write_tiled_tiff(tmp_path / "a.tif", img, tile=128, overviews=(2, 4, 8), gcps=g, **kw)
    r = cog.open_tiff(p)
    assert np.array_equal(r.read(), img)
    assert [o.width for o in r.overviews] == [265, 132, 66]
    ov4 = img[:700 // 4 * 4, :530 // 4 * 4].reshape(175, 4, 132, 4).mean(axis=(1, 3)).astype(np.uint16)
    assert np.array_equal(r.read(r.overviews[1]), ov4)
    rows, cols, lat, lon = r.gcp_grid()
    assert lat.shape == (6, 9) and lat[0, 0] == pytest.approx(55.0) and lon[-1, -1] == pytest.approx(20 + 1e-4 * 529
                                                                                                    + 2e-5 * 699)
    full = r.bytes_read
    r2 = cog.TiffReader(cog.file_fetch(p), head_bytes=4096)
    small, fr, fc = r2.read_decimated(10)                  # the 1/8 overview, nothing averaged further
    assert small.shape == (87, 66) and fr == pytest.approx(700 / 87) and fc == pytest.approx(530 / 66)
    assert r2.bytes_read < full / 10


def test_scattered_gcps_fitted(tmp_path):
    img = _image(400, 300)
    rng = np.random.default_rng(3)
    c, r = rng.uniform(0, 299, 60), rng.uniform(0, 399, 60)
    g = np.c_[c, r, 10 + 2e-4 * c + 1e-8 * c * r, -30 + 3e-4 * r, np.zeros(60)]
    p = cog.write_tiled_tiff(tmp_path / "s.tif", img, gcps=g)
    rows, cols, lat, lon = cog.open_tiff(p).gcp_grid(grid=(5, 7))
    R, C = np.meshgrid(rows, cols, indexing="ij")
    assert np.allclose(lat, -30 + 3e-4 * R, atol=1e-7) and np.allclose(lon, 10 + 2e-4 * C + 1e-8 * C * R, atol=1e-7)


def test_strips_from_pillow_lzw_and_deflate(tmp_path):
    from PIL import Image
    img = _image(300, 257)
    for comp in ("tiff_lzw", "tiff_adobe_deflate", "packbits"):
        Image.fromarray(img).save(tmp_path / f"{comp}.tif", compression=comp)
        r = cog.open_tiff(tmp_path / f"{comp}.tif")
        assert not r.main.tiled and np.array_equal(r.read(), img), comp


def test_lzw_table_growth():
    """Codes widen 9 -> 10 -> 11 -> 12 bits and a clear resets: checked on a long, varied string that Pillow
    compresses, since the decoder has to agree with libtiff exactly."""
    from PIL import Image
    rng = np.random.default_rng(7)
    data = np.repeat(rng.integers(0, 256, 30000), rng.integers(1, 4, 30000))[: 200 * 300].astype(np.uint8)
    import io
    buf = io.BytesIO()
    Image.fromarray(data.reshape(200, 300)).save(buf, format="TIFF", compression="tiff_lzw")
    raw = buf.getvalue()
    r = cog.TiffReader(lambda o, n: raw[o:o + n])
    assert np.array_equal(r.read(), data.reshape(200, 300))


def test_compressed_safe_reads_through_products(tmp_path):
    """A product whose measurement TIFF is compressed (as a converted or cloud copy is) still reads."""
    from ew_toolbox.sar import products as sp
    safe = sp.synthetic_safe(tmp_path)[0]
    tif = next((safe / "measurement").glob("*.tiff"))
    ref = sp.read_product(safe, decimate=4)
    img = cog.open_tiff(tif).read()
    cog.write_tiled_tiff(tif, img, tile=256, compression="deflate", predictor=2, overviews=(2, 4))
    got = sp.read_product(safe, decimate=4)
    n = min(ref.image.shape[0], got.image.shape[0]), min(ref.image.shape[1], got.image.shape[1])
    a, b = ref.image[:n[0], :n[1]], got.image[:n[0], :n[1]]
    assert np.median(np.abs(10 * np.log10(a / b))) < 0.5   # the overview averages amplitude, not power


class _Range(BaseHTTPRequestHandler):
    blob = b""
    honour = True

    def do_GET(self):
        rng = self.headers.get("Range", "")
        if self.honour and rng.startswith("bytes="):
            a, b = (int(v) for v in rng[6:].split("-"))
            part = self.blob[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{a + len(part) - 1}/{len(self.blob)}")
        else:
            part = self.blob
            self.send_response(200)
        self.send_header("Content-Length", str(len(part)))
        self.end_headers()
        self.wfile.write(part)

    def log_message(self, *a):
        pass


def test_reads_over_http_by_byte_range(tmp_path):
    img = _image(600, 400)
    p = cog.write_tiled_tiff(tmp_path / "h.tif", img, tile=128, compression="deflate", predictor=2,
                             overviews=(2, 4, 8, 16))
    _Range.blob = p.read_bytes()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Range)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/h.tif?sig=x"
        r = cog.TiffReader(cog.http_fetch(url), head_bytes=4096)
        small, _, _ = r.read_decimated(16)
        assert small.shape == (37, 25)
        assert r.bytes_read < len(_Range.blob) / 5
        _Range.honour = False
        with pytest.raises(OSError, match="ignored the byte range"):
            cog.TiffReader(cog.http_fetch(url), head_bytes=4096).read_decimated(16)
    finally:
        _Range.honour = True
        srv.shutdown()
