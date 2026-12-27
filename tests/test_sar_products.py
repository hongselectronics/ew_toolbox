"""Reading radar satellite products, finding interference stripes, and crossing two products' stripes."""

import json
import struct
import zipfile

import numpy as np
import pytest

from ew_toolbox.sar import products as P


@pytest.fixture(scope="module")
def safes(tmp_path_factory):
    return P.synthetic_safe(tmp_path_factory.mktemp("safe"))


def test_tiff_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    for img in (rng.integers(0, 65535, (37, 23)).astype(np.uint16),
                rng.integers(-3000, 3000, (12, 40)).astype(np.int16),
                rng.standard_normal((9, 9)).astype(np.float32)):
        P.write_tiff(tmp_path / "t.tif", img)
        assert np.array_equal(P.read_tiff(tmp_path / "t.tif"), img.astype(np.float32))
    img = np.arange(40 * 60, dtype=np.uint16).reshape(40, 60)
    P.write_tiff(tmp_path / "t.tif", img)
    small = P.read_tiff(tmp_path / "t.tif", decimate=4)
    assert small.shape == (10, 15) and small[1, 2] == pytest.approx(img[4:8, 8:12].mean())


def test_tiled_tiff(tmp_path):
    img = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)
    tw = th = 16
    tiles = [img[y:y + th, x:x + tw] for y in range(0, 32, th) for x in range(0, 48, tw)]
    entries = [(256, 4, 1, 48), (257, 4, 1, 32), (258, 3, 1, 16), (259, 3, 1, 1), (277, 3, 1, 1),
               (322, 4, 1, tw), (323, 4, 1, th), (324, 4, len(tiles), None), (325, 4, len(tiles), None)]
    ifd = 8
    offs_pos = ifd + 2 + 12 * len(entries) + 4
    cnt_pos = offs_pos + 4 * len(tiles)
    data_pos = cnt_pos + 4 * len(tiles)
    b = bytearray(b"II" + struct.pack("<HI", 42, ifd) + struct.pack("<H", len(entries)))
    for tag, typ, n, v in entries:
        val = offs_pos if tag == 324 else cnt_pos if tag == 325 else v
        b += struct.pack("<HHIHH", tag, typ, n, val, 0) if typ == 3 else struct.pack("<HHII", tag, typ, n, val)
    b += struct.pack("<I", 0)
    size = tw * th * 2
    b += struct.pack(f"<{len(tiles)}I", *[data_pos + k * size for k in range(len(tiles))])
    b += struct.pack(f"<{len(tiles)}I", *[size] * len(tiles))
    for t in tiles:
        b += t.astype("<u2").tobytes()
    (tmp_path / "tiled.tif").write_bytes(bytes(b))
    assert np.array_equal(P.read_tiff(tmp_path / "tiled.tif"), img)
    assert P.read_tiff(tmp_path / "tiled.tif", 2)[3, 5] == pytest.approx(img[6:8, 10:12].mean())


def test_tiff_compressed_and_refused(tmp_path):
    img = (np.arange(64 * 48) % 4000).reshape(64, 48).astype(np.uint16)
    from ew_toolbox.sar import cog
    cog.write_tiled_tiff(tmp_path / "c.tif", img, tile=16, compression="deflate", predictor=2)
    assert np.array_equal(P.read_tiff(tmp_path / "c.tif"), img.astype(np.float32))      # compressed: read
    cog.write_tiled_tiff(tmp_path / "b.tif", img, tile=16, bigtiff=True)
    assert np.array_equal(P.read_tiff(tmp_path / "b.tif"), img.astype(np.float32))      # BigTIFF: read
    P.write_tiff(tmp_path / "t.tif", np.zeros((4, 4), np.uint16))
    raw = bytearray((tmp_path / "t.tif").read_bytes())
    i = raw.find(struct.pack("<HHI", 259, 3, 1))
    raw[i + 8:i + 10] = struct.pack("<H", 7)                       # JPEG: refused, named
    (tmp_path / "j.tif").write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="JPEG"):
        P.read_tiff(tmp_path / "j.tif")


def test_read_safe_and_geolocation(safes):
    p = P.read_product(safes[0], decimate=2)
    assert p.pass_dir == "Ascending" and p.heading_deg == pytest.approx(344.4, abs=0.1)
    assert (p.lines, p.samples) == (1600, 800) and p.image.shape == (800, 400)
    la, lo = p.latlon(p.grid_line[3], p.grid_pixel[7])
    assert la == pytest.approx(p.grid_lat[3, 7], abs=1e-9) and lo == pytest.approx(p.grid_lon[3, 7], abs=1e-9)


def test_stripes_and_crossing(safes):
    prods = [P.read_product(s, decimate=2) for s in safes]
    found = [P.find_stripes(p)[0] for p in prods]
    assert all(len(f) >= 1 for f in found)
    for p, f in zip(prods, found):
        assert f[0].strength_db > 10 and len(f[0].blocks) == 6
    lat, lon, cov, ang = P.cross([f[0] for f in found])
    miss = np.hypot((lon + 100.0) * np.cos(np.radians(50.0)), lat - 50.0) * 111_195.0
    assert miss < 1000.0 and ang == pytest.approx(31.1, abs=0.5)
    assert miss < 3 * np.sqrt(np.linalg.eigvalsh(cov)[1])


def test_zip_and_sidecar(safes, tmp_path):
    zp = tmp_path / "prod.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for f in safes[0].rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(safes[0].parent))
    pz = P.read_product(zp, decimate=4, workdir=tmp_path / "x")
    assert pz.image.shape == (400, 200) and pz.pass_dir == "Ascending"
    img = np.ones((100, 60), np.float32)
    img[48:52] = 50.0
    np.save(tmp_path / "scene.npy", img)
    (tmp_path / "scene.geo.json").write_text(json.dumps({"corners": [[51, -1], [51, 1], [50, -1], [50, 1]]}))
    ps = P.read_product(tmp_path / "scene.npy", decimate=1)
    la, lo = ps.latlon(99, 59)
    assert la == pytest.approx(50.0) and lo == pytest.approx(1.0)
    st, _ = P.find_stripes(ps, window_km=30.0)
    assert st and abs(st[0].row - 50) < 2


def test_cli_demo(monkeypatch, tmp_path, capsys):
    import matplotlib
    matplotlib.use("Agg")
    from ew_toolbox import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["ew-toolbox", "sar-rfi-detect", "--demo"])
    cli.main()
    out = capsys.readouterr().out
    assert "stripes cross at 31 deg: 50.0" in out and (tmp_path / "sar_rfi_detect.png").exists()
