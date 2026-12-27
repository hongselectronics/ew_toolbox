"""Sentinel-1 from the cloud archive (search, signing, reading) and the multi-pass interference scan.

No network: the catalogue and token service are replaced by functions returning records shaped like the
Planetary Computer's, and images are files written in the archive's layout (tiled, compressed, overviews, ground
control points) read through the same byte-range path."""

import json

import numpy as np
import pytest

from ew_toolbox.sar import cog, scan
from ew_toolbox.sar import products as sp
from ew_toolbox.sources import sentinel1 as s1


def _item(i, state="ascending", when="2026-12-26T18:11:57.165920Z", href="https://x.blob.core.windows.net/s1-grd/a"):
    return {"type": "Feature", "id": f"S1C_IW_GRDH_1SDV_2026122{i}T181144_2026122{i}T181209_0109{i:02d}_015EF{i}",
            "bbox": [-6.7, 44.5, -3.1, 46.4],
            "geometry": {"type": "Polygon", "coordinates": [[[-6.7, 44.5], [-3.1, 44.9], [-3.6, 46.4], [-6.2, 46.0],
                                                             [-6.7, 44.5]]]},
            "properties": {"datetime": when, "platform": "sentinel-1c", "sat:orbit_state": state,
                           "sat:relative_orbit": 1, "sar:instrument_mode": "IW", "sar:polarizations": ["VV", "VH"]},
            "assets": {"vv": {"href": f"{href}/measurement/iw-vv.tiff"}, "vh": {"href": f"{href}/measurement/iw-vh.tiff"},
                       "thumbnail": {"href": f"{href}/preview/quick-look.png"}}}


def test_area_and_request():
    g = s1.area(at=(54.7, 20.5), radius_km=100)
    ring = np.array(g["coordinates"][0])
    assert ring.shape == (33, 2) and np.allclose(ring[0], ring[-1])
    from ew_toolbox.hfradar.locate import great_circle_km
    assert np.allclose(great_circle_km(54.7, 20.5, ring[:, 1], ring[:, 0]), 100, rtol=1e-3)
    b = s1.search_body(s1.area(bbox=(20, 54, 22, 55)), "2026-12-01", "2026-12-25")
    assert b["collections"] == ["sentinel-1-grd"] and b["datetime"] == "2026-12-01T00:00:00Z/2026-12-25T23:59:59Z"
    assert b["query"] == {"sar:instrument_mode": {"eq": "IW"}} and b["intersects"]["type"] == "Polygon"
    assert s1.default_dates(12, today="2026-12-27") == ("2026-12-15", "2026-12-27")


def test_search_pages_and_choice():
    calls = []

    def http(url, body):
        calls.append((url, json.loads(json.dumps(body)) if body else None))
        if len(calls) == 1:
            return {"features": [_item(i, "ascending" if i % 3 else "descending") for i in range(1, 6)],
                    "links": [{"rel": "next", "href": url, "method": "POST", "body": {"token": "next:abc"},
                               "merge": True}]}
        return {"features": [_item(i, "descending") for i in range(6, 9)], "links": []}

    scenes = s1.search(s1.area(at=(50, 10)), "2026-12-01", "2026-12-25", http=http)
    assert len(scenes) == 8 and calls[1][1]["token"] == "next:abc" and calls[1][1]["collections"] == ["sentinel-1-grd"]
    sc = scenes[0]
    assert sc.mode == "IW" and sc.polarizations == ("VV", "VH") and sc.pass_dir == "Ascending"
    assert sc.assets["vv"].endswith("measurement/iw-vv.tiff") and sc.relative_orbit == 1
    pick = s1.choose(scenes, 4)
    states = [s.orbit_state for s in pick]
    assert len(pick) == 4 and states.count("ascending") == 2 and states.count("descending") == 2


def test_signer_adds_and_renews_token():
    got = []

    def http(url, body):
        got.append(url)
        return {"token": f"st=1&sig={len(got)}", "msft:expiry": "2000-01-01T00:00:00Z" if len(got) == 1 else
                "2099-01-01T00:00:00Z"}

    sig = s1.Signer(http=http)
    a = sig.sign("https://sentinel1euwest.blob.core.windows.net/s1-grd/x/iw-vv.tiff")
    assert a.endswith("?st=1&sig=1") and got[0].endswith("/token/sentinel-1-grd")
    b = sig.sign("https://sentinel1euwest.blob.core.windows.net/s1-grd/y/iw-vv.tiff?old=1")
    assert b.endswith("y/iw-vv.tiff?st=1&sig=2")            # the first token had expired
    sig.sign("https://sentinel1euwest.blob.core.windows.net/s1-grd/z.tiff")
    assert len(got) == 2
    assert sig.sign("/local/file.tif") == "/local/file.tif"


def _cloud_copies(tmp_path, products_dir, gcps=True):
    """Write synthetic products as the archive holds them (COG with overviews and ground control points) and
    make matching catalogue records; returns (scenes, fetch_for)."""
    files, scenes = {}, []
    for k, safe in enumerate(products_dir):
        tif = next((safe / "measurement").glob("*.tiff"))
        xml = next((safe / "annotation").glob("*.xml"))
        ann = sp.read_annotation(xml)
        img = cog.open_tiff(tif).read()
        g = None
        if gcps:
            L, P = np.meshgrid(ann["grid_line"], ann["grid_pixel"], indexing="ij")
            g = np.c_[P.ravel(), L.ravel(), ann["grid_lon"].ravel(), ann["grid_lat"].ravel(), np.zeros(L.size)]
        name = f"S1C_IW_GRDH_1SDV_2026120{k}T05000{k}_2026120{k}T05002{k}_0100{k:02d}_0ABCD{k}"
        out = cog.write_tiled_tiff(tmp_path / f"{name}.tif", img, tile=256, compression="deflate", predictor=2,
                                   overviews=(2, 4, 8), gcps=g)
        href = f"https://sentinel1euwest.blob.core.windows.net/s1-grd/{name}/measurement/iw-vv.tiff"
        files[href] = out
        corners = [sp.read_product(safe, decimate=8).latlon(np.array([r]), np.array([c]))
                   for r, c in ((0, 0), (0, ann["samples"] - 1), (ann["lines"] - 1, ann["samples"] - 1),
                                (ann["lines"] - 1, 0))]
        ring = [[float(lo[0]), float(la[0])] for la, lo in corners]
        scenes.append(s1.Scene(name, f"2026-12-0{k + 1}T05:00:00Z", "sentinel-1c", ann["pass_dir"].lower(), 1, "IW",
                               ("VV",), (), {"type": "Polygon", "coordinates": [ring[1:] + ring[:2]]}, {"vv": href}))

    def fetch_for(url):
        return cog.file_fetch(files[url.split("?")[0]])
    return scenes, fetch_for


class _NoToken(s1.Signer):
    def __init__(self):
        super().__init__(http=lambda u, b: {"token": "sig=test", "msft:expiry": "2099-01-01T00:00:00Z"})


@pytest.mark.parametrize("gcps", [True, False])
def test_read_scene_and_locate(tmp_path, gcps):
    from ew_toolbox.sar.rfi import run
    safes = sp.synthetic_safe(tmp_path / "safe", run(passes_each=2, seed=5), lat0=54.7, lon0=20.5)
    scenes, fetch_for = _cloud_copies(tmp_path, safes, gcps=gcps)
    prods = []
    for sc in scenes:
        p, note = s1.read_scene(sc, "vv", 2, cache=tmp_path / "cache", signer=_NoToken(), fetch_for=fetch_for)
        assert ("footprint" in note) != gcps
        assert p.heading_deg is not None and (np.cos(np.radians(p.heading_deg)) > 0) == (sc.orbit_state == "ascending")
        prods.append(p)
    again, note = s1.read_scene(scenes[0], "vv", 2, cache=tmp_path / "cache", fetch_for=None)
    assert note.endswith("(cached)") and np.array_equal(again.image, prods[0].image)
    found = [sp.find_stripes(p) for p in prods]
    cands = scan.candidates(prods, found, centre=(54.7, 20.5), radius_km=150, min_passes=3)
    assert len(cands) == 1 and cands[0].passes == 4 and (cands[0].ascending, cands[0].descending) == (2, 2)
    from ew_toolbox.hfradar.locate import great_circle_km
    assert great_circle_km(cands[0].lat, cands[0].lon, 54.7, 20.5) < (3 if gcps else 6)


def test_scan_separates_emitters_and_ignores_stray_lines(tmp_path):
    prods = scan.demo_products(tmp_path, 2)
    found = [sp.find_stripes(p) for p in prods]
    rng = np.random.default_rng(1)
    for p, (st, _) in zip(prods, found):        # two stray stripes per image at random rows
        for _ in range(2):
            row = rng.uniform(0.05, 0.95) * p.lines
            cols = np.linspace(0, p.samples - 1, 25)
            la, lo = p.latlon(np.full(25, row), cols)
            st.append(sp.Stripe(row, (row - 10, row + 10), 5.0, [0], (0, p.samples - 1), 2000.0, np.c_[la, lo]))
    cands = scan.candidates(prods, found, min_passes=3)
    from ew_toolbox.hfradar.locate import great_circle_km
    assert len(cands) == 2
    assert great_circle_km(cands[0].lat, cands[0].lon, 50.0, -100.0) < 3 and cands[0].passes == 6
    assert great_circle_km(cands[1].lat, cands[1].lon, 50.6, -99.2) < 3 and cands[1].passes == 4
    assert all(c.p_chance < 0.01 for c in cands)
    loose = scan.candidates(prods, found, min_passes=3, max_p=1.0)     # without the chance test, strays get in
    assert len(loose) > 2


def test_slices_of_one_pass_count_once():
    assert scan.pass_key("S1C_IW_GRDH_1SDV_20261226T181144_20261226T181209_010949_015EF8") == \
        scan.pass_key("S1C_IW_GRDH_1SDV_20261226T181209_20261226T181234_010949_015EF8") == "S1C_010949_015EF8"
    assert scan.pass_key("my_image.tif") == "my_image.tif"


def test_scan_command_demo_and_list(tmp_path, monkeypatch, capsys):
    import matplotlib
    matplotlib.use("Agg")
    import sys

    from ew_toolbox import cli
    out, js = tmp_path / "scan.png", tmp_path / "scan.json"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "sar-rfi-scan", "--demo", "--out", str(out), "--json", str(js)])
    cli.main()
    text = capsys.readouterr().out
    assert "10 images from 10 passes" in text and out.exists()
    rec = json.loads(js.read_text())
    assert [c["passes"] for c in rec["candidates"]] == [6, 4]
    monkeypatch.setattr(s1, "search", lambda *a, **k: s1.parse_items({"features": [_item(1), _item(2, "descending")]}))
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "sar-rfi-scan", "--at", "54.7,20.5", "--radius-km", "80",
                                      "--start", "2026-12-01", "--end", "2026-12-25", "--list"])
    cli.main()
    text = capsys.readouterr().out
    assert "80 km around 54.700, 20.500, 2026-12-01 to 2026-12-25" in text and "2 images: 1 ascending" in text
