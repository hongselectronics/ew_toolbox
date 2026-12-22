"""The live demo's wide sheet (a slice of the globe drawn curved) and its over-the-horizon radar scene."""

import json
import math

import numpy as np
import pytest

from ew_toolbox.web.chart import unpack_heights
from ew_toolbox.web.oth import oth
from ew_toolbox.web.wide import CHAINS, PACIFIC, R_KM, WideSheet, read_land, read_topography


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance on the same sphere, worked out the textbook way rather than with the sheet's own code."""
    p1, p2, dl = math.radians(lat1), math.radians(lat2), math.radians(lon2 - lon1)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_KM * math.asin(math.sqrt(a))


def ring(lats, lons, hole=False):
    """A coastline ring the way :func:`read_land` gives them."""
    return np.array(lats, float), np.array(lons, float), hole


@pytest.fixture(scope="module")
def scene():
    return oth(detail=0.5)


def test_wide_sheet_projection_round_trip_and_ranges():
    s = PACIFIC
    assert s.to_en(s.lat, s.lon) == pytest.approx((0.0, 0.0), abs=1e-6)
    lat = np.array([23.7, 26.5, 13.45, 7.5, 35.4, -2.0])
    lon = np.array([121.0, 128.0, 144.8, 134.6, 139.8, 150.0])
    e, n = s.to_en(lat, lon)
    back_lat, back_lon = s.to_latlon(e, n)
    assert back_lat == pytest.approx(lat, abs=1e-7) and back_lon == pytest.approx(lon, abs=1e-7)
    # on this projection the distance from the middle of the sheet is the great-circle distance, and the bearing is the true one
    rng, brg = s.range_bearing(lat, lon)
    assert np.hypot(e, n) == pytest.approx(rng, rel=1e-9)
    for la, lo, r in zip(lat, lon, rng):
        assert r == pytest.approx(haversine_km(s.lat, s.lon, la, lo), rel=1e-6)
    north, east = s.range_bearing(s.lat + 5.0, s.lon), s.range_bearing(s.lat, s.lon + 5.0)
    assert north[1] == pytest.approx(0.0, abs=1e-6) and north[0] == pytest.approx(math.radians(5.0) * R_KM, rel=1e-9)
    assert 85.0 < east[1] < 90.0                                             # a parallel is not a great circle: due east starts just north of 90 degrees back


def test_wide_sheet_mask_ignores_land_on_the_far_side_of_the_globe():
    s = WideSheet(10.0, 120.0, -500.0, 500.0, -500.0, 500.0, step=10.0, name="t")
    near = ring([9.0, 9.0, 11.0, 11.0], [121.0, 123.0, 123.0, 121.0])
    far = ring([-20.0, -20.0, 0.0, 0.0], [-70.0, -50.0, -50.0, -70.0])     # holds the sheet's antipode: projected whole, it would swallow the map
    lake = ring([9.8, 9.8, 10.2, 10.2], [121.8, 122.2, 122.2, 121.8], hole=True)
    mask = s.land_mask([near, far])
    w, h = s.size
    assert mask.shape == (h, w) and 0.02 < mask.mean() < 0.08               # about 220 km square of a 1000 km sheet
    e, n = s.to_en(10.0, 122.0)
    col, row = int((e - s.e0) / s.step), int((s.n1 - n) / s.step)
    assert mask[row, col] and not mask[row, 5] and not s.land_mask([far]).any()
    holed = s.land_mask([lake, near])                                       # a lake is cut out of the land whatever order the rings come in
    assert not holed[row, col] and holed.sum() < mask.sum() and holed[row, col - 8]


def test_wide_sheet_heights_keep_shores_where_the_coastline_says(tmp_path):
    s = WideSheet(10.0, 120.0, -300.0, 300.0, -300.0, 300.0, step=10.0, name="t")
    glat, glon = np.arange(0.0, 20.01, 0.5), np.arange(110.0, 130.01, 0.5)
    grid = np.full((len(glat), len(glon)), 40.0)                            # a coarse grid that calls everything low land
    grid[:, glon > 121.0] = -30.0                                           # ... except a shallow sea to the east
    shore = ring([9.0, 9.0, 11.0, 11.0], [119.0, 120.5, 120.5, 119.0])
    z = s.heights(glat, glon, grid, [shore])
    land = s.land_mask([shore])
    assert z[land].min() >= 2.0 and z[~land].max() <= -2.0                  # the coastline decides which side of zero a cell is on
    meta = s.bake(str(tmp_path), glat, glon, grid, [shore])
    assert meta["curve_km"] == pytest.approx(R_KM) and meta["terrain"] == "t.png" and meta["window"]["w"] == s.size[0]
    assert np.abs(unpack_heights(str(tmp_path / "t.png")) - np.round(z)).max() <= 0.5
    assert json.loads((tmp_path / "t_geo.json").read_text())["window"] == meta["window"]
    flat = s.heights(glat, glon, grid, None)                                # no coastline: the grid's own sign stands
    assert (flat > 0).mean() == pytest.approx(float((s.cells()[1] <= 121.25).mean()), abs=0.03)


def test_wide_sheet_reads_geojson_and_grids(tmp_path):
    feature = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]], [[0.2, 0.1], [0.8, 0.1], [0.8, 0.6], [0.2, 0.1]]]}},
        {"type": "Feature", "geometry": {"type": "MultiPolygon", "coordinates": [[[[5, 5], [6, 5], [6, 6], [5, 5]]], [[[7, 7], [8, 7], [8, 8], [7, 7]]]]}}]}
    path = tmp_path / "land.geojson"
    path.write_text(json.dumps(feature))
    rings = read_land(str(path))
    assert len(rings) == 4 and [hole for _lat, _lon, hole in rings] == [False, True, False, False]   # a polygon's later rings are its lakes
    assert rings[0][0] == pytest.approx([0, 0, 1, 0]) and rings[0][1] == pytest.approx([0, 1, 1, 0])   # latitudes first; GeoJSON gives longitude first
    lat, lon, m = np.linspace(-1, 1, 5), np.linspace(0, 4, 9), np.arange(45.0).reshape(5, 9)
    np.savez(tmp_path / "g.npz", lat=lat, lon=lon, topo=m)
    back = read_topography(str(tmp_path / "g.npz"))
    assert back[0] == pytest.approx(lat) and back[1] == pytest.approx(lon) and back[2] == pytest.approx(m)


def test_pacific_sheet_holds_both_island_chains():
    meta = PACIFIC.describe(np.zeros(PACIFIC.size[::-1]))
    assert meta["curve_km"] == pytest.approx(R_KM) and len(meta["meridians"]) >= 4 and len(meta["parallels"]) >= 4
    assert {"Taiwan", "Guam", "Okinawa"} <= {p["text"] for p in meta["places"]}
    for _name, points in CHAINS:
        e, n = PACIFIC.to_en(np.array([p[0] for p in points]), np.array([p[1] for p in points]))
        assert e.min() > PACIFIC.e0 and e.max() < PACIFIC.e1 and n.min() > PACIFIC.n0 and n.max() < PACIFIC.n1
    first, second = (PACIFIC.range_bearing(np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))[0] for _name, pts in CHAINS)
    assert first.min() < 1000.0 and second.min() > 2400.0                   # one chain is near, the other a long way out


def test_oth_scene_rays_and_skip(scene):
    d = scene
    assert d["id"] == "oth" and d["sheet"] == "pacific" and list(d["acts"]) == ["rays", "ladder", "track", "day"]
    ends = [d["acts"][k] for k in d["acts"]]
    assert all(a[1] > a[0] for a in ends) and all(b[0] >= a[1] for a, b in zip(ends, ends[1:])) and d["duration"] > ends[-1][1]
    rays = d["rays"]["list"]
    down, through = [r for r in rays if r["lands"]], [r for r in rays if not r["lands"]]
    assert len(down) >= 6 and len(through) >= 4
    assert max(r["elev_deg"] for r in down) < min(r["elev_deg"] for r in through) == d["rays"]["escape_deg"]   # too steep and a ray goes through
    assert d["rays"]["skip_km"] == min(r["to_km"] for r in down) > 800                      # nothing lands nearer than that
    assert all(r["km"][-1] == pytest.approx(r["to_km"], abs=1.0) and r["h"][-1] < 1.0 and 80.0 < r["top_km"] < 400.0 for r in down)
    assert all(len(r["km"]) == len(r["h"]) for r in rays) and max(r["top_km"] for r in through) > max(r["top_km"] for r in down)
    assert d["iono"]["hmF2_km"] == max(r["top_km"] for r in down) or d["iono"]["hmF2_km"] == round(max(r["top_km"] for r in down))


def test_oth_scene_each_frequency_lights_a_band_farther_out(scene):
    d = scene
    lit = [row for row in d["ladder"] if row["near_km"] is not None]
    assert len(lit) >= 6 and [row["mhz"] for row in d["ladder"]] == sorted(row["mhz"] for row in d["ladder"])
    skips = [row["skip_km"] for row in lit]
    assert skips == sorted(skips) and skips[-1] > 2 * skips[0]                              # a higher frequency skips farther
    assert all(row["near_km"] - row["skip_km"] >= -60 and row["far_km"] > row["near_km"] for row in lit)   # nothing is lit inside the skip distance
    assert sum(abs(row["near_km"] - row["skip_km"]) <= 60 for row in lit) >= len(lit) - 1      # and most bands start right at it (the focus)
    assert all(row["peak_db"] >= d["need_db"] for row in lit)
    assert all(len(row["snr_db"]) == len(d["range_km"]) for row in d["ladder"])
    cov = d["coverage"]
    assert cov["near_km"] == min(row["near_km"] for row in lit) and cov["far_km"] == max(row["far_km"] for row in lit)
    assert cov["near_km"] > 400 and 3000 < cov["far_km"] <= 4000                            # blind close in; reaches the far chain on one hop
    assert all(a < b for a, b in cov["best_runs"]) and cov["best_runs"][0][0] >= cov["near_km"] - 30
    assert all(row["wavelength_m"] == pytest.approx(299.79 / row["mhz"], abs=0.06) for row in d["ladder"])
    assert all(row["rx_beam_deg"] < 1.5 < row["tx_beam_deg"] for row in d["ladder"])        # a wide floodlight and a narrow ear


def test_oth_scene_track_and_reach(scene):
    d, t = scene, scene["track"]
    n = t["looks"]
    assert n == len(t["t"]) == len(t["range_km"]) == len(t["mhz"]) == len(t["snr_db"]) == len(t["seen"]) and t["hits"] == sum(t["seen"])
    assert t["range_km"] == sorted(t["range_km"], reverse=True) and t["range_km"][0] > 3000 > 1000 > t["range_km"][-1]   # it flies in
    assert 0.4 * n < t["hits"] < n and t["first_km"] == t["range_km"][t["seen"].index(True)]
    assert all(s is not None and s >= d["need_db"] for s, seen in zip(t["snr_db"], t["seen"]) if seen)
    assert all(f is not None for f, seen in zip(t["mhz"], t["seen"]) if seen)
    used = [f for f, seen in zip(t["mhz"], t["seen"]) if seen]
    assert used[0] > used[-1]                                                               # followed down the frequencies as it closes
    reach = d["reach"]
    assert reach["Taiwan"] < reach["Okinawa"] < reach["Bonin Islands"] < reach["Palau"] < reach["Guam"]
    assert reach["Guam"] == pytest.approx(haversine_km(PACIFIC.lat, PACIFIC.lon, 13.45, 144.8), abs=1.0)
    assert d["coverage"]["near_km"] < reach["Taiwan"] and reach["Bonin Islands"] < d["coverage"]["far_km"]   # painted out to the second chain
    assert [c["name"] for c in d["chains"]] == ["First island chain", "Second island chain"] and all(len(c["pts"]) >= 8 for c in d["chains"])


def test_oth_scene_day_moves_the_coverage(scene):
    rows = scene["day"]["rows"]
    assert [r["hour"] for r in rows] == sorted(r["hour"] for r in rows) and len(rows) == 6 and scene["day"]["at_km"] == [1000.0, 2000.0, 3000.0]
    fo = [r["foF2_mhz"] for r in rows]
    noon, night = max(rows, key=lambda r: r["foF2_mhz"]), min(rows, key=lambda r: r["foF2_mhz"])
    assert 8 <= noon["hour"] <= 16 and (night["hour"] <= 4 or night["hour"] >= 20) and max(fo) > 1.5 * min(fo)   # the mirror thins at night
    # the night-time hour with a frequency at some range (this coarse grid steps 4 MHz, so the thinnest hour can
    # fall between its frequencies against P.372's night noise)
    dark = min((r for r in rows if r["hour"] <= 4 or r["hour"] >= 20),
               key=lambda r: (all(m is None for m in r["mhz_at"]), r["foF2_mhz"]))
    both = [(a, b) for a, b in zip(noon["mhz_at"], dark["mhz_at"]) if a is not None and b is not None]
    assert both and all(a > b for a, b in both)                                             # so the same range needs a lower frequency
    assert all(lo < hi for r in rows for lo, hi in r["runs"])
    json.dumps(scene)                                                                       # plain numbers all the way down
