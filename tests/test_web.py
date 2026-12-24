"""The live demo's data: the chart sheet, the relief it bakes, and the scenes written for the web page."""

import base64
import io
import json

import numpy as np
import pytest

from ew_toolbox.web import STRAIT, Chart, fetch_terrain, hunt, run, sar, scan
from ew_toolbox.web.chart import decode_terrarium, sample_mosaic, tile_xy, unpack_heights
from ew_toolbox.web.scenes import contours, simplify


def nearest_km(point, curves) -> float:
    """Distance from a point to the nearest place on a set of polylines."""
    p, best = np.asarray(point, float), np.inf
    for c in curves:
        a, b = np.asarray(c, float)[:-1], np.asarray(c, float)[1:]
        ab = b - a
        t = np.clip(np.sum((p - a) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1e-12), 0.0, 1.0)
        best = min(best, float(np.hypot(*(a + t[:, None] * ab - p).T).min()))
    return best


def test_chart_frame_round_trip_and_graticule():
    e, n = np.array([-298.0, 0.0, 310.0, 150.0]), np.array([286.0, 0.0, -270.0, 100.0])
    lat, lon = STRAIT.en_to_latlon(e, n)
    back_e, back_n = STRAIT.latlon_to_en(lat, lon)
    assert np.abs(back_e - e).max() < 1e-5 and np.abs(back_n - n).max() < 1e-5          # a centimetre
    assert float(lat[1]) == pytest.approx(24.0, abs=1e-9) and float(lon[1]) == pytest.approx(119.6, abs=1e-9)
    south, north, west, east = STRAIT.bounds()
    assert south < 22 and north > 26 and west < 117 and east > 122
    info = STRAIT.describe()
    par = next(p for p in info["parallels"] if p["deg"] == 24)
    assert min(abs(q[1]) for q in par["pts"] if abs(q[0]) < 5) < 0.2                    # 24 N runs through the centre
    assert [lab["text"] for lab in info["labels"]][0] == "Taiwan Strait" and info["window"]["w"] == 1224
    json.dumps(info)


def test_terrain_fetch_bake_and_read_back(tmp_path):
    from PIL import Image

    chart = Chart(10.0, 20.0, -20.0, 20.0, -16.0, 16.0, step=1.0)
    zoom, asked = 9, []

    def tile(url):                                   # a terrarium tile of a plane that rises to the east and north
        z, x, y = (int(v) for v in url[:-4].rsplit("/", 3)[1:])
        asked.append((z, x, y))
        n = 2 ** z * 256
        px, py = np.meshgrid(x * 256 + np.arange(256) + 0.5, y * 256 + np.arange(256) + 0.5)
        lon = px / n * 360.0 - 180.0
        lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * py / n))))
        v = np.round(800.0 * (lon - 20.0) + 500.0 * (lat - 10.0) + 32768.0).astype(int)
        rgb = np.dstack([v // 256, v % 256, np.zeros_like(v)]).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgb, "RGB").save(buf, "PNG")
        return buf.getvalue()

    npz = str(tmp_path / "mosaic.npz")
    w, h = fetch_terrain(chart, npz, zoom=zoom, margin_deg=0.3, opener=tile)
    assert w % 256 == 0 and h % 256 == 0 and all(z == zoom for z, _, _ in asked)
    assert tile_xy(10.0, 20.0, zoom) in [(x, y) for _, x, y in asked]
    assert float(decode_terrarium(np.array([128, 0, 0]))) == 0.0 and float(decode_terrarium(np.array([130, 16, 128]))) == 528.5
    assert float(sample_mosaic(npz, np.array([10.0]), np.array([20.0]))[0]) == pytest.approx(0.0, abs=1.5)
    meta = chart.bake(npz, str(tmp_path))
    got = unpack_heights(str(tmp_path / "terrain.png"))
    assert got.shape == (32, 40) and meta["window"]["w"] == 40 and meta["window"]["h"] == 32
    e = chart.e0 + (np.arange(40) + 0.5) * chart.step
    n = chart.n1 - (np.arange(32) + 0.5) * chart.step
    lat, lon = chart.en_to_latlon(*np.meshgrid(e, n))
    want = 800.0 * (lon - 20.0) + 500.0 * (lat - 10.0)
    assert np.abs(got - want).max() < 2.0                                               # metres, after packing to whole metres
    assert got[0, 0] > got[-1, 0] and got[0, -1] > got[0, 0]                            # row 0 is north, the last column east
    with pytest.raises(ValueError):
        sample_mosaic(npz, np.array([30.0]), np.array([20.0]))


def test_curves_are_simplified_within_tolerance():
    t = np.linspace(0, 2 * np.pi, 400)
    line = np.column_stack([t * 10, np.sin(t) * 5])
    thin = simplify(line, 0.05)
    assert 8 < len(thin) < 80 and np.allclose(thin[0], line[0]) and np.allclose(thin[-1], line[-1])
    e, n = np.linspace(-10, 10, 81), np.linspace(-10, 10, 81)
    ee, nn = np.meshgrid(e, n)
    ring = contours(e, n, np.hypot(ee, nn), 6.0, min_km=1.0)
    assert len(ring) == 1 and np.allclose(np.hypot(*np.asarray(ring[0]).T), 6.0, atol=0.06)
    half = contours(e, n, np.hypot(ee, nn), 6.0, ok=ee, min_km=1.0)                     # only where east is positive
    assert half and all(np.asarray(c)[:, 0].min() > -0.3 for c in half)


def test_hunt_also_finds_a_radar_ashore_and_a_radio_relay():
    d = hunt()
    radar, relay = d["more"]
    assert [x["name"] for x in d["more"]] == ["Coast radar", "Radio relay"] and "more" not in radar and d["name"] == "Ship"
    for source in [d, radar, relay]:
        spec = source["spectrum"]
        bins = spec["bins"]
        step = spec["span_hz"] / bins
        levels = np.array([np.frombuffer(base64.b64decode(rx), dtype=np.uint8) for rx in spec["receivers"]])
        levels = levels.reshape(2, -1, bins)
        assert levels.shape[1] == int(source["duration"] / spec["step_s"]) + 1
        assert levels.max() <= -spec["floor_db"] * spec["steps_per_db"]
        assert ("wet_receivers" in spec) == (source["f0_mhz"] >= 1000)
        if source is d:
            rx0, rx1 = spec["paths"]
            assert rx0["fspl_db"][0] - rx0["fspl_db"][-1] == pytest.approx(2.39, abs=0.02)
            assert rx1["fspl_db"][0] - rx1["fspl_db"][-1] == pytest.approx(-1.14, abs=0.02)
        # The difference of the two nearest FFT bins tracks the noisy FDOA observation.
        peaks = levels.argmax(axis=2)
        for snap in source["snaps"]:
            k = int(snap["t"] / spec["step_s"])
            diff = (peaks[1, k] - peaks[0, k]) * step
            assert diff == pytest.approx(snap["fdoa_hz"], abs=step + 3 * source["sigma_fdoa_hz"])
    for x in d["more"]:
        first, last = x["snaps"][0], x["snaps"][-1]
        assert last["miss_m"] < 1000 * last["axes_km"][0] and first["axes_km"][0] > 5 * last["axes_km"][0]       # each fix lands inside its ellipse's long axis, which shrinks
        assert x["kind"] == "site" and x["aircraft"] == d["aircraft"]                                           # the same two aircraft, the same looks
    assert radar["sigma_tdoa_ns"] < d["sigma_tdoa_ns"] < relay["sigma_tdoa_ns"] and relay["sigma_fdoa_hz"] < d["sigma_fdoa_hz"]
    assert relay["snaps"][-1]["axes_km"][0] < radar["snaps"][-1]["axes_km"][0]                                   # twelve looks of fine Doppler beat fine timing on a short baseline


def test_spectrum_scales_the_signal_and_preserves_local_noise():
    from ew_toolbox.geoloc.observables import TDOAFDOA, LinearTrack
    from ew_toolbox.web.spectrum import tone_spectrum

    chart = Chart(0, 0, -1, 105, -1, 1)
    tracks = [LinearTrack(chart.frame, (km * 1000, 0), (0, 0), 400) for km in (25, 50)]
    model = TDOAFDOA(tracks, 9.41e9, [0], 1e-7, 0.1)
    heights = np.zeros(chart.size[::-1])

    def run():
        return tone_spectrum(model, chart.frame.ground(0, 0), 8, 42, chart, heights, (0, 0))

    spec = run()

    def decode(key):
        bins = np.array([np.frombuffer(base64.b64decode(rx), dtype=np.uint8) for rx in spec[key]])
        return bins.reshape(2, -1, spec["bins"]) / spec["steps_per_db"] + spec["floor_db"]

    dry, wet = decode("receivers"), decode("wet_receivers")
    center = spec["bins"] // 2
    sea = np.array([p["sea_db"] for p in spec["paths"]])                     # the sea's reflection, over this all-sea chart
    assert np.mean(dry[0, :, center] - dry[1, :, center]) == pytest.approx(6.02 + np.mean(sea[1] - sea[0]), abs=0.35)
    assert np.mean(dry[:, :, center] - wet[:, :, center]) == pytest.approx(5.34, abs=0.3)
    assert np.median(dry[:, :, :80]) == pytest.approx(np.median(wet[:, :, :80]), abs=0.1)
    assert max(spec["paths"][0]["terrain_db"]) == 0
    heights[:, 25:29] = 500
    blocked = run()
    assert min(blocked["paths"][0]["terrain_db"]) > 20
    assert blocked["paths"][0]["fspl_db"] == spec["paths"][0]["fspl_db"]
    assert blocked["receivers"] != spec["receivers"]


def test_hunt_scene_curves_pass_through_the_ship():
    d = hunt(snapshots=5, more=False)
    json.dumps(d)
    ship, snaps = (d["ship"]["e"], d["ship"]["n"]), d["snaps"]
    assert len(snaps) == 5 and d["duration"] == pytest.approx(48.0) and d["ship"]["lat"] == pytest.approx(24.181, abs=0.002)
    for s in snaps:
        assert nearest_km(ship, s["tdoa_curve"]) < 0.5 and nearest_km(ship, s["fdoa_curve"]) < 1.0
        assert nearest_km(ship, s["tdoa_near"]) < 0.2 and nearest_km(ship, s["fdoa_near"]) < 0.6
        assert len(s["ellipse"]) == 48 and s["axes_km"][0] >= s["axes_km"][1] > 0
    assert snaps[-1]["axes_km"][0] < 0.6 * snaps[0]["axes_km"][0]                       # more looks, smaller ellipse
    assert snaps[0]["axes_km"] == pytest.approx([1.485, 0.043], abs=0.002)              # the first look, as the toolbox prints it
    assert np.hypot(snaps[-1]["fix"][0] - ship[0], snaps[-1]["fix"][1] - ship[1]) * 1e3 == pytest.approx(snaps[-1]["miss_m"], abs=1.0)


def test_scan_scene_arcs_cross_at_each_ship():
    d = scan()
    json.dumps(d)
    assert [s["name"] for s in d["ships"]] == ["A", "B", "C"] and len(d["receivers"]) == 3
    assert d["farthest_km"] < d["horizon_km"]                                           # every ship is above the receivers' horizon
    for s in d["ships"]:
        spec = s["spectrum"]
        pulse, gain = np.array(spec["pulse_db"]), np.array(spec["gain_db"])
        assert pulse.size == spec["bins"] and pulse.argmax() == pulse.size // 2 and pulse.max() == 0
        assert gain.shape == (3, round(d["duration"] / spec["step_s"]) + 1)
        assert np.all(gain.min(axis=1) < -25)
        for rx, crossing in zip(s["receivers"], s["first_s"]):
            assert gain[rx, int(np.ceil(crossing / spec["step_s"]))] > -1
        mid = (s["mid_e"], s["mid_n"])
        assert s["method"] == "scan only" and len(s["arcs"]) == 2
        for arc in s["arcs"]:
            assert arc["from"] == 0 and 0 < arc["angle_deg"] < 360 and nearest_km(mid, arc["curve"]) < 1.0
        assert np.hypot(s["fix"][0] - mid[0], s["fix"][1] - mid[1]) * 1e3 == pytest.approx(s["error_m"], abs=25.0)
        assert s["error_m"] < 500 and s["period_fit_s"] == pytest.approx(s["period_s"], rel=1e-3)
        assert len(s["first_s"]) == 3 and s["receivers"][0] == 0


def test_run_scene_is_consistent_with_itself():
    d = run(episodes=30, flights=2)
    json.dumps(d)
    steps = len(d["e"])
    assert steps == len(d["n"]) == len(d["action"]) == len(d["cost"]) and d["duration"] == pytest.approx((steps - 1) * d["dt"])
    assert len(d["radars"]) == 4 and all(len(m) == steps for m in d["mode"]) and all(len(s) == steps for s in d["strobe"])
    assert np.all(np.diff(d["cost"]) >= -1e-9) and d["cost"][-1] == pytest.approx(d["total_cost"], abs=0.06)
    assert sum(sum(m) for m in d["mode"]) * d["dt"] == pytest.approx(d["tracked_s"])
    for i, r in enumerate(d["radars"]):
        assert r["burn_spot_km"] < r["burn_barrage_km"] < r["reach_km"] and len(r["snr_db"]) == steps
        rng = np.sqrt((np.array(d["e"]) - r["e"]) ** 2 + (np.array(d["n"]) - r["n"]) ** 2 + d["alt_km"] ** 2)
        assert np.allclose(rng, r["range_km"], atol=0.02)
        assert all(0 <= p[0] <= d["duration"] and p[3] in (0, 1) for p in r["plots"])
        hits_while_tracking = [p for p in r["plots"] if p[4]]
        assert len(hits_while_tracking) == sum(d["mode"][i][:-1])                       # one look a step while it tracks
    names = [p["policy"] for p in d["policies"]]
    assert names == ["always silent", "always barrage", "always spot", "jam once tracked", "learned"]
    assert {e["kind"] for e in d["events"]} <= {"track", "drop", "jam"}
    spot = [k for k, a in enumerate(d["action"]) if a == 2]
    assert all(0 <= d["target"][k] < 4 for k in spot)


def test_web_data_command(tmp_path, monkeypatch, capsys):
    import sys

    from ew_toolbox.cli import main

    out = tmp_path / "data"
    np.savez(tmp_path / "globe.npz", lat=np.arange(-90.0, 90.1, 2.0), lon=np.arange(-180.0, 180.1, 2.0), topo=np.full((91, 181), -4000.0))   # a globe that is all sea
    land = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[120, 22], [122, 22], [122, 25], [120, 25], [120, 22]]]}}]}
    (tmp_path / "land.geojson").write_text(json.dumps(land))
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "web-data", "--out", str(out), "--detail", "0.34", "--plays", "1",                 # also writes the mission and its invented sheet
                                      "--wide-topo", str(tmp_path / "globe.npz"), "--wide-land", str(tmp_path / "land.geojson")])
    main()
    text = capsys.readouterr().out
    assert "hunt.json" in text and "Saved the demo's data" in text and "Baked the wide sheet: 1040 x 1000 cells" in text
    wide = unpack_heights(str(out / "pacific.png"))
    assert wide.shape == (1000, 1040) and wide.min() == -4000.0 and wide.max() == 2.0 and 0.001 < (wide > 0).mean() < 0.01    # one island, where the coastline put it
    assert json.loads((out / "pacific_geo.json").read_text())["curve_km"] == pytest.approx(6371.0, abs=0.1)
    oth_file = json.loads((out / "oth.json").read_text())
    assert oth_file["sheet"] == "pacific" and oth_file["coverage"]["far_km"] > oth_file["reach"]["Bonin Islands"] and "oth.json" in text
    cover_file = json.loads((out / "cover.json").read_text())
    assert cover_file["id"] == "cover" and [f["mhz"] for f in cover_file["freqs"]] == [14.0, 7.0] and "cover.json" in text
    sar_file = json.loads((out / "sar.json").read_text())
    assert sorted(sar_file["more"]) == ["fakes", "ghosts", "height", "locate", "spot", "wake"] and sar_file["more"]["height"]["profile"] is None     # open sea: no fringes
    for name in ("sar_spot.png", "sar_wake.png", "sar_ghosts.png", "sar_fakes.png", "sar_locate.png", "sar_fringes.png", "sar_clean.png"):
        assert (out / name).stat().st_size > 500
    hunt_file = json.loads((out / "hunt.json").read_text())
    assert hunt_file["snaps"][-1]["axes_km"] == pytest.approx([0.178, 0.012], abs=0.002)
    form_file = json.loads((out / "formation.json").read_text())
    assert [f["key"] for f in form_file["flights"]] == ["both", "between", "apart", "quiet", "slow", "fast"] and form_file["band_m"] == [40.0, 120.0]
    stand_file = json.loads((out / "standoff.json").read_text())
    assert stand_file["walk"]["pulled_m"] > 3500 and stand_file["decoys"]["most"] == 4 and not (out / "run.json").exists()
    assert not (out / "terrain.png").exists()                                           # no elevation file given, so no relief
    assert not (out / "df.json").exists() and not (out / "gmti.json").exists() and (out / "isar.json").exists()   # land scenes need the relief
    ops_file = json.loads((out / "ops.json").read_text())
    assert ops_file["order"][0] == "alone" and (out / "coast.png").exists() and json.loads((out / "coast_geo.json").read_text())["coast"]
    assert len(ops_file["order"]) == 6 and ops_file["spread"]["cut"]["plays"] == 1 and ops_file["spread"]["alone"]["home"]["mean"] == 0.0   # one more play of each run, for the averages


def test_sar_scene_images_the_sheet_and_focuses_a_ship():
    w, h = STRAIT.size
    z = np.full((h, w), -60.0)
    z[:, 300:420] = 40.0                                                                # a strip of low land inside the swath
    d = sar(STRAIT, z, more=False)
    wide, chip = d["images"]["sar.png"], d["images"]["sar_chip.png"]
    assert wide.shape == (h, w) and wide.dtype == np.uint8
    c0, c1 = [int(round((d["swath"][k] - STRAIT.e0) / STRAIT.step)) for k in ("e0", "e1")]
    assert not wide[:, :c0].any() and not wide[:, c1:].any()                            # nothing outside the swath
    row = lambda n: int((STRAIT.n1 - n) / STRAIT.step)
    quiet = wide[row(-150) - 20:row(-150) + 20]
    assert quiet[:, 320:400].mean() > 3 * quiet[:, 600:900].mean()                      # land is bright, the sea is dark
    j = d["jammer"]
    assert wide[row(j["n"]), 600:900].mean() > 4 * quiet[:, 600:900].mean() and j["js_db"] > 0   # the stripe crosses the swath
    assert j["ships_hidden"] == ["C"] and 0 < j["hidden_km"] < 3 * j["lobe_km"]
    k = d["chip"]
    assert chip.shape == (k["size"], k["size"] * len(k["frames"]))
    assert [f["pulses"] for f in k["frames"]][-1] == k["pulses"] and k["frames"][-1]["detail_m"] == pytest.approx(k["limit_m"], rel=0.02)
    assert k["measured"]["along_m"] == pytest.approx(k["theory"]["along_m"], rel=0.1)
    assert k["measured"]["range_m"] == pytest.approx(k["theory"]["range_m"], rel=0.1)
    assert d["pass_s"] == pytest.approx((STRAIT.n1 - STRAIT.n0 + 40) / d["track"]["speed_kms"])
    json.dumps({key: value for key, value in d.items() if key != "images"})             # everything else is plain numbers



def test_film_script_cuts_the_readme_animation_from_shots_the_film_has():
    """tools/render_film.py names three shots by scene and caption: they must be in the page's film."""
    import importlib.util
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("render_film", root / "tools" / "render_film.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)                                          # its browser imports are inside main()
    page = (root / "docs" / "demo" / "js" / "main.js").read_text(encoding="utf-8")
    film = page[page.index("const MAIN = ["):page.index("\n];", page.index("const MAIN = ["))]
    shots = {(m[1], m[3]): float(m[2]) for m in re.finditer(r"scene: '(\w+)'.*?seconds: ([\d.]+), cap: '(\w+)'", film)}
    assert len(shots) >= 10
    for scene, cap, start, end, nth in tool.HERO:
        assert (scene, cap) in shots, f"the film has no {scene} shot captioned {cap}"
        assert 0 <= start < end <= shots[(scene, cap)] and nth >= 1
    assert tool.software("ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (LLVM 10.0.0)), SwiftShader driver)")
    assert not tool.software("ANGLE (NVIDIA, NVIDIA GeForce RTX 3090 Direct3D11 vs_5_0 ps_5_0, D3D11)")


def test_radar_locate_scenario_crosses_two_stripes_at_the_jammer():
    from ew_toolbox.web import radar

    d = radar.locate()
    sheet = d.pop("images")["sar_locate.png"]
    assert sheet.dtype == np.uint8 and sheet.shape == (d["size"][1], 2 * d["size"][0])
    a, b = d["passes"]
    assert a["ascending"] and not b["ascending"] and 10 < d["cross_deg"] < 30
    for p in (a, b):                                    # each stripe's line passes the jammer within a few sigma
        q, u = np.array(p["point_m"]), np.array(p["dir"])
        assert abs(q[0] * u[1] - q[1] * u[0]) < 4 * d["sigma_m"]
        s0, s1 = np.array(p["stripe"])
        assert np.hypot(*(s1 - s0)) == pytest.approx(d["swath_km"], rel=1e-3)
    assert d["miss_m"] == pytest.approx(np.hypot(*d["found_m"]), abs=0.2)
    e = np.array(d["ellipse_m"]) - d["found_m"]
    ang = np.arctan2(-d["found_m"][1], -d["found_m"][0])           # the jammer seen from the crossing
    rim = e[np.argmin(np.abs(np.angle(np.exp(1j * (np.arctan2(e[:, 1], e[:, 0]) - ang)))))]
    assert np.hypot(*rim) > d["miss_m"]                              # inside its own 95 % ellipse
