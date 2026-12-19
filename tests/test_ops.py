"""The invented coast, the scenario engine and the mission run five ways."""

import json

import numpy as np
import pytest

from ew_toolbox.ops import (
    Engine,
    NoiseJammer,
    RadarSet,
    Sheet,
    Unit,
    cross_bearings,
    gnss_denied_km,
    gnss_footprint,
    gnss_js_db,
    invented,
    mission,
)
from ew_toolbox.ops.coast import OFFSET_M

SEA = Sheet(0.0, 400.0, 0.0, 400.0, np.full((800, 800), -100.0, np.float32))
SEARCH = dict(role="search", band="L", freq_hz=1.3e9, erp_dbw=85.0, bandwidth_hz=1e6, detect_km=170.0, scan_s=10.0, reach_km=380.0)
FIRE = dict(role="fire", band="X", freq_hz=9.0e9, erp_dbw=80.0, bandwidth_hz=5e6, detect_km=75.0, scan_s=1.0, reach_km=110.0, engage_km=70.0)


def still(e, n, alt, steps):
    return np.tile([float(e), float(n), float(alt)], (steps, 1))


def inbound(e, n0, n1, alt, steps):
    return np.c_[np.full(steps, float(e)), np.linspace(n0, n1, steps), np.full(steps, float(alt))]


def first(flags_runs, key):
    return flags_runs[key][0][0] if key in flags_runs else None


def test_the_coast_is_repeatable_and_has_sea_a_range_and_a_pass(tmp_path):
    a, b = invented(), invented()
    assert np.array_equal(a.heights_m, b.heights_m) and not np.array_equal(a.heights_m, invented(seed=3).heights_m)
    z, (w, h) = a.heights_m, a.size
    assert (w, h) == (840, 680) and 0.25 < float((z < 0).mean()) < 0.5 and 2000 < z.max() <= 3000
    crest = lambda e: float(z[:, int(e / a.step)].max())                                  # noqa: E731
    assert crest(252.0) < 700 and crest(180.0) > 1800 and crest(330.0) > 1800             # one way through the range
    e, n = a.high_ground(150.0, 170.0, 5.0)
    assert a.height_m(e, n) == pytest.approx(z[int((a.n1 - n) / a.step), int(e / a.step)], abs=1.0)
    meta = a.bake(str(tmp_path))
    from PIL import Image

    rgb = np.asarray(Image.open(tmp_path / "coast.png").convert("RGB"), dtype=np.int32)
    assert np.abs(rgb[..., 0] * 256 + rgb[..., 1] - OFFSET_M - z).max() <= 0.51                # stored to the nearest metre
    assert meta["window"]["w"] == 840 and json.loads((tmp_path / "coast_geo.json").read_text())["labels"][0]["text"] == "Gulf of Veyra"


def test_line_of_sight_follows_the_curve_of_the_earth_and_the_relief():
    assert not SEA.sees((200, 20, 100), (200, 380, 100))                                  # 360 km apart at 100 m: far below the horizon
    assert SEA.sees((200, 20, 100), (200, 60, 100)) and SEA.sees((200, 20, 9000), (200, 380, 100))
    far = 4.12 * (np.sqrt(100.0) + np.sqrt(100.0))                                        # the usual radio-horizon rule, km
    assert SEA.sees((200, 20, 100), (200, 20 + 0.9 * far, 100)) and not SEA.sees((200, 20, 100), (200, 20 + 1.1 * far, 100))
    coast = invented()
    assert not coast.sees((180, 150, 400), (180, 290, 400)) and coast.sees((180, 150, 9000), (180, 290, 9000))   # the range stands between
    many = coast.sees(np.array([180.0, 40.0, 1500.0]), np.c_[np.full(40, 180.0), np.linspace(20, 320, 40), np.full(40, 400.0)])
    assert many.shape == (40,) and many[0] and not many[-1]
    assert all(bool(many[i]) == coast.sees((180.0, 40.0, 1500.0), (180.0, 20 + i * 300 / 39, 400.0)) for i in (0, 13, 26, 39))


def test_a_search_radar_tracks_at_about_its_reference_range_and_a_jammer_pulls_that_in():
    steps = 1400
    target = Unit("T", "Target", "blue", "striker", inbound(200, 390, 24, 8000, steps), rcs_m2=1.0)
    radar = Unit("R", "Radar", "red", "search", still(200, 20, 30, steps), radar=RadarSet(**SEARCH), link="land")
    post = Unit("C", "Post", "red", "command", still(190, 20, 10, steps))
    behind = Unit("J", "Jammer", "blue", "jammer", still(200, 395, 9000, steps), rcs_m2=20.0, jammer=NoiseJammer(33.0, 300e6, ("L",)))
    aside = Unit("J", "Jammer", "blue", "jammer", still(395, 200, 9000, steps), rcs_m2=20.0, jammer=NoiseJammer(33.0, 300e6, ("L",)))
    rng_at = lambda k: 0.0 if k is None else 370.0 - k * 366.0 / (steps - 1)              # noqa: E731

    def tracked_from(units, **flags):
        return rng_at(first(Engine(SEA, units).run(seed=1, **flags)["track"], "R|T"))

    clear = tracked_from([target, radar, post])
    assert 150 < clear < 215                                                              # 170 km for 1 m^2 at 13 dB; tracks form a little outside it
    in_beam, in_sidelobe = tracked_from([target, radar, post, behind], jam=True), tracked_from([target, radar, post, aside], jam=True)
    assert in_beam < in_sidelobe < clear and in_beam < 0.2 * clear
    assert tracked_from([target, radar, post, aside], jam=True, cancel=True) > 1.5 * in_sidelobe   # a sidelobe canceller wins much of it back
    assert tracked_from([target, radar, post, behind], jam=True, cancel=True) == pytest.approx(in_beam, rel=0.25)   # but nothing against a jammer in the beam


def test_a_cue_from_the_picture_lets_a_battery_lock_sooner_and_farther_out():
    steps = 900
    target = Unit("T", "Target", "blue", "striker", inbound(200, 320, 110, 6000, steps), rcs_m2=3.0)
    units = [target, Unit("R", "Radar", "red", "search", still(200, 60, 30, steps), radar=RadarSet(**SEARCH), link="land"),
             Unit("B", "Battery", "red", "battery", still(200, 100, 15, steps), radar=RadarSet(**FIRE)), Unit("C", "Post", "red", "command", still(190, 60, 10, steps))]
    cued, alone = Engine(SEA, units).run(seed=2), Engine(SEA, units).run(seed=2, net=False)
    assert first(cued["lock"], "B|T") + 60 < first(alone["lock"], "B|T")
    assert cued["summary"]["exposure_s"] > alone["summary"]["exposure_s"] > 0 and not alone["picture"]
    assert any(e["kind"] == "lock" and "cued" in e["text"] for e in cued["events"]) and any("alone" in e["text"] for e in alone["events"])


def duel(emcon=False, decoy=False, gnss=False, rules=None):
    steps = 400
    units = [Unit("E1", "Escort 1", "blue", "escort", inbound(195, 175, 110, 3000, steps), rcs_m2=3.0, esm=True, arms=1),
             Unit("E2", "Escort 2", "blue", "escort", inbound(215, 175, 110, 3000, steps), rcs_m2=3.0, esm=True, arms=0),
             Unit("B", "Battery", "red", "battery", still(200, 100, 15, steps), radar=RadarSet(**FIRE)), Unit("C", "Post", "red", "command", still(190, 60, 10, steps))]
    if decoy:
        units.append(Unit("D", "Decoy", "red", "decoy", still(200.4, 100.3, 8, steps), guards="B"))
    if gnss:
        units.append(Unit("G", "Navigation jammer", "red", "gnss", still(201, 101, 12, steps), erp_dbw=10.0))
    return Engine(SEA, units, rules).run(seed=3, arm=True, emcon=emcon, gnss=gnss)


def test_a_missile_homes_on_a_radar_that_stays_on_and_misses_one_that_goes_dark():
    hit = duel()
    (m,) = hit["missiles"]
    assert m["outcome"] == "homing" and m["kill"] and m["miss_m"] <= 25.0 and hit["summary"]["kills"] == ["B"]
    assert m["t1"] - m["t0"] == pytest.approx(np.hypot(5.0, 75.0 - 65.0 * m["t0"] / 399) / 0.7, abs=3.0)   # range at launch over the missile's speed
    dark = duel(emcon=True)
    (m,) = dark["missiles"]
    assert m["outcome"] == "memory" and not m["kill"] and dark["summary"]["kills"] == []
    assert m["sigma_m"] == pytest.approx(np.hypot(np.radians(0.4) * m["lost"]["left_km"] * 1e3, 10.0), abs=0.1)   # the seeker's last bearing over the range left
    assert [e["kind"] for e in dark["events"] if e["kind"] in ("launch", "alarm", "dark", "miss")] == ["launch", "alarm", "dark", "miss"]
    assert dark["summary"]["off_air_s"]["B"] >= 60.0 and dark["summary"]["exposure_s"] < hit["summary"]["exposure_s"] + 400


def test_a_decoy_takes_the_missile_and_navigation_jamming_widens_the_miss():
    lured = duel(emcon=True, decoy=True)
    (m,) = lured["missiles"]
    assert m["outcome"] == "decoy" and lured["summary"]["kills"] == ["D"] and "B" not in lured["dead_at"]
    clean, denied = duel(emcon=True)["missiles"][0], duel(emcon=True, gnss=True)["missiles"][0]
    assert denied["denied_s"] > 20 and clean["denied_s"] == 0
    assert denied["sigma_m"] == pytest.approx(np.hypot(np.radians(0.4) * denied["lost"]["left_km"] * 1e3, np.hypot(10.0, 1.5 * denied["denied_s"])), abs=0.1)
    assert denied["sigma_m"] > clean["sigma_m"]


def test_navigation_jamming_budget_and_crossed_bearings():
    r = gnss_denied_km(10.0, 40.0)
    assert r == pytest.approx(40.3, abs=0.2) and float(gnss_js_db(10.0, r)) == pytest.approx(40.0, abs=1e-6)
    assert gnss_denied_km(30.0, 40.0) == pytest.approx(10 * r) and gnss_denied_km(10.0, 65.0) == pytest.approx(r / 10 ** 1.25)   # an anti-jam antenna worth 25 dB
    open_sea = gnss_footprint(SEA, (200.0, 200.0, 12.0), 10.0)                            # over open water the whole circle is denied
    assert (open_sea > 0).sum() * 1.0 == pytest.approx(np.pi * r ** 2, rel=0.02) and open_sea.max() > 30
    coast = invented()
    shadowed = gnss_footprint(coast, (259.0, 289.0, float(coast.ground_m(259.0, 289.0)) + 12.0), 10.0)
    assert 0.2 * np.pi * r ** 2 < (shadowed > 0).sum() < 0.95 * np.pi * r ** 2             # relief takes a bite out of it
    sites, emitter = np.array([[0.0, 0.0], [14.0, 2.0], [5.0, -9.0]]), np.array([40.0, 55.0])
    brg = np.degrees(np.arctan2(emitter[0] - sites[:, 0], emitter[1] - sites[:, 1]))
    assert np.allclose(cross_bearings(sites, brg), emitter) and np.allclose(cross_bearings(sites[:2], brg[:2]), emitter)


def test_the_mission_runs_five_ways_and_each_step_does_what_it_should():
    coast = invented()
    d = mission(coast)
    v = d["variants"]
    assert d.pop("images")["ops_gnss.png"].shape == (340, 420) and 0 < d["rules"]["gnss_shadow_pct"] < 80
    assert d["order"] == ["alone", "masked", "jammed", "sead", "protected"] and json.loads(json.dumps(d))["id"] == "ops"
    ex = {k: v[k]["summary"]["exposure_s"] for k in v}
    warn = {k: v[k]["summary"]["warning_s"] for k in v}
    assert ex["alone"] > 3 * ex["masked"] > 0                       # the relief hides a low package from the batteries
    assert warn["jammed"] < 0.5 * warn["masked"]                    # jamming the search radars costs the defender most of its warning
    assert warn["protected"] > 2 * warn["jammed"]                   # and sidelobe cancellers win it back
    assert v["sead"]["summary"]["kills"] and ex["sead"] < 0.3 * ex["jammed"]
    p = v["protected"]
    assert p["summary"]["missiles"] > v["sead"]["summary"]["missiles"] and any(m["outcome"] == "decoy" for m in p["missiles"])
    assert sum(p["summary"]["off_air_s"].values()) > 60 and ex["protected"] < ex["jammed"]          # going dark is suppression too
    assert any(mode == 2 for _, _, mode in p["link"]["A"]) and all(mode == 3 for _, _, mode in p["link"]["R2"])  # the aircraft by radio; the radar beyond the range through the satellite
    by = {u["id"]: u for u in d["units"]}
    for b in ("B1", "B2"):                                           # the batteries stand guard over the command post
        assert np.hypot(by[b]["e"] - by["C"]["e"], by[b]["n"] - by["C"]["n"]) < by[b]["radar"]["engage_km"]
    floors = np.array(by["B1"]["floors"]["km"])                      # what a battery on the plain cannot see under: least over open ground, most behind the range
    assert floors.shape == (72, 8) and by["B1"]["floors"]["rings_km"][-1] == 70.0 and floors[:, -1].max() > 2 * floors[:, -1].min() > 0
    quiet, loud = v["masked"], v["jammed"]
    assert min(quiet["cover"]["R1"]) == max(quiet["cover"]["R1"]) == 170.0 and quiet["notch"]["R1"] == quiet["cover"]["R1"]
    assert loud["jam_s"] == [60.0, 2610.0] and quiet["jam_s"] is None
    assert loud["cover"]["R1"][0] == loud["cover"]["R1"][-1] == 170.0 and loud["cover"]["R1"][20] < 60.0   # full reach until the noise comes on, and again once it stops
    assert [e["t"] for e in loud["events"] if e["kind"] == "jam"] == [60.0, 2610.0]
    heard = [(c, n) for c, n in zip(loud["cover"]["R1"], loud["notch"]["R1"]) if c < 169.0]
    assert heard and all(n < 0.5 * c for c, n in heard)              # toward the jammer no sidelobe protects it
    assert np.median([c for c, _ in heard]) < np.median([c for c in p["cover"]["R1"] if c < 169.0])   # the cancellers give reach back
    for u in d["units"]:
        if not u["flies"]:
            assert coast.height_m(u["e"], u["n"]) > 0 and u["alt"] * 1e3 >= coast.height_m(u["e"], u["n"])     # every site stands on land
    for route in d["routes"].values():
        for uid, path in route.items():
            e, n, alt = np.array(path["e"]), np.array(path["n"]), np.array(path["alt"]) * 1e3
            assert e.min() > 0 and e.max() < 420 and n.min() > 0 and n.max() < 340 and np.all(alt >= coast.ground_m(e, n) + 90), uid
    assert mission(coast)["variants"]["protected"]["events"] == p["events"]                          # the same seed, the same story


def test_ops_mission_command_prints_the_five_runs(monkeypatch, capsys):
    import sys

    from ew_toolbox.cli import main

    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "ops-mission", "--run", "sead"])
    main()
    text = capsys.readouterr().out
    assert all(label in text for label in ("Alone, at height", "With jamming", "Against a protected defender")) and "Battery 2" in text
    assert "fires an anti-radiation missile" in text and "reaches the command post" not in text      # the log leaves the link's comings and goings out


def test_the_floor_of_a_radars_view():
    flat = SEA.floors(200.0, 200.0, 30.0, 170.0, bearings=8, rings=4)
    floor = np.array(flat["km"])
    horizon = np.sqrt(2 * 4 / 3 * 6371.0 * 0.03)                     # km to the horizon from a 30 m mast
    assert flat["rings_km"] == [42.5, 85.0, 127.5, 170.0] and np.allclose(floor, floor[0])
    assert floor[0] == pytest.approx((np.array(flat["rings_km"]) - horizon) ** 2 / (2 * 4 / 3 * 6371.0), abs=0.011)   # over the sea only the Earth's curve hides anything
    z = np.full((800, 800), -100.0, np.float32)
    z[:, 480:484] = 1500.0                                           # a wall of hills 40 km to the east
    ridge = np.array(Sheet(0.0, 400.0, 0.0, 400.0, z).floors(200.0, 200.0, 30.0, 170.0, bearings=8, rings=4)["km"])
    assert ridge[2, 0] > 1.4 and ridge[2, -1] > 5.0                  # east: nothing below the line that grazes the ridge
    assert np.allclose(ridge[6], floor[6])                           # west: as over open sea
