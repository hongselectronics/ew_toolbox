"""The invented coast, the scenario engine and the mission run six ways."""

import json

import numpy as np
import pytest

from ew_toolbox.ops import (
    VARIANTS,
    Engine,
    LinkJammer,
    NoiseJammer,
    RadarSet,
    Rules,
    Sheet,
    Unit,
    cross_bearings,
    gnss_denied_km,
    gnss_footprint,
    gnss_js_db,
    invented,
    mission,
    spread,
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
    agile = tracked_from([target, radar, post, behind], jam=True, agile=True)                # hopping makes the jammer cover ten times the band: 10 dB, in the beam too
    assert 1.5 * in_beam < agile < 3.0 * in_beam < clear                                     # range goes as the fourth root: about 1.8 times, and tracks form a scan at a time


def test_a_cue_from_the_picture_lets_a_battery_lock_sooner_and_farther_out():
    steps = 900
    target = Unit("T", "Target", "blue", "striker", inbound(200, 320, 110, 6000, steps), rcs_m2=3.0)
    units = [target, Unit("R", "Radar", "red", "search", still(200, 60, 30, steps), radar=RadarSet(**SEARCH), link="land"),
             Unit("B", "Battery", "red", "battery", still(200, 100, 15, steps), radar=RadarSet(**FIRE)), Unit("C", "Post", "red", "command", still(190, 60, 10, steps))]
    cued, alone = Engine(SEA, units).run(seed=2), Engine(SEA, units).run(seed=2, net=False)
    assert first(cued["lock"], "B|T") + 60 < first(alone["lock"], "B|T")
    assert cued["summary"]["exposure_s"] > alone["summary"]["exposure_s"] > 0 and not alone["picture"]
    assert any(e["kind"] == "lock" and "cued" in e["text"] for e in cued["events"]) and any("alone" in e["text"] for e in alone["events"])


def test_link_jamming_cuts_a_sensor_off_until_it_is_close_or_its_link_hops():
    steps = 900

    def net(flags=None, **jammer):
        units = [Unit("T", "Target", "blue", "striker", inbound(200, 320, 110, 6000, steps), rcs_m2=3.0),
                 Unit("A", "Early-warning aircraft", "red", "aew", inbound(200, 20, 96, 5000, steps), rcs_m2=40.0, radar=RadarSet(**SEARCH), link="radio"),   # it flies toward the command post
                 Unit("C", "Post", "red", "command", still(200, 100, 10, steps)), Unit("B", "Battery", "red", "battery", still(205, 100, 15, steps), radar=RadarSet(**FIRE)),
                 Unit("J", "Jammer", "blue", "jammer", still(200, 360, 9000, steps), rcs_m2=20.0, linkjam=LinkJammer(on_s=30.0, **jammer))]
        return Engine(SEA, units).run(seed=2, **(flags or {}))

    lock = lambda r: next(e for e in r["events"] if e["kind"] == "lock")                       # noqa: E731
    clear, cut = net(), net({"linkjam": True})
    assert clear["link"]["A"] == [[20, 900, 2], [0, 20, 3]] and clear["linkjam_s"] is None and clear["link_js"] == {}     # by radio once the link has held 20 s; the relay until then
    js = np.array(cut["link_js"]["A"], dtype=float)                                              # nothing until the jammer comes on
    rs = np.hypot(100.0 - np.linspace(20, 96, steps)[::4], 5.0 - 0.01)                           # the aircraft's range from the post, and the jammer's 260 km
    assert np.isnan(js[:8].astype(float)).all() and np.allclose(js[8:].astype(float), (33.0 - 17.0 - 20 * np.log10(np.hypot(260.0, 9.0 - 0.01) / rs))[8:], atol=0.06)
    a = cut["link"]["A"][1][0]
    assert cut["link"]["A"] == [[20, 30, 2], [a, 900, 2], [0, 20, 3], [30, a, 4]] and cut["uplink_js_db"] == 5.0 and cut["linkjam_s"] == [30.0, 899.0]   # cut off, radio and relay both, until its radio burns through
    assert js[a // 4 - 1] > -10.0 >= js[a // 4 + 1] and 12.0 < rs[a // 4] < 14.0                   # which is where jamming falls 10 dB under its signal: 13 km out
    assert cut["track"]["A|T"] == clear["track"]["A|T"] and clear["picture"]["T"][0][0] < 200     # it sees as well as ever,
    assert cut["picture"]["T"] == [[a, 900]] and cut["summary"]["first_seen_s"] == float(a)     # and nobody hears of it until then
    assert [e["kind"] for e in cut["events"] if e["kind"] in ("linkjam", "cut", "link")] == ["link", "linkjam", "cut", "link"]
    assert "cued" in lock(clear)["text"] and "alone" in lock(cut)["text"] and lock(cut)["t"] > lock(clear)["t"] + 200    # the battery finds it alone, minutes later
    at_lock = lambda r: 320.0 - lock(r)["t"] * 210.0 / (steps - 1) - 100.0                    # noqa: E731
    assert at_lock(clear) > 2 * at_lock(cut) > 60                                               # and at less than half the range
    relay = net({"linkjam": True}, uplink_dbw=None)                                             # a jammer that cannot reach the satellite: the relay carries it
    assert relay["link"]["A"] == [[20, 30, 2], [a, 900, 2], [0, 20, 3], [30, a, 3]] and relay["picture"]["T"] == clear["picture"]["T"] and relay["uplink_js_db"] is None
    hop = net({"linkjam": True, "hop": True})                                                   # 25 dB of hopping: jamming may now be 15 dB over the signal
    assert hop["link"]["A"] == clear["link"]["A"] and 5.0 < max(x for x in hop["link_js"]["A"] if x is not None) < 15.0 and lock(hop)["t"] == lock(clear)["t"]


def duel(emcon=False, decoy=False, gnss=False, rules=None, sams=0):
    steps = 400
    units = [Unit("E1", "Escort 1", "blue", "escort", inbound(195, 175, 110, 3000, steps), rcs_m2=3.0, esm=True, arms=1),
             Unit("E2", "Escort 2", "blue", "escort", inbound(215, 175, 110, 3000, steps), rcs_m2=3.0, esm=True, arms=0),
             Unit("B", "Battery", "red", "battery", still(200, 100, 15, steps), radar=RadarSet(**FIRE), sams=sams), Unit("C", "Post", "red", "command", still(190, 60, 10, steps))]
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


def shots(seed=1, sams=4, towed=0, chaff=0, **flags):
    steps = 300
    units = [Unit("T", "Target", "blue", "striker", inbound(200, 200, 120, 3000, steps), rcs_m2=3.0, towed=towed, chaff=chaff),
             Unit("B", "Battery", "red", "battery", still(200, 100, 15, steps), radar=RadarSet(**FIRE), sams=sams)]
    return Engine(SEA, units).run(seed=seed, net=False, **flags)


def test_a_battery_fires_on_a_lock_it_has_held_and_one_missile_at_a_time():
    runs = [shots(seed=i) for i in range(30)]
    r = next(x for x in runs if x["missiles"][0]["kill"])
    (m,) = r["missiles"]                                              # the aircraft is down, so nothing more is fired
    lock = first(r["lock"], "B|T")
    assert m["kind"] == "sam" and m["t0"] == lock + 8.0               # held for eight seconds inside the envelope
    gap0 = 100.0 - m["t0"] * 80.0 / 299                               # km between them at the shot
    assert m["t1"] - m["t0"] == pytest.approx(gap0 / (1.0 + 80.0 / 299), abs=2.0)        # the missile at 1 km/s and the aircraft closing
    assert m["outcome"] == "guided" and m["miss_m"] <= 15.0 and r["dead_at"] == {"T": m["t1"]} and r["summary"]["lost"] == ["T"]
    assert r["lock"]["B|T"] == [[lock, int(m["t1"]) + 1]] and r["summary"]["exposure_s"] == pytest.approx(m["t1"] - lock, abs=1.0)   # the lock and the exposure end with the aircraft
    assert [e["kind"] for e in r["events"]] == ["lock", "fire", "down", "break"] and r["summary"]["sams"] == 1 and r["summary"]["missiles"] == 0
    kills = sum(x["missiles"][0]["kill"] for x in runs)
    assert 19 <= kills <= 29                                          # a miss spread of 8 m against 15 m: about five in six
    spared = next(x for x in runs if not x["missiles"][0]["kill"])
    a, b = spared["missiles"][:2]
    assert a["miss_m"] > 15.0 and b["t0"] > a["t1"] and b["t0"] - a["t0"] >= 12.0        # the next one only when the first is down, and no sooner than the reload
    assert shots(shoot=False)["summary"]["sams"] == 0 and shots(sams=0)["missiles"] == []
    assert len(spared["missiles"]) > 1 and len(shots(seed=runs.index(spared), sams=1)["missiles"]) == 1   # it fires what it has


def test_a_towed_decoy_takes_the_first_missile_and_chaff_widens_the_next():
    r = shots(seed=1, cm=True, towed=1, chaff=1)
    a, b = r["missiles"][:2]
    assert a["outcome"] == "towed" and not a["kill"] and a["miss_m"] is None
    assert b["outcome"] == "chaff" and b["sigma_m"] == 24.0           # three times the spread
    assert [e["kind"] for e in r["events"]][:4] == ["lock", "fire", "towed", "fire"]
    plain = shots(seed=1, towed=1, chaff=1)["missiles"][0]            # carried but not used: the run has no countermeasures
    assert plain["outcome"] == "guided" and plain["sigma_m"] == 8.0
    with_chaff = sum(shots(seed=i, cm=True, chaff=1)["missiles"][0]["kill"] for i in range(30))
    assert with_chaff <= 11                                           # 24 m against 15 m: about one in six
    third = [shots(seed=i, cm=True, towed=1, chaff=1)["missiles"] for i in range(30)]
    assert all(m[2]["outcome"] in ("guided", "flying") for m in third if len(m) > 2)     # once both are spent the aircraft has nothing left


def test_a_battery_that_goes_dark_or_is_destroyed_loses_the_missile_it_was_guiding():
    both = duel(sams=4)                                               # as fast as they are, the battery's missiles arrive first: both escorts are down,
    assert both["summary"]["lost"] == ["E1", "E2"] and both["summary"]["kills"] == ["B"]     # and the missile one of them fired still finds the radar
    hit = duel(sams=4, rules=Rules(sam_speed_kms=0.4))                # a slow missile, so that the escort's lands while it is still flying
    arm = next(m for m in hit["missiles"] if m["kind"] == "arm")
    up = [m for m in hit["missiles"] if m["kind"] == "sam"]
    assert arm["kill"] and hit["summary"]["kills"] == ["B"] and hit["summary"]["lost"] == [] and hit["summary"]["sams"] == len(up) == 2
    assert all(m["outcome"] == "unguided" and not m["kill"] and m["t0"] < arm["t1"] < m["t1"] for m in up)     # destroyed, it guides nothing
    assert [e["kind"] for e in hit["events"]][-3:] == ["kill", "wide", "wide"]
    dark = duel(emcon=True, sams=4, rules=Rules(sam_after_s=2.0))     # quick enough on the trigger to fire before it goes dark
    went = next(e["t"] for e in dark["events"] if e["kind"] == "dark")
    first_shot = next(m for m in dark["missiles"] if m["kind"] == "sam")
    assert first_shot["t0"] < went < first_shot["t1"] and first_shot["outcome"] == "unguided"
    later = [m["t0"] for m in dark["missiles"] if m["kind"] == "sam"][1:]
    assert later and min(later) >= went + 60.0                        # dark, it does not fire; back on the air, it does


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


def test_the_mission_runs_six_ways_and_each_step_does_what_it_should():
    coast = invented()
    d = mission(coast)
    v = d["variants"]
    assert d.pop("images")["ops_gnss.png"].shape == (340, 420) and 0 < d["rules"]["gnss_shadow_pct"] < 80
    assert d["order"] == ["alone", "masked", "jammed", "cut", "sead", "protected"] and json.loads(json.dumps(d))["id"] == "ops"
    ex = {k: v[k]["summary"]["exposure_s"] for k in v}
    warn = {k: v[k]["summary"]["warning_s"] for k in v}
    home, over = {k: v[k]["summary"]["home"] for k in v}, {k: v[k]["summary"]["arrived"] for k in v}
    shot = lambda key: [m["outcome"] for m in v[key]["missiles"] if m["kind"] == "sam"]            # noqa: E731
    assert home["alone"] == over["alone"] == 0 and len(v["alone"]["summary"]["lost"]) == 6          # at height nothing breaks a lock
    assert 0 < home["masked"] < home["jammed"] <= home["cut"] < home["sead"] == 6 and over["masked"] < over["jammed"] == 4   # the relief, then the decoys, then the escorts' missiles
    assert not {"towed", "chaff"} & set(shot("masked")) and {"towed", "chaff"} <= set(shot("jammed"))
    assert "unguided" in shot("masked")                             # low, the relief breaks a lock with a missile in the air
    assert v["sead"]["summary"]["sams"] < v["jammed"]["summary"]["sams"] and v["sead"]["summary"]["lost"] == []   # a destroyed battery fires no more
    for run in v.values():
        for uid in run["summary"]["lost"]:                          # nothing holds an aircraft that is down, and it is counted once
            assert all(b <= run["dead_at"][uid] + 1 for key, spans in run["lock"].items() if key.endswith("|" + uid) for _, b in spans)
        assert run["summary"]["home"] == 6 - len(run["summary"]["lost"]) and run["summary"]["sams"] <= 16
    assert warn["jammed"] < 0.5 * warn["masked"]                    # jamming the search radars costs the defender most of its warning
    assert warn["protected"] > 2 * warn["jammed"]                   # and sidelobe cancellers win it back
    assert v["sead"]["summary"]["kills"] and ex["sead"] < 0.3 * ex["jammed"]
    links, first_lock = v["cut"], lambda run: next(e for e in run["events"] if e["kind"] == "lock")           # noqa: E731
    assert warn["cut"] is None and warn["sead"] is None and set(links["picture"]) <= {"J"}            # with the links jammed the command post never sees the package
    assert links["linkjam_s"] == [60.0, 2610.0] and links["uplink_js_db"] == 5.0 and v["jammed"]["linkjam_s"] is None
    assert [mode for a, b, mode in links["link"]["R2"] if a <= 1000 < b] == [4]                       # the radar beyond the range: its relay's uplink is jammed
    through = [(a, b) for a, b, mode in links["link"]["A"] if mode == 2 and a > 60 and b < 2610]
    post, orbit = next(u for u in d["units"] if u["id"] == "C"), d["routes"]["masked"]["A"]
    flight = np.c_[orbit["e"], orbit["n"], orbit["alt"]]             # where the early-warning aircraft is, every other second
    for a, b in through:                                             # its radio gets through only while it is near the command post
        assert np.linalg.norm(flight[a // 2:b // 2] - [post["e"], post["n"], post["alt"]], axis=1).max() < 16.0
    assert through and "alone" in first_lock(links)["text"] and "cued" in first_lock(v["jammed"])["text"] and first_lock(links)["t"] > first_lock(v["jammed"])["t"]
    assert ex["cut"] < 0.8 * ex["jammed"]                           # alone, the batteries hold aircraft under lock for less time
    p = v["protected"]
    assert p["flags"]["hop"] and all(mode != 4 for runs in p["link"].values() for _, _, mode in runs) and warn["protected"] > 600   # links that hop get through
    assert p["summary"]["missiles"] > v["sead"]["summary"]["missiles"] and any(m["outcome"] == "decoy" for m in p["missiles"])
    assert sum(p["summary"]["off_air_s"].values()) > 60 and ex["protected"] < ex["jammed"]          # going dark is suppression too
    assert shot("protected").count("unguided") >= 3 and home["protected"] < home["sead"]             # dark, a battery drops its own missiles; back on the air, it shoots again
    assert any(mode == 2 for _, _, mode in p["link"]["A"]) and all(mode == 3 for _, _, mode in p["link"]["R2"])  # the aircraft by radio; the radar beyond the range through the satellite
    by = {u["id"]: u for u in d["units"]}
    assert by["B1"]["sams"] == 8 and by["S1"]["towed"] == 1 and by["E2"]["chaff"] == 2 and d["rules"]["sam_lethal_m"] == 15.0
    assert by["J"]["linkjam"] == {"erp_dbw": 33.0, "uplink_dbw": 50.0} and by["A"]["link"] == "radio" and by["R1"]["link"] == "land" and by["B1"]["radar"]["alone_s"] == 45.0
    assert d["rules"]["link_need_db"] == 10.0 and d["rules"]["hop_db"] == 25.0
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


def test_played_many_times_a_run_has_a_mean_and_a_range():
    coast = invented()
    two = spread(coast, seeds=3, variants={key: VARIANTS[key] for key in ("alone", "sead")})
    assert list(two) == ["alone", "sead"] and two["sead"]["label"] == "With missiles" and two["alone"]["plays"] == 3
    assert two["alone"]["plays_with_battery_loss"] == 0 and two["sead"]["plays_with_battery_loss"] == 3
    assert two["alone"]["home"] == {"mean": 0.0, "min": 0.0, "max": 0.0} and two["alone"]["arrived"]["max"] == 0.0     # at height, whatever the dice
    home = two["sead"]["home"]
    assert home["min"] <= home["mean"] <= home["max"] <= 6.0 and home["mean"] > 5.0 and two["sead"]["sams"]["mean"] < two["alone"]["sams"]["mean"]
    assert spread(coast, seeds=1, variants={"sead": VARIANTS["sead"]})["sead"]["exposure_s"]["mean"] > 0


def test_battery_loss_counts_plays_and_excludes_decoys(monkeypatch):
    outcomes = [{"D2": 10, "S1": 12}, {"B1": 15, "B2": 20}, {}]

    def replay(self, seed, **flags):
        return {"dead_at": outcomes[seed], "summary": {"sams": 0, "exposure_s": 0}}

    monkeypatch.setattr(Engine, "run", replay)
    stats = spread(seeds=len(outcomes), variants={"protected": VARIANTS["protected"]})["protected"]
    assert stats["plays_with_battery_loss"] == 1 and stats["plays"] == 3


def test_ops_mission_command_prints_the_six_runs(monkeypatch, capsys):
    import sys

    from ew_toolbox.cli import main

    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "ops-mission", "--run", "sead"])
    main()
    text = capsys.readouterr().out
    assert all(label in text for label in ("Alone, at height", "With jamming", "Against a protected defender")) and "Battery 2" in text
    assert "fires an anti-radiation missile" in text and "reaches the command post" not in text      # the log leaves the link's comings and goings out
    assert "come home" in text and "6 of 6" in text and "0 of 4" in text and "takes Escort 1's towed decoy" in text
    assert "With the links jammed" in text and "none" in text and "is cut off from the command post" in text and "played" not in text
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "ops-mission", "--plays", "1"])
    main()
    text = capsys.readouterr().out
    assert "Each run played 1 times" in text and "0.0 (0 to 0)" in text
    assert "plays losing a battery" in text and "1/1 (100%)" in text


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
