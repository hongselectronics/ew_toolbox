import json
import os
import threading
import urllib.request

import numpy as np
import pytest

from ew_toolbox.cmo import LiveScene, emitter_params, parse, read_inst, sensor_class
from ew_toolbox.cmo.bridge import LUA_DIR, install, watch
from ew_toolbox.cmo.demo import snapshot_lines
from ew_toolbox.specan import View

# what ewtb_snap.lua wrote against a stand-in for the game (names cleaned of commas and semicolons)
SAMPLE = ("EWTB2;1447305311;USN;U,g1,USN,DDG  51,Ship,26.10000,56.20000,0.0,330.0,20.0;S,g1,5276,2201,2001,165.0,SPG 62;"
          "U,r1,Iran,Radar (Tin Shield),Facility,27.40000,56.20000,20.0,0.0,0.0;S,r1,4007,2002,2001,190.0,Tin Shield A [5N59];"
          "E,c1,Radar (Tin Shield A [5N59]),Fixed Facility,27.41000,56.21000,20.0,4007,2002,4.0,Tin Shield A [5N59],r1")


def test_parse_reads_units_sensors_and_emissions():
    s = parse(SAMPLE)
    assert s.time == 1447305311 and s.player == "USN" and set(s.units) == {"g1", "r1"}
    assert s.units["r1"].sensors == [(4007, 2002, 2001, 190.0, "Tin Shield A [5N59]")]
    e = s.emissions[0]
    assert (e.dbid, e.age_s, e.actual, e.emitter) == (4007, 4.0, "r1", "Tin Shield A [5N59]")
    with pytest.raises(ValueError):
        parse("EWTB1;123;abc")


def test_read_inst_takes_the_comments_field(tmp_path):
    p = tmp_path / "ewtb_live.inst"
    p.write_text(json.dumps({"DB_ID": 1, "MemberRecords": [], "Name": "EWTB live", "Comments": SAMPLE}), encoding="utf-8")
    assert read_inst(str(p)).units["g1"].name == "DDG  51"
    p.write_text(json.dumps({"Comments": "not ours"}), encoding="utf-8")
    assert read_inst(str(p)) is None
    p.write_text("{ half written", encoding="utf-8")
    assert read_inst(str(p)) is None


def test_watch_yields_each_new_snapshot_once(tmp_path):
    p = tmp_path / "ewtb_live.inst"
    lines = snapshot_lines(duration_s=6.0)
    writes = iter(lines + [lines[-1]])                                # the last one written twice: one snapshot
    state = {"n": 0}

    def sleep(_):
        try:
            text = next(writes)
        except StopIteration:
            state["done"] = True
            return
        p.write_text(json.dumps({"Comments": text}), encoding="utf-8")
        st = os.stat(p)
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000 * (state["n"] + 1)))
        state["n"] += 1

    got = list(watch(str(p), stop=lambda: state.get("done"), sleep=sleep))
    assert [s.time for s in got] == [parse(ln).time for ln in lines]


def test_generic_emitters_are_stable_and_by_class():
    assert sensor_class(2028, 30) == "nav" and sensor_class(2201, 40) == "fire" and sensor_class(2103, 110) == "acq"
    assert sensor_class(2002, 190) == "search" and sensor_class(2001, 20) == "nav"
    a, b = emitter_params(4007, 2002, 190.0), emitter_params(4007, 2002, 190.0)
    assert a == b                                                      # the same type is always on the same frequency
    assert 1.215e9 <= a["f_hz"] <= 3.1e9 and a["f_hz"] % 1e6 == 0
    assert 8.5e9 <= emitter_params(5276, 2201, 165.0)["f_hz"] <= 9.9e9
    assert emitter_params(1, 2028, 20.0)["erp_dbw"] < emitter_params(2, 2002, 200.0)["erp_dbw"]


def test_live_scene_feeds_the_analyzer():
    live = LiveScene()
    for ln in snapshot_lines():
        live.add(parse(ln))
    s = live.scene()
    json.dumps(s)
    on = s["variants"]["live"]["on"]
    assert on["red-sam-1-7003"] == [[300.0, 480.0]] and on["red-site-1-7002"][0][0] == 120.0
    assert s["variants"]["live"]["heard"] == {"red-site-1-7001": 1.0}
    assert {r["name"] for r in s["receivers"]} == {"Patrol aircraft", "Blue ship 1", "Blue ship 2"}
    assert s["receivers"][0]["name"] == "Patrol aircraft"                # aircraft first
    ship = next(r for r in s["receivers"] if r["id"] == "blue-ship-0")
    assert ship["blank"] == ["blue-ship-0-9001"]                         # a receiver is blanked to its own radar
    fire = next(e for e in s["emitters"] if e["id"] == "red-sam-1-7003")
    assert fire["ant"] == {"type": "toward", "toward": "blue-air-1", "beam_deg": 1.5, "floor_db": -30.0}
    v = View(s, "live", "blue-air-1")
    em = next(e for e in v.emitters if e["id"] == "red-sam-1-7003")
    p = v.received_dbm(em, np.array([290.0, 350.0, 500.0]))
    assert np.isneginf(p[0]) and np.isneginf(p[2])
    d = float(v.distance_km("red-sam-1", "blue-air-1", 350.0))
    assert p[1] == pytest.approx(fire["erp_dbw"] + 30 - (32.45 + 20 * np.log10(fire["f_hz"] / 1e6) + 20 * np.log10(d)), abs=0.01)


def test_window_drops_old_snapshots_and_far_paths_lose_over_the_horizon():
    live = LiveScene(window_s=100.0)
    for ln in snapshot_lines(duration_s=300.0):
        live.add(parse(ln))
    assert min(live.snaps) >= max(live.snaps) - 100.0
    s = live.scene()
    assert s["first"] >= s["duration"] - 100.0 - 1e-9
    v = View(s, "live", "blue-ship-0")                                    # the ship is far beyond the island's horizon
    em = next(e for e in v.emitters if e["id"] == "red-site-1-7002")
    assert v.loss[em["id"]].max() > 10.0


def test_server_publishes_the_scene(tmp_path):
    from http.server import ThreadingHTTPServer

    from ew_toolbox.cmo.server import _State, feed, handler

    (tmp_path / "specan").mkdir()
    (tmp_path / "specan" / "index.html").write_text("<!doctype html><title>x</title>")
    state, live = _State(), LiveScene()
    feed((parse(ln) for ln in snapshot_lines(duration_s=10.0)), live, state, log=lambda *a: None)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler(state, str(tmp_path)))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        port = httpd.server_address[1]
        scene = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/specan/live.json").read())
        assert scene["live"] and scene["duration"] == 10.0
        assert b"<title>x</title>" in urllib.request.urlopen(f"http://127.0.0.1:{port}/specan/index.html").read()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_install_copies_the_lua_scripts(tmp_path):
    out = install(str(tmp_path))
    assert sorted(os.path.basename(p) for p in out) == ["ewtb_install.lua", "ewtb_snap.lua", "ewtb_uninstall.lua"]
    snap = open(os.path.join(LUA_DIR, "ewtb_snap.lua"), encoding="utf-8").read()
    assert "ScenEdit_ExportInst" in snap and "io." not in snap and "os." not in snap    # nothing the Steam edition blocks


def test_lua_bridge_writes_what_parse_reads():
    lupa = pytest.importorskip("lupa")
    L = lupa.LuaRuntime()
    L.execute('''
T = 1447305311
function ScenEdit_CurrentTime() return T end
function ScenEdit_PlayerSide() return "USN" end
function VP_GetSides() return {{name="USN"},{name="Iran"}} end
local U = {USN={{guid="g-grp",type="Group",name="TF"},
                {guid="g1",type="Ship",name="DDG, 51",latitude=26.1,longitude=56.2,altitude=0,heading=330,speed=20,
                 sensors={{sensor_isactive=true,sensor_dbid=5276,sensor_role=2201,sensor_type=2001,sensor_maxrange=165,sensor_name="SPG;62"},
                          {sensor_isactive=false,sensor_dbid=1}}}},
           Iran={{guid="r1",type="Facility",name="Radar (Tin Shield)",latitude=27.4,longitude=56.2,altitude=20,heading=0,speed=0,
                  sensors={{sensor_isactive=true,sensor_dbid=4007,sensor_role=2002,sensor_type=2001,sensor_maxrange=190,sensor_name="Tin Shield A [5N59]"}}},
                 {guid="r2",type="Facility",name="Quiet",latitude=27,longitude=56,sensors={{sensor_isactive=false}}}}}
function VP_GetSide(t) local l={} for _,u in ipairs(U[t.side]) do l[#l+1]={guid=u.guid} end return {units=l} end
function ScenEdit_GetUnit(t) for _,s in pairs(U) do for _,u in ipairs(s) do if u.guid==t.guid then return u end end end end
function ScenEdit_GetContacts(s) return {{guid="c1",name="Radar (Tin Shield A [5N59])",type="Fixed Facility",latitude=27.41,longitude=56.21,altitude=20,
  actualunitid="r1",emissions={{age=4,sensor_dbid=4007,sensor_role=2002,name="Tin Shield A [5N59]"}}},
  {guid="c2",name="old",latitude=1,longitude=2,emissions={{age=9999}}}} end
function ScenEdit_ExportInst(s,u,f) EXPORTED=f.comment; FILE=f.filename; ANCHOR=u[1]; return 1 end
''')
    L.execute(open(os.path.join(LUA_DIR, "ewtb_snap.lua"), encoding="utf-8").read())
    assert L.eval("FILE") == "ewtb_live.inst" and L.eval("ANCHOR") == "g1"
    assert parse(L.eval("EXPORTED")) == parse(SAMPLE)
    L.execute("T = T + 1")
    L.execute(open(os.path.join(LUA_DIR, "ewtb_snap.lua"), encoding="utf-8").read())
    assert L.eval("EWTB_COUNT") == 1                                      # rate-limited to one snapshot every 2 s


def _fake_db(path, rows, bands=()):
    import sqlite3

    from ew_toolbox.cmo.db import COLUMNS

    cols = [c.strip() for c in COLUMNS.split(",")]
    con = sqlite3.connect(path)
    con.execute(f"CREATE TABLE DataSensor ({', '.join(cols)})")
    con.execute("CREATE TABLE DataSensorFrequencySearchAndTrack (ID, Frequency)")
    con.execute("CREATE TABLE DataSensorFrequencyIlluminate (ID, Frequency)")
    for r in rows:
        con.execute(f"INSERT INTO DataSensor ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", [r.get(c, 0) for c in cols])
    for table, dbid, code in bands:
        con.execute(f"INSERT INTO {table} VALUES (?, ?)", (dbid, code))
    con.commit()
    con.close()
    return str(path)


# made-up sensors with the database's columns and units (W, microseconds, Hz, degrees, kHz)
FAKE = [dict(ID=7001, Name="Search radar R", Type=2001, Role=2002, ScanInterval=6, FrequencyLower=2.9e9, FrequencyUpper=3.1e9,
             RadarHorizontalBeamwidth=2.0, RadarVerticalBeamwidth=2.0, RadarPeakPower=400e3, RadarPulseWidth=1.5, RadarPRF=400),
        dict(ID=7002, Name="Surface radar R", Type=2001, Role=2028, ScanInterval=3, RadarHorizontalBeamwidth=1.0, RadarVerticalBeamwidth=20.0,
             RadarPeakPower=25e3, RadarPulseWidth=0.5, RadarPRF=1000),                                 # no frequency: only a band
        dict(ID=7003, Name="Fire control R", Type=2001, Role=2201, ScanInterval=1, RadarHorizontalBeamwidthIlluminate=1.0,
             RadarVerticalBeamwidthIlluminate=1.0, RadarPeakPowerIlluminate=5e3, RadarPulseWidthIlluminate=1000, RadarPRFIlluminate=10000),
        dict(ID=7004, Name="Jammer R", Type=3002, Role=4001, FrequencyLower=8e9, FrequencyUpper=10e9, ECMGain=15.0, ECMPeakPower=1000.0,
             ECMBandwidth=500000.0)]


def test_database_gives_each_sensor_its_numbers(tmp_path):
    from ew_toolbox.cmo.db import SensorDB

    db = SensorDB(_fake_db(tmp_path / "DB3K_999.db3", FAKE, [("DataSensorFrequencySearchAndTrack", 7002, 1009),
                                                             ("DataSensorFrequencyIlluminate", 7003, 1009)]))
    p = db.params(7001, "Search radar R")
    assert 2.9e9 <= p["f_hz"] <= 3.1e9 and p["pw_s"] == pytest.approx(1.5e-6) and p["pri_s"] == pytest.approx(1 / 400)
    assert p["erp_dbw"] == pytest.approx(10 * np.log10(400e3) + 10 * np.log10(26000 / 4.0), abs=0.05)
    assert p["ant"]["period_s"] == 6 and p["ant"]["beam_deg"] == 2.0
    assert 8e9 <= db.params(7002, "Surface radar R")["f_hz"] <= 10e9                              # placed inside its I band
    fire = db.params(7003, "Fire control R")                                                        # an illuminator's own fields
    assert fire["cls"] == "fire" and fire["pw_s"] == pytest.approx(0.95e-4) and 8e9 <= fire["f_hz"] <= 10e9
    jam = db.params(7004, "Jammer R")
    assert jam["kind"] == "noise" and jam["f_hz"] == 9e9 and jam["bw_hz"] == 500e6 and jam["erp_dbw"] == 45.0
    assert db.params(7001, "Some other radar") is None and db.params(1, "x") is None            # another database's id: not used


def test_choose_keeps_the_database_the_scenario_uses(tmp_path):
    from ew_toolbox.cmo.db import choose, find

    (tmp_path / "DB").mkdir()
    other = [dict(r, Name=r["Name"] + " (other)") for r in FAKE]
    _fake_db(tmp_path / "DB" / "DB3K_998.db3", other)
    _fake_db(tmp_path / "DB" / "CWDB_500.db3", FAKE)
    paths = find(str(tmp_path))
    assert [os.path.basename(p) for p in paths] == ["DB3K_998.db3", "CWDB_500.db3"]                 # newest first
    db = choose(paths, [(7001, "Search radar R"), (7003, "Fire control R")])
    assert os.path.basename(db.path) == "CWDB_500.db3"
    assert choose(paths, [(1, "Nothing")]) is None


def test_live_scene_uses_the_database_and_falls_back(tmp_path):
    (tmp_path / "DB").mkdir()
    path = _fake_db(tmp_path / "DB" / "DB3K_999.db3", FAKE[:1])
    live = LiveScene(db_paths=[path])
    for ln in snapshot_lines(duration_s=320.0):
        live.add(parse(ln))
    em = {e["id"]: e for e in live.scene()["emitters"]}
    assert em["red-site-1-7001"]["source"] == "db" and em["red-site-1-7001"]["pw_s"] == pytest.approx(1.5e-6)
    assert "source" not in em["red-site-1-7002"]                                                     # not in this database: generic


def test_default_receivers_put_airborne_aircraft_first():
    line = ("EWTB2;100;Blue;U,p1,Blue,Parked 1,Aircraft,10.0,-160.0,0.0,0.0,0.0;U,p2,Blue,Parked 2,Aircraft,10.0,-160.0,0.0,0.0,0.0;"
            "U,s1,Blue,Ship,Ship,10.0,-160.1,0.0,0.0,15.0;U,f1,Blue,Bulldog #1,Aircraft,10.2,-160.0,9000.0,90.0,480.0")
    live = LiveScene(max_receivers=2)
    live.add(parse(line))
    assert [r["name"] for r in live.scene()["receivers"]] == ["Bulldog #1", "Parked 1"]
    live = LiveScene(receivers=["bulldog"])
    live.add(parse(line))
    assert [r["name"] for r in live.scene()["receivers"]] == ["Bulldog #1"]
