"""Tacview output: the ACMI text against the published format, the live host's handshake, and the scene recordings."""

import socket
import threading

import numpy as np
import pytest

from ew_toolbox.tacview import Recording, TacviewHost, read_acmi
from ew_toolbox.tacview.acmi import split_frames
from ew_toolbox.tacview.host import PROTOCOL


def small() -> Recording:
    rec = Recording("Two objects, one comma", ref_lat=35, ref_lon=-107)
    plane = rec.put(rec.new_id(), 35.2, -106.9, 9000.0, heading=90.0, Type="Air+FixedWing", Name="RX0")
    site = rec.put(rec.new_id(), 35.1, -106.5, 1600.0, Type="Ground+Static+Building", Name="Emitter", Color="Red")
    rec.set(plane, LockedTarget=site, RadarMode=1)
    rec.at(1.0)
    rec.put(plane, 35.2, -106.898, 9000.0, heading=91.0)
    rec.message("hello, world", plane)
    rec.at(2.5)
    rec.put(plane, 35.2000001, -106.896, 9050.0)
    rec.remove(site)
    return rec


def test_text_follows_the_format(tmp_path):
    rec = small()
    lines = rec.text().split("\n")
    assert lines[:2] == ["FileType=text/acmi/tacview", "FileVersion=2.2"]          # the two mandatory lines, first
    assert "0,ReferenceLongitude=-107" in lines and "0,ReferenceLatitude=35" in lines
    assert "0,Title=Two objects\\, one comma" in lines                             # commas in text are escaped
    assert "#0" in lines and "#1" in lines and "#2.5" in lines
    assert "101,T=0.1|0.2|9000|0|0|90,Type=Air+FixedWing,Name=RX0" in lines       # longitude first, as offsets
    assert "101,LockedTarget=102,RadarMode=1" in lines                             # object references are hexadecimal ids
    assert "101,T=0.104|0.2000001|9050|||" in lines                                # empty fields keep the last attitude
    assert "0,Event=Message|101|hello\\, world" in lines and "-102" in lines
    path = tmp_path / "a.acmi"
    assert rec.save(path) == 3
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw and raw.endswith(b"\n")


def test_reading_back_gives_what_was_written():
    p = read_acmi(small().text())
    assert p.info["Title"] == "Two objects, one comma" and p.times == [0.0, 1.0, 2.5]
    plane = p.named("RX0")
    assert plane.props["LockedTarget"] == "102" and plane.props["Type"] == "Air+FixedWing"
    t, lat, lon, alt, roll, pitch, yaw = plane.samples[-1]
    assert (t, alt, roll, pitch, yaw) == (2.5, 9050.0, 0.0, 0.0, 91.0)             # heading carried over
    assert lat == pytest.approx(35.2000001, abs=1e-9) and lon == pytest.approx(-106.896, abs=1e-9)
    assert p.named("Emitter").removed_at == 2.5
    assert p.events == [(1.0, "Message", [0x101], "hello, world")]


def test_what_the_recording_refuses():
    rec = small()
    with pytest.raises(ValueError, match="backwards"):
        rec.at(1.0)
    with pytest.raises(ValueError, match="heading"):
        rec.put(rec.put(rec.new_id(), 35, -107, 0.0), 35, -107, 0.0, heading=10.0)   # the coordinate form is for life
    with pytest.raises(ValueError, match="not been placed"):
        rec.set(999, Color="Red")
    with pytest.raises(ValueError, match="first two lines"):
        split_frames("hello\nworld\n")


def test_outline_is_a_closed_chain():
    rec = Recording(ref_lat=35, ref_lon=-107)
    ring = rec.outline([35.0, 35.1, 35.1], [-107.0, -107.0, -106.9], 1600.0, Color="Orange")
    p = read_acmi(rec.text())
    nxt = [int(p.objects[i].props["Next"], 16) for i in ring]
    assert nxt == ring[1:] + ring[:1]
    rec.at(1.0)
    assert rec.outline([35.2, 35.3, 35.3], [-107.0, -107.0, -106.9], 1600.0, ids=ring) == ring   # moved, not remade
    assert len(read_acmi(rec.text()).objects[ring[0]].samples) == 2


def _client(port, reply, out):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
        buf = b""
        while not buf.endswith(b"\0"):
            buf += c.recv(1024)
        out["hello"] = buf
        c.sendall(reply)
        data = b""
        while True:
            chunk = c.recv(65536)
            if not chunk:
                break
            data += chunk
        out["stream"] = data


def test_live_host_shakes_hands_and_streams():
    rec = small()
    out = {}
    with TacviewHost(port=0) as host:
        reply = ("\n".join([*PROTOCOL, "tester", "0"]) + "\0").encode()
        th = threading.Thread(target=_client, args=(host.port, reply, out))
        th.start()
        conn, who = host.accept(timeout_s=5)
        waits = []
        with conn:
            sent = host.play(conn, rec, speed=1.0, linger_s=0.0, sleep=waits.append, clock=lambda: 0.0)
        th.join(5)
    assert out["hello"] == b"XtraLib.Stream.0\nTacview.RealTimeTelemetry.0\new_toolbox\n\0"
    assert who == "tester" and sent == 3
    assert out["stream"].decode() == rec.text()                         # the same text as the file, without the mark
    assert waits == [1.0, 2.5]                                          # each frame waits for its own time
    with TacviewHost(port=0) as host:                                   # a client that is not Tacview is turned away
        th = threading.Thread(target=_client, args=(host.port, b"GET / HTTP/1.1\n\0", {}))
        th.start()
        with pytest.raises(ConnectionError, match="not a Tacview"):
            host.accept(timeout_s=5)
        th.join(5)


def test_geolocation_recordings():
    from ew_toolbox.geoloc import demos
    from ew_toolbox.tacview.scenes import fdoa_progress, record_geolocation

    full, fixes = fdoa_progress(snapshots=4)
    p = read_acmi(record_geolocation(full, fixes, "two aircraft").text())
    rx0 = p.named("RX0").position()
    north_m = (rx0[-1, 1] - rx0[0, 1]) * 111_132.0 * (1 - 0.0016)       # a degree of latitude at 35 N, roughly
    assert north_m / (rx0[-1, 0] - rx0[0, 0]) == pytest.approx(220.0, rel=0.01)    # the aircraft flies north at 220 m/s
    assert rx0[0, 3] == pytest.approx(9600.0)
    marker = p.named("Fix")
    assert len(marker.samples) == 4 and [e[0] for e in p.events] == [0.0, 6.0, 12.0, 18.0]
    lat, lon, _ = fixes[-1][1].lla
    assert marker.samples[-1][1] == pytest.approx(lat, abs=1e-6) and marker.samples[-1][2] == pytest.approx(lon, abs=1e-6)
    assert "4 snapshots: 95 % ellipse" in marker.props["Label"]
    assert {e[3] for e in p.events} == {"new fix"}                       # Tacview shows the name and label itself
    ring = [o for o in p.objects.values() if "Next" in o.props]
    assert len(ring) == 24 and all(len(o.samples) == 4 and o.props["Name"] == "95 % ellipse" for o in ring)
    _, _, run = demos.run_aoa(trials=0, plots=False)
    p = read_acmi(record_geolocation(run["scene"], [(0.0, run["fix"], "")], "bearings", bearings_rad=run["z"]).text())
    site = p.named("RX1")
    assert float(site.props["RadarAzimuth"]) == pytest.approx(np.degrees(run["z"][1]) % 360, abs=1e-3)
    assert float(site.props["RadarHorizontalBeamwidth"]) == pytest.approx(4.0)     # two standard deviations of 2 deg


def test_scan_and_track_recordings():
    from ew_toolbox.esm.scanloc import demo_scene, run_scanloc
    from ew_toolbox.hf.skywave import Track
    from ew_toolbox.tacview.scenes import record_scan, record_track
    from ew_toolbox.terrain import distance_bearing

    sc = demo_scene(duration_s=8.0)
    res = run_scanloc(sc)
    p = read_acmi(record_scan(sc, res.fixes, duration_s=5.0, step_s=0.05).text())
    radar = p.named(sc.emitters[1].name)                                 # B turns once in 2 s
    yaw = np.array([s[6] for s in radar.samples])
    turned = np.unwrap(np.radians(yaw))
    assert np.degrees(turned[-1] - turned[0]) == pytest.approx(360.0 * 5.0 / 2.0, abs=1.0)
    b_id = next(i for i, o in p.objects.items() if o is radar)
    sweeps = [e for e in p.events if e[3] == "sweeps RX0" and e[2] == [b_id]]
    assert len(sweeps) in (2, 3) and np.diff([e[0] for e in sweeps]) == pytest.approx(2.0, abs=0.06)
    n = 6
    track = Track(np.arange(n) * 150.0, np.linspace(3000.0, 2250.0, n), np.array([15.0, 15.0, np.nan, 14.0, 14.0, 13.0]),
                  np.zeros(n, int), np.zeros(n), np.array([5.0, 20.0, np.nan, 22.0, 8.0, 25.0]), np.full(n, 250.0),
                  np.zeros(n), np.array([False, True, False, True, False, True]), 15.0)
    p = read_acmi(record_track(track, alt_m=10000.0).text())
    plane = p.named("TGT").position()
    back = [distance_bearing(40.0, -30.0, lat, lon)[0] for _, lat, lon, _ in plane]    # range from the site again
    assert back == pytest.approx(track.range_km, abs=0.01) and np.all(plane[:, 3] == 10000.0)
    assert [e[3].split(" at ")[0] for e in p.events] == ["first detection,", "lost", "reacquired", "lost", "reacquired"]
    assert p.events[0][3] == "first detection, at 2850 km"
    assert len(p.named("Radar track").samples) == 3                       # it only moves when the radar detects


def test_commands(tmp_path, monkeypatch, capsys):
    import sys

    from ew_toolbox.cli import main

    out = tmp_path / "aoa.acmi"
    monkeypatch.setattr(sys, "argv", ["ew-toolbox", "geo-aoa", "--trials", "0", "--out", str(tmp_path / "a.png"),
                                      "--acmi", str(out)])
    main()
    assert "Open it in Tacview" in capsys.readouterr().out
    assert read_acmi(out).named("Emitter (truth)").props["Color"] == "Red"


def test_the_mission_on_the_invented_coast_becomes_a_recording():
    from ew_toolbox.ops import play
    from ew_toolbox.tacview.scenes import record_mission

    sheet, units, result = play(run="sead")
    rec = record_mission(sheet, units, result)
    p = read_acmi(rec.text())
    assert rec.duration_s == pytest.approx(2640.0) and p.info["Title"].startswith("A strike package")
    lead, battery, missile = p.named("Striker 1"), p.named("Battery 2"), p.named("Anti-radiation missile")
    assert len(lead.samples) == 661 and battery.removed_at == pytest.approx(result["dead_at"]["B2"], abs=4.0)       # destroyed, so taken off the map
    pos = lead.position()
    assert np.abs(pos[:, 1] + 20.0).max() < 3.5 and np.abs(pos[:, 2] + 125.0).max() < 4.5                            # laid down in mid-ocean
    end, site = missile.position()[-1], battery.position()[0]
    assert np.hypot((end[1] - site[1]) * 111.0, (end[2] - site[2]) * 111.0 * np.cos(np.radians(20.0))) < 0.1       # it comes down on the radar
    assert any("fires an anti-radiation missile" in text for _, kind, _, text in p.events if kind == "Message")
    assert sum(1 for o in p.objects.values() if o.props.get("Name") == "Invented coast") > 50                       # the shoreline is drawn
    sams = [o for o in p.objects.values() if o.props.get("Name") == "Surface-to-air missile"]
    assert len(sams) == result["summary"]["sams"] == 3 and all(o.props["Color"] == "Red" for o in sams)             # the batteries' missiles fly too
    sheet, units, result = play(run="masked")
    p = read_acmi(record_mission(sheet, units, result).text())
    down = result["summary"]["lost"]
    assert down and p.named("Escort 1").removed_at == pytest.approx(result["dead_at"]["E1"], abs=4.0)               # an aircraft that is shot down leaves the map
    assert len(p.named("Striker 1").samples) == 661 and "S1" not in down

