"""Tacview recordings of the toolbox's own scenes.

Each function returns a :class:`~ew_toolbox.tacview.acmi.Recording`; save it or stream it.

How things are drawn:

* aircraft are ``Air+FixedWing``, ground sites ``Ground+Static+Building``
* a fix is a waypoint, with its 95 % error ellipse as a ring of chained waypoints around it
* a bearing, or a rotating radar's beam, is the site's radar beam (``RadarAzimuth``,
  ``RadarRange`` and the two beamwidths)
* what happens when is on the timeline as messages. Tacview puts the object's name and label in front of
  a message's text, so the texts here are short and leave the subject out

Everything is generic and synthetic. The geolocation and scan scenes sit in the toolbox's test
area in the high desert; the HF track is placed in mid-ocean, away from any real site.
"""

from __future__ import annotations

import numpy as np

from ..geoloc.geodesy import ecef2lla, enu_basis
from ..terrain import destination
from .acmi import Recording

SENSOR, EMITTER, FIX = "Blue", "Red", "Orange"


def _lla(x):
    lat, lon, h = ecef2lla(np.asarray(x, dtype=float))
    return float(lat), float(lon), float(h)


def _heading(pos, vel) -> float:
    lat, lon, _ = _lla(pos)
    e, n, _ = enu_basis(lat, lon)
    return float(np.degrees(np.arctan2(vel @ e, vel @ n)) % 360.0)


def _sensors(problem) -> tuple[list, list]:
    """(moving platforms, fixed sites as ECEF) of a geolocation problem, without repeats."""
    if hasattr(problem, "problems"):
        air, ground = [], []
        for p in problem.problems:
            a, g = _sensors(p)
            air += [x for x in a if x not in air]
            ground += [x for x in g if not any(np.allclose(x, y, atol=0.5) for y in ground)]
        return air, ground
    if hasattr(problem, "platforms"):
        return list(problem.platforms), []
    return [], [np.asarray(s, dtype=float) for s in np.atleast_2d(getattr(problem, "S", np.zeros((0, 3))))]


def ellipse_points(fix, conf: float = 0.95, n: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude of ``n`` points round a fix's error ellipse."""
    lat, lon, _ = _lla(fix.ecef)
    e, nn, _ = enu_basis(lat, lon)
    en = np.asarray(fix.ellipse(conf, n + 1)).T[:n]
    pts = [_lla(fix.ecef + de * e + dn * nn) for de, dn in en]
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def fix_label(fix, truth=None) -> str:
    major, minor, _ = fix.summary()
    text = f"95 % ellipse {2 * major / 1e3:.2f} x {2 * minor / 1e3:.2f} km"
    if truth is not None:
        text += f", miss {float(np.hypot(*fix.offset_en(truth))):.0f} m"
    return text


def record_geolocation(scene, fixes, title: str, duration_s: float | None = None, step_s: float = 1.0,
                       bearings_rad=None, bearing_sigma_rad: float | None = None,
                       platform_type: str = "Air+FixedWing", sensor_name: str = "RX") -> Recording:
    """Sensors, the emitter and one or more fixes of a geolocation scene.

    ``fixes`` is a list of ``(time_s, Fix, label)``: the fix marker and its ellipse move to each new
    fix at its time, with the label as a message. Sensors that move (``problem.platforms``) fly their
    tracks; the others stand still. With ``bearings_rad`` (one per fixed site) each site shows its
    measured bearing as a beam two standard deviations wide.
    """
    fr = scene.frame
    air, ground = _sensors(scene.problem)
    fixes = sorted(fixes, key=lambda f: f[0])
    end = duration_s if duration_s is not None else (fixes[-1][0] + 6.0 if air else 10.0)
    rec = Recording(title, ref_lat=np.floor(fr.lat), ref_lon=np.floor(fr.lon), Category="Demonstration",
                    Comments=f"Generic synthetic scene. {scene.note}")
    e_lat, e_lon, e_h = _lla(scene.x_true)
    emitter = rec.new_id()
    planes = [rec.new_id() for _ in air]
    sites = [rec.new_id() for _ in ground]
    marker, ring, pending = rec.new_id(), None, list(fixes)
    reach = max([np.linalg.norm(s - scene.x_true) for s in ground], default=0.0) * 1.3
    for t in np.arange(0.0, end + step_s / 2, step_s):
        rec.at(t)
        first = t == 0.0
        for i, (obj, ac) in enumerate(zip(planes, air)):
            pos, vel = ac.state(float(t))
            extra = dict(Type=platform_type, Name="Receiver", CallSign=f"{sensor_name}{i}", Color=SENSOR,
                         Coalition="Sensors") if first else {}
            rec.put(obj, *_lla(pos), heading=_heading(pos, vel), **extra)
        if first:
            for k, (obj, s) in enumerate(zip(sites, ground)):
                beam = {}
                if bearings_rad is not None:
                    width = 2 * np.degrees(bearing_sigma_rad if bearing_sigma_rad else getattr(scene.problem, "sigma", 0.02))
                    beam = dict(RadarMode=1, RadarAzimuth=float(np.degrees(bearings_rad[k]) % 360.0), RadarElevation=0.0,
                                RadarRange=float(reach), RadarHorizontalBeamwidth=float(max(width, 0.2)),
                                RadarVerticalBeamwidth=1.0)
                rec.put(obj, *_lla(s), heading=0.0 if beam else None, Type="Ground+Static+Building",
                        Name=f"{sensor_name}{k}", Color=SENSOR, Coalition="Sensors", **beam)
            rec.put(emitter, e_lat, e_lon, e_h, Type="Ground+Static+Building", Name="Emitter (truth)", Color=EMITTER,
                    Coalition="Emitters")
        while pending and pending[0][0] <= t + 1e-9:
            _, fix, label = pending.pop(0)
            lat, lon, h = _lla(fix.ecef)
            text = f"{label}: {fix_label(fix, scene.x_true)}" if label else fix_label(fix, scene.x_true)
            new = ring is None
            rec.put(marker, lat, lon, h, Label=text, **(dict(Type="Navaid+Static+Waypoint", Name="Fix", Color=FIX,
                                                             Coalition="Sensors") if new else {}))
            ring = rec.outline(*ellipse_points(fix), h, ids=ring,
                               **(dict(Name="95 % ellipse", Color=FIX, Coalition="Sensors") if new else {}))
            rec.message("new fix", marker)
    return rec


def fdoa_progress(emitter_km=(5.0, 20.0), snapshots: int = 10, spacing_s: float = 6.0, sigma_tdoa_ns: float = 100.0,
                  sigma_fdoa_hz: float = 0.1, seed: int = 3):
    """The two-aircraft TDOA+FDOA scene with a fix after every snapshot, each using all snapshots so far.

    Returns (the scene with all snapshots, [(time_s, Fix, label)]).
    """
    from ..geoloc.scenarios import fdoa_scene
    from ..geoloc.solver import locate

    times = np.arange(snapshots) * spacing_s
    full = fdoa_scene(emitter_km, times, sigma_tdoa_ns=sigma_tdoa_ns, sigma_fdoa_hz=sigma_fdoa_hz)
    z = full.problem.measure(full.x_true, np.random.default_rng(seed))
    per = len(z) // snapshots
    fixes = []
    for k in range(1, snapshots + 1):
        sc = fdoa_scene(emitter_km, times[:k], sigma_tdoa_ns=sigma_tdoa_ns, sigma_fdoa_hz=sigma_fdoa_hz)
        fixes.append((float(times[k - 1]), locate(sc.problem, z[:per * k], sc.frame), f"{k} snapshot{'s' if k > 1 else ''}"))
    return full, fixes


def record_scan(scene, fixes, duration_s: float = 12.0, step_s: float = 0.05,
                title: str = "Rotating radars located from the timing of their beams") -> Recording:
    """Rotating radars sweeping their beams past the receivers, with the fixes from scan timing.

    ``scene`` is a :class:`~ew_toolbox.esm.scanloc.ScanScene` after its pulses were generated (that
    sets each antenna's starting angle) and ``fixes`` the :class:`ScanFix` list from ``run_scanloc``.
    """
    from ..geoloc.geodesy import azimuth

    fr = scene.frame
    rec = Recording(title, ref_lat=np.floor(fr.lat), ref_lon=np.floor(fr.lon), Category="Demonstration",
                    Comments="Generic synthetic scene. Each radar's beam is drawn at its own beamwidth.")
    rx = [scene.receiver_ecef(k, 0.0) for k in range(len(scene.receivers_en_km))]
    em0 = [scene.emitter_ecef(i, 0.0) for i in range(len(scene.emitters))]
    reach = 1.15 * max(float(np.linalg.norm(r - e)) for r in rx for e in em0)
    radars = [rec.new_id() for _ in scene.emitters]
    sites = [rec.new_id() for _ in rx]
    look = np.array([[np.degrees(azimuth(e, r)) % 360.0 for r in rx] for e in em0])       # radar -> receiver
    last = None
    for t in np.arange(0.0, duration_s + step_s / 2, step_s):
        rec.at(t)
        first = t == 0.0
        if first:
            for k, (obj, r) in enumerate(zip(sites, rx)):
                rec.put(obj, *_lla(r), Type="Ground+Static+Building", Name=f"RX{k}", Color=SENSOR, Coalition="Sensors")
        point = np.array([float(em.boresight_deg(t, scene.phase_deg[i])) % 360.0 for i, em in enumerate(scene.emitters)])
        for i, (obj, em) in enumerate(zip(radars, scene.emitters)):
            extra = dict(Type="Ground+Static+Building", Name=em.name, Color=EMITTER, Coalition="Emitters", RadarMode=1,
                         RadarAzimuth=0.0, RadarElevation=0.0, RadarRange=reach,
                         RadarHorizontalBeamwidth=float(em.beamwidth_deg), RadarVerticalBeamwidth=8.0) if first else {}
            rec.put(obj, *_lla(scene.emitter_ecef(i, float(t))), heading=float(point[i]), **extra)
            if last is not None:
                swept = (point[i] - last[i]) % 360.0 if em.scan_clockwise else (last[i] - point[i]) % 360.0
                start = last[i] if em.scan_clockwise else point[i]
                for k in range(len(rx)):
                    if (look[i, k] - start) % 360.0 < swept:
                        rec.message(f"sweeps RX{k}", obj)
        last = point
        if first:
            for sf in fixes:
                lat, lon, h = _lla(sf.fix.ecef)
                name = scene.emitters[sf.truth].name.split(":")[0] if sf.truth >= 0 else "?"
                marker = rec.put(rec.new_id(), lat, lon, h, Type="Navaid+Static+Waypoint", Name=f"Fix {name}", Color=FIX,
                                 Coalition="Sensors", Label=f"{sf.method}: {fix_label(sf.fix)}")
                rec.outline(*ellipse_points(sf.fix), h, Name="95 % ellipse", Color=FIX, Coalition="Sensors")
                rec.message("located", marker)
    return rec


def record_track(track, site_lat: float = 40.0, site_lon: float = -30.0, bearing_deg: float = 90.0,
                 alt_m: float = 10000.0, title: str = "Aircraft through skywave radar coverage") -> Recording:
    """An aircraft flying along a skywave radar's boresight, with what the radar makes of each look.

    ``track`` is a :class:`~ew_toolbox.hf.skywave.Track`. The aircraft's label carries the frequency
    and signal-to-noise ratio of the latest look; "Radar track" sits on the ground under the
    last position the radar detected, so it falls behind whenever looks are missed.
    """
    rec = Recording(title, ref_lat=np.floor(site_lat), ref_lon=np.floor(site_lon), Category="Demonstration",
                    Comments="Generic synthetic scene. The site is a point in mid-ocean, not a real radar.")
    rec.put(rec.new_id(), site_lat, site_lon, 0.0, Type="Ground+Static+Building", Name="Skywave radar", Color=SENSOR,
            Coalition="Sensors")
    lat, lon = destination(site_lat, site_lon, bearing_deg, track.range_km)
    inbound = track.range_km[-1] < track.range_km[0]
    heading = (bearing_deg + (180.0 if inbound else 0.0)) % 360.0
    plane, plot, seen = rec.new_id(), rec.new_id(), None
    for i, t in enumerate(track.time_s):
        rec.at(float(t))
        hit = bool(track.detected[i])
        label = (f"{track.f_mhz[i]:.1f} MHz, {track.snr_db[i]:.0f} dB" if np.isfinite(track.f_mhz[i])
                 else "no frequency reaches it")
        extra = dict(Type="Air+FixedWing", Name="Aircraft", CallSign="TGT", Coalition="Targets") if i == 0 else {}
        rec.put(plane, lat[i], lon[i], alt_m, heading=heading, Color="Green" if hit else EMITTER,
                Label=label + ("" if hit else " (not detected)"), **extra)
        if hit:
            new = seen is None
            rec.put(plot, lat[i], lon[i], 0.0, Label=f"{track.range_km[i]:.0f} km", **(dict(
                Type="Navaid+Static+Waypoint", Name="Radar track", Color=FIX, Coalition="Sensors") if new else {}))
            if new:
                rec.message(f"first detection, at {track.range_km[i]:.0f} km", plane)
            elif not seen:
                rec.message(f"reacquired at {track.range_km[i]:.0f} km", plane)
        elif seen:
            rec.message(f"lost at {track.range_km[i]:.0f} km", plane)
        seen = hit if (hit or seen is not None) else None
    return rec


def record_engagement(eng, hist, step_s: float = 0.5,
                      title: str = "Aircraft with a jammer against search-and-track radars") -> Recording:
    """A flight of the engagement model: the radars' beams, their locks, and what the jammer does.

    ``eng`` is an :class:`~ew_toolbox.engage.model.Engagement` and ``hist`` the :class:`History` of one
    run. A searching radar turns its beam at its scan rate; a tracking radar points at the aircraft
    and shows a lock line to it. The aircraft's label is the jammer's state.
    """
    from ..engage.model import ACTIONS, SPOT, TRACK, albersheim_snr_db

    sc = eng.sc
    fr = sc.frame
    rec = Recording(title, ref_lat=np.floor(fr.lat), ref_lon=np.floor(fr.lon), Category="Demonstration",
                    Comments="Generic synthetic scene. Cost %.0f, %.0f radar-seconds tracked." % (hist.total, hist.tracked_s))
    plane = rec.new_id()
    radars = [rec.new_id() for _ in sc.radars]
    sites = [_lla(fr.ground(r.en_km[0], r.en_km[1], fr.h + 10.0)) for r in sc.radars]
    reach = [r.detect_km * 1e3 * 10 ** ((r.snr_ref_db + 10 * np.log10(sc.rcs_m2) - float(albersheim_snr_db(0.5, r.pfa))) / 40)
             for r in sc.radars]
    dt = float(hist.t[1] - hist.t[0])
    last_mode, last_act = np.full(len(radars), -1), (-1, -1)
    for t in np.arange(0.0, float(hist.t[-1]) + dt, step_s):
        rec.at(t)
        k = min(int(t // dt), len(hist.t) - 1)
        first = t == 0.0
        e, n, heading = (float(v) for v in sc.position(t))
        lat, lon, h = _lla(fr.ground(e, n, fr.h + sc.alt_m))
        act, target = int(hist.action[k]), int(hist.target[k])
        state = ACTIONS[act] + (f" on {sc.radars[target].name}" if act == SPOT else "")
        changed = (act, target) != last_act
        rec.put(plane, lat, lon, h, heading=heading, **(dict(Type="Air+FixedWing", Name="Aircraft", CallSign="ACFT",
                Color=SENSOR, Coalition="Aircraft") if first else {}), Label=f"jammer: {state}" if changed else None)
        if changed and not first:
            rec.message("jammer switched", plane)
        last_act = (act, target)
        for i, (obj, r) in enumerate(zip(radars, sc.radars)):
            mode = int(hist.mode[k, i])
            de, dn = e - r.en_km[0], n - r.en_km[1]
            if mode == TRACK:
                point = float(np.degrees(np.arctan2(de, dn)) % 360.0)
                elev = float(np.degrees(np.arctan2(sc.alt_m / 1e3, np.hypot(de, dn))))
            else:
                point, elev = float(r.boresight_deg(t)), 1.0
            extra = dict(Type="Ground+Static+Building", Name=f"Radar {r.name}", Color=EMITTER, Coalition="Radars",
                         RadarMode=1, RadarAzimuth=0.0, RadarRange=reach[i], RadarHorizontalBeamwidth=r.beamwidth_deg,
                         RadarVerticalBeamwidth=10.0) if first else {}
            if mode != last_mode[i]:
                extra.update(LockedTargetMode=int(mode == TRACK), LockedTarget=plane if mode == TRACK else 0)
                if not first:
                    rec.message("tracking" if mode == TRACK else "lost the track", obj)
                last_mode[i] = mode
            rec.put(obj, *sites[i], heading=point, RadarElevation=elev, **extra)
    return rec


def record_mission(sheet, units, result, lat: float = -20.0, lon: float = -125.0, step_s: float = 4.0,
                   title: str = "A strike package against an air defence network") -> Recording:
    """One run of :mod:`ew_toolbox.ops` (``sheet, units, result = play(...)``) as a recording.

    The invented coast has no place on the Earth, so it is laid down in mid-ocean about ``lat``, ``lon``
    with its shoreline drawn as outlines. Search radars turn their beams out to what they can see at that
    moment, a battery's radar shows a lock line to an aircraft it holds, both sides' missiles fly, an aircraft
    that is shot down leaves the map, and the log is on the timeline.
    """
    from ..geoloc.geodesy import LocalFrame

    fr = LocalFrame(lat, lon, 0.0)
    here = lambda p: _lla(fr.ground(p[0], p[1], float(p[2])))                                  # noqa: E731
    rec = Recording(title, ref_lat=np.floor(lat), ref_lon=np.floor(lon), Category="Demonstration",
                    Comments=f"{result['label']}. An invented coast laid down in mid-ocean; every unit and parameter is notional.")
    for line in sheet.coastline(every=14, shortest_km=60.0):
        pts = [here((e, n, 0.0)) for e, n in line]
        rec.outline([p[0] for p in pts], [p[1] for p in pts], 0.0, Color="Green", Name="Invented coast")
    dt, steps = float(result["dt"]), len(units[0].path)
    series = lambda runs: np.isin(np.arange(steps), np.concatenate([np.arange(a, b) for a, b in runs] or [[-1]]))   # noqa: E731
    on = {uid: series(runs) for uid, runs in result["radiating"].items()}
    locks = {key: series(runs) for key, runs in result["lock"].items()}
    ids = {u.id: rec.new_id() for u in units if u.role != "decoy" or result["flags"]["emcon"]}
    shots = {m["id"]: rec.new_id() for m in result["missiles"]}
    events, gone, held = sorted(result["events"], key=lambda e: e["t"]), set(), {}
    for t in np.arange(0.0, (steps - 1) * dt + 1e-9, step_s):
        rec.at(t)
        k, first = int(round(t / dt)), t == 0.0
        for u in units:
            if u.id not in ids or u.id in gone:
                continue
            obj = ids[u.id]
            if result["dead_at"].get(u.id, np.inf) <= t:
                rec.event("Destroyed", "", obj)
                rec.remove(obj)
                gone.add(u.id)
                continue
            p, nxt = u.path[k], u.path[min(k + 1, steps - 1)]
            blue = u.side == "blue"
            if u.flies:
                heading = float(np.degrees(np.arctan2(nxt[0] - p[0], nxt[1] - p[1])) % 360.0) if k + 1 < steps else None
                props = dict(Type="Air+FixedWing", Name=u.name, Color=SENSOR if blue else EMITTER, Coalition="Package" if blue else "Defender") if first else {}
            else:
                heading, props = 0.0, (dict(Type="Ground+Static+Building", Name=u.name, Color=EMITTER, Coalition="Defender") if first else {})
            if u.radar and u.id in on:
                if u.radar.role == "search":
                    reach = result["reach"][u.id]
                    heading = float(360.0 * t / u.radar.scan_s % 360.0) if not u.flies else heading
                    props.update(RadarMode=int(on[u.id][k]), RadarRange=1e3 * reach[min(k // 4, len(reach) - 1)], RadarElevation=0.5,
                                 **(dict(RadarAzimuth=0.0, RadarHorizontalBeamwidth=u.radar.beamwidth_deg, RadarVerticalBeamwidth=8.0) if first else {}))
                else:
                    target = next((key.split("|")[1] for key, flags in locks.items() if key.startswith(u.id + "|") and flags[k]), None)
                    if target != held.get(u.id, "") or first:
                        props.update(LockedTargetMode=int(target is not None), LockedTarget=ids[target] if target else 0, Label="locked" if target else ("searching" if on[u.id][k] else "dark"))
                        held[u.id] = target
            if first or u.flies or props:
                rec.put(obj, *here(p), heading=heading, **props)
        for m in result["missiles"]:
            obj = shots[m["id"]]
            sam = m.get("kind") == "sam"                                                        # a battery's missile, which ends in the air beside its aircraft
            metres = lambda z: z * (1e3 if z < 50 else 1.0)                                     # noqa: E731
            if m["t0"] <= t < m["t1"]:
                x = (t - m["t0"]) / m.get("step_s", 4.0)
                j = min(int(x), len(m["track"]) - 2)
                a, b = np.asarray(m["track"][j], float), np.asarray(m["track"][j + 1], float)
                q = a + (b - a) * min(x - j, 1.0)
                new = dict(Type="Weapon+Missile", Name="Surface-to-air missile" if sam else "Anti-radiation missile", Color=EMITTER if sam else SENSOR) if obj not in rec._fields else {}
                rec.put(obj, *here((q[0], q[1], metres(q[2]))), **new)
            elif t >= m["t1"] and obj in rec._fields:
                if m["id"] in gone:
                    rec.remove(obj)
                else:                                                                           # one frame where it ended, then off the map
                    rec.put(obj, *here((m["end"][0], m["end"][1], metres(m["end"][2]) if sam else sheet.ground_m(m["end"][0], m["end"][1]))))
                    gone.add(m["id"])
        while events and events[0]["t"] <= t:
            e = events.pop(0)
            if e["kind"] not in ("link", "formation") and e["unit"] in ids and e["unit"] not in gone:
                rec.message(e["text"], ids[e["unit"]])
    return rec

