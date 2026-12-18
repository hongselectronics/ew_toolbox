"""The demo's three scenes, computed by the toolbox and written as JSON for the web page.

``hunt``   two aircraft locate a ship's emitter from time and Doppler differences, look by look
``scan``   three shore receivers locate ships from the timing of their rotating radar beams
``run``    an aircraft with a noise jammer flies past four search-and-track radars

Each function runs the same code as the toolbox's own demos from a fixed seed and returns a
dictionary: positions in local east/north kilometres on the chart, the fixes and their ellipses,
and the curves each measurement puts the emitter on (found by contouring the measurement model
on a grid of surface points). The default positions are a notional layout over the Taiwan
Strait sheet: every ship, radar, receiver and aircraft is invented, with generic parameters.
"""

from __future__ import annotations

import json
import os

import numpy as np

from .chart import STRAIT, Chart


def _r(x, places: int = 2):
    """Rounded plain floats or nested lists, for compact JSON."""
    return np.round(np.asarray(x, dtype=float), places).tolist()


def ellipse_en(chart: Chart, fix, n: int = 48) -> list:
    """Points round a fix's 95 % ellipse in local east/north km."""
    ce, cn = chart.en_of(fix.ecef)
    ring = np.asarray(fix.ellipse(0.95, n + 1)).T[:n] / 1e3
    return _r(ring + np.array([ce, cn]), 4)

def simplify(line: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker, iterative."""
    if len(line) < 3:
        return line
    keep = np.zeros(len(line), bool)
    keep[[0, -1]] = True
    stack = [(0, len(line) - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        seg = line[b] - line[a]
        L = np.hypot(*seg)
        pts = line[a + 1:b] - line[a]
        d = np.abs(pts[:, 0] * seg[1] - pts[:, 1] * seg[0]) / L if L > 0 else np.hypot(pts[:, 0], pts[:, 1])
        i = int(np.argmax(d))
        if d[i] > tol:
            keep[a + 1 + i] = True
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return line[keep]


def contours(e, n, field, level: float, ok=None, tol: float = 0.05, min_km: float = 4.0) -> list:
    """Polylines where ``field`` equals ``level``; with ``ok`` (a field), only where that is positive."""
    out = []
    from contourpy import contour_generator

    gen = contour_generator(e, n, field)
    for line in gen.lines(level):
        line = np.asarray(line)
        parts = [line]
        if ok is not None:
            ie = np.clip(np.round((line[:, 0] - e[0]) / (e[1] - e[0])).astype(int), 0, len(e) - 1)
            jn = np.clip(np.round((line[:, 1] - n[0]) / (n[1] - n[0])).astype(int), 0, len(n) - 1)
            good = ok[jn, ie] > 0
            edges = np.flatnonzero(np.diff(good.astype(int)))
            bounds = [0, *(edges + 1), len(line)]
            parts = [line[a:b] for a, b in zip(bounds[:-1], bounds[1:]) if good[a]]
        for p in parts:
            if len(p) > 1 and np.hypot(*np.diff(p, axis=0).T).sum() >= min_km:
                out.append(_r(simplify(p, tol), 3))
    return out


# ---------------------------------------------------------------------------------------------------- hunt
def hunt(chart: Chart = STRAIT, snapshots: int = 12, spacing_s: float = 10.0, seed: int = 3, ship_km=(5.0, 20.0),
         starts_km=((-40.0, -50.0), (35.0, -55.0)), velocities_ms=((0.0, 220.0), (200.0, 0.0))) -> dict:
    from contourpy import contour_generator  # noqa: F401  (matplotlib's own dependency)

    from ew_toolbox.geoloc.observables import TDOAFDOA, LinearTrack
    from ew_toolbox.geoloc.solver import locate

    fr, alt_m, f0 = chart.frame, 8000.0, 1.0e9
    start, vel = [tuple(s) for s in starts_km], [tuple(v) for v in velocities_ms]
    ac = [LinearTrack(fr, (s[0] * 1e3, s[1] * 1e3), v, alt_m) for s, v in zip(start, vel)]
    times = np.arange(snapshots) * spacing_s
    sig_t, sig_f = 100e-9, 0.1
    full = TDOAFDOA(ac, f0, times, sig_t, sig_f)
    truth = fr.ground(*ship_km)
    z = full.measure(truth, np.random.default_rng(seed))
    e = np.arange(-110.0, 120.01, 0.5)
    n = np.arange(-70.0, 130.01, 0.5)
    ee, nn = np.meshgrid(e, n)
    surface = fr.ground(ee, nn)
    le = ship_km[0] + np.arange(-1.7, 1.701, 0.02)                   # a close-up grid round the ship, for the inset
    ln = ship_km[1] + np.arange(-1.7, 1.701, 0.02)
    lee, lnn = np.meshgrid(le, ln)
    close = fr.ground(lee, lnn)
    snaps = []
    for k in range(snapshots):
        prob = TDOAFDOA(ac, f0, times[:k + 1], sig_t, sig_f)
        fix = locate(prob, z[:2 * (k + 1)], fr)
        fe, fn = chart.en_of(fix.ecef)
        major, minor, _ = fix.summary()
        field = full.snapshot(surface, float(times[k]))
        near = full.snapshot(close, float(times[k]))
        tdoa, fdoa = float(z[2 * k]), float(z[2 * k + 1])
        snaps.append({"t": float(times[k]), "tdoa_us": round(tdoa * 1e6, 4), "fdoa_hz": round(fdoa, 3),
                      "tdoa_curve": contours(e, n, field[..., 0] * 1e6, tdoa * 1e6, tol=0.02),
                      "fdoa_curve": contours(e, n, field[..., 1], fdoa, tol=0.02),
                      "tdoa_near": contours(le, ln, near[..., 0] * 1e6, tdoa * 1e6, tol=0.001, min_km=0.2),
                      "fdoa_near": contours(le, ln, near[..., 1], fdoa, tol=0.001, min_km=0.2),
                      "fix": [round(fe, 4), round(fn, 4)], "ellipse": ellipse_en(chart, fix),
                      "axes_km": [round(2 * major / 1e3, 3), round(2 * minor / 1e3, 3)],
                      "miss_m": round(float(np.hypot(*fix.offset_en(truth))), 1)})
    lat, lon = chart.en_to_latlon(*ship_km)
    return {"id": "hunt", "duration": float(times[-1] + 8.0), "alt_km": alt_m / 1e3, "f0_mhz": f0 / 1e6,
            "sigma_tdoa_ns": sig_t * 1e9, "sigma_fdoa_hz": sig_f, "spacing_s": spacing_s,
            "aircraft": [{"name": f"RX{i}", "p0": list(start[i]), "v_ms": list(vel[i])} for i in range(2)],
            "ship": {"e": ship_km[0], "n": ship_km[1], "lat": round(float(lat), 3), "lon": round(float(lon), 3)},
            "snaps": snaps}


# ---------------------------------------------------------------------------------------------------- scan
def scan(chart: Chart = STRAIT, seed: int = 1, duration_s: float = 20.0, receiver_height_m: float = 400.0, level_db: float = -20.0,
         ripple: float = 0.003, ships_km=((60.0, 30.0), (80.0, 70.0), (50.0, 55.0)),
         receivers_km=((100.0, -15.0), (118.0, 50.0), (132.0, 85.0))) -> dict:
    from ew_toolbox.esm.scanloc import ScanScene, demo_scene, run_scanloc
    from ew_toolbox.geoloc.observables import ScanAngle
    from ew_toolbox.terrain import radio_horizon_km

    radars = demo_scene(seed, 3, duration_s, ripple=ripple, level_db=level_db).emitters
    ships_km, rx_km = [tuple(s) for s in ships_km], [tuple(x) for x in receivers_km]
    vel = [(0.0, 0.0), (0.0, 0.0), (-6.0, -5.3)]
    sc = ScanScene(radars, ships_km, rx_km, sigma_clock_s=10e-9, duration_s=duration_s, seed=seed, emitters_vel_ms=vel,
                   frame=chart.frame, mast_m=receiver_height_m)
    res = run_scanloc(sc, clockwise=True, use_tdoa=True, assumed_ripple=ripple)
    e = np.arange(-10.0, 150.01, 0.4)
    n = np.arange(-60.0, 130.01, 0.4)
    ee, nn = np.meshgrid(e, n)
    surface = chart.frame.ground(ee, nn)
    ships = []
    for i, em in enumerate(radars):
        ships.append({"name": "ABC"[i], "label": em.name.split(": ")[1], "e": ships_km[i][0], "n": ships_km[i][1],
                      "v_ms": list(vel[i]), "period_s": em.scan_period_s, "phase_deg": round(float(sc.phase_deg[i]), 3),
                      "beamwidth_deg": em.beamwidth_deg, "freq_mhz": em.freq_hz / 1e6,
                      "ripple": em.scan_ripple, "ripple_deg": em.scan_ripple_deg})
    for sf in res.fixes:
        ship = ships[sf.truth]
        rot = sf.rotation
        sites = sc.receivers_ecef[rot.receivers]
        model = ScanAngle(sites, rot.period_s, clockwise=sf.clockwise).model(surface)
        arcs = []
        for k in range(len(rot.angles_rad)):
            d = model[..., k] - rot.angles_rad[k]
            arcs.append({"from": int(rot.receivers[0]), "to": int(rot.receivers[k + 1]),
                         "angle_deg": round(float(np.degrees(rot.angles_rad[k])), 3),
                         "sigma_deg": round(float(rot.sigma_deg[k]), 3),
                         "curve": contours(e, n, np.sin(d), 0.0, ok=np.cos(d), tol=0.04, min_km=6.0)})
        fe, fn = chart.en_of(sf.fix.ecef)
        major, minor, _ = sf.fix.summary()
        ship.update({"fix": [round(fe, 4), round(fn, 4)], "ellipse": ellipse_en(chart, sf.fix), "method": sf.method,
                     "axes_km": [round(2 * major / 1e3, 3), round(2 * minor / 1e3, 3)], "error_m": round(float(sf.error_m), 1),
                     "period_fit_s": round(float(rot.period_s), 5), "turns": int(max(rot.n_passages)),
                     "first_s": _r(rot.first_s, 5), "receivers": [int(x) for x in rot.receivers], "arcs": arcs,
                     "mid_e": round(ships_km[sf.truth][0] + vel[sf.truth][0] * duration_s / 2e3, 4),
                     "mid_n": round(ships_km[sf.truth][1] + vel[sf.truth][1] * duration_s / 2e3, 4)})
    far = max(float(np.hypot(*(np.subtract(s, x)))) for s in ships_km for x in rx_km)
    return {"id": "scan", "duration": duration_s, "receiver_height_m": receiver_height_m,
            "horizon_km": round(radio_horizon_km(receiver_height_m, 25.0), 1), "farthest_km": round(far, 1),
            "clock_ns": 10.0, "ripple_pct": ripple * 100,
            "receivers": [{"name": f"RX{k}", "e": x[0], "n": x[1]} for k, x in enumerate(rx_km)], "ships": ships}


# ---------------------------------------------------------------------------------------------------- run
def run(chart: Chart = STRAIT, episodes: int = 300, seed: int = 1, flights: int = 10, radars_km=None, path_km=None) -> dict:
    from ew_toolbox.engage.agent import QAgent, always, rule_of_thumb
    from ew_toolbox.engage.model import (
        ACTIONS,
        BARRAGE,
        SEARCH,
        SILENT,
        SPOT,
        TRACK,
        Engagement,
        Radar,
        Scenario,
        albersheim_snr_db,
    )

    spots = radars_km or {"A": (-95.0, -110.0), "B": (-10.0, 10.0), "C": (30.0, 50.0), "D": (70.0, 120.0)}
    radars = [Radar(name, en, freq_hz=(2.9 + 0.2 * i) * 1e9, phase=0.1 + 0.23 * i) for i, (name, en) in enumerate(spots.items())]
    path = [tuple(p) for p in (path_km or [(-150.0, -160.0), (-60.0, -40.0), (10.0, 60.0), (90.0, 190.0)])]
    sc = Scenario(radars, path, frame=chart.frame)
    agent = QAgent(seed=seed)
    agent.train(episodes)
    policies = {"always silent": always(SILENT), "always barrage": always(BARRAGE), "always spot": always(SPOT),
                "jam once tracked": rule_of_thumb, "learned": agent.policy}
    eng = Engagement(sc)
    table = []
    for name, pol in policies.items():
        runs = [eng.run(pol, s) for s in range(flights)]
        table.append({"policy": name, "cost": round(float(np.mean([h.total for h in runs])), 1),
                      "tracked_s": round(float(np.mean([h.tracked_s for h in runs])), 0)})
    flight_seed = 0
    hist = eng.run(agent.policy, flight_seed)
    m, n = eng.range_km.shape
    draws = np.random.default_rng(flight_seed).random((m, n))
    e, nn, heading = sc.position(eng.t)
    plots = [[] for _ in range(m)]
    prev = np.zeros(m, int)
    for k in range(n):
        act, threat = int(hist.action[k]), int(hist.target[k])
        for i in range(m):
            level = act if act != SPOT else (SPOT if i == threat else SILENT)
            if prev[i] == TRACK or eng.passes[i, k]:
                hit = bool(draws[i, k] < eng.pd[level, TRACK if prev[i] == TRACK else SEARCH, i, k])
                plots[i].append([float(eng.t[k]), round(float(eng.range_km[i, k]), 2), round(float(eng.bearing[i, k]), 2),
                                 int(hit), int(prev[i] == TRACK)])
        prev = hist.mode[k].copy()
    out_radars = []
    for i, rd in enumerate(sc.radars):
        reach = rd.detect_km * 10 ** ((rd.snr_ref_db + 10 * np.log10(sc.rcs_m2) - float(albersheim_snr_db(0.5, rd.pfa))) / 40)
        lat, lon = chart.en_to_latlon(*rd.en_km)
        out_radars.append({"name": rd.name, "e": rd.en_km[0], "n": rd.en_km[1], "lat": round(float(lat), 2), "lon": round(float(lon), 2),
                           "freq_ghz": rd.freq_hz / 1e9, "scan_s": rd.scan_s, "phase": rd.phase, "beamwidth_deg": rd.beamwidth_deg,
                           "reach_km": round(float(reach), 1),
                           "burn_spot_km": round(sc.jammer.burn_through_km(rd, sc.rcs_m2, sc.jammer.spot_hz), 2),
                           "burn_barrage_km": round(sc.jammer.burn_through_km(rd, sc.rcs_m2, sc.jammer.barrage_hz), 2),
                           "snr_db": _r(rd.snr_db(eng.range_km[i], sc.rcs_m2), 1),
                           "js_barrage_db": _r(sc.jammer.js_db(rd, eng.range_km[i], sc.rcs_m2, sc.jammer.barrage_hz), 1),
                           "js_spot_db": _r(sc.jammer.js_db(rd, eng.range_km[i], sc.rcs_m2, sc.jammer.spot_hz), 1),
                           "range_km": _r(eng.range_km[i], 2), "bearing_deg": _r(eng.bearing[i], 1), "plots": plots[i]})
    events = []
    last_mode, last_act = np.zeros(m, int), (0, -1)
    for k in range(n):
        for i in range(m):
            if hist.mode[k, i] != last_mode[i]:
                events.append({"t": float(eng.t[k]), "kind": "track" if hist.mode[k, i] == TRACK else "drop", "radar": i})
        act = (int(hist.action[k]), int(hist.target[k]))
        if act != last_act:
            events.append({"t": float(eng.t[k]), "kind": "jam", "action": ACTIONS[act[0]], "radar": act[1]})
        last_mode, last_act = hist.mode[k].copy(), act
    return {"id": "run", "duration": float(eng.t[-1]), "dt": sc.dt_s, "alt_km": sc.alt_m / 1e3, "speed_ms": sc.speed_ms,
            "rcs_m2": sc.rcs_m2, "jammer": {"erp_dbw": sc.jammer.erp_dbw, "barrage_mhz": sc.jammer.barrage_hz / 1e6,
                                             "spot_mhz": sc.jammer.spot_hz / 1e6},
            "path": [list(p) for p in path], "e": _r(e, 3), "n": _r(nn, 3), "heading": _r(heading, 1),
            "action": hist.action.tolist(), "target": hist.target.tolist(), "mode": hist.mode.T.tolist(),
            "strobe": hist.strobe.T.astype(int).tolist(), "cost": _r(np.cumsum(hist.cost), 2),
            "actions": list(ACTIONS), "radars": out_radars, "events": events, "policies": table,
            "tracked_s": float(hist.tracked_s), "total_cost": round(float(hist.total), 1), "episodes": episodes,
            "costs": {"track": sc.costs.track, "triangulated": sc.costs.triangulated, "bearing": sc.costs.bearing,
                      "transmit": sc.costs.transmit}}


def write_scenes(out_dir: str, chart: Chart = STRAIT, log=None) -> dict:
    """Run the three scenes and write ``hunt.json``, ``scan.json`` and ``run.json`` into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    sizes = {}
    for build in (hunt, scan, run):
        data = build(chart)
        path = os.path.join(out_dir, f"{data['id']}.json")
        with open(path, "w") as f:
            json.dump(data, f, separators=(",", ":"))
        sizes[data["id"]] = os.path.getsize(path)
        if log:
            log(f"  {data['id']}.json  {sizes[data['id']] / 1e3:.0f} kB")
    return sizes
