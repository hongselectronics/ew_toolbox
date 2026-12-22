"""The demo's scenes, computed by the toolbox and written as JSON for the web page.

``hunt``   two aircraft locate a ship's emitter from time and Doppler differences, look by look
``scan``   three shore receivers locate ships from the timing of their rotating radar beams
``run``    an aircraft with a noise jammer flies past four search-and-track radars
``sar``    a radar satellite images the sheet's relief, a jammer stripes the image, and one ship is brought into focus;
           five more scenarios come from :mod:`.radar`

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
from .spectrum import MAST_M, pulse_spectrum, tone_spectrum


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
HUNTED = (                                                               # what else the two aircraft can be set to find: invented, like the ship
    {"name": "Coast radar", "noun": "radar", "kind": "site", "intro": "An air-search radar on the far coast sweeps on {f} MHz, in short pulses that time well.",
     "at_km": (109.0, 50.0), "f0": 3.0e9, "sig_t": 50e-9, "sig_f": 0.3, "span_km": 6.4},
    {"name": "Radio relay", "noun": "relay", "kind": "site", "intro": "A relay on a headland sends a steady, narrow signal on {f} MHz. It times poorly, but its Doppler shift reads to a hair.",
     "at_km": (-90.0, 79.0), "f0": 0.4e9, "sig_t": 2e-6, "sig_f": 0.02, "span_km": 6.4},
)


def hunt(chart: Chart = STRAIT, snapshots: int = 12, spacing_s: float = 10.0, seed: int = 3, ship_km=(5.0, 20.0),
         starts_km=((-40.0, -50.0), (35.0, -55.0)), velocities_ms=((0.0, 220.0), (200.0, 0.0)), f0: float = 1.0e9, sig_t: float = 100e-9,
         sig_f: float = 0.1, span_km: float = 3.2, what=None, more: bool = True, heights_m=None) -> dict:
    from contourpy import contour_generator  # noqa: F401  (matplotlib's own dependency)

    from ew_toolbox.geoloc.observables import TDOAFDOA, LinearTrack
    from ew_toolbox.geoloc.solver import locate

    fr, alt_m = chart.frame, 8000.0
    start, vel = [tuple(s) for s in starts_km], [tuple(v) for v in velocities_ms]
    ac = [LinearTrack(fr, (s[0] * 1e3, s[1] * 1e3), v, alt_m) for s, v in zip(start, vel)]
    times = np.arange(snapshots) * spacing_s
    full = TDOAFDOA(ac, f0, times, sig_t, sig_f)
    truth = fr.ground(*ship_km)
    z = full.measure(truth, np.random.default_rng(seed))
    e = np.arange(-110.0, 120.01, 0.5)
    n = np.arange(-70.0, 130.01, 0.5)
    ee, nn = np.meshgrid(e, n)
    surface = fr.ground(ee, nn)
    half = span_km * 1.7 / 3.2                                         # a close-up grid round the emitter, for the inset
    le = ship_km[0] + np.linspace(-half, half, 171)
    ln = ship_km[1] + np.linspace(-half, half, 171)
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
                      "tdoa_near": contours(le, ln, near[..., 0] * 1e6, tdoa * 1e6, tol=0.001 * span_km / 3.2, min_km=0.2 * span_km / 3.2),
                      "fdoa_near": contours(le, ln, near[..., 1], fdoa, tol=0.001 * span_km / 3.2, min_km=0.2 * span_km / 3.2),
                      "fix": [round(fe, 4), round(fn, 4)], "ellipse": ellipse_en(chart, fix),
                      "axes_km": [round(2 * major / 1e3, 3), round(2 * minor / 1e3, 3)],
                      "miss_m": round(float(np.hypot(*fix.offset_en(truth))), 1)})
    lat, lon = chart.en_to_latlon(*ship_km)
    what = what or {"name": "Ship", "noun": "ship", "kind": "ship", "intro": "A ship in mid-strait transmits on {f} MHz."}
    out = {"id": "hunt", "duration": float(times[-1] + 8.0), "alt_km": alt_m / 1e3, "f0_mhz": f0 / 1e6,
           "sigma_tdoa_ns": sig_t * 1e9, "sigma_fdoa_hz": sig_f, "spacing_s": spacing_s, "span_km": span_km,
           "name": what["name"], "noun": what["noun"], "kind": what["kind"], "intro": what["intro"].format(f=f"{f0 / 1e6:,.0f}"),
           "aircraft": [{"name": f"RX{i}", "p0": list(start[i]), "v_ms": list(vel[i])} for i in range(2)],
           "ship": {"e": ship_km[0], "n": ship_km[1], "lat": round(float(lat), 3), "lon": round(float(lon), 3)},
           "snaps": snaps}
    out["spectrum"] = tone_spectrum(full, truth, out["duration"], seed + 1000, chart, heights_m, ship_km)
    if more:                                                          # the same two aircraft and the same looks, on other emitters
        out["more"] = [hunt(chart, snapshots, spacing_s, seed + 1 + i, h["at_km"], starts_km, velocities_ms, h["f0"], h["sig_t"], h["sig_f"], h["span_km"], h, False, heights_m)
                       for i, h in enumerate(HUNTED)]
    return out


# ---------------------------------------------------------------------------------------------------- scan
def scan(chart: Chart = STRAIT, seed: int = 1, duration_s: float = 20.0, receiver_height_m: float = 400.0, level_db: float = -20.0,
         ripple: float = 0.003, ships_km=((60.0, 30.0), (80.0, 70.0), (50.0, 55.0)),
         receivers_km=((100.0, -15.0), (118.0, 50.0), (132.0, 85.0)), heights_m=None) -> dict:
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
        ships[-1]["spectrum"] = pulse_spectrum(em, sc.phase_deg[i], ships_km[i], vel[i], rx_km, duration_s, chart, heights_m, receiver_height_m)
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
            "horizon_km": round(radio_horizon_km(receiver_height_m, MAST_M), 1), "farthest_km": round(far, 1),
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


def sar(chart: Chart = STRAIT, heights_m=None, seed: int = 4, track_e_km: float = -420.0, altitude_km: float = 600.0,
        speed_kms: float = 7.5, swath_km=(220.0, 620.0), wavelength_m: float = 0.0555, bandwidth_hz: float = 50e6,
        antenna_m: float = 10.0, ships_km=((60.0, 30.0), (80.0, 70.0), (50.0, 55.0), (5.0, 20.0)),
        jammer_km=(20.0, 56.0), jammer_erp_w: float = 1e3, more: bool = True, detail: float = 1.0) -> dict:
    """A radar satellite passes west of the sheet, looking east, and images it.

    ``heights_m`` is the sheet's relief (:meth:`Chart.heights`, row 0 at the north edge); without
    it the sheet is open sea. The wide image is :func:`ew_toolbox.sar.relief_image` over the swath,
    with the ships added as bright cells and a noise jammer's stripe at the level
    :func:`ew_toolbox.sar.jamming_to_signal_db` gives. The close-up of the first ship is formed from
    simulated echoes by backprojection, and kept at six aperture lengths. The two images are
    returned under ``images`` as 8-bit arrays; everything else is plain numbers.

    With ``more``, five further scenarios from :mod:`ew_toolbox.web.radar` come under that key, with
    their pictures: a spotlight dwell, a moving ship, a repeater's false ships and height from fringes.
    ``detail`` below 1 coarsens their pixels.
    """
    from .. import sar as model

    w, h = chart.size
    step, rng = chart.step, np.random.default_rng(seed)
    z = np.zeros((h, w)) if heights_m is None else np.asarray(heights_m, float)
    alt = altitude_km * 1e3
    e0, e1 = track_e_km + swath_km[0], track_e_km + swath_km[1]
    c0, c1 = int(round((e0 - chart.e0) / step)), int(round((e1 - chart.e0) / step))
    c0, c1 = max(c0, 0), min(c1, w)
    near = (chart.e0 + c0 * step - track_e_km) * 1e3
    power, visible = model.relief_image(z[:, c0:c1], step * 1e3, alt, near, looks=8, seed=seed)
    rows_n = chart.n1 - (np.arange(h) + 0.5) * step

    def cell(e, n):
        return int(np.clip(round((chart.n1 - n) / step - 0.5), 0, h - 1)), int(np.clip(round((e - chart.e0) / step - 0.5) - c0, 0, c1 - c0 - 1))

    # The wide mode: 100 m cells, a 3 MHz pulse 50 microseconds long, 60 pulses added per cell.
    mid_inc = np.arctan2(sum(swath_km) / 2, altitude_km)
    sigma0_db = float(10 * np.log10(0.0133 * np.cos(mid_inc) / (np.sin(mid_inc) + 0.1 * np.cos(mid_inc)) ** 3))
    wide = {"peak_power_w": 4000.0, "antenna_gain_db": 45.0, "cell_m": 100.0, "time_bandwidth": 150.0, "pulses": 60}
    jam_range = float(np.hypot(jammer_km[0] - track_e_km, altitude_km)) * 1e3
    js_db = model.jamming_to_signal_db(jammer_erp_w, jam_range, wide["peak_power_w"], wide["antenna_gain_db"], sigma0_db,
                                       wide["cell_m"] ** 2, wide["time_bandwidth"], wide["pulses"])
    lobe_km = wavelength_m * jam_range / antenna_m / 1e3                                  # the beam's first null along the track
    stripe = 10 ** (js_db / 10.0) * np.sinc((rows_n - jammer_km[1]) / lobe_km) ** 2        # the antenna pattern, one way, as the beam goes by
    clean = power.copy()
    for e, n in ships_km:                                                                 # a ship is a few bright cells on a dark sea
        r, c = cell(e, n)
        clean[r, c] += 2.2
        for dr_, dc_ in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            clean[np.clip(r + dr_, 0, h - 1), np.clip(c + dc_, 0, c1 - c0 - 1)] += 0.45
    jammed = clean + stripe[:, None] * rng.gamma(8, 1.0 / 8, clean.shape)
    to_byte = lambda p: np.clip((10 * np.log10(np.maximum(p, 1e-6)) + 22.0) / 30.0, 0.0, 1.0)   # -22 dB to +8 dB about flat land
    wide_img = np.zeros((h, w), np.uint8)
    wide_img[:, c0:c1] = np.round(255 * to_byte(jammed) ** 1.15)
    hidden_km = float(np.sum(stripe > 1.0) * step)                                         # along-track length where jamming exceeds flat land
    ship_rows = [cell(e, n)[0] for e, n in ships_km]

    # The close-up: the first ship, from echoes. The whole footprint is the aperture, so the detail is half the antenna.
    ship_e, ship_n = ships_km[0]
    ground = (ship_e - track_e_km) * 1e3
    slant, inc = float(np.hypot(ground, alt)), float(np.arctan2(ground, alt))
    aperture = wavelength_m * slant / antenna_m                                            # the footprint at the ship
    n_pulses = 224
    along = np.linspace(-aperture / 2, aperture / 2, n_pulses)
    positions = np.c_[along, np.zeros(n_pulses), np.full(n_pulses, alt)]
    heading, length, beam = np.radians(32.0), 180.0, 26.0
    t = np.r_[np.linspace(-0.5, 0.5, 24), np.linspace(-0.5, 0.5, 24), np.linspace(-0.32, 0.22, 7)]
    side = np.r_[np.full(24, -0.5), np.full(24, 0.5), np.zeros(7)] * beam * np.r_[np.cos(np.linspace(-1.3, 1.3, 24)) ** 0.5, np.cos(np.linspace(-1.3, 1.3, 24)) ** 0.5, np.ones(7)]
    hull_x = t * length * np.cos(heading) - side * np.sin(heading)                         # along the track (north)
    hull_y = t * length * np.sin(heading) + side * np.cos(heading)                         # across it (east)
    amp = np.r_[rng.uniform(0.5, 1.0, 48), rng.uniform(1.8, 3.0, 7)]
    buoy = (-150.0, 110.0)                                                                 # a lone reflector to measure the detail on
    pts = np.c_[np.r_[hull_x, buoy[0]], ground + np.r_[hull_y, buoy[1]], np.zeros(len(t) + 1)]
    amps = np.r_[amp, 2.5] * np.exp(2j * np.pi * rng.uniform(size=len(t) + 1))
    hist = model.echoes(pts, amps, positions, wavelength_m, bandwidth_hz, margin_m=260.0, noise=0.9, seed=seed)
    px, half = 2.0, 200.0
    g = np.arange(-half, half, px)
    counts = [1, 14, 28, 56, 112, n_pulses]
    shots = model.backproject(hist, g, ground + g, snapshots=counts)
    final = np.abs(shots[-1])
    br, bc = int(round((buoy[1] + half) / px)), int(round((buoy[0] + half) / px))
    win = final[br - 12:br + 13, bc - 12:bc + 13]
    pr, pc = np.unravel_index(win.argmax(), win.shape)
    pr, pc = pr + br - 12, pc + bc - 12
    measured = {"along_m": round(float(model.width_3db(final[pr, pc - 14:pc + 15], px)), 2),
                "range_m": round(float(model.width_3db(final[pr - 14:pr + 15, pc], px)), 2)}
    top = float(np.percentile(final, 99.9))
    sprite = np.hstack([np.round(255 * np.clip(np.abs(s_) / (top * k / n_pulses) / (1.0 if k > 1 else 2.2), 0, 1) ** 0.62)[::-1] for s_, k in zip(shots, counts)]).astype(np.uint8)
    frames = [{"pulses": k, "aperture_km": round(aperture * (k - 1) / (n_pulses - 1) / 1e3, 3) if k > 1 else 0.0,
               "detail_m": round(model.cross_range_resolution(wavelength_m, slant, aperture * k / n_pulses), 1) if k > 1 else round(aperture, 0)}
              for k in counts]
    margin = 20.0
    pass_s = (chart.n1 - chart.n0 + 2 * margin) / speed_kms
    out = {"id": "sar", "duration": round(pass_s + 72.0, 1), "pass_s": round(pass_s, 2),
            "track": {"e": track_e_km, "n_start": chart.n0 - margin, "alt_km": altitude_km, "speed_kms": speed_kms},
            "swath": {"e0": chart.e0 + c0 * step, "e1": chart.e0 + c1 * step, "near_km": swath_km[0], "far_km": swath_km[1]},
            "radar": {"wavelength_cm": round(wavelength_m * 100, 2), "bandwidth_mhz": bandwidth_hz / 1e6, "antenna_m": antenna_m,
                      "wide": wide, "sigma0_db": round(sigma0_db, 1), "looks": 8},
            "ships": [{"name": "ABCD"[i], "e": e, "n": n} for i, (e, n) in enumerate(ships_km)],
            "jammer": {"e": jammer_km[0], "n": jammer_km[1], "erp_w": jammer_erp_w, "range_km": round(jam_range / 1e3, 1), "js_db": round(js_db, 1),
                       "lobe_km": round(lobe_km, 2), "hidden_km": round(hidden_km, 1),
                       "ships_hidden": ["ABCD"[i] for i, r in enumerate(ship_rows) if stripe[r] > 2.0]},
            "shadow_cells": int((~visible).sum()), "land_cells": int((z[:, c0:c1] > 0).sum()),
            "chip": {"ship": "A", "e": ship_e, "n": ship_n, "range_km": round(slant / 1e3, 1), "incidence_deg": round(float(np.degrees(inc)), 1),
                     "aperture_km": round(aperture / 1e3, 2), "dwell_s": round(aperture / (speed_kms * 1e3), 3), "pulses": n_pulses,
                     "slant_res_m": round(model.range_resolution(bandwidth_hz), 2),
                     "theory": {"along_m": round(0.886 * model.stripmap_limit(antenna_m), 2), "range_m": round(float(0.886 * model.range_resolution(bandwidth_hz) / np.sin(inc)), 2)},
                     "measured": measured, "limit_m": model.stripmap_limit(antenna_m), "px_m": px, "size": len(g), "across_m": 2 * half,
                     "frames": frames, "file": "sar_chip.png"},
            "file": "sar.png", "images": {"sar.png": wide_img, "sar_chip.png": sprite}}
    if more:
        from . import radar

        extra = radar.more(chart, heights_m, detail)
        clean_img = np.zeros((h, w), np.uint8)                                            # the same pass with the jammer off, for the scenarios it has no part in
        clean_img[:, c0:c1] = np.round(255 * to_byte(clean) ** 1.15)
        out["images"].update(extra.pop("images"), **{"sar_clean.png": clean_img})
        out["more"], out["clean_file"] = extra, "sar_clean.png"
    return out


def write_scenes(out_dir: str, chart: Chart = STRAIT, log=None, detail: float = 1.0, plays: int = 20) -> dict:
    """Run the scenes and write ``hunt.json``, ``scan.json``, ``standoff.json``, ``formation.json``, ``oth.json``, ``sar.json`` (with its pictures), ``isar.json``, ``cover.json``, ``df.json`` and ``gmti.json`` (the last two when the relief is baked) and ``ops.json`` (with its invented sheet) into ``out_dir``.

    The radar image is made from the relief already baked into ``out_dir`` as ``terrain.png``; without that file it shows open sea.
    ``detail`` below 1 coarsens the radar close-ups. ``plays`` is how many times each run of the mission is played with
    different draws for the averages beside its results; that takes most of the time, and 0 leaves them out.
    """
    from .chart import unpack_heights

    os.makedirs(out_dir, exist_ok=True)
    sizes = {}
    baked = os.path.join(out_dir, "terrain.png")
    heights = unpack_heights(baked) if os.path.exists(baked) else None
    if heights is not None and heights.shape != chart.size[::-1]:
        heights = None
    from .cover import cover
    from .dfscene import df
    from .formation import formation
    from .gmti import gmti
    from .isarscene import isar_scene
    from .oth import oth
    from .stand import standoff

    for build in (lambda c: hunt(c, heights_m=heights), lambda c: scan(c, heights_m=heights),
                  standoff, formation, lambda c: oth(detail=detail), lambda c: sar(c, heights, detail=detail),
                  lambda c: df(c, heights) if heights is not None else None,
                  lambda c: gmti(c, heights) if heights is not None else None, lambda c: isar_scene(c),
                  lambda c: cover(detail=detail)):
        data = build(chart)
        if data is None:                                                # a scene that needs the relief, run without it
            continue
        for name, pixels in data.pop("images", {}).items():
            from PIL import Image

            Image.fromarray(pixels, "L").save(os.path.join(out_dir, name), optimize=True)
            sizes[name] = os.path.getsize(os.path.join(out_dir, name))
            if log:
                log(f"  {name}  {sizes[name] / 1e3:.0f} kB")
        path = os.path.join(out_dir, f"{data['id']}.json")
        with open(path, "w") as f:
            json.dump(data, f, separators=(",", ":"))
        sizes[data["id"]] = os.path.getsize(path)
        if log:
            log(f"  {data['id']}.json  {sizes[data['id']] / 1e3:.0f} kB")
    from ..ops import invented, mission, spread  # the mission on the invented coast brings its own sheet

    coast = invented()
    coast.bake(out_dir)
    path = os.path.join(out_dir, "ops.json")
    data = mission(coast)
    if plays:
        data["spread"] = spread(coast, plays)
    for name, pixels in data.pop("images").items():
        from PIL import Image

        Image.fromarray(pixels, "L").save(os.path.join(out_dir, name), optimize=True)
    with open(path, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    sizes["ops"] = os.path.getsize(path)
    if log:
        log(f"  ops.json  {sizes['ops'] / 1e3:.0f} kB, with {coast.name}.png and {coast.name}_geo.json")
    return sizes
