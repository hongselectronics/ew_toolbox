"""One connected mission on the invented coast, run six ways.

A strike package (four strikers in formation, two escorts with receivers and anti-radiation
missiles, a stand-off jammer over the sea) crosses the coast to a point inland and comes back. A
defender's network waits for it: two search radars on the range, an early-warning aircraft behind
it linked by radio or through a relay satellite, a command post, and two batteries whose
fire-control radars guard the pass and whose missiles follow the radars' locks. The six runs add
one thing at a time:

``alone``      the package flies straight in at height, with nothing to help it
``masked``     it comes in low and through the pass, with the relief between it and the radars
``jammed``     the stand-off jammer is switched on, and each aircraft has a towed decoy and chaff (soft kill)
``cut``        the jammer also fills the defender's radio link and the relay satellite's uplink with noise
``sead``       the escorts fire at the fire-control radars that lock on (hard kill)
``protected``  the defender answers: sidelobe cancellers, frequency agility, hopping links, emission control, decoys, navigation jamming

The result of each run is how many of the six aircraft come home, and how many strikers were still
flying over the target. *Exposure*, the seconds each aircraft spends locked by a fire-control radar
inside its battery's envelope, is kept beside it; it stops counting for an aircraft once it is shot
down. Every site and aircraft is invented and every parameter notional.
"""

from __future__ import annotations

import numpy as np

from .coast import Sheet, invented
from .engine import Engine, LinkJammer, NoiseJammer, RadarSet, Rules, Unit, gnss_denied_km, gnss_footprint

VARIANTS = {
    "alone": {"label": "Alone, at height", "route": "direct", "flags": {}},
    "masked": {"label": "Low, through the pass", "route": "masked", "flags": {}},
    "jammed": {"label": "With jamming and decoys", "route": "masked", "flags": {"jam": True, "cm": True}},
    "cut": {"label": "With the links jammed", "route": "masked", "flags": {"jam": True, "cm": True, "linkjam": True}},
    "sead": {"label": "With missiles", "route": "masked", "flags": {"jam": True, "cm": True, "linkjam": True, "arm": True}},
    "protected": {"label": "Against a protected defender", "route": "masked",
                  "flags": {"jam": True, "cm": True, "linkjam": True, "arm": True, "emcon": True, "gnss": True, "cancel": True, "agile": True, "hop": True}},
}


def _fly(points, speed_ms: float, steps: int, dt: float) -> np.ndarray:
    """East and north along straight legs at a steady speed, holding the last point when the route ends."""
    p = np.asarray(points, float)
    leg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s = np.minimum(np.arange(steps) * dt * speed_ms / 1e3, leg[-1])
    return np.c_[np.interp(s, leg, p[:, 0]), np.interp(s, leg, p[:, 1])]


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    pad = np.r_[np.full(n, x[0]), x, np.full(n, x[-1])]
    return np.convolve(pad, np.ones(2 * n + 1) / (2 * n + 1), mode="valid")


def _racetrack(centre, half_km: float, alt_m: float, speed_ms: float, steps: int, dt: float, phase: float = 0.0) -> np.ndarray:
    """A long east-west loop at a steady height."""
    lap = 4 * half_km + 2 * np.pi * 8.0
    a = 2 * np.pi * (np.arange(steps) * dt * speed_ms / 1e3 / lap + phase)
    return np.c_[centre[0] + half_km * np.cos(a), centre[1] + 8.0 * np.sin(a), np.full(steps, alt_m)]


def _package(sheet: Sheet, route: str, steps: int, dt: float) -> dict:
    """Paths of the strikers and escorts, and when the formation changes shape."""
    speed = 240.0
    if route == "direct":
        lead2 = _fly([(250, 4), (252, 150), (258, 305), (270, 318), (284, 300), (262, 150), (262, 4)], speed, steps, dt)
        alt = np.full(steps, 6000.0)
        wall = np.ones(steps)
    else:
        lead2 = _fly([(250, 4), (252, 128), (252, 160), (251, 205), (252, 250), (258, 305), (268, 316), (280, 300), (256, 250), (254, 205), (256, 150), (262, 4)], speed, steps, dt)
        ground = np.maximum.reduce([sheet.ground_m(lead2[:, 0] + de, lead2[:, 1] + dn) for de in (-1.5, 0, 1.5) for dn in (-1.5, 0, 1.5)])
        alt = _smooth(np.maximum.accumulate(np.r_[ground, ground[-1:]])[:0].size * 0 + _smooth(ground, 8), 6) + 150.0
        wall = _smooth(np.where((lead2[:, 1] > 135) & (lead2[:, 1] < 262), 0.0, 1.0), 20)       # line abreast over the sea and the plain, in trail through the pass
    vel = np.gradient(lead2, axis=0)
    hdg = np.arctan2(_smooth(vel[:, 0], 6), _smooth(vel[:, 1], 6))
    right = np.c_[np.cos(hdg), -np.sin(hdg)]
    k = np.arange(steps, dtype=float)

    def wing(side_km: float, behind_s: float, ahead_s: float = 0.0, up_m: float = 0.0, loose: float = 1.0) -> np.ndarray:
        w = 1.0 - (1.0 - wall) * loose
        at = np.clip(k - behind_s / dt * (1.0 - w) + ahead_s / dt, 0, steps - 1)
        e, n = np.interp(at, k, lead2[:, 0]) + right[:, 0] * side_km * w, np.interp(at, k, lead2[:, 1]) + right[:, 1] * side_km * w
        z = np.maximum(np.interp(at, k, alt), sheet.ground_m(e, n) + 120.0) + up_m
        return np.c_[e, n, z]

    paths = {"S1": wing(0.0, 0.0), "S2": wing(2.0, 9.0), "S3": wing(-2.0, 18.0), "S4": wing(4.0, 27.0),
             "E1": wing(7.0, 0.0, ahead_s=70.0, up_m=120.0, loose=0.75), "E2": wing(-7.0, 0.0, ahead_s=55.0, up_m=120.0, loose=0.75)}
    change = np.flatnonzero(np.diff((wall > 0.5).astype(int)))
    return {"paths": paths, "changes": [(int(i), "line abreast" if wall[i + 1] > 0.5 else "trail") for i in change]}


def build(sheet: Sheet, route: str = "masked", duration_s: float = 2640.0, dt: float = 1.0) -> list:
    """The units of the mission with their paths."""
    steps = int(duration_s / dt) + 1
    here = lambda e, n, mast: np.tile([e, n, float(sheet.ground_m(e, n)) + mast], (steps, 1))      # noqa: E731
    site = lambda e, n, r=6.0: sheet.high_ground(e, n, r)                                          # noqa: E731
    search = dict(role="search", band="L", freq_hz=1.3e9, erp_dbw=85.0, bandwidth_hz=1e6, detect_km=170.0, scan_s=10.0, reach_km=380.0)
    fire = dict(role="fire", band="X", freq_hz=9.0e9, erp_dbw=80.0, bandwidth_hz=5e6, detect_km=75.0, scan_s=1.0, reach_km=110.0, engage_km=70.0)
    pack = _package(sheet, route, steps, dt)
    units = [Unit(f"S{i}", f"Striker {i}", "blue", "striker", pack["paths"][f"S{i}"], rcs_m2=3.0, towed=1, chaff=2) for i in (1, 2, 3, 4)]
    units += [Unit(f"E{i}", f"Escort {i}", "blue", "escort", pack["paths"][f"E{i}"], rcs_m2=3.0, esm=True, arms=2, towed=1, chaff=2) for i in (1, 2)]
    units.append(Unit("J", "Stand-off jammer", "blue", "jammer", _racetrack((250, 52), 34.0, 9000.0, 210.0, steps, dt), rcs_m2=25.0,
                      jammer=NoiseJammer(erp_dbw=33.0, bandwidth_hz=300e6, bands=("L", "S"), on_s=60.0, off_s=(steps - 1) * dt - 30.0),
                      linkjam=LinkJammer(erp_dbw=33.0, uplink_dbw=50.0, on_s=60.0, off_s=(steps - 1) * dt - 30.0)))   # on before the package can be seen, off once it is away
    e1, e2, cp = site(150, 170, 5.0), site(345, 168, 5.0), (268.0, 314.0)             # the search radars on coastal hills, the command post where the package is going
    b1, b2 = (222.0, 276.0), (276.0, 298.0)                                                # the batteries on the plain behind the range, between the coast and what they guard
    units += [Unit("R1", "Search radar West", "red", "search", here(*e1, 30.0), radar=RadarSet(**search), link="land"),
              Unit("R2", "Search radar East", "red", "search", here(*e2, 30.0), radar=RadarSet(**search), link="radio"),   # no land line: the range is in the way, so the relay satellite carries it
              Unit("A", "Early-warning aircraft", "red", "aew", _racetrack((225, 322), 60.0, 5000.0, 200.0, steps, dt, 0.3), rcs_m2=40.0,
                   radar=RadarSet(role="search", band="S", freq_hz=3.0e9, erp_dbw=82.0, bandwidth_hz=2e6, detect_km=210.0, scan_s=10.0, reach_km=420.0), link="radio"),
              Unit("B1", "Battery 1", "red", "battery", here(*b1, 15.0), radar=RadarSet(**fire), sams=8),
              Unit("B2", "Battery 2", "red", "battery", here(*b2, 15.0), radar=RadarSet(**fire), sams=8),
              Unit("C", "Command post", "red", "command", here(*cp, 20.0)),
              Unit("D1", "Decoy 1", "red", "decoy", here(b1[0] + 0.45, b1[1] - 0.35, 8.0), guards="B1"),
              Unit("D2", "Decoy 2", "red", "decoy", here(b2[0] - 0.4, b2[1] + 0.4, 8.0), guards="B2"),
              Unit("G", "Navigation jammer", "red", "gnss", here(*site(262, 290, 4.0), 12.0), erp_dbw=10.0)]
    for u in units:
        u.changes = pack["changes"] if u.id == "S1" else []
    return units


def play(sheet: Sheet | None = None, run: str = "protected", seed: int = 5, duration_s: float = 2640.0, dt: float = 1.0):
    """One run of the mission: the sheet, the units with their paths, and everything the engine recorded."""
    sheet = sheet or invented()
    v = VARIANTS[run]
    units = build(sheet, v["route"], duration_s, dt)
    result = Engine(sheet, units, Rules(), dt).run(seed=seed, **v["flags"])
    result.update(label=v["label"], route=v["route"], dt=dt)
    return sheet, units, result


def spread(sheet: Sheet | None = None, seeds: int = 20, duration_s: float = 2640.0, dt: float = 1.0, variants=None) -> dict:
    """Each run played ``seeds`` times with different draws: the mean and the range of how it ends.

    One seed is one story. Every detection and every miss is a draw, so another seed tells another story;
    this says how much of a result belongs to the run and how much to the dice. Returns, for each run,
    the mean, min and max of home, arrived, sams and exposure_s. The count
    ``plays_with_battery_loss`` includes a play once if any battery was destroyed.
    """
    sheet, rules, out = sheet or invented(), Rules(), {}
    for key, v in (variants or VARIANTS).items():
        units = build(sheet, v["route"], duration_s, dt)
        eng, over = Engine(sheet, units, rules, dt), float(np.argmax(units[0].path[:, 1]) * dt)
        got = {"home": [], "arrived": [], "sams": [], "exposure_s": []}
        batteries = {u.id for u in units if u.role == "battery"}
        losses = 0
        for seed in range(seeds):
            res = eng.run(seed=seed, **v["flags"])
            down = res["dead_at"]
            if not batteries.isdisjoint(down):
                losses += 1
            got["home"].append(sum(u.role in ("striker", "escort") and u.id not in down for u in units))
            got["arrived"].append(sum(u.role == "striker" and down.get(u.id, np.inf) > over for u in units))
            got["sams"].append(res["summary"]["sams"])
            got["exposure_s"].append(res["summary"]["exposure_s"])
        out[key] = {"label": v["label"], "plays": seeds, **{name: {"mean": round(float(np.mean(x)), 2), "min": float(np.min(x)), "max": float(np.max(x))} for name, x in got.items()}}
        out[key]["plays_with_battery_loss"] = losses
    return out


def mission(sheet: Sheet | None = None, seed: int = 5, duration_s: float = 2640.0, dt: float = 1.0, variants=None) -> dict:
    """Run the mission each way and return everything the web page needs, as plain numbers."""
    sheet = sheet or invented()
    rules, out, routes, units_out = Rules(), {}, {}, None
    q = lambda a, d=2: np.round(np.asarray(a, float), d).tolist()                                  # noqa: E731
    for key, v in (variants or VARIANTS).items():
        units = build(sheet, v["route"], duration_s, dt)
        eng = Engine(sheet, units, rules, dt)
        res = eng.run(seed=seed, **v["flags"])
        for i, shape in units[0].changes:
            res["events"].append({"t": i * dt, "kind": "formation", "text": f"The strikers close into {shape}", "unit": "S1", "target": ""})
        res["events"].sort(key=lambda e: e["t"])
        lead = units[0].path
        over = float(np.argmax(lead[:, 1]) * dt)                                               # when the lead is deepest inland
        seen = res["summary"]["first_seen_s"]
        down = res["dead_at"]
        res["summary"].update(over_target_s=over, warning_s=None if seen is None else round(max(over - seen, 0.0), 1),
                              arrived=sum(u.role == "striker" and down.get(u.id, np.inf) > over for u in units),      # strikers still flying when the lead is over the target
                              home=sum(u.role in ("striker", "escort") and u.id not in down for u in units))
        for m in res["missiles"]:
            m["track"], m["from"], m["end"] = [[round(p[0], 2), round(p[1], 2), round(p[2] / 1e3, 3)] for p in m["track"]], q(m["from"], 1), q(m["end"], 2)
        res.update(label=v["label"], route=v["route"])
        out[key] = res
        if v["route"] not in routes:
            routes[v["route"]] = {u.id: {"e": q(u.path[::2, 0]), "n": q(u.path[::2, 1]), "alt": q(u.path[::2, 2] / 1e3, 3)} for u in units if u.flies}
        if units_out is None:
            units_out = [{"id": u.id, "name": u.name, "side": u.side, "role": u.role, "flies": u.flies,
                          **({} if u.flies else {"e": round(float(u.path[0, 0]), 2), "n": round(float(u.path[0, 1]), 2), "alt": round(float(u.path[0, 2]) / 1e3, 3)}),
                          **({"radar": {"role": u.radar.role, "band": u.radar.band, "detect_km": u.radar.detect_km, "reach_km": u.radar.reach_km,
                                        "engage_km": u.radar.engage_km, "scan_s": u.radar.scan_s, "beamwidth_deg": u.radar.beamwidth_deg,
                                        **({"cue_s": u.radar.cue_s, "alone_s": u.radar.alone_s, "alone_db": u.radar.alone_db} if u.radar.role == "fire" else {})}} if u.radar else {}),
                          **({"link": u.link} if u.link else {}), **({"linkjam": {"erp_dbw": u.linkjam.erp_dbw, "uplink_dbw": u.linkjam.uplink_dbw}} if u.linkjam else {}),
                          **({"floors": sheet.floors(float(u.path[0, 0]), float(u.path[0, 1]), float(u.path[0, 2]), u.radar.engage_km or u.radar.detect_km)}
                             if u.radar and not u.flies else {}),
                          **({"guards": u.guards} if u.guards else {}), **({"arms": u.arms} if u.arms else {}), **({"sams": u.sams} if u.sams else {}),
                          **({"towed": u.towed, "chaff": u.chaff} if u.towed or u.chaff else {})} for u in units]
    g = next(u for u in build(sheet, "masked", 10.0, dt) if u.role == "gnss")
    denied_km = gnss_denied_km(g.erp_dbw, rules.gnss_threshold_db)
    foot = gnss_footprint(sheet, g.path[0], g.erp_dbw, 150.0, rules.gnss_threshold_db)                 # for a receiver 150 m up, as the package flies
    cell = (2 * sheet.step) ** 2
    shadow = 1.0 - float((foot > 0).sum() * cell / (np.pi * denied_km ** 2))
    picture = np.where(foot > 0, 110 + 145 * np.clip(foot / 30.0, 0, 1), 0).astype(np.uint8)
    return {"id": "ops", "sheet": sheet.name, "duration": duration_s, "dt": dt, "path_dt": 2 * dt, "reach_dt": 4 * dt, "units": units_out, "routes": routes,
            "variants": out, "order": list(out),
            "rules": {"arm_range_km": rules.arm_range_km, "arm_speed_kms": rules.arm_speed_kms, "lethal_m": rules.lethal_m, "dark_s": rules.dark_s,
                      "seeker_deg": rules.seeker_deg, "gnss_threshold_db": rules.gnss_threshold_db, "canceller_db": rules.canceller_db, "agile_db": rules.agile_db,
                      "sam_after_s": rules.sam_after_s, "sam_speed_kms": rules.sam_speed_kms, "sam_lethal_m": rules.sam_lethal_m, "chaff_x": rules.chaff_x,
                      "link_erp_dbw": rules.link_erp_dbw, "relay_erp_dbw": rules.relay_erp_dbw, "link_need_db": rules.link_need_db, "hop_db": rules.hop_db,
                      "gnss_erp_w": round(10 ** (g.erp_dbw / 10.0), 1), "gnss_denied_km": round(denied_km, 1),
                      "gnss_denied_antijam_km": round(gnss_denied_km(g.erp_dbw, rules.gnss_threshold_db + 25.0), 1), "gnss_shadow_pct": round(100 * shadow)},
            "gnss_file": "ops_gnss.png", "images": {"ops_gnss.png": picture}}
