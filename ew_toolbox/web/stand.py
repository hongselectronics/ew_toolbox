"""The live demo's stand-off scene: an aircraft that jams from outside three ships' weapons, and what they can still learn.

Four acts on one clock. The ships track the aircraft; its noise takes the range away but not the bearing, and three
bearings cross; a repeater walks one ship's range tracker off; and three decoys with repeaters fly in while the aircraft
leaves. Everything is invented, with textbook numbers (:mod:`ew_toolbox.engage.standoff`).
"""

from __future__ import annotations

import numpy as np

from ..engage import standoff as so
from ..engage.model import Jammer, Radar


def _r(a, places: int = 2) -> list:
    return [round(float(x), places) for x in np.asarray(a).ravel()]


def _racetrack(centre, half_km: float, radius_km: float, bearing_deg: float, speed_ms: float, t) -> np.ndarray:
    """Positions (km) round a racetrack whose straights run along ``bearing_deg``, at the times ``t``."""
    straight, turn = 2 * half_km, np.pi * radius_km
    s = (np.asarray(t, float) * speed_ms / 1e3) % (2 * straight + 2 * turn)
    x, y = np.zeros_like(s), np.zeros_like(s)                             # x along the straight, y across it
    a = s < straight
    x[a], y[a] = s[a] - half_km, -radius_km
    b = (s >= straight) & (s < straight + turn)
    ang = (s[b] - straight) / radius_km
    x[b], y[b] = half_km + radius_km * np.sin(ang), -radius_km * np.cos(ang)
    c = (s >= straight + turn) & (s < 2 * straight + turn)
    x[c], y[c] = half_km - (s[c] - straight - turn), radius_km
    d = s >= 2 * straight + turn
    ang = (s[d] - 2 * straight - turn) / radius_km
    x[d], y[d] = -half_km - radius_km * np.sin(ang), radius_km * np.cos(ang)
    h = np.radians(bearing_deg)
    return np.c_[centre[0] + x * np.sin(h) + y * np.cos(h), centre[1] + x * np.cos(h) - y * np.sin(h)]


def standoff(chart, ships=None, centre=(20.0, -150.0), jammer_erp_dbw: float = 33.0, rcs_m2: float = 5.0, bare_rcs_m2: float = 0.05,
             sigma_deg: float = 0.5, sidelobe_db: float = 30.0, seed: int = 3, dt: float = 2.0) -> dict:
    """Run the four acts and return what the page needs to draw them."""
    spots = ships or {"A": (-95.0, -110.0), "B": (-10.0, 10.0), "C": (30.0, 50.0)}
    radars = [Radar(name, en, freq_hz=(3.0 + 0.1 * i) * 1e9, erp_dbw=88.0, detect_km=130.0, phase=0.1 + 0.23 * i) for i, (name, en) in enumerate(spots.items())]
    jammer = Jammer(erp_dbw=jammer_erp_dbw)
    acts = {"noise": [100.0, 360.0], "walk": [360.0, 580.0], "decoys": [580.0, 1060.0]}   # long enough to read each caption at the page's usual speed
    t = np.arange(0.0, acts["decoys"][1] + dt, dt)
    speed, dash, leave = 220.0, 300.0, acts["decoys"][0]
    path = _racetrack(centre, 22.0, 8.0, 50.0, speed, t)
    k0 = int(leave / dt)                                                  # then it turns for home, to the south-east
    away = np.radians(135.0)
    path[k0:] = path[k0] + np.outer((t[k0:] - leave) * dash / 1e3, [np.sin(away), np.cos(away)])
    step = np.gradient(path, axis=0)
    heading = np.degrees(np.arctan2(step[:, 0], step[:, 1])) % 360.0
    site = np.array([r.en_km for r in radars], float)
    rng_km = np.linalg.norm(path[None, :, :] - site[:, None, :], axis=2)  # (ships, time)
    brg = np.degrees(np.arctan2(path[None, :, 0] - site[:, None, 0], path[None, :, 1] - site[:, None, 1])) % 360.0
    noisy = (t >= acts["noise"][0]) & (t < acts["noise"][1])
    reach = [so.reach_km(r, rcs_m2) for r in radars]
    burn = [so.burn_through_km(r, jammer, rcs_m2, jammer.barrage_hz) for r in radars]
    cover = np.array([[so.reach_under_noise_km(r, rcs_m2, so.noise_over_noise_db(r, jammer, d, jammer.barrage_hz, sidelobe_db)) if on else reach[i]
                       for d, on in zip(rng_km[i], noisy)] for i, r in enumerate(radars)])
    seen = np.where(noisy[None, :], rng_km <= np.array(burn)[:, None], rng_km <= np.array(reach)[:, None])

    rng = np.random.default_rng(seed)                                     # the bearings three jammed radars report, and where they cross
    kf = int((acts["noise"][0] + 0.55 * (acts["noise"][1] - acts["noise"][0])) / dt)
    told = brg[:, kf] + sigma_deg * rng.standard_normal(len(radars))
    p, major, minor, lie = so.bearing_fix(site, told, sigma_deg)
    two = so.bearing_fix(site[:2], told[:2], sigma_deg)

    walk = so.range_gate_pull_off(seed=seed)
    lead = so.range_gate_pull_off(leading_edge=True, seed=seed)
    weak = so.range_gate_pull_off(js_db=-6.0, seed=seed)
    every = 4                                                             # 0.2 s between the points the page draws

    d_speed, names = 160.0, ["1", "2", "3"]
    td = t[k0:] - leave
    decoys, closest = [], []
    for name, aim in zip(names, site):
        toward = (aim - path[k0]) / np.linalg.norm(aim - path[k0])
        dp = path[k0] + np.outer(td * d_speed / 1e3, toward)
        dr = np.linalg.norm(dp[None, :, :] - site[:, None, :], axis=2)
        inside = np.where(dr.min(axis=0) <= so.reach_km(radars[0], bare_rcs_m2))[0]
        decoys.append({"name": name, "e": _r(dp[:, 0]), "n": _r(dp[:, 1]), "bare_s": None if not len(inside) else round(float(leave + td[inside[0]]), 0)})
        closest.append(float(dr.min()))
    tracks = {}
    for i, r in enumerate(radars):                                        # what each ship's picture holds once the decoys fly: the aircraft while in reach, and every decoy
        count = seen[i].astype(int)
        for d in decoys:
            dr = np.hypot(np.array(d["e"]) - site[i, 0], np.array(d["n"]) - site[i, 1])
            count[k0:] += (dr <= reach[i]).astype(int)
        tracks[r.name] = count.tolist()
    gone = np.where(~seen[:, k0:].any(axis=0))[0]
    out_radars = []
    for i, r in enumerate(radars):
        lat, lon = chart.en_to_latlon(*r.en_km)
        out_radars.append({"name": r.name, "e": r.en_km[0], "n": r.en_km[1], "lat": round(float(lat), 2), "lon": round(float(lon), 2), "freq_ghz": round(r.freq_hz / 1e9, 1),
                           "scan_s": r.scan_s, "phase": r.phase, "beamwidth_deg": r.beamwidth_deg, "reach_km": round(reach[i], 1), "burn_km": round(burn[i], 1),
                           "cover_km": _r(cover[i], 1), "range_km": _r(rng_km[i], 1), "bearing_deg": _r(brg[i], 1), "seen": seen[i].astype(int).tolist(),
                           "told_deg": round(float(told[i]), 2)})
    return {"id": "standoff", "duration": float(t[-1]), "dt": dt, "acts": acts, "rcs_m2": rcs_m2, "speed_ms": speed,
            "aircraft": {"e": _r(path[:, 0]), "n": _r(path[:, 1]), "heading": _r(heading, 1), "gone_s": None if not len(gone) else round(float(leave + gone[0] * dt), 0)},
            "radars": out_radars,
            "noise": {"erp_kw": round(10 ** (jammer_erp_dbw / 10.0) / 1e3, 1), "sidelobe_db": sidelobe_db, "sigma_deg": sigma_deg, "fix_t": float(t[kf]),
                      "jn_side_db": round(so.noise_over_noise_db(radars[0], jammer, float(rng_km[0, kf]), jammer.barrage_hz, sidelobe_db), 1),
                      "cover_km": round(float(np.median(cover[:, noisy])), 0), "burn_km": round(float(np.mean(burn)), 1),
                      "fix": {"e": round(float(p[0]), 2), "n": round(float(p[1]), 2), "major_km": round(major, 2), "minor_km": round(minor, 2), "lie_deg": round(lie, 1),
                              "miss_km": round(float(np.linalg.norm(p - path[kf])), 2)},
                      "two": {"major_km": round(two[1], 1), "minor_km": round(two[2], 1)}},
            "walk": {"ship": radars[0].name, "js_db": 10.0, "accel_g": 2.0, "dwell_s": 2.0, "walk_s": 20.0, "gate_m": 300.0, "t": _r(walk["t"][::every], 2),
                     "offset_m": [None if np.isnan(x) else round(float(x), 0) for x in walk["offset_m"][::every]],
                     "gate_m_t": [None if np.isnan(x) else round(float(x), 0) for x in walk["gate_m"][::every]],
                     "lead_m_t": [None if np.isnan(x) else round(float(x), 0) for x in lead["gate_m"][::every]],
                     "pulled_m": round(walk["pulled_m"], 0), "lost_s": round(walk["lost_s"], 1), "lead_worst_m": round(lead["worst_m"], 0), "weak_js_db": -6.0,
                     "weak_pulled_m": round(weak["pulled_m"], 0)},
            "decoys": {"speed_ms": d_speed, "rcs_m2": rcs_m2, "bare_rcs_m2": bare_rcs_m2, "gain_db": round(so.repeater_gain_db(rcs_m2, radars[0].freq_hz), 0),
                       "closest_km": round(min(closest), 0), "power_w": round(so.repeater_power_w(rcs_m2, min(closest), radars[0].erp_dbw), 2),
                       "bare_reach_km": round(so.reach_km(radars[0], bare_rcs_m2), 0), "list": decoys, "tracks": tracks, "most": int(max(max(v) for v in tracks.values()))}}
