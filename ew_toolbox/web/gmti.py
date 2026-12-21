"""The GMTI scene: an aircraft off the coast cancels the ground with STAP and finds the vehicles moving on it.

Computed with :mod:`ew_toolbox.stap` on the sheet's relief: the aircraft flies north along the strait with an
eight-channel array along its fuselage, looking east at the coastal plain. Every few seconds it forms one
coherent interval of ten pulses: ground clutter, noise and the movers, each at its range cell, radial speed
and angle in the beam. Range-Doppler maps are formed without adaptation and with three-bin post-Doppler STAP,
at five look angles across the beam; a detection is a cell well over the noise, placed on the chart at its
range and at the look angle where it was strongest. The aircraft, radar and vehicles are invented; the
vehicles drive on the real coastal plain.
"""

from __future__ import annotations

import base64

import numpy as np

from ..stap import core as S
from .dfscene import _road


def _pack(db: np.ndarray, lo: float = -5.0, hi: float = 35.0) -> str:
    """dB values to one byte each (``lo`` to ``hi``), base64."""
    q = np.clip(np.round((db - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode()


def gmti(chart, heights_m=None, freq_hz: float = 450e6, speed_ms: float = 50.0, altitude_km: float = 6.0,
         offshore_km: float = 55.0, n_start: float = -95.0, duration_s: float = 42.0, every_s: float = 3.0,
         cells: int = 120, cell_m: float = 150.0, snr_db: float = 3.0, cnr_db: float = 40.0,
         looks_deg=(-6.0, -3.0, 0.0, 3.0, 6.0), threshold_db: float = 16.0, seed: int = 5) -> dict:
    """Run the scene and return it as the demo's JSON-ready dict (id ``gmti``).

    The coast road comes from the same coastal plain as the direction-finding scene. Vehicles: a truck driving
    the coast road (mostly across the beam, so slow in range rate), a car on a road running inland, and one
    standing still. ``snr_db`` is each mover's echo per element and pulse; ``cnr_db`` the ground's.
    """
    if heights_m is None:
        raise ValueError("the GMTI scene needs the sheet's relief")
    rng = np.random.default_rng(seed)
    prf = 2 * speed_ms / (S.C / freq_hz / 2)                     # beta 1
    radar = S.Radar(n=8, m=10, freq_hz=freq_hz, prf_hz=prf, speed_ms=speed_ms, cnr_db=cnr_db)
    cov = S.covariance(radar)
    road, along = _road(chart, heights_m, -20.0, -110.0, 7.0, 0.25)
    coast_e = float(np.median(road[:, 0]))
    track_e = coast_e - offshore_km
    times = np.arange(0.0, duration_s + 1e-9, every_s)
    plane = np.c_[np.full(len(times), track_e), n_start + speed_ms * times / 1e3]
    # vehicles: (name, path points (e, n), speed m/s)
    k0 = int(np.argmin(np.abs(road[:, 1] - (n_start + 1.0))))
    truck_path = road[k0::-1] if road[k0, 1] < road[0, 1] else road[k0:]
    inland_start = road[int(np.argmin(np.abs(road[:, 1] - (n_start + 7.0))))]
    car_path = np.array([inland_start + [2.0, 0.6], inland_start + [16.0, 2.6]])
    parked = road[int(np.argmin(np.abs(road[:, 1] - (n_start - 4.0))))] + [3.0, 0.0]
    vehicles = [("Truck on the coast road", truck_path, 22.0), ("Car on a road inland", car_path, 15.0),
                ("Parked lorry", np.array([parked, parked]), 0.0)]

    def place(path, speed, t):
        seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
        s = min(speed * t / 1e3, seg[-1] if seg[-1] > 0 else 0.0)
        p = np.array([np.interp(s, seg, path[:, 0]), np.interp(s, seg, path[:, 1])]) if seg[-1] > 0 else path[0].copy()
        j = min(np.searchsorted(seg, s, side="right") - 1, len(path) - 2) if seg[-1] > 0 else 0
        d = path[j + 1] - path[j] if seg[-1] > 0 else np.zeros(2)
        v = speed * d / max(np.hypot(*d), 1e-9)
        return p, v                                               # km, m/s (east, north)

    r0 = None
    frames = []
    dop = np.linspace(-prf / 2, prf / 2, 8 * radar.m + 1)[:-1]
    for i, t in enumerate(times):
        pl = plane[i]
        slant_alt = altitude_km
        movers = []
        for name, path, spd in vehicles:
            p, v = place(path, spd, t)
            de, dn = p[0] - pl[0], p[1] - pl[1]
            ground = float(np.hypot(de, dn))
            rng_km = float(np.hypot(ground, slant_alt))
            az = float(np.degrees(np.arctan2(dn, de)))             # off broadside (east), positive ahead (north)
            los = np.array([de, dn]) / ground * (ground / rng_km)  # horizontal part of the unit line of sight
            radial = float(-(v @ los))                             # toward the radar positive
            movers.append(dict(name=name, e=float(p[0]), n=float(p[1]), range_km=rng_km, az_deg=az, radial_ms=radial,
                               ground_ms=spd, doppler_hz=radial * 2 / radar.wavelength))
        if r0 is None:
            r0 = float(np.round(min(m["range_km"] for m in movers) - 4.0, 1))
        targets = []
        for m in movers:
            cell = int(round((m["range_km"] - r0) * 1e3 / cell_m))
            m["cell"] = cell
            if 0 <= cell < cells:
                targets.append((cell, m["az_deg"], m["radial_ms"], snr_db))
        x = S.cube(radar, cells, targets, cov=cov, rng=rng.integers(1 << 30))
        conv, _ = S.range_doppler(radar, x, "conventional", az_deg=0.0, dop=dop)
        best_db, best_az = None, None
        for look in looks_deg:
            p, _ = S.range_doppler(radar, x, "post-doppler", az_deg=look, dop=dop)
            db = 10 * np.log10(p)
            if best_db is None:
                best_db, best_az = db, np.full(db.shape, look)
            else:
                better = db > best_db
                best_db = np.where(better, db, best_db)
                best_az = np.where(better, look, best_az)
        stap0, _ = S.range_doppler(radar, x, "post-doppler", az_deg=0.0, dop=dop)
        dets = []
        hit = best_db > threshold_db
        hit[:, np.abs(dop) < prf / radar.m * 0.6] = False          # the clutter notch: nothing is called there
        for c, j in zip(*np.where(hit)):
            if best_db[c, j] < best_db[max(c - 1, 0):c + 2, max(j - 1, 0):j + 2].max():
                continue
            rk = r0 + c * cell_m / 1e3
            gk = float(np.sqrt(max(rk ** 2 - slant_alt ** 2, 0.0)))
            a = np.radians(best_az[c, j])
            dets.append(dict(cell=int(c), doppler_hz=round(float(dop[j]), 1), radial_ms=round(float(dop[j] * radar.wavelength / 2), 1),
                             snr_db=round(float(best_db[c, j]), 1), look_deg=float(best_az[c, j]),
                             e=round(float(pl[0] + gk * np.cos(a)), 3), n=round(float(pl[1] + gk * np.sin(a)), 3)))
        for m in movers:
            m.update(e=round(m["e"], 3), n=round(m["n"], 3), range_km=round(m["range_km"], 3), az_deg=round(m["az_deg"], 2),
                     radial_ms=round(m["radial_ms"], 2), doppler_hz=round(m["doppler_hz"], 1))
        tol = prf / radar.m / 2                                    # half a Doppler bin's width
        for dd in dets:                                            # each detection goes to the nearest mover, if near enough
            near = [(abs(dd["cell"] - m["cell"]) / 2 + abs(dd["doppler_hz"] - m["doppler_hz"]) / tol, m) for m in movers
                    if abs(dd["cell"] - m["cell"]) <= 2 and abs(dd["doppler_hz"] - m["doppler_hz"]) <= tol]
            dd["mover"] = min(near, key=lambda q: q[0])[1]["name"] if near else None
        for m in movers:
            m["found"] = any(dd["mover"] == m["name"] for dd in dets)
        conv_db = 10 * np.log10(conv)
        for m in movers:                               # how far under the ground's echo each mover sits without adaptation
            j = int(np.argmin(np.abs(dop - m["doppler_hz"])))
            m["under_db"] = round(float(np.median(conv_db[:, j]) - (snr_db + 10 * np.log10(radar.n * radar.m))), 1)
        frame = dict(t=round(float(t), 2), plane={"e": round(float(pl[0]), 3), "n": round(float(pl[1]), 3)}, movers=movers,
                     detections=dets, stap=_pack(10 * np.log10(stap0)))
        if i == 0:
            frame["conventional"] = _pack(conv_db)     # the ground looks the same in every interval: one map is enough
        frames.append(frame)
    rl = S.dopplers(radar, 121)
    loss = 10 * np.log10(np.maximum(S.sinr_loss(radar, S.post_doppler_weights(radar, 3, cov=cov), dop=rl, cov=cov), 1e-6))
    mdv = S.mdv(radar, loss, rl, -5.0)
    found = {v[0]: sum(any(m["name"] == v[0] and m["found"] for m in f["movers"]) for f in frames) for v in vehicles}
    false = sum(d["mover"] is None for f in frames for d in f["detections"])
    return {"id": "gmti", "duration": round(duration_s + 34.0, 1), "every_s": every_s, "freq_mhz": freq_hz / 1e6,
            "prf_hz": round(prf, 1), "speed_ms": speed_ms, "altitude_km": altitude_km, "channels": radar.n, "pulses": radar.m,
            "cnr_db": cnr_db, "snr_db": snr_db, "cells": cells, "cell_m": cell_m, "r0_km": r0, "threshold_db": threshold_db,
            "looks_deg": list(looks_deg), "dopplers_hz": [round(float(f), 2) for f in dop], "pack_db": [-5.0, 35.0],
            "track": {"e": round(track_e, 3), "n0": float(n_start), "n1": round(float(plane[-1, 1]), 3)},
            "beam_deg": round(float(np.degrees(0.886 * 2 / radar.n)), 1),
            "roads": {"coast": [[round(float(a), 3), round(float(b), 3)] for a, b in road[::4]],
                      "inland": [[round(float(a), 3), round(float(b), 3)] for a, b in car_path]},
            "frames": frames,
            "summary": {"mdv_ms": round(mdv, 1), "frames": len(frames), "found": found, "false": int(false),
                        "notch_hz": round(float(prf / radar.m * 0.6), 1)}}
