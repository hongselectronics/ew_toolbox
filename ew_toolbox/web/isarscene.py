"""The ISAR scene: a patrol aircraft images a rolling frigate in the strait and chooses the window to image it in.

Computed with :mod:`ew_toolbox.isar`: the generic frigate rolls, pitches and yaws while the aircraft, standing
off and circling slowly, records its echoes. Every 1.5 s a 2 s window is imaged; each window is scored by the
straight-line fits to the scatterers' Doppler tracks (lower is steadier) and checked against the known rotation.
The ship and the aircraft are invented; the sea is the real strait.
"""

from __future__ import annotations

import base64

import numpy as np

from ..isar import core as I


def _pack(db: np.ndarray, lo: float = -35.0) -> str:
    q = np.clip(np.round((db - lo) / -lo * 255), 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode()


def isar_scene(chart=None, ship_km=(-40.0, -20.0), ship_heading_deg: float = 20.0, standoff_km: float = 40.0,
               bearing_from_ship_deg: float = 140.0, altitude_km: float = 3.0, duration_s: float = 30.0,
               window_s: float = 2.0, step_s: float = 2.0, size: int = 96, doppler_hz: float = 120.0, seed: int = 1) -> dict:
    """Run the scene and return it as the demo's JSON-ready dict (id ``isar``).

    The aircraft is ``standoff_km`` from the ship, on ``bearing_from_ship_deg``; the radar's look direction relative
    to the ship's bow sets which way the ship turns across the line of sight. Images keep Doppler within
    ``doppler_hz`` and the whole range swath, pooled to ``size`` by ``size`` (each cell the peak of its block).
    """
    ship, motion, radar = I.Ship.frigate(), I.Motion(), I.Radar()
    look_from_bow = (ship_heading_deg - bearing_from_ship_deg) % 360           # off the bow, to port positive
    elev = np.degrees(np.arctan2(altitude_km, standoff_km))
    u = I.look(look_from_bow, elev)
    e = I.echoes(ship, motion, radar, u, duration_s, seed=seed)
    tracks = I.doppler_tracks(e)
    fine = np.arange(0.0, duration_s - window_s + 1e-9, 0.25)                    # every window is scored...
    steady = np.array([I.steadiness(tracks[0], tracks[1], s, window_s) for s in fine])
    truth = np.array([I.truth_variation(motion, u, s, window_s) for s in fine])
    best, worst = int(np.argmin(steady)), int(np.argmax(truth[:, 0]))

    def picture(s):
        p, f = I.image(e, s, window_s)
        keep = np.abs(f) <= doppler_hz                                 # the ship's Doppler, then the whole range swath
        sub = p[keep]
        a, b = sub.shape[0] // size, sub.shape[1] // size              # pooled to size by size, keeping each block's peak
        sub = sub[: a * size, : b * size].reshape(size, a, size, b).max(axis=(1, 3))
        db = 10 * np.log10(sub / sub.max() + 1e-12)
        k = int(round(s / 0.25))
        return dict(start_s=round(float(s), 2), image=_pack(db),
                    contrast=round(I.contrast(p), 3), steady=round(float(steady[k]), 4), change=round(float(truth[k, 0]), 4),
                    sweep_deg=round(float(truth[k, 1]), 2))

    shown = [picture(s) for s in np.arange(0.0, duration_s - window_s + 1e-9, step_s)]       # ...and some are imaged
    contrast_all = [I.contrast(I.image(e, s, window_s)[0]) for s in fine]
    by_contrast = int(np.argmax(contrast_all))
    t = np.arange(0.0, duration_s, 0.25)
    roll, pitch, _ = (np.degrees(a) for a in motion.angles(t))
    b = np.radians(bearing_from_ship_deg)
    ae, an = ship_km[0] + standoff_km * np.sin(b), ship_km[1] + standoff_km * np.cos(b)
    rank = lambda x: np.argsort(np.argsort(x))                       # noqa: E731
    corr = float(np.corrcoef(rank(steady), rank(truth[:, 0]))[0, 1])
    dcell = 1.0 / (window_s * 2)                                    # Doppler cell after the 2x zero padding
    return {"id": "isar", "duration": round(duration_s + 24.0, 1), "window_s": window_s, "step_s": step_s, "size": size,
            "freq_ghz": radar.freq_hz / 1e9, "resolution_m": round(radar.resolution_m, 2), "range_cell_m": round(float(e.ranges_m[1] - e.ranges_m[0]), 3),
            "doppler_cell_hz": round(dcell, 3), "doppler_hz": doppler_hz, "range_m": round(float(e.ranges_m[-1] - e.ranges_m[0]), 1), "pack_db": [-35.0, 0.0],
            "ship": {"e": ship_km[0], "n": ship_km[1], "heading_deg": ship_heading_deg, "length_m": ship.length_m},
            "aircraft": {"e": round(float(ae), 3), "n": round(float(an), 3), "altitude_km": altitude_km, "standoff_km": standoff_km,
                         "orbit_km": 6.0},
            "motion": {"roll_deg": motion.roll_deg, "roll_s": motion.roll_s, "pitch_deg": motion.pitch_deg, "pitch_s": motion.pitch_s,
                       "yaw_deg": motion.yaw_deg, "yaw_s": motion.yaw_s,
                       "t": [round(float(x), 2) for x in t], "roll": [round(float(x), 2) for x in roll], "pitch": [round(float(x), 2) for x in pitch]},
            "look_from_bow_deg": round(float(look_from_bow), 1),
            "windows": shown, "picked": picture(fine[best]), "worst": picture(fine[worst]), "by_contrast": picture(fine[by_contrast]),
            "scores": {"t": [round(float(x), 2) for x in fine], "steady": [round(float(x), 4) for x in steady],
                       "change": [round(float(x), 4) for x in truth[:, 0]]},
            "summary": {"corr": round(corr, 2), "median_change": round(float(np.median(truth[:, 0])), 3),
                        "best_change": round(float(truth[:, 0].min()), 3)}}
