"""The live demo's formation scene: what one radar counts as aircraft close in, and where a homing missile ends up.

Three acts on one clock. A formation closes on a tracking radar in three shapes, and the radar's resolution cell
decides how many it reports. A homing missile is flown at two aircraft at three spacings: both inside its warhead's
reach, told apart too late, and told apart in time. Then a wider pair jams in turn, slowly and quickly. Everything
is invented, with textbook numbers (:mod:`ew_toolbox.engage.formation`).
"""

from __future__ import annotations

import numpy as np

from ..engage import formation as fm

SHAPES = (("tight", "Close abreast", 60.0, "across"), ("trail", "In trail", 300.0, "along"), ("spread", "Spread abreast", 2500.0, "across"))


def formation(chart, radar=(-10.0, 10.0), bearing_deg: float = 205.0, bandwidth_hz: float = 1e6, beamwidth_deg: float = 1.5,
              seeker_deg: float = 8.0, limit_g: float = 20.0, lag_s: float = 0.3, closing_ms: float = 900.0, start_km: float = 12.0,
              lethal_m: float = 15.0, seeds: int = 40) -> dict:
    """The scene as plain numbers for the page. ``chart`` is unused: the scene is laid out in the chart's own kilometres."""
    kw = dict(seeker_deg=seeker_deg, limit_g=limit_g, lag_s=lag_s, closing_ms=closing_ms, start_km=start_km, lethal_m=lethal_m)
    ranges = np.linspace(150.0, 10.0, 141)
    depth, width = fm.cell(ranges, bandwidth_hz, beamwidth_deg)
    shapes = []
    for key, label, spacing, way in SHAPES:
        steps = (np.arange(4) - 1.5) * spacing
        offsets = np.c_[steps, np.zeros(4)] if way == "along" else np.c_[np.zeros(4), steps]
        counts = [fm.count(offsets, r, bandwidth_hz, beamwidth_deg) for r in ranges]
        apart = next((float(r) for r, c in zip(ranges, counts) if c == 4), None)
        shapes.append({"key": key, "label": label, "spacing_m": spacing, "offsets_m": offsets.tolist(), "count": counts,
                       "apart_km": apart if way == "along" else round(fm.split_km(spacing, beamwidth_deg), 1)})

    def flown(spacing, pick, **more):
        """One flight to show: the first of the seeds that ends the way most of them do."""
        runs = [fm.intercept(spacing, seed=i, **kw, **more) for i in range(seeds if "blink_s" not in more else 1)]
        chosen = next((r for r in runs if pick(r)), runs[0])
        return {key: chosen[key] for key in ("t", "range_km", "across_m", "aim_m", "spacing_m", "split_km", "blink_s", "end_m", "misses_m", "miss_m", "kill", "chose", "passed")}

    both = lambda r: max(r["misses_m"]) <= lethal_m                                               # noqa: E731
    reach_both = int(sum(both(fm.intercept(20.0, seed=i, **kw)) for i in range(seeds)))
    flights = [dict(flown(20.0, both), key="both", both_of=[reach_both, seeds]), dict(flown(80.0, lambda r: r["passed"] == "between" and not r["kill"]), key="between"),
               dict(flown(300.0, lambda r: r["kill"]), key="apart")]
    wide = 400.0
    need = fm.cross_s(wide, limit_g, lag_s)
    blinks = [dict(flown(wide, lambda r: r["kill"]), key="quiet"), dict(flown(wide, lambda r: True, blink_s=8.0), key="slow"), dict(flown(wide, lambda r: True, blink_s=1.0), key="fast")]
    curve = fm.spacing_curve([10, 20, 30, 40, 50, 60, 80, 100, 120, 150, 200, 300, 400], seeds=seeds, **kw)
    band = [s for s, k in zip(curve["spacing_m"], curve["kill"]) if k < 0.5]
    shown, hold, t0 = [], 2.7, 56.0
    flight_s = start_km * 1e3 / closing_ms
    for f in flights + blinks:
        f["from"], f["to"] = round(t0, 2), round(t0 + flight_s, 2)
        shown.append(f)
        t0 += flight_s + hold
    return {"id": "formation", "duration": round(t0, 1), "approach_s": 54.0, "flight_s": round(flight_s, 2),
            "radar": {"e": radar[0], "n": radar[1], "bandwidth_hz": bandwidth_hz, "beamwidth_deg": beamwidth_deg, "depth_m": round(float(depth), 1)},
            "bearing_deg": bearing_deg, "pair_km": 40.0,
            "approach": {"range_km": np.round(ranges, 1).tolist(), "width_m": np.round(width, 0).tolist(), "shapes": shapes},
            "seeker": {**kw, "cross_s": round(need, 1)}, "flights": shown, "curve": curve, "band_m": [min(band), max(band)] if band else None,
            "blink": {"spacing_m": wide, "curve": fm.blink_curve([8, 6, 4, 3, 2, 1.5, 1, 0.5, 0.25], wide, seeds=seeds, **kw)}}
