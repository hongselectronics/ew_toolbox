"""A synthetic bridge recording, for tests and for trying the live view without CMO.

Invented platforms in open ocean (around 10 N, 160 W): two blue ships and a patrol aircraft, and a red
island with a search radar, a surface radar and a fire-control radar that switch on as the aircraft comes
in. The text is exactly what ``ewtb_snap.lua`` writes.
"""

from __future__ import annotations

import math


def snapshot_lines(duration_s: float = 600.0, step_s: float = 2.0, t0: float = 1.8e9) -> list:
    lines = []
    lat0, lon0 = 10.0, -160.0
    for k in range(int(duration_s / step_s) + 1):
        t = k * step_s
        rec = []
        # blue ships, slowly north; the aircraft flies at the island from the south
        for i, (dlat, dlon) in enumerate(((-1.6, -0.3), (-1.7, 0.2))):
            rec.append(f"U,blue-ship-{i},Blue,Blue ship {i + 1},Ship,{lat0 + dlat + t * 3e-6:.5f},{lon0 + dlon:.5f},0.0,0.0,15.0")
        rec.append(f"U,blue-air-1,Blue,Patrol aircraft,Aircraft,{lat0 - 1.5 + t * 0.0018:.5f},{lon0 + 0.1:.5f},7000.0,0.0,350.0")
        rec.append("S,blue-ship-0,9001,2028,2001,30.0,Surface radar B")
        # red island radars: search always, surface radar from 120 s, fire control from 300 s to 480 s
        rec.append(f"U,red-site-1,Red,Island radar site,Facility,{lat0:.5f},{lon0:.5f},40.0,0.0,0.0")
        rec.append("S,red-site-1,7001,2002,2001,190.0,Search radar R")
        if t >= 120:
            rec.append("S,red-site-1,7002,2028,2001,40.0,Surface radar R")
        if 300 <= t < 480:
            rec.append(f"U,red-sam-1,Red,Island battery,Facility,{lat0 + 0.05:.5f},{lon0 + 0.05:.5f},30.0,0.0,0.0")
            rec.append("S,red-sam-1,7003,2201,2001,40.0,Fire control R")
        # what blue heard: the search radar once the aircraft is within 300 km
        d_km = math.hypot((1.5 - t * 0.0018) * 110.6, 0.1 * 109.0)
        if d_km < 300:
            rec.append(f"E,contact-1,Radar R,Fixed Facility,{lat0:.5f},{lon0:.5f},40.0,7001,2002,1.0,Search radar R,red-site-1")
        lines.append(f"EWTB2;{t0 + t:.0f};Blue;" + ";".join(rec))
    return lines


def write(path: str, **kw) -> str:
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(snapshot_lines(**kw)) + "\n")
    return path
