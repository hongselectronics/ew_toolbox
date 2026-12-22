"""The HF coverage scene: where one transmitter can be heard over the western Pacific, hour by hour.

Every point of a 100 km grid over the Pacific sheet gets the treatment of :func:`ew_toolbox.hf.area.snr_points`
(IRI's maps at each hop's control point, ray-traced hops, antenna gains, absorption, ground bounces, an excess
loss, and ITU-R P.372 noise at the receiver), for a transmitter at the sheet's invented site, through one UTC
day, at a low and a high frequency. The page colours the sea by SNR and moves the day/night line.
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta

import numpy as np

from ..hf import ccir
from ..hf.area import snr_points
from .wide import PACIFIC


def _pack(snr: np.ndarray) -> str:
    """SNR to one byte per point: 0 means no mode reaches; otherwise dB + 61, clipped to 1..255."""
    q = np.where(np.isfinite(snr), np.clip(np.round(snr) + 61, 1, 255), 0).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode()


def _terminator(e, n, lat, lon, when) -> list:
    """The sunrise/sunset line (solar zenith 90 degrees) on the sheet, as lists of [e, n] points."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    ut = when.hour + when.minute / 60.0
    _, chi, _, _ = ccir.solar(when.timetuple().tm_yday, (ut + lon / 15.0) % 24.0, lat, lon)
    fig, ax = plt.subplots()
    cs = ax.contour(e, n, chi, levels=[90.0])
    segs = [[[round(float(x), 0), round(float(y), 0)] for x, y in seg[:: max(1, len(seg) // 60)]]
            for seg in cs.allsegs[0] if len(seg) > 3]
    plt.close(fig)
    return segs


def cover(freqs=(14.0, 7.0), date=(2026, 6, 21), ssn: float = 70.0, power_w: float = 10e3, step_km: float = 150.0,
          hours=None, need_db: float = 10.0, tx_en=(0.0, 0.0), detail: float = 1.0) -> dict:
    """The scene as plain numbers for the page. ``detail`` below 1 coarsens the grid and the hours (for tests)."""
    sheet = PACIFIC
    step = step_km / max(detail, 0.05)
    if hours is None:
        hours = list(range(0, 24, max(1, int(round(1 / detail))) if detail < 1 else 1))
    hours = list(hours)
    e = np.arange(sheet.e0, sheet.e1 + 1e-9, step)
    n = np.arange(sheet.n0, sheet.n1 + 1e-9, step)
    ee, nn = np.meshgrid(e, n)                       # row j is north n[j], column i is east e[i]
    lat, lon = sheet.to_latlon(ee, nn)
    tx = tuple(float(v) for v in sheet.to_latlon(*tx_en))
    base = datetime(*date)
    out_f = []
    for f in freqs:
        rows = []
        for h in hours:
            when = base + timedelta(hours=h)
            snr, mode, dist = snr_points(tx, when, float(f), ssn, lat, lon, power_w=power_w)
            heard = np.isfinite(snr)
            good = heard & (snr >= need_db)
            rows.append({"ut": h, "local": round((h + tx[1] / 15.0) % 24.0, 2), "snr": _pack(snr),
                         "heard_pct": round(float(heard.mean() * 100), 1), "good_pct": round(float(good.mean() * 100), 1),
                         "skip_km": round(float(dist[heard].min()), 0) if heard.any() else None,
                         "reach_km": round(float(dist[good].max()), 0) if good.any() else None,
                         "foF2_tx": round(float(ccir.peak(*tx, when, ssn).foF2), 1),
                         "night": _terminator(ee, nn, lat, lon, when)})
        out_f.append({"mhz": float(f), "hours": rows})
    return {"id": "cover", "grid": {"e0": float(e[0]), "n0": float(n[0]), "step_km": float(step), "ne": int(e.size), "nn": int(n.size)},
            "tx": {"e": tx_en[0], "n": tx_en[1], "lat": round(tx[0], 2), "lon": round(tx[1], 2)},
            "date": "%04d-%02d-%02d" % tuple(date), "ssn": ssn, "power_w": power_w, "need_db": need_db,
            "antenna": "half-wave dipole at both ends, cut for each frequency", "bandwidth_hz": 3000.0,
            "freqs": out_f}
