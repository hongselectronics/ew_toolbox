"""The live demo's over-the-horizon scene: a skywave radar that looks out past one island chain to the next.

Four acts on one clock. Rays leave an invented transmitter, the ionosphere turns them back to the sea beyond the
horizon, and inside the skip distance nothing lands. Each frequency lights one band of ranges just beyond its own
skip distance, so stepping the frequency paints the coverage outward. An aircraft flies in and the radar follows it
down the frequencies. Then a day passes: the ionosphere thins at night, the frequencies fall and the coverage moves.

Everything comes from :mod:`ew_toolbox.hf.skywave`, with the ionosphere of a real date from IRI's F2 maps
(:mod:`ew_toolbox.hf.ccir`) over a control point 1500 km out along the boresight, or the teaching ionosphere
with ``maps=False``. The site is invented and the radar
is a generic one (a line of log-periodic elements to transmit, a 2 km line of monopole pairs to receive); the map
under it is real. It describes no real radar.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from ..hf.antennas import azimuth_beamwidth_deg, kit
from ..hf.hfswr import aircraft_rcs_m2
from ..hf.ionosphere import diurnal
from ..hf.skywave import Conditions, SkywaveRadar, detection_span, fly, ray_paths, scan_day
from .wide import CHAINS, PACIFIC, WideSheet

C_KM_S = 299792.458


def _runs(ok, ranges) -> list:
    """Stretches of range where ``ok`` holds, as [near, far] km."""
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(ok, bool), False]))
    step = float(ranges[1] - ranges[0])
    return [[round(float(ranges[a] - step / 2)), round(float(ranges[b - 1] + step / 2))] for a, b in zip(edges[::2], edges[1::2])]


def oth(sheet: WideSheet = PACIFIC, boresight_deg: float = 105.0, half_sector_deg: float = 30.0, hour: float = 13.0,
        ray_mhz: float = 18.0, wingspan_m: float = 20.0, need_db: float = 15.0, power_kw: float = 200.0, cit_s: float = 4.0,
        bandwidth_khz: float = 10.0, max_km: float = 4000.0, detail: float = 1.0, seed: int = 1, maps: bool = True,
        date: tuple = (2026, 6, 21), ssn: float = 70.0, control_km: float = 1500.0) -> dict:
    """The scene as plain numbers for the page.

    ``detail`` below 1 coarsens the day (fewer hours and frequencies), which is what takes the time. With
    ``maps`` the ionosphere of each local hour of ``date`` comes from IRI's maps at ``control_km`` along the
    boresight, for 12-month sunspot number ``ssn`` (IRI's scale); otherwise from the teaching model.
    """
    lat = sheet.lat
    radar = SkywaveRadar(tx=kit("lpda-array"), rx=kit("rx-long"), tx_ground="wet", rx_ground="wet", p_avg_w=power_kw * 1e3,
                         cit_s=cit_s, bandwidth_hz=bandwidth_khz * 1e3, max_hops=1)
    day_of_year = datetime(*date).timetuple().tm_yday
    if maps:
        from ..hf import ccir

        frac = control_km / (np.pi * 6371.0)
        far = (np.degrees(np.arcsin(np.sin(np.radians(lat)) * np.cos(np.pi * frac) + np.cos(np.radians(lat)) * np.sin(np.pi * frac) * np.cos(np.radians(boresight_deg)))),)
        cp_lat = float(far[0])
        cp_lon = float(sheet.lon + np.degrees(np.arctan2(np.sin(np.radians(boresight_deg)) * np.sin(np.pi * frac) * np.cos(np.radians(lat)),
                                                         np.cos(np.pi * frac) - np.sin(np.radians(lat)) * np.sin(np.radians(cp_lat)))))

        def iono_at(h):
            ut = (h - cp_lon / 15.0) % 24.0
            return ccir.peak(cp_lat, cp_lon, datetime(*date) + timedelta(hours=ut), ssn).table()
        source = {"kind": "maps", "date": "%04d-%02d-%02d" % tuple(date), "ssn": ssn, "lat": round(cp_lat, 2), "lon": round(cp_lon, 2)}
        dt = (sheet.lon - cp_lon) / 15.0               # the radar's local time less the control point's
    else:
        dt = 0.0
        def iono_at(h):
            return diurnal(h, lat, day_of_year)
        source = {"kind": "teaching"}
    iono = iono_at(hour)
    site = (lat, sheet.lon)                           # P.372 noise at the radar for its place and month
    cond = Conditions.at(iono, hour, lat, day_of_year, site=site, month=date[1], site_dt_h=dt)

    def rcs(f):
        return aircraft_rcs_m2(f, wingspan_m)

    # the rays of one frequency: which come down, where, and which go through
    rays = []
    for el, (ground, height) in zip(np.arange(2.0, 44.0, 2.0), ray_paths(iono, ray_mhz, np.arange(2.0, 44.0, 2.0))):
        ground, height = np.asarray(ground, float), np.asarray(height, float)
        keep = np.unique(np.r_[np.linspace(0, len(ground) - 1, 40).round().astype(int), int(np.argmax(height))])
        lands = bool(height[-1] < 1.0)
        rays.append({"elev_deg": float(el), "lands": lands, "top_km": round(float(height.max()), 1), "to_km": round(float(ground[-1])) if lands else None,
                     "layer": ("E" if height.max() < 150.0 else "F") if lands else None,
                     "km": np.round(ground[keep], 1).tolist(), "h": np.round(height[keep], 1).tolist()})

    # the ladder: each frequency's skip distance and the ranges where the aircraft's echo is strong enough
    freqs = np.arange(10.0, 28.1, 1.0 if detail >= 1 else 2.0)
    scan = radar.scan(cond, freqs, rcs)
    keep = scan.range_km <= max_km
    ladder = []
    for f, res in zip(freqs, scan.results):
        span = detection_span(res.range_km[keep], res.snr_db[keep], need_db)
        snr = np.where(np.isfinite(res.snr_db[keep]), res.snr_db[keep], np.nan)
        ladder.append({"mhz": float(f), "skip_km": round(float(res.skip_km)), "near_km": None if not span else round(span.near_km), "far_km": None if not span else round(span.far_km),
                       "peak_db": None if np.all(np.isnan(snr)) else round(float(np.nanmax(snr)), 1), "rcs_m2": round(float(rcs(f)), 1), "wavelength_m": round(C_KM_S * 1e3 / (f * 1e6), 1),
                       "tx_beam_deg": round(float(azimuth_beamwidth_deg(radar.tx, f, "wet")), 1), "rx_beam_deg": round(float(azimuth_beamwidth_deg(radar.rx, f, "wet")), 2),
                       "snr_db": [None if np.isnan(x) else round(float(x), 1) for x in snr[::2]]})
    lit = [row for row in ladder if row["near_km"] is not None]
    best = scan.best()[0][keep]

    # an aircraft flown in along one bearing, with the frequency that suits its range on every look
    track = fly(scan, 3400.0, 900.0, 250.0, 150.0, need_db, seed=seed)
    seen = track.detected

    # a day: the ionosphere, the noise and the absorption of each hour
    hours = np.arange(0.0, 24.0, 1.0 if detail >= 1 else 4.0)
    day = scan_day(radar, rcs, np.arange(6.0, 30.1, 1.0 if detail >= 1 else 4.0), hours=hours, lat_deg=lat, day_of_year=day_of_year,
                   need_db=need_db, iono_at=iono_at, site=site, site_dt_h=dt)
    dkeep = day.range_km <= max_km
    at = [1000.0, 2000.0, 3000.0]
    cols = [int(np.argmin(np.abs(day.range_km - r))) for r in at]
    day_rows = [{"hour": float(h), "foF2_mhz": round(float(fo), 1), "runs": _runs(np.nan_to_num(snr[dkeep], nan=-99.0) >= need_db, day.range_km[dkeep]),
                 "mhz_at": [None if np.isnan(day.best_mhz[i, c]) or not np.nan_to_num(day.snr_db[i, c], nan=-99.0) >= need_db else float(day.best_mhz[i, c]) for c in cols]}
                for i, (h, fo, snr) in enumerate(zip(day.hours, day.foF2_mhz, day.snr_db))]

    def line(points):
        e, n = sheet.to_en(np.array([p[0] for p in points]), np.array([p[1] for p in points]))
        return [[round(float(a), 1), round(float(b), 1)] for a, b in zip(e, n)]

    acts = {"rays": [0.0, 30.0], "ladder": [30.0, 30.0 + 2.5 * len(lit)], "track": [0.0, 0.0], "day": [0.0, 0.0]}
    acts["track"] = [acts["ladder"][1] + 2.0, acts["ladder"][1] + 2.0 + 0.6 * len(track.time_s)]
    acts["day"] = [acts["track"][1] + 2.0, acts["track"][1] + 2.0 + 1.5 * 24.0]
    return {"id": "oth", "sheet": sheet.name, "duration": round(acts["day"][1] + 3.0, 1), "acts": acts, "hour": hour, "need_db": need_db,
            "radar": {"lat": sheet.lat, "lon": sheet.lon, "boresight_deg": boresight_deg, "half_sector_deg": half_sector_deg, "power_kw": power_kw, "cit_s": cit_s,
                      "bandwidth_khz": bandwidth_khz, "cell_km": round(C_KM_S / (2 * bandwidth_khz * 1e3), 1), "receive_e": -110.0, "receive_n": 130.0,
                      "tx": "16 log-periodic elements in a line", "rx": "200 monopole pairs in a line 2 km long"},
            "iono": {"foF2_mhz": round(float(iono.fmax_mhz), 1), "hmF2_km": round(float(max(r["top_km"] for r in rays if r["lands"])), 0), "source": source},
            "target": {"wingspan_m": wingspan_m, "bearing_deg": 108.0, "speed_ms": 250.0},
            "rays": {"mhz": ray_mhz, "list": rays, "skip_km": round(float(min(r["to_km"] for r in rays if r["lands"]))),
                     "escape_deg": next((r["elev_deg"] for r in rays if not r["lands"]), None)},
            "ladder": ladder, "range_km": np.round(scan.range_km[keep][::2], 0).tolist(),
            "coverage": {"near_km": min(r["near_km"] for r in lit), "far_km": max(r["far_km"] for r in lit), "best_runs": _runs(np.nan_to_num(best, nan=-99.0) >= need_db, scan.range_km[keep])},
            "track": {"t": np.round(track.time_s, 0).tolist(), "range_km": np.round(track.range_km, 0).tolist(), "mhz": [None if np.isnan(f) else float(f) for f in track.f_mhz],
                      "snr_db": [None if not np.isfinite(x) else round(float(x), 1) for x in track.snr_db], "seen": [bool(x) for x in seen],
                      "first_km": None if not seen.any() else round(float(track.first_detection_km())), "looks": int(len(seen)), "hits": int(seen.sum())},
            "day": {"rows": day_rows, "at_km": at},
            "chains": [{"name": name, "pts": line(points)} for name, points in CHAINS],
            "reach": {name: round(float(sheet.range_bearing(la, lo)[0])) for name, la, lo in (("Taiwan", 23.7, 121.0), ("Okinawa", 26.5, 128.0), ("Guam", 13.45, 144.8), ("Palau", 7.5, 134.6), ("Bonin Islands", 27.1, 142.2))}}
