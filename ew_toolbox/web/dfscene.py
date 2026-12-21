"""The direction-finding scene: a van with a five-element circle drives a coast road and fixes a transmitter.

Everything is computed here with :mod:`ew_toolbox.df` and :mod:`ew_toolbox.geoloc` on the sheet's relief:
the road follows the real coastal plain, the transmitter stands on a real hilltop, and each stop's signal
comes through the knife-edge loss of the real profile between them. The transmitter, the van and every
number in the link are invented and generic.
"""

from __future__ import annotations

import numpy as np

from ..df import arrays as A
from ..df import estimate as E
from ..df import simulate as S
from ..geoloc.observables import AOA
from ..geoloc.solver import locate
from ..terrain import clearance
from .spectrum import _profile


def _road(chart, heights, n_from: float, n_to: float, inland_km: float, every_km: float):
    """A road along the coastal plain: ``inland_km`` east of the smoothed west coast, between two northings."""
    ns = np.arange(n_from, n_to - 0.5, -1.0)
    e_cells = chart.e0 + (np.arange(heights.shape[1]) + 0.5) * chart.step
    coast = []
    for n in ns:
        row = int(round((chart.n1 - n) / chart.step - 0.5))
        land = (heights[row] > 2.0) & (e_cells > 40.0)
        coast.append(e_cells[land][0] if land.any() else np.nan)
    coast = np.array(coast)
    k = 9
    pad = np.r_[np.full(k // 2, coast[0]), coast, np.full(k // 2, coast[-1])]
    smooth = np.convolve(pad, np.ones(k) / k, mode="valid")
    line = np.c_[smooth + inland_km, ns]
    seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    s = np.arange(0.0, seg[-1] + 1e-9, every_km)
    return np.c_[np.interp(s, seg, line[:, 0]), np.interp(s, seg, line[:, 1])], s


def df(chart, heights_m=None, freq_hz: float = 446e6, eirp_w: float = 5.0, tx_km=(105.0, -61.0), mast_m: float = 10.0,
       road=(-20.0, -100.0), inland_km: float = 7.0, every_km: float = 2.0, clutter_db: float = 15.0,
       noise_figure_db: float = 8.0, bandwidth_hz: float = 12.5e3, samples: int = 256, compass_deg: float = 2.0,
       site_deg: float = 3.0, floor_snr_db: float = -6.0, step_s: float = 1.6, seed: int = 11) -> dict:
    """Run the scene and return it as the demo's JSON-ready dict (id ``df``).

    Each stop: the profile from the transmitter to the van on the sheet's relief gives the knife-edge loss;
    with free-space loss and ``clutter_db`` near the ground that sets the SNR per channel. MUSIC on simulated
    samples from the five-element circle gives the bearing relative to the van; the van's heading, with
    ``compass_deg`` of error and ``site_deg`` of error from reflections near the van (both assumed, random
    each stop), turns it into a compass bearing. Below ``floor_snr_db`` no bearing is taken. After each
    bearing the geolocation solver fixes the transmitter from all of them so far.
    """
    if heights_m is None:
        raise ValueError("the direction-finding scene needs the sheet's relief")
    rng = np.random.default_rng(seed)
    array = A.uca(5, A.uca_radius_for(freq_hz))
    stops, along = _road(chart, heights_m, road[0], road[1], inland_km, every_km)
    tx = np.asarray(tx_km, float)
    head = np.arctan2(*np.gradient(stops, axis=0).T)                                 # compass heading of the van
    noise_dbm = -174.0 + 10 * np.log10(bandwidth_hz) + noise_figure_db
    eirp_dbm = 10 * np.log10(eirp_w * 1e3)
    az_grid = np.radians(np.arange(0.0, 360.0, 2.0))
    out_stops, bearings, sites, sig = [], [], [], []
    tx_ground = None
    for k, (p, hd) in enumerate(zip(stops, head)):
        d, z = _profile(chart, heights_m, tx, p)
        tx_ground = float(z[0])
        c = clearance(d, z, mast_m, 2.0, freq_hz / 1e6)
        rng_km = float(np.hypot(*(tx - p)))
        fspl = 20 * np.log10(4 * np.pi * rng_km * 1e3 * freq_hz / A.C)
        snr = eirp_dbm - fspl - c.loss_db - clutter_db - noise_dbm
        true_az = float(np.arctan2(*(tx - p)) % (2 * np.pi))
        stop = {"e": round(float(p[0]), 3), "n": round(float(p[1]), 3), "s_km": round(float(along[k]), 2), "t": round(k * step_s, 2),
                "heading_deg": round(float(np.degrees(hd) % 360), 1), "range_km": round(rng_km, 2), "true_deg": round(float(np.degrees(true_az)), 2),
                "loss_db": round(float(c.loss_db), 1), "clear": bool(c.loss_db < 6.0), "snr_db": round(float(snr), 1)}
        if snr >= floor_snr_db:
            x = S.snapshots(array, freq_hz, [S.Source(np.degrees(true_az - hd), snr)], samples, seed=seed * 1000 + k)
            rel, _, _ = E.bearing(x, array, freq_hz, grid_deg=1.0)
            r = E.covariance(x)
            spec = E.music(r, array, freq_hz, az_grid - hd, 1)                       # sampled on compass azimuths
            spec_db = 10 * np.log10(spec / spec.max())
            err = np.radians(compass_deg) * rng.standard_normal() + np.radians(site_deg) * rng.standard_normal()
            b = float((rel[0] + hd + err) % (2 * np.pi))
            crb = E.crb_rad(array, freq_hz, true_az - hd, snr, samples)
            sigma = float(np.sqrt(crb ** 2 + np.radians(compass_deg) ** 2 + np.radians(site_deg) ** 2))
            bearings.append(b)
            sites.append(chart.frame.ground(p[0], p[1], float(z[-1]) + 2.0))
            sig.append(sigma)
            stop.update(bearing_deg=round(float(np.degrees(b)), 2), error_deg=round(float(np.degrees(np.angle(np.exp(1j * (b - true_az))))), 2),
                        receiver_deg=round(float(np.degrees(crb)), 3), spectrum_db=[int(round(max(v, -40.0))) for v in spec_db])
            if len(bearings) >= 2:
                problem = AOA(np.array(sites), float(np.sqrt(np.mean(np.square(sig)))))
                fix = locate(problem, np.array(bearings), chart.frame, tx_ground, half_km=120.0, n_grid=121)
                fe, fn, _ = chart.frame.ecef2enu(fix.ecef)
                major, minor, lie = fix.summary(0.95)
                stop["fix"] = {"e": round(float(fe) / 1e3, 3), "n": round(float(fn) / 1e3, 3), "major_km": round(major / 1e3, 3),
                               "minor_km": round(minor / 1e3, 3), "lie_deg": round(float(lie), 1),
                               "miss_km": round(float(np.hypot(fe / 1e3 - tx[0], fn / 1e3 - tx[1])), 3),
                               "inside": bool(fix.contains(chart.frame.ground(tx[0], tx[1], tx_ground)))}
        out_stops.append(stop)
    taken = [s for s in out_stops if "bearing_deg" in s]
    last = next(s["fix"] for s in reversed(out_stops) if "fix" in s)
    errs = np.array([s["error_deg"] for s in taken])
    return {"id": "df", "duration": round(len(out_stops) * step_s + 30.0, 1), "step_s": step_s,
            "freq_mhz": freq_hz / 1e6, "eirp_w": eirp_w, "mast_m": mast_m, "clutter_db": clutter_db, "noise_dbm": round(noise_dbm, 1),
            "bandwidth_khz": bandwidth_hz / 1e3, "samples": samples, "compass_deg": compass_deg, "site_deg": site_deg,
            "floor_snr_db": floor_snr_db, "array": {"elements": array.size, "radius_m": round(float(np.hypot(*array.positions[0, :2])), 3),
                                                    "aperture_m": round(array.aperture_m(), 3)},
            "tx": {"e": float(tx[0]), "n": float(tx[1]), "ground_m": round(tx_ground, 0)},
            "road_km": round(float(along[-1]), 1), "stops": out_stops, "spectrum_step_deg": 2.0,
            "summary": {"stops": len(out_stops), "bearings": len(taken), "blocked": sum(not s["clear"] for s in out_stops),
                        "rms_error_deg": round(float(np.sqrt(np.mean(errs ** 2))), 2), "fix": last,
                        "snr_db": [round(min(s["snr_db"] for s in out_stops), 1), round(max(s["snr_db"] for s in out_stops), 1)],
                        "range_km": [round(min(s["range_km"] for s in out_stops), 1), round(max(s["range_km"] for s in out_stops), 1)]}}
