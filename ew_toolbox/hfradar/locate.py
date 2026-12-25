"""Where is it: locate an HF radar from when its pulses reach receivers in different places.

Each receiver's recording must carry GNSS time (KiwiSDRs do; see :mod:`ew_toolbox.sources.kiwi`). One recording's
measurement gives the radar's waveform; a matched filter built from it times the pulses in every recording on that
receiver's GNSS clock. Since the radar repeats, only each receiver's arrival time within one period counts:

    phase_i = (arrival_i - emission) mod period

A grid over the Earth asks, for each place, how long the signal would take to reach each receiver by skywave (hops
off a layer ``layer_km`` up, as many as the distance needs), and how well those delays explain the phases once the
unknown emission time is taken out. Because a radar repeats every few tens of ms, distant receivers are
ambiguous by whole periods; the grid search takes that in its stride, and the area that fits is often long, or in
several pieces, until receivers on other sides close it down.

The skywave delay is the weak part: the real ionosphere's height and the number of hops are unknown, so each delay
carries a model error (``model_sigma_s``, default 0.3 ms) on top of the timing error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .measure import C, Measurement, _correlate, matched_reference, measure

R_E = 6371.0


@dataclass
class Arrival:
    """One receiver's timing of the radar."""

    name: str
    lat: float
    lon: float
    phase_s: float              # GNSS time of an arrival, modulo the period
    sigma_s: float              # how well it is timed (scatter over periods / sqrt(n)), before the model error
    strength_db: float          # the matched filter's peak over its noise
    periods: int


@dataclass
class Fix:
    lat: float
    lon: float
    grid_lat: np.ndarray
    grid_lon: np.ndarray
    cost: np.ndarray            # chi-square of each grid point
    agree: list                 # receivers whose phase the best point explains within 3 sigma
    residual_s: dict            # receiver -> phase left over at the best point
    area_deg2: float            # how big the region within the 95 % contour is
    fits: list = field(default_factory=list)    # (site name, radar, distance km, inside the area?)
    site_ll: dict = field(default_factory=dict)  # site name -> (lat, lon)

    def summary(self) -> str:
        return (f"around {abs(self.lat):.1f} {'N' if self.lat >= 0 else 'S'}, {abs(self.lon):.1f} "
                f"{'E' if self.lon >= 0 else 'W'} at best; {len(self.agree)} of {len(self.residual_s)} receivers agree")


def skywave_delay_s(dist_km, layer_km: float = 300.0, max_hop_km: float = 3800.0) -> np.ndarray:
    """Group delay over the ground distance by the fewest hops off a mirror ``layer_km`` up that keep each hop
    under ``max_hop_km`` (spherical Earth). Below about 60 km it is the ground wave."""
    d = np.asarray(dist_km, float)
    n = np.maximum(1, np.ceil(d / max_hop_km))
    half = d / R_E / (2 * n)
    leg = np.sqrt(R_E ** 2 + (R_E + layer_km) ** 2 - 2 * R_E * (R_E + layer_km) * np.cos(half))
    sky = 2 * n * leg
    return np.where(d < 60, d, sky) * 1e3 / C


def great_circle_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(np.radians(np.asarray(lon2) - lon1))
    return R_E * np.arccos(np.clip(c, -1, 1))


def arrivals(captures: list, ref: Measurement | None = None) -> tuple:
    """Each capture's arrival phase on its GNSS clock, all timed with one matched filter (built from ``ref``, or from
    the measurement of the strongest capture). Returns (arrivals, the measurement used)."""
    caps = [c for c in captures if c.timestamped and c.receiver is not None and np.isfinite(c.receiver.lat)]
    if len(caps) < 3:
        raise ValueError("need at least three GNSS-timed recordings from receivers with known positions")
    if ref is None:
        ms = [(measure(c.x, c.fs_measured, c.tuned_hz), c) for c in caps]
        ref = max(ms, key=lambda t: t[0].snr_db)[0]
    T = ref.period_s
    out = []
    for c in caps:
        fs = c.fs_measured
        f0 = ref.sweep_from_hz - c.tuned_hz
        r = matched_reference(ref.kind if ref.kind != "coded" else "pulse", ref.pulse_s, T, f0 if ref.kind in
                              ("fmop", "fmcw") else ref.centre_hz - c.tuned_hz, ref.sweep_rate, fs)
        mag = np.abs(_correlate(np.asarray(c.x, np.complex64), r))
        m = int(round(T * fs))
        k = len(mag) // m
        if k < 3:
            continue
        # fold the matched filter's output over periods (on this receiver's own true rate) and take the peak
        idx = (np.arange(k * m) % m)
        fold = np.bincount(idx, weights=mag[: k * m] ** 2, minlength=m) / k
        j = int(np.argmax(fold))
        a, b, cc = fold[j - 1], fold[j], fold[(j + 1) % m]
        den = a - 2 * b + cc
        frac = 0.5 * (a - cc) / den if den != 0 else 0.0
        # each period's own peak near the fold's, for the scatter
        w = max(2, m // 20)
        offs = []
        for q in range(k):
            a0 = q * m + j - w
            if a0 < 0 or a0 + 2 * w >= len(mag):
                continue
            offs.append(a0 + int(np.argmax(mag[a0:a0 + 2 * w])) - q * m - j)
        offs = np.array(offs, float)
        jit = (1.4826 * np.median(np.abs(offs - np.median(offs))) / fs) if offs.size > 3 else 1e-4
        t_arr = c.time_of(j + frac)
        strength = 10 * math.log10(b / (np.median(fold) + 1e-30))
        out.append(Arrival(c.receiver.name, c.receiver.lat, c.receiver.lon, float(t_arr % T),
                           float(max(jit, 0.3 / fs) / math.sqrt(k)), float(strength), k))
    return out, ref


def _wrap(x, T):
    return (np.asarray(x) + T / 2) % T - T / 2


def locate(arr: list, period_s: float, step_deg: float = 1.0, model_sigma_s: float = 3e-4, layer_km: float = 300.0,
           region: tuple = (-80, 80, -180, 180), refine: bool = True, sites: list | None = None) -> Fix:
    """Grid search for the place whose skywave delays best explain the arrival phases. ``sites``: (name, radar, lat,
    lon) to check against the area (see :func:`known_sites`)."""
    T = period_s
    lats = np.arange(region[0], region[1] + 1e-9, step_deg)
    lons = np.arange(region[2], region[3] + 1e-9, step_deg)
    LA, LO = np.meshgrid(lats, lons, indexing="ij")
    cost = _cost_grid(arr, LA, LO, T, model_sigma_s, layer_km)
    i, j = np.unravel_index(int(np.argmin(cost)), cost.shape)
    if refine:                                                   # a finer grid around the best few points
        best = np.argsort(cost.ravel())[:3]
        fine = []
        for q in best:
            a, b = np.unravel_index(q, cost.shape)
            la = np.arange(lats[a] - step_deg, lats[a] + step_deg + 1e-9, step_deg / 10)
            lo = np.arange(lons[b] - step_deg, lons[b] + step_deg + 1e-9, step_deg / 10)
            FA, FO = np.meshgrid(la, lo, indexing="ij")
            fc = _cost_grid(arr, FA, FO, T, model_sigma_s, layer_km)
            k = np.unravel_index(int(np.argmin(fc)), fc.shape)
            fine.append((fc[k], FA[k], FO[k]))
        _, blat, blon = min(fine)
    else:
        blat, blon = LA[i, j], LO[i, j]
    res = _residuals(arr, blat, blon, T, layer_km)
    sig = {a.name: math.hypot(a.sigma_s, model_sigma_s) for a in arr}
    agree = [n for n, r in res.items() if abs(r) < 3 * sig[n]]
    dof = len(arr) - 3
    thresh = cost.min() + 5.99                                   # 95 % for two parameters
    cell = step_deg ** 2 * np.cos(np.radians(LA))
    area = float(cell[cost <= thresh].sum())
    fits = []
    for name, radar, la, lo in (sites or []):
        d = float(great_circle_km(blat, blon, la, lo))
        a = int(np.argmin(np.abs(lats - la)))
        b = int(np.argmin(np.abs(lons - lo)))
        inside = bool(cost[a, b] <= thresh) if 0 <= a < len(lats) and 0 <= b < len(lons) else False
        fits.append((name, radar, d, inside))
    fits.sort(key=lambda t: (not t[3], t[2]))
    del dof
    fx = Fix(float(blat), float(blon), lats, lons, cost, agree, res, area, fits)
    fx.site_ll = {name: (la, lo) for name, _, la, lo in (sites or [])}
    return fx


def _cost_grid(arr, LA, LO, T, model_sigma_s, layer_km):
    """Chi-square at each point, with the emission time that fits best taken out (a weighted circular mean)."""
    n = len(arr)
    ph = np.array([a.phase_s for a in arr])
    w = np.array([1 / (a.sigma_s ** 2 + model_sigma_s ** 2) for a in arr])
    tau = np.stack([skywave_delay_s(great_circle_km(LA, LO, a.lat, a.lon), layer_km) for a in arr])
    e = (ph[:, None, None] - tau)                                 # emission time each receiver implies
    ang = 2 * np.pi * e / T
    z = (w[:, None, None] * np.exp(1j * ang)).sum(axis=0)
    e0 = np.angle(z) * T / (2 * np.pi)
    r = _wrap(e - e0[None], T)
    del n
    return (w[:, None, None] * r ** 2).sum(axis=0)


def _residuals(arr, lat, lon, T, layer_km) -> dict:
    ph = np.array([a.phase_s for a in arr])
    w = np.array([1 / (a.sigma_s ** 2 + 9e-8) for a in arr])
    tau = np.array([float(skywave_delay_s(great_circle_km(lat, lon, a.lat, a.lon), layer_km)) for a in arr])
    e = ph - tau
    e0 = np.angle((w * np.exp(2j * np.pi * e / T)).sum()) * T / (2 * np.pi)
    return {a.name: float(_wrap(ei - e0, T)) for a, ei in zip(arr, e)}


def known_sites(radars: list) -> list:
    """(site name, radar name, lat, lon) of every site in the radar list."""
    return [(s["name"], r.name, s["lat"], s["lon"]) for r in radars for s in r.sites]


def simulate(lat: float, lon: float, receivers: list, period_s: float, sigma_s: float = 2e-5, layer_km: float = 300.0,
             model_sigma_s: float = 1.5e-4, seed: int = 0) -> list:
    """Arrival phases a radar at (lat, lon) would give at ``receivers`` ((name, lat, lon) tuples), with timing and
    skywave-model errors, for testing and for planning which receivers to use."""
    rng = np.random.default_rng(seed)
    e = rng.uniform(0, period_s)
    out = []
    for name, la, lo in receivers:
        tau = float(skywave_delay_s(great_circle_km(lat, lon, la, lo), layer_km))
        t = e + tau + rng.normal(0, sigma_s) + rng.normal(0, model_sigma_s)
        out.append(Arrival(name, la, lo, t % period_s, sigma_s, 20.0, 100))
    return out


def plot_fix(fix: Fix, arr: list, title: str = ""):
    """The map: the world with the receivers, and a close-up of the area that fits (95 % shaded) with known sites."""
    import matplotlib.pyplot as plt

    from ..hf.area import world_outlines
    fig, (aw, az) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.6, 1]})
    d = fix.cost - fix.cost.min()
    half = float(np.clip(math.sqrt(max(fix.area_deg2, 1.0)) * 1.5, 6.0, 40.0))
    for ax, zoom in ((aw, False), (az, True)):
        for seg in world_outlines():
            ax.plot(seg[:, 0], seg[:, 1], lw=0.5, color="0.6")
        ax.contourf(fix.grid_lon, fix.grid_lat, d, levels=[0, 2.3, 5.99], colors=["#d9480f", "#ffa94d"], alpha=0.8)
        ax.contour(fix.grid_lon, fix.grid_lat, d, levels=[5.99], colors="#d9480f", linewidths=0.8)
        for a in arr:
            good = a.name in fix.agree
            ax.plot(a.lon, a.lat, "o", color="#1c7ed6" if good else "#adb5bd", ms=6, mec="w")
            if not zoom:
                ax.annotate(a.name, (a.lon, a.lat), fontsize=7, xytext=(4, 3), textcoords="offset points")
        ax.plot(fix.lon, fix.lat, "P", color="k", ms=11, mec="w")
        ax.set_aspect("equal")
        if zoom:
            ax.set_xlim(fix.lon - half * 1.4, fix.lon + half * 1.4)
            ax.set_ylim(fix.lat - half, fix.lat + half)
            for name, radar, dist, inside in fix.fits:
                if dist > 3 * half * 111:
                    continue
                la, lo = _site_ll(fix, name)
                ax.plot(lo, la, "s", ms=6, mfc="none", mec="#2f9e44" if inside else "0.4")
                ax.annotate(f"{radar}\n{name}", (lo, la), fontsize=7, xytext=(-6, -6), textcoords="offset points",
                            ha="right", va="top", color="#2f9e44" if inside else "0.35",
                            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.8})
            ax.set_title("Close-up: the area that fits (95 % shaded), known sites", fontsize=9, loc="left")
        else:
            ax.set_xlim(fix.grid_lon[0], fix.grid_lon[-1])
            ax.set_ylim(fix.grid_lat[0], fix.grid_lat[-1])
            ax.set_title(title or f"Where is it: {fix.summary()}", fontsize=10, loc="left")
    fig.tight_layout()
    return fig


def _site_ll(fix: Fix, name: str) -> tuple:
    return fix.site_ll.get(name, (math.nan, math.nan)) if hasattr(fix, "site_ll") else (math.nan, math.nan)
