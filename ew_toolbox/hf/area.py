"""Where one HF transmitter can be heard: SNR over a map at one frequency and time.

The area view of a circuit prediction. Every receiver on a latitude/longitude grid gets the same treatment as a
path in :mod:`ew_toolbox.hf.link`: each n-hop mode reflects at the middle of each hop, where IRI's maps give the
profile; the hop is ray-traced through it for the low ray's elevation and group path; the signal is power,
antenna gains at that elevation, spreading, absorption at each control point, ground bounces and the excess
loss; the noise is P.372's at the receiver's local time. To keep it quick, control points are snapped to a grid
(``node_deg``, 2 degrees by default) and each node's ray fan is traced once.

Same limits as :mod:`ew_toolbox.hf.link` (median day, no variability, no lateral gradients, great-circle short
path only). Country outlines are Natural Earth's 1:110m (public domain).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import ccir
from .antennas import kit
from .link import MAX_HOP_KM, RE_KM, _low_ray, great_circle_km, intermediate
from .noise import external_noise_fa_db
from .skywave import KT0_DBW_HZ, absorption_db, bounce_loss_db, hop_paths

_WORLD = Path(__file__).resolve().parent.parent / "data" / "world_110m.npz"


@lru_cache(maxsize=1)
def world_outlines() -> list[np.ndarray]:
    """Natural Earth 1:110m country outlines as a list of (lon, lat) arrays."""
    with np.load(_WORLD) as z:
        xy, lens = z["lonlat"], z["lengths"]
    return np.split(xy.astype(float), np.cumsum(lens)[:-1])


def destination(lat_deg, lon_deg, bearing_deg, dist_km):
    """The point ``dist_km`` from a start along an initial bearing, on a sphere."""
    p1, l1, b = np.radians(lat_deg), np.radians(lon_deg), np.radians(bearing_deg)
    d = np.asarray(dist_km, dtype=float) / RE_KM
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(b))
    l2 = l1 + np.arctan2(np.sin(b) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * np.sin(p2))
    return np.degrees(p2), (np.degrees(l2) + 540.0) % 360.0 - 180.0


@dataclass
class Area:
    tx: tuple
    when: datetime
    f_mhz: float
    ssn: float
    lat: np.ndarray
    lon: np.ndarray
    snr_db: np.ndarray         # (lat, lon), nan where no mode reaches
    mode: np.ndarray           # (lat, lon) strongest mode, "" if none
    distance_km: np.ndarray
    required_snr_db: float

    def lines(self) -> list[str]:
        ok = np.isfinite(self.snr_db)
        good = ok & (self.snr_db >= self.required_snr_db)
        d_ok = self.distance_km[good]
        out = [f"{self.f_mhz:g} MHz from {self.tx[0]:g}, {self.tx[1]:g} at {self.when:%Y-%m-%d %H:%M} UT, sunspot "
               f"number {self.ssn:g}",
               f"  a mode reaches {ok.mean() * 100:.0f} % of the grid; {good.mean() * 100:.0f} % has the "
               f"{self.required_snr_db:g} dB needed"]
        if d_ok.size:
            out.append(f"  usable from {d_ok.min():.0f} to {d_ok.max():.0f} km")
        return out

    def at(self, lat_deg: float, lon_deg: float) -> tuple[float, str]:
        i = int(np.argmin(np.abs(self.lat - lat_deg)))
        j = int(np.argmin(np.abs(self.lon - lon_deg)))
        return float(self.snr_db[i, j]), str(self.mode[i, j])


def _one_peak(peaks, j):
    """Point ``j`` of a :class:`ccir.F2Peak` computed over an array of points."""
    from dataclasses import fields, replace

    pick = {}
    for fl in fields(peaks):
        v = getattr(peaks, fl.name)
        if isinstance(v, np.ndarray) and v.ndim == 1:
            pick[fl.name] = float(v[j])
    return replace(peaks, **pick)


def snr_points(tx, when: datetime, f_mhz: float, ssn: float, lat, lon, node_deg: float = 2.0,
               power_w: float = 100.0, tx_antenna: str = "dipole", rx_antenna: str = "dipole", ground="wet",
               bounce_ground="wet", bandwidth_hz: float = 3000.0, excess_db: float | None = None,
               noise_env: str = "rural", max_hops: int = 3, maps: str = "ursi"):
    """SNR (dB, nan where no mode reaches), strongest mode and distance (km) at receivers ``lat``/``lon`` (any
    shape) from a transmitter at ``tx`` (lat, lon), at UTC ``when``. ``excess_db`` None takes VOACAP's excess
    system loss at each control point, as :func:`ew_toolbox.hf.link.predict` does. Past 9000 km the signal is
    ITU-R P.533's long-distance method (:mod:`ew_toolbox.hf.p533long`), blended with the hops from 7000 km, as
    ``predict`` does too."""
    from .p372 import excess_loss, geomagnetic_latitude
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    shape = lat.shape
    la, lo = lat.ravel(), lon.ravel()
    elev = np.r_[np.arange(1.0, 30.0, 0.5), np.arange(30.0, 86.0, 2.0)]
    eg = np.arange(0.0, 90.01, 0.5)
    g_tx = kit(tx_antenna, f_mhz).gain_dbi(eg, 0.0, f_mhz, ground)
    g_rx = kit(rx_antenna, f_mhz).gain_dbi(eg, 0.0, f_mhz, ground)
    rx_fo = ccir.peak(la, lo, when, ssn, maps=maps).foF2
    rx_fo = np.atleast_1d(rx_fo)
    ut = when.hour + when.minute / 60.0

    def snap(pt):
        return (round(pt[0] / node_deg) * node_deg, round(pt[1] / node_deg) * node_deg)

    # First the geometry alone: each receiver's modes and their control points, so the ionosphere at every
    # node and the excess loss at every control point can be worked out in one go.
    plan, cps = [], []
    dist = np.zeros(la.shape)
    for i in range(la.size):
        rx = (float(la[i]), float(lo[i]))
        d = great_circle_km(*tx, *rx)
        dist[i] = d
        if d < 50.0:
            continue
        n0 = max(1, int(np.ceil(d / MAX_HOP_KM)))
        modes = []
        for n in (range(n0, n0 + max_hops) if d < 9000.0 else ()):   # beyond 9000 km: P.533's method alone
            first = len(cps)
            cps.extend(intermediate(*tx, *rx, (2 * k + 1) / (2 * n)) for k in range(n))
            modes.append((n, first))
        plan.append((i, rx, d, modes))
    keys = sorted({snap(cp) for cp in cps})
    nodes: dict = {}
    if keys:
        kl = np.array([k[0] for k in keys])
        kn = np.array([k[1] for k in keys])
        peaks = ccir.peak(kl, kn, when, ssn, maps=maps)

        def trace(j):
            p = _one_peak(peaks, j)
            h = hop_paths(p.table(top_km=float(p.hmF2) + 30.0), f_mhz, elev, dh_km=0.5)
            return p, h.ground_km[None, :], h.group_km[None, :], h.apex_km[None, :]

        nodes = {key: trace(j) for j, key in enumerate(keys)}
    if excess_db is None and cps:
        cl = np.array([c[0] for c in cps])
        cn = np.array([c[1] for c in cps])
        gm = geomagnetic_latitude(cl, cn, when)
        loc = (ut + cn / 15.0) % 24.0
        ex_short = excess_loss(gm, loc, when.month, 0.0)[0]
        ex_long = excess_loss(gm, loc, when.month, 1e9)[0]

    # P.533's long-distance method for every receiver past 7000 km, in one batch
    from . import p533long
    far = [(i, rx, d) for i, rx, d, _ in plan if d > 7000.0]
    lps = dict(zip((i for i, _, _ in far), p533long.long_paths(tx, [rx for _, rx, _ in far], when, ssn, maps=maps,
                                                               ig12=None)))
    if far:
        g_tl = p533long.best_low_gain(kit(tx_antenna, f_mhz), f_mhz, ground)
        g_rw = p533long.best_low_gain(kit(rx_antenna, f_mhz), f_mhz, ground)
        hh = int(round(ut)) % 24
        pt_dbkw = 10 * np.log10(power_w / 1000.0)

    snr = np.full(la.shape, np.nan)
    mode = np.full(la.shape, "", dtype=object)
    p_dbw = 10 * np.log10(power_w)
    for i, rx, d, modes in plan:
        exs = None if excess_db is not None else (ex_long if d > 2500.0 else ex_short)
        total, best, best_lab, best_grx = 0.0, -np.inf, "", 0.0
        for n, first in modes:
            hop = d / n
            es, gs, absb, ap, exl = [], 0.0, 0.0, 0.0, []
            ok = True
            for k in range(n):
                p, g, gp, apx = nodes[snap(cps[first + k])]
                if excess_db is None:
                    exl.append(float(exs[first + k]))
                e, grp = _low_ray(g, gp, elev, hop, apx)
                if not np.isfinite(e[0]):
                    ok = False
                    break
                _, a = _low_ray(g, apx, elev, hop, apx)
                es.append(e[0])
                gs += grp[0]
                ap = max(ap, a[0])
                absb += float(absorption_db(f_mhz, e[0], p.chi, ssn))
            if not ok:
                continue
            em = float(np.mean(es))
            bounce = (n - 1) * float(bounce_loss_db(em, f_mhz, bounce_ground))
            lbf = 32.45 + 20 * np.log10(f_mhz) + 20 * np.log10(gs)
            xs = float(np.mean(exl)) if excess_db is None else float(excess_db)
            s = p_dbw + np.interp(em, eg, g_tx) + np.interp(em, eg, g_rx) - lbf - absb - bounce - xs
            total += 10 ** (s / 10)
            if s > best:
                best, best_lab = s, f"{n}{'E' if ap < 160.0 else 'F'}"
                best_grx = float(np.interp(em, eg, g_rx))
        if i in lps:
            lp = lps[i]
            e_l = float(lp.field([f_mhz], pt_dbkw, g_tl, hour=hh)[0]) if lp.share(f_mhz, hh) > 0 else -np.inf
            if d >= 9000.0:
                e_p = e_l
            else:
                e_s = (10 * np.log10(total) - best_grx + 20 * np.log10(f_mhz) + 107.2) if total > 0 else -np.inf
                e_p = float(p533long.blend_field(e_s, e_l, d))
            total = 10 ** (float(p533long.power_dbw(e_p, f_mhz, g_rw)) / 10) if np.isfinite(e_p) else 0.0
            best_lab = "long" if d >= 9000.0 else best_lab
        if total > 0:
            local = (ut + rx[1] / 15.0) % 24.0
            fa = external_noise_fa_db(f_mhz, local, noise_env, fo_mhz=float(rx_fo[i]), lat_deg=rx[0], lon_deg=rx[1],
                                      month=when.month)
            snr[i] = 10 * np.log10(total) - (KT0_DBW_HZ + 10 * np.log10(bandwidth_hz) + fa)
            mode[i] = best_lab
    return snr.reshape(shape), mode.reshape(shape), dist.reshape(shape)


def area(tx, when: datetime, f_mhz: float, ssn: float, lat_range=(-10.0, 80.0), lon_range=(-160.0, 60.0),
         step_deg: float = 2.0, node_deg: float = 2.0, power_w: float = 100.0, tx_antenna: str = "dipole",
         rx_antenna: str = "dipole", ground="wet", bounce_ground="wet", bandwidth_hz: float = 3000.0,
         required_snr_db: float = 10.0, excess_db: float | None = None, noise_env: str = "rural", max_hops: int = 3,
         maps: str = "ursi") -> Area:
    """SNR at ``f_mhz`` from a transmitter at ``tx`` (lat, lon) over a grid of receivers, at UTC ``when``."""
    lat = np.arange(lat_range[0], lat_range[1] + 1e-9, step_deg)
    lon = np.arange(lon_range[0], lon_range[1] + 1e-9, step_deg)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    snr, mode, dist = snr_points(tx, when, f_mhz, ssn, la, lo, node_deg, power_w, tx_antenna, rx_antenna, ground,
                                 bounce_ground, bandwidth_hz, excess_db, noise_env, max_hops, maps)
    return Area(tuple(tx), when, float(f_mhz), float(ssn), lat, lon, snr, mode, dist, required_snr_db)


def plot(a: Area, title: str = ""):
    """The SNR map with country outlines, range rings from the transmitter and the day/night line."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 6.2), constrained_layout=True)
    ax.set_facecolor("#e3e3e3")
    dl = a.lat[1] - a.lat[0] if len(a.lat) > 1 else 1.0
    dn = a.lon[1] - a.lon[0] if len(a.lon) > 1 else 1.0
    mesh = ax.pcolormesh(np.r_[a.lon, a.lon[-1] + dn] - dn / 2, np.r_[a.lat, a.lat[-1] + dl] - dl / 2,
                         np.ma.masked_invalid(a.snr_db), cmap="YlGnBu", vmin=a.required_snr_db - 20,
                         vmax=a.required_snr_db + 30, shading="flat")
    fig.colorbar(mesh, ax=ax, label=f"SNR, dB (needed {a.required_snr_db:g}; grey: no mode)", shrink=0.85)
    ax.contour(a.lon, a.lat, np.nan_to_num(a.snr_db, nan=-99.0), levels=[a.required_snr_db], colors="#1a1a1a",
               linewidths=1.2)
    for ring in world_outlines():
        ax.plot(ring[:, 0], ring[:, 1], color="#4d4d4d", lw=0.5)
    for d in range(2000, 20001, 2000):
        b = np.linspace(0, 360, 361)
        rl, ro = destination(a.tx[0], a.tx[1], b, d)
        jumps = np.r_[0, np.nonzero(np.abs(np.diff(ro)) > 180)[0] + 1, len(ro)]
        for s0, s1 in zip(jumps[:-1], jumps[1:]):
            ax.plot(ro[s0:s1], rl[s0:s1], color="#7a7a7a", lw=0.6, ls=":")
    glat, glon = np.meshgrid(np.linspace(-89, 89, 179), np.linspace(-180, 180, 361), indexing="ij")
    ut = a.when.hour + a.when.minute / 60.0
    _, chi, _, _ = ccir.solar(a.when.timetuple().tm_yday, (ut + glon / 15.0) % 24.0, glat, glon)
    ax.contour(glon, glat, chi, levels=[90.0], colors="#c47a00", linewidths=1.4, linestyles="--")
    ax.plot(a.tx[1], a.tx[0], marker="*", ms=14, mfc="#c47a00", mec="black")
    ax.set_xlim(a.lon[0] - dn / 2, a.lon[-1] + dn / 2)
    ax.set_ylim(a.lat[0] - dl / 2, a.lat[-1] + dl / 2)
    ax.set_aspect(1.0 / np.cos(np.radians(np.clip(np.mean(a.lat), -60, 60))))
    ax.set_xlabel("Longitude, deg")
    ax.set_ylabel("Latitude, deg")
    ax.set_title(title or (f"{a.f_mhz:g} MHz from {a.tx[0]:.1f}, {a.tx[1]:.1f} at {a.when:%Y-%m-%d %H:%M} UT, "
                           f"sunspot number {a.ssn:g}\ndotted: every 2000 km; dashed: sunrise/sunset; "
                           f"black: {a.required_snr_db:g} dB"), fontsize=10)
    return fig
