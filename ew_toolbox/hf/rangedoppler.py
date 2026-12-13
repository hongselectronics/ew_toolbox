"""Illustrative skywave OTH range-Doppler map with land/sea clutter and targets.

The map is built from the ray trace, so its geometry is real:

* **Where clutter appears.** A fine fan of rays is traced at the radar
  frequency. Each ray that lands contributes backscatter at its own
  **group range**. Ray-landing density sets the clutter strength per range
  cell, so the skip zone is empty and the caustic just past the skip
  distance is brightest.
* **What the clutter looks like in Doppler.** Ground ranges before
  ``coast_km`` are land: one clutter line at 0 Hz. Beyond the coast is sea:
  the two first-order Bragg lines at +/- f_B = +/- sqrt(g f / pi c) (shifted
  by any radial surface current), with a weaker second-order continuum.
  Every clutter line is broadened by ionospheric Doppler spread and by the
  Doppler resolution 1 / CIT (coherent integration time).
* **Targets.** A target shows up only if a one-hop path illuminates it. It
  appears at its echo group range and at Doppler 2 v f / c.

The power levels (clutter-to-noise, target SNR, land vs sea) are
**illustrative parameters, not a radar equation**. The geometry, where
things sit in range and Doppler, is computed.

The two classic OTH modes fall out of the parameters:

* **aircraft mode:** CIT ~ 2 s, Doppler span ~ +/-30 Hz. Sea clutter
  collapses to a narrow ridge near 0 Hz, and a 250 m/s aircraft
  (~20 Hz at 12 MHz) sits far outside it.
* **ship mode:** CIT ~ 40 s, Doppler span ~ +/-1 Hz. The Bragg lines are
  resolved, and a 10 m/s ship (~0.8 Hz) has to be found next to them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .raytrace import _as_table, target_hits, trace_fan
from .surface import bragg_frequency_hz

C = 299_792_458.0


@dataclass
class Target:
    name: str
    ground_km: float
    alt_km: float = 10.0
    radial_speed_ms: float = 250.0  # + toward the radar (positive Doppler)
    snr_db: float = 22.0


@dataclass
class RangeDopplerMap:
    f_mhz: float
    group_km: np.ndarray  # range-cell centres
    doppler_hz: np.ndarray
    power_db: np.ndarray  # shape (n_range, n_doppler), 0 dB = noise floor
    cit_s: float
    coast_km: float | None
    targets: list[dict] = field(default_factory=list)  # name, illuminated, group_km, doppler_hz
    bragg_hz: float = 0.0


def _line(fd, f0, width):
    return np.exp(-0.5 * ((fd - f0) / width) ** 2)


def range_doppler_map(iono, f_mhz: float, coast_km: float | None = None, targets: list[Target] | None = None,
                      cit_s: float = 2.0, doppler_span_hz: float = 30.0, range_cell_km: float = 15.0,
                      land_cnr_db: float = 45.0, sea_cnr_db: float = 40.0, iono_spread_hz: float = 0.05,
                      current_ms: float = 0.0, adv_rec_db: float = 6.0, target_window_km: float = 50.0,
                      seed: int = 0) -> RangeDopplerMap:
    """Build an illustrative range-Doppler map (dB above noise) at one radar frequency."""
    rng = np.random.default_rng(seed)
    prof = _as_table(iono)
    elev = np.concatenate([np.arange(0.2, 6.0, 0.01), np.arange(6.0, 70.0, 0.05)])  # dense at low angles (long range)
    fan = trace_fan(prof, f_mhz, elev, step_km=1.0)
    land = fan.landed
    g_land, p_land = fan.ground_km[land], fan.group_km[land]
    lo = (np.nanmin(p_land) if p_land.size else 0.0) - 300.0
    hi = (np.nanmax(p_land) if p_land.size else 3000.0) + 300.0
    for t in targets or []:
        lo, hi = min(lo, t.ground_km - 200), max(hi, t.ground_km + 400)
    edges = np.arange(max(lo, 0.0), hi + range_cell_km, range_cell_km)
    centres = 0.5 * (edges[1:] + edges[:-1])
    df = 1.0 / cit_s
    fd = np.arange(-doppler_span_hz, doppler_span_hz + df / 2, df / 4)  # 4x oversampled for display
    is_sea = (g_land > coast_km) if coast_km is not None else np.zeros(g_land.size, dtype=bool)
    n_sea, _ = np.histogram(p_land[is_sea], edges)
    n_land, _ = np.histogram(p_land[~is_sea], edges)
    peak = max(n_sea.max(initial=0), n_land.max(initial=0), 1)
    width = np.hypot(iono_spread_hz, 0.6 * df)  # ionospheric spread with the resolution cell
    fb = bragg_frequency_hz(f_mhz)
    shift = 2 * current_ms * f_mhz * 1e6 / C
    adv = 10 ** (adv_rec_db / 20)
    land_shape = _line(fd, 0.0, width)
    sea_shape = (adv * _line(fd, fb + shift, width) + _line(fd, -fb + shift, width) / adv) / (adv + 1 / adv)
    for f0 in (np.sqrt(2) * fb, 0.6 * fb):
        sea_shape = sea_shape + 10 ** (-25 / 10) * (_line(fd, f0 + shift, 0.25 * fb + width)
                                                    + _line(fd, -f0 + shift, 0.25 * fb + width))
    clutter = (10 ** (land_cnr_db / 10) * np.outer(n_land / peak, land_shape)
               + 10 ** (sea_cnr_db / 10) * np.outer(n_sea / peak, sea_shape))
    # Doppler sidelobes of a windowed FFT spread strong clutter a little (-60 dB floor relative to the line)
    clutter = clutter + 1e-6 * clutter.max(axis=1, keepdims=True)
    power = clutter * rng.exponential(1.0, clutter.shape) + rng.exponential(1.0, clutter.shape)
    info = []
    for t in targets or []:
        ff = trace_fan(prof, f_mhz, np.arange(1.0, 70.0, 0.25), record_paths=True)
        alt = max(t.alt_km, 0.05)  # surface targets (ships): evaluate just above the surface
        hm, _, gt = target_hits(ff, t.ground_km, alt, target_window_km, re_km=prof.re_km)
        fd_t = 2 * t.radial_speed_ms * f_mhz * 1e6 / C
        lit = bool(hm.any())
        g_t = float(np.nanmin(gt[hm])) if lit else float("nan")  # strongest/earliest echo: lowest mode
        if lit and abs(fd_t) <= doppler_span_hz:
            k = int(np.clip(np.searchsorted(edges, g_t) - 1, 0, centres.size - 1))
            power[k] += 10 ** (t.snr_db / 10) * _line(fd, fd_t, 0.6 * df)
        info.append({"name": t.name, "illuminated": lit, "group_km": g_t, "doppler_hz": fd_t,
                     "ground_km": t.ground_km, "over": (None if coast_km is None else
                                                         ("ocean" if t.ground_km > coast_km else "land"))})
    return RangeDopplerMap(f_mhz, centres, fd, 10 * np.log10(power), cit_s, coast_km, info, fb)


def plot_range_doppler(rd: RangeDopplerMap, ax=None, title: str | None = None, vmax_db: float | None = None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from .plots import INK, INK2, _style

    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    cmap = LinearSegmentedColormap.from_list("rd", ["#0b1020", "#1d3b6e", "#2f7fc1", "#8fd0c8", "#f2e8b0", "#ffffff"])
    vmax = vmax_db if vmax_db is not None else float(np.percentile(rd.power_db, 99.9))
    mesh = ax.pcolormesh(rd.doppler_hz, rd.group_km, rd.power_db, cmap=cmap, vmin=0, vmax=vmax, shading="auto",
                         rasterized=True)
    for t in rd.targets:
        if t["illuminated"] and abs(t["doppler_hz"]) <= rd.doppler_hz.max():
            ax.annotate(f"{t['name']}\n{t['doppler_hz']:+.2f} Hz", (t["doppler_hz"], t["group_km"]),
                        (14, 14), textcoords="offset points", fontsize=8, color="white",
                        arrowprops=dict(arrowstyle="-", color="white", lw=0.8))
    span = rd.doppler_hz.max()
    if rd.coast_km is not None and rd.bragg_hz < span:
        for s in (+1, -1):
            ax.axvline(s * rd.bragg_hz, color="white", lw=0.5, ls=":", alpha=0.6)
    ax.set_xlabel("Doppler (Hz)")
    ax.set_ylabel("Group range (km)")
    ax.set_title(title or f"{rd.f_mhz:g} MHz, CIT {rd.cit_s:g} s", fontsize=10, loc="left", color=INK)
    _style(ax)
    ax.grid(False)
    ax.tick_params(colors=INK2)
    if own:
        cb = fig.colorbar(mesh, ax=ax, pad=0.01)
        cb.set_label("dB above noise", fontsize=8)
        return fig
    return ax, mesh


def plot_oth_modes(iono, f_mhz: float = 12.0, coast_km: float | None = 1200.0,
                   aircraft: Target | None = None, ship: Target | None = None, seed: int = 0):
    """Two-panel figure: aircraft mode (short CIT, wide Doppler) vs ship mode (long CIT, fine Doppler)."""
    import matplotlib.pyplot as plt

    from .plots import INK, INK2

    aircraft = aircraft or Target("aircraft", 1500.0, 10.0, 250.0, 22.0)
    ship = ship or Target("ship", 1300.0, 0.0, 6.0, 26.0)
    a = range_doppler_map(iono, f_mhz, coast_km, [aircraft, ship], cit_s=2.0, doppler_span_hz=30.0, seed=seed)
    s = range_doppler_map(iono, f_mhz, coast_km, [aircraft, ship], cit_s=40.0, doppler_span_hz=1.2, seed=seed + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), constrained_layout=True)
    vmax = max(np.percentile(a.power_db, 99.9), np.percentile(s.power_db, 99.9))
    _, mesh = plot_range_doppler(a, axes[0], "Aircraft mode: CIT 2 s, ±30 Hz", vmax)
    plot_range_doppler(s, axes[1], "Ship mode: CIT 40 s, ±1.2 Hz (Bragg lines resolved)", vmax)
    if coast_km is not None:
        for ax, rd in ((axes[0], a), (axes[1], s)):
            g_coast = _coast_group_range(iono, f_mhz, coast_km)
            if np.isfinite(g_coast):
                ax.axhline(g_coast, color="white", lw=0.6, ls="--", alpha=0.7)
                ax.text(rd.doppler_hz.min(), g_coast, " coast (low-ray group range)", color="white", fontsize=7,
                        va="bottom")
    cb = fig.colorbar(mesh, ax=axes, pad=0.01, shrink=0.9)
    cb.set_label("dB above noise (illustrative levels)", fontsize=8)
    where = "" if coast_km is None else f", coast at {coast_km:,.0f} km"
    fig.suptitle(f"Skywave OTH range-Doppler, {f_mhz:g} MHz{where}: land clutter at 0 Hz, sea clutter at the "
                 f"Bragg lines ±{a.bragg_hz:.3f} Hz", fontsize=10, color=INK, x=0.01, ha="left")
    notes = []
    for t in a.targets:
        state = (f"illuminated, group range {t['group_km']:,.0f} km, Doppler {t['doppler_hz']:+.2f} Hz"
                 if t["illuminated"] else "not illuminated at this frequency")
        notes.append(f"{t['name']} at {t['ground_km']:,.0f} km" + (f" over {t['over']}" if t["over"] else "")
                     + f": {state}")
    fig.text(0.01, -0.02, "   ·   ".join(notes), fontsize=8, color=INK2, va="top")
    return fig


def _coast_group_range(iono, f_mhz: float, coast_km: float) -> float:
    """Group range at which the one-hop footprint crosses the coastline (low ray)."""
    prof = _as_table(iono)
    fan = trace_fan(prof, f_mhz, np.arange(0.5, 70.0, 0.1), step_km=1.0)
    ok = fan.landed
    if not ok.any():
        return float("nan")
    g, p = fan.ground_km[ok], fan.group_km[ok]
    near = np.abs(g - coast_km) < 40.0
    return float(np.median(p[near])) if near.any() else float("nan")
