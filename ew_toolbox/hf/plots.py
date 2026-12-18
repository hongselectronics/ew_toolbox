"""HF figures: ray fans over a curved Earth, frequency-sweep animation,
ionograms, coverage maps, MUF curves, ground-wave and sea-echo spectra.

Colour use: named series take fixed categorical slots in order; magnitudes
(ionization, ray-landing density, launch elevation) use single-hue sequential
ramps; grey marks "no result" (escaped rays, skip zone).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from .ionosphere import Ionosphere
from .raytrace import _as_table, coverage_map, oblique_ionogram, skip_distances, target_hits, trace_fan, vertical_ionogram
from .surface import (
    DRY_GROUND,
    SEA,
    bragg_frequency_hz,
    ground_wave_attenuation,
    ground_wave_field_dbuv,
    sea_echo_spectrum,
    sommerfeld_attenuation,
)

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ESCAPED = "#b3b3b3"
HIT = "#008a17"  # rays that illuminate the target

# Simple top-view aircraft marker (nose pointing left, toward the radar)
from matplotlib.path import Path as _Path  # noqa: E402

AIRCRAFT = _Path(
    [(-1.0, 0.0), (-0.7, 0.12), (-0.1, 0.12), (0.25, 0.9), (0.45, 0.9), (0.3, 0.12), (0.75, 0.12), (0.9, 0.45),
     (1.0, 0.45), (0.95, 0.0), (1.0, -0.45), (0.9, -0.45), (0.75, -0.12), (0.3, -0.12), (0.45, -0.9),
     (0.25, -0.9), (-0.1, -0.12), (-0.7, -0.12), (-1.0, 0.0)],
    [_Path.MOVETO] + [_Path.LINETO] * 17 + [_Path.CLOSEPOLY])
IONO_CMAP = LinearSegmentedColormap.from_list("iono", ["#ffffff", "#c9ddf7", "#6aa6ec", "#1d5fb0", "#0b2e5c"])
RAY_CMAP = LinearSegmentedColormap.from_list("rays", ["#f9c9a8", "#f47230", "#a8400c"])
DENSITY_CMAP = LinearSegmentedColormap.from_list("dens", ["#eef0fb", "#a99cf0", "#6a4ce2", "#2d1a8a"])


def _style(ax):
    ax.grid(color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def _xy(ground_km, h_km, re_km, vex):
    """Map (ground range, height) to Cartesian with Earth curvature and vertical exaggeration."""
    th = np.asarray(ground_km) / re_km
    r = re_km + vex * np.asarray(h_km)
    return r * np.sin(th), r * np.cos(th) - re_km


# ---------------------------------------------------------------------------
# Ray fans
# ---------------------------------------------------------------------------

def _frame_limits(prof, max_range_km, vex):
    """Axis limits that just contain Earth, ionosphere and height labels (no dead space)."""
    re = prof.re_km
    top = prof.top_km + 100
    x_far, y_far = _xy([max_range_km], [0.0], re, vex)
    x_top, _ = _xy([max_range_km], [top], re, vex)
    left = -0.075 * max_range_km  # room for the height labels
    right = max(x_far[0], x_top[0]) + 0.01 * max_range_km
    bottom = y_far[0] - 40 * vex
    return (left, right), (bottom, vex * top * 1.02)


LAND_FILL, LAND_EDGE = "#d9d2c3", "#8a7f6a"
SEA_FILL, SEA_EDGE = "#9cc4e8", "#3d7fbf"


def _draw_background(ax, iono, max_range_km, vex, coast_km: float | None = None):
    """Ionosphere shading, height grid and the Earth surface.

    With ``coast_km`` set, the surface is land from the radar to the coast and
    ocean beyond it.
    """
    prof = _as_table(iono)
    re = prof.re_km
    top = prof.top_km + 100
    g = np.linspace(0, max_range_km, 400)
    h = np.linspace(0, top, 300)
    G, H = np.meshgrid(g, h)
    X, Y = _xy(G, H, re, vex)
    fp = np.sqrt(prof.fp2_at(H))
    mesh = ax.pcolormesh(X, Y, np.ma.masked_less_equal(fp, 0.05), cmap=IONO_CMAP, shading="auto",
                         vmin=0, vmax=max(prof.fmax_mhz, 1e-3), rasterized=True)
    ex, ey = _xy(g, np.zeros_like(g), re, vex)
    if coast_km is None or coast_km >= max_range_km:
        ax.fill_between(ex, ey, ey - 40 * vex, color=LAND_FILL, lw=0)
        ax.plot(ex, ey, color=LAND_EDGE, lw=1.2)
    else:
        land = g <= coast_km
        sea = g >= coast_km
        ax.fill_between(ex[land], ey[land], ey[land] - 40 * vex, color=LAND_FILL, lw=0)
        ax.plot(ex[land], ey[land], color=LAND_EDGE, lw=1.2)
        ax.fill_between(ex[sea], ey[sea], ey[sea] - 40 * vex, color=SEA_FILL, lw=0)
        ax.plot(ex[sea], ey[sea], color=SEA_EDGE, lw=1.2)
        cx, cy = _xy([coast_km], [0.0], re, vex)
        ax.annotate("coast", (cx[0], cy[0]), (0, -16), textcoords="offset points", ha="center", fontsize=7,
                    color=INK2)
        mx, my = _xy([0.5 * (coast_km + max_range_km)], [0.0], re, vex)
        ax.text(mx[0], my[0] - 20 * vex, "ocean", ha="center", va="center", fontsize=8, color=SEA_EDGE,
                rotation=-np.degrees(0.5 * (coast_km + max_range_km) / re) * 1.6, style="italic")
    for hh in (100, 200, 300, 400):
        if hh < top:
            hx, hy = _xy(g, np.full_like(g, hh), re, vex)
            ax.plot(hx, hy, color=GRID, lw=0.5, zorder=1)
            ax.text(hx[0] - 0.01 * max_range_km, hy[0], f"{hh} km", fontsize=7, color=INK2, ha="right", va="center")
    xl, yl = _frame_limits(prof, max_range_km, vex)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_aspect("equal")
    ax.axis("off")
    return mesh


def _draw_radar(ax, prof, vex):
    x, y = _xy([0.0], [0.0], prof.re_km, vex)
    ax.plot(x, y, marker="^", ms=9, color=INK, zorder=6)
    ax.annotate("radar", (x[0], y[0]), (0, -14), textcoords="offset points", ha="center", fontsize=8, color=INK)


def _target_xy(prof, target_range_km, target_alt_km, vex):
    x, y = _xy([target_range_km], [target_alt_km], prof.re_km, vex)
    return x[0], y[0]


def plot_ray_fan(iono, f_mhz: float, elevations_deg=None, max_range_km: float = 3500.0,
                 vex: float = 3.0, ax=None, title: str | None = None,
                 target_range_km: float | None = None, target_alt_km: float = 10.0, target_window_km: float = 50.0,
                 coast_km: float | None = None):
    """Rays over a curved Earth, coloured by launch elevation; escaped rays dashed grey.

    With ``target_range_km`` set, an aircraft is drawn at that range and
    altitude, and rays that illuminate it are highlighted.
    """
    elev = np.arange(2, 62, 2.0) if elevations_deg is None else np.asarray(elevations_deg)
    fan = trace_fan(iono, f_mhz, elev, record_paths=True)
    prof = _as_table(iono)
    own = ax is None
    if own:
        xl, yl = _frame_limits(prof, max_range_km, vex)
        w = 11.0
        fig, ax = plt.subplots(figsize=(w + 1.6, w * (yl[1] - yl[0]) / (xl[1] - xl[0]) + 0.5), constrained_layout=True)
    mesh = _draw_background(ax, prof, max_range_km, vex, coast_km)
    n_hits = 0
    norm = plt.Normalize(elev.min(), elev.max())
    for (g, h), e, ok in zip(fan.paths, fan.elevation_deg, fan.landed):
        keep = g <= max_range_km * 1.02
        x, y = _xy(g[keep], h[keep], prof.re_km, vex)
        if ok:
            ax.plot(x, y, color=RAY_CMAP(norm(e)), lw=1.0, zorder=3)
        else:
            ax.plot(x, y, color=ESCAPED, lw=0.8, ls=(0, (3, 2)), zorder=2)
    _draw_radar(ax, prof, vex)
    if target_range_km is not None:
        # fine fan so the answer doesn't depend on the display spacing
        ff = trace_fan(prof, f_mhz, np.arange(1.0, 70.0, 0.25), record_paths=True)
        hm, _, gt = target_hits(ff, target_range_km, target_alt_km, target_window_km, re_km=prof.re_km)
        idx = np.nonzero(hm)[0]
        n_hits = idx.size
        for j in idx[np.unique(np.linspace(0, max(idx.size - 1, 0), min(4, idx.size)).round().astype(int))] if idx.size else []:
            g, h = ff.paths[j]
            keep = g <= max_range_km * 1.02
            ax.plot(*_xy(g[keep], h[keep], prof.re_km, vex), color=HIT, lw=2.0, zorder=5)
        tx, ty = _target_xy(prof, target_range_km, target_alt_km, vex)
        ax.plot(tx, ty, marker=AIRCRAFT, ms=16, color=HIT if n_hits else INK, zorder=7)
        state = (f"illuminated: elev {ff.elevation_deg[idx].min():.1f}-{ff.elevation_deg[idx].max():.1f}°\n"
                 f"group range {np.nanmin(gt[idx]):,.0f}-{np.nanmax(gt[idx]):,.0f} km" if n_hits else "not illuminated")
        over = "" if coast_km is None else (" (over ocean)" if target_range_km > coast_km else " (over land)")
        ax.annotate(f"target {target_range_km:,.0f} km{over}\n{state}", (tx, ty), (0, 22), textcoords="offset points",
                    ha="center", fontsize=8, color=INK, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    skip = np.nanmin(fan.ground_km) if fan.landed.any() else np.nan
    if np.isfinite(skip) and f_mhz > prof.fmax_mhz and target_range_km is None:
        sx, sy = _xy([skip], [0], prof.re_km, vex)
        ax.annotate(f"skip distance\n{skip:,.0f} km", (sx[0], sy[0]), (sx[0], sy[0] - 230 * vex / 3),
                    ha="center", fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_title(title or f"HF ray fan at {f_mhz:g} MHz (foF2 {prof.fmax_mhz:.1f} MHz, heights ×{vex:g})",
                 fontsize=10, color=INK, loc="left")
    if own:
        cb = fig.colorbar(mesh, ax=ax, shrink=0.8, pad=0.01)
        cb.set_label("Plasma frequency (MHz)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=RAY_CMAP)
        cb2 = fig.colorbar(sm, ax=ax, shrink=0.8, pad=0.01)
        cb2.set_label("Launch elevation (°)", fontsize=8)
        cb2.ax.tick_params(labelsize=7)
        return fig
    return ax


def _build_sweep(iono, freqs_mhz=None, elevations_deg=None, max_range_km: float = 3500.0, vex: float = 3.0,
                 target_range_km: float | None = None, target_alt_km: float = 10.0,
                 target_window_km: float = 50.0, width_in: float = 10.0, dpi: int = 100,
                 coast_km: float | None = None):
    """Shared figure + per-frame update for the GIF and the sounding video.

    Returns (fig, update, freqs, hit_info). ``hit_info[i]`` is
    (fine fan, illuminating ray indices, drawn subset, echo group range per ray)
    or None without a target.
    """
    prof = _as_table(iono)
    freqs = np.arange(3.0, 30.5, 0.75) if freqs_mhz is None else np.asarray(freqs_mhz, dtype=float)
    elev = np.arange(2, 62, 2.0) if elevations_deg is None else np.asarray(elevations_deg)
    fans = [trace_fan(prof, float(f), elev, record_paths=True) for f in freqs]
    has_target = target_range_km is not None
    # Illumination uses a fine fan (0.25 deg) so the answer doesn't depend on
    # the display spacing; up to MAX_HIT_RAYS of the illuminating rays are drawn.
    MAX_HIT_RAYS = 4
    fine_elev = np.arange(1.0, 70.0, 0.25)
    hit_info = []
    for f in freqs:
        if not has_target:
            hit_info.append(None)
            continue
        ff = trace_fan(prof, float(f), fine_elev, record_paths=True)
        hm, _, gt = target_hits(ff, target_range_km, target_alt_km, target_window_km, re_km=prof.re_km)
        idx = np.nonzero(hm)[0]
        pick = idx[np.unique(np.linspace(0, idx.size - 1, min(MAX_HIT_RAYS, idx.size)).round().astype(int))] if idx.size else idx
        hit_info.append((ff, idx, pick, gt))

    # Figure sized to the geometry so there is no dead space left/right
    xl, yl = _frame_limits(prof, max_range_km, vex)
    plot_h = width_in * (yl[1] - yl[0]) / (xl[1] - xl[0])
    title_h, strip_h = 0.35, (2.1 if has_target else 0.0)
    H = plot_h + title_h + strip_h
    # whole, even pixel dimensions (H.264 needs even sizes)
    w_px = int(round(width_in * dpi / 2)) * 2
    h_px = int(round(H * dpi / 2)) * 2
    width_in, H = w_px / dpi, h_px / dpi
    plot_h = H - title_h - strip_h
    fig = plt.figure(figsize=(width_in, H), dpi=dpi)
    ax = fig.add_axes([0.0, strip_h / H, 1.0, plot_h / H])
    _draw_background(ax, prof, max_range_km, vex, coast_km)
    _draw_radar(ax, prof, vex)
    title = fig.text(0.01, 1 - 0.5 * title_h / H, "", fontsize=10, color=INK, va="center")
    status = fig.text(0.99, 1 - 0.5 * title_h / H, "", fontsize=10, color=INK, va="center", ha="right")
    norm = plt.Normalize(elev.min(), elev.max())
    lines = [ax.plot([], [], lw=1.0)[0] for _ in elev]
    hit_lines = [ax.plot([], [], lw=2.2, color=HIT, zorder=5)[0] for _ in range(MAX_HIT_RAYS)]
    plane = None
    if has_target:
        tx, ty = _target_xy(prof, target_range_km, target_alt_km, vex)
        plane = ax.plot(tx, ty, marker=AIRCRAFT, ms=15, color=INK, zorder=7)[0]
        over = "" if coast_km is None else (" over ocean" if target_range_km > coast_km else " over land")
        ax.annotate(f"target  {target_range_km:,.0f} km, {target_alt_km:g} km alt{over}", (tx, ty), (0, 22),
                    textcoords="offset points", ha="center", fontsize=8, color=INK, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
        # Range display: echo group range vs frequency, revealed as the sweep runs
        rax = fig.add_axes([0.075, 0.28 * strip_h / H, 0.9, 0.62 * strip_h / H])
        step = np.median(np.diff(freqs)) if freqs.size > 1 else 1.0
        rax.set_xlim(freqs.min() - step / 2, freqs.max() + step / 2)
        pts = {"E": ([], [], []), "F": ([], [], [])}  # f, group range, frame index
        all_g = []
        for k, (f, info) in enumerate(zip(freqs, hit_info)):
            ff, idx, _, gt = info
            for j in idx:
                mode = "E" if ff.apex_km[j] < 150.0 else "F"
                pts[mode][0].append(f)
                pts[mode][1].append(gt[j])
                pts[mode][2].append(k)
                all_g.append(gt[j])
        lo = min(all_g + [target_range_km]) if all_g else target_range_km
        hi = max(all_g + [target_range_km]) if all_g else target_range_km * 1.3
        pad = 0.08 * (hi - lo + 100)
        rax.set_ylim(lo - pad, hi + pad)
        rax.axhline(target_range_km, color=INK2, lw=0.9, ls="--")
        rax.text(freqs.max() + step / 2, target_range_km, "true ground range ", ha="right", va="bottom",
                 fontsize=7, color=INK2)
        mode_style = {"E": (SERIES[2], "1E echo"), "F": (SERIES[0], "1F echo")}
        scat = {}
        for mode, (color, name) in mode_style.items():
            scat[mode] = rax.scatter([], [], s=10, color=color, label=name, zorder=3)
        gaps = [rax.axvspan(f - step / 2, f + step / 2, color="#eeeeee", lw=0, zorder=0, visible=False) for f in freqs]
        cursor = rax.axvline(freqs[0], color=INK, lw=1.0)
        rax.set_xlabel("Frequency (MHz)  ·  grey = target not illuminated", fontsize=8, color=INK2, labelpad=1)
        rax.set_ylabel("Group range (km)", fontsize=8, color=INK2)
        rax.legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
        _style(rax)
        for mode in pts:
            pts[mode] = tuple(np.asarray(a) for a in pts[mode])

    def update(i):
        fan = fans[i]
        for ln, (g, h), e, ok in zip(lines, fan.paths, fan.elevation_deg, fan.landed):
            keep = g <= max_range_km * 1.02
            x, y = _xy(g[keep], h[keep], prof.re_km, vex)
            ln.set_data(x, y)
            ln.set_color(RAY_CMAP(norm(e)) if ok else ESCAPED)
            ln.set_linestyle("-" if ok else (0, (3, 2)))
        for hl in hit_lines:
            hl.set_data([], [])
        f = float(fan.f_mhz)
        title.set_text(f"OTH ray fan  {f:5.2f} MHz   (foF2 {prof.fmax_mhz:.1f} MHz, heights ×{vex:g})")
        skip = np.nanmin(fan.ground_km) if fan.landed.any() else np.nan
        lit = False
        if has_target:
            ff, idx, pick, gt = hit_info[i]
            lit = idx.size > 0
            for hl, j in zip(hit_lines, pick):
                g, h = ff.paths[j]
                keep = g <= max_range_km * 1.02
                hl.set_data(*_xy(g[keep], h[keep], prof.re_km, vex))
            for mode, (fx, gy, kk) in pts.items():
                m = kk <= i
                scat[mode].set_offsets(np.column_stack([fx[m], gy[m]]) if m.any() else np.zeros((0, 2)))
            if lit:
                msg = (f"TARGET ILLUMINATED: elev {ff.elevation_deg[idx].min():.1f}-{ff.elevation_deg[idx].max():.1f}°, "
                       f"echo group range {np.nanmin(gt[idx]):,.0f}-{np.nanmax(gt[idx]):,.0f} km")
            else:
                fskip = np.nanmin(ff.ground_km) if ff.landed.any() else np.nan
                if not ff.landed.any():
                    why = "all rays escape"
                elif np.isfinite(fskip) and fskip > target_range_km:
                    why = f"target inside skip zone (skip {fskip:,.0f} km)"
                else:
                    why = "beyond one-hop reach"
                msg = f"not illuminated: {why}"
            for k, gap in enumerate(gaps):
                gap.set_visible(k <= i and hit_info[k][1].size == 0)
            plane.set_color(HIT if lit else INK)
            cursor.set_xdata([f, f])
        else:
            if f <= prof.fmax_mhz:
                msg = "below foF2: no skip zone"
            elif np.isfinite(skip):
                msg = f"skip distance {skip:,.0f} km"
            else:
                msg = "all rays escape"
        status.set_text(msg)
        status.set_color(HIT if lit else INK)
        return lines

    return fig, update, freqs, hit_info


def animate_frequency_sweep(iono, out_path: str, freqs_mhz=None, elevations_deg=None,
                            max_range_km: float = 3500.0, vex: float = 3.0, fps: int = 6,
                            target_range_km: float | None = None, target_alt_km: float = 10.0,
                            target_window_km: float = 50.0, width_in: float = 10.0, dpi: int = 100,
                            coast_km: float | None = None):
    """GIF of the ray fan as frequency sweeps up: the skip zone opens and high rays escape.

    With ``target_range_km`` set, an aircraft sits at that range and altitude.
    Each frame says whether a one-hop path illuminates it (rays highlighted),
    and a range panel under the plot fills in the echo group range for each
    frequency, by mode. That is the frequency-management problem of an
    over-the-horizon radar.
    """
    from ..gif import animate_figure

    fig, update, freqs, _ = _build_sweep(iono, freqs_mhz, elevations_deg, max_range_km, vex, target_range_km,
                                         target_alt_km, target_window_km, width_in, dpi, coast_km)
    animate_figure(fig, update, len(freqs), out_path, fps, fig.dpi)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Profiles and ionograms
# ---------------------------------------------------------------------------

def plot_profile(iono: Ionosphere, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(4, 5), constrained_layout=True)
    prof = _as_table(iono)
    h = np.linspace(0, prof.top_km + 50, 800)
    fp = np.sqrt(prof.fp2_at(h))
    ax.plot(fp, h, color=SERIES[0], lw=2)
    if isinstance(iono, Ionosphere):
        for l in iono.layers:
            if l.fo_mhz > 0:
                ax.annotate(f"{l.name}: fo {l.fo_mhz:g} MHz", (l.fo_mhz, l.hm_km), (6, 0), textcoords="offset points",
                            fontsize=8, color=INK, va="center")
    ax.set_xlabel("Plasma frequency (MHz)")
    ax.set_ylabel("Height (km)")
    ax.set_xlim(0, prof.fmax_mhz * 1.5)
    ax.set_title("Electron density profile", fontsize=10, loc="left")
    _style(ax)
    return fig if own else ax


def plot_vertical_ionogram(iono, freqs_mhz=None, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    prof = _as_table(iono)
    f = np.linspace(0.5, prof.fmax_mhz * 1.05, 600) if freqs_mhz is None else np.asarray(freqs_mhz)
    hv = vertical_ionogram(prof, f)
    ax.plot(f, hv, color=SERIES[0], lw=2)
    if isinstance(iono, Ionosphere):
        for l in iono.layers:
            if l.fo_mhz > 0:
                ax.axvline(l.fo_mhz, color=INK2, lw=0.8, ls=":")
                ax.text(l.fo_mhz, 0.98, f" fo{l.name}", transform=ax.get_xaxis_transform(), fontsize=8, color=INK2, va="top")
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Virtual height h′ (km)")
    ax.set_ylim(0, min(np.nanmax(hv) * 1.1, 1200) if np.isfinite(hv).any() else 800)
    ax.set_title("Synthetic vertical ionogram", fontsize=10, loc="left")
    _style(ax)
    return fig if own else ax


def plot_oblique_ionogram(iono, ground_km: float, freqs_mhz=None, ax=None):
    """Group path vs frequency at a fixed range, by mode (E / F) and ray (low / high)."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    prof = _as_table(iono)
    f = np.arange(2.0, 35.0, 0.25) if freqs_mhz is None else np.asarray(freqs_mhz)
    tr = oblique_ionogram(prof, ground_km, f)
    styles = {("E", "low"): (SERIES[2], "o", "1E low ray"), ("E", "high"): (SERIES[2], "o", "1E high ray"),
              ("F", "low"): (SERIES[0], "o", "1F low ray"), ("F", "high"): (SERIES[0], "o", "1F high (Pedersen) ray")}
    for (mode, ray), (color, mk, name) in styles.items():
        m = (tr.mode == mode) & (tr.ray == ray)
        if m.any():
            filled = ray == "low"
            ax.plot(tr.f_mhz[m], tr.group_km[m], mk, ms=4, color=color, mfc=color if filled else "white",
                    mew=1.2, label=name)
    for mode in ("E", "F"):
        m = tr.mode == mode
        if m.any():
            fmax = tr.f_mhz[m].max()
            ax.axvline(fmax, color=INK2, lw=0.8, ls=":")
            ax.text(fmax, 0.02, f" MUF(1{mode}) {fmax:.1f}", transform=ax.get_xaxis_transform(), fontsize=8,
                    color=INK, va="bottom", rotation=90)
    if tr.f_mhz.size:
        ax.set_xlim(f.min(), tr.f_mhz.max() * 1.12)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Group path P′ (km)")
    ax.set_title(f"Synthetic oblique ionogram, {ground_km:,.0f} km one-hop", fontsize=10, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    _style(ax)
    return fig if own else ax


# ---------------------------------------------------------------------------
# Coverage and MUF
# ---------------------------------------------------------------------------

def skip_and_muf(iono, freqs_mhz) -> tuple[np.ndarray, np.ndarray]:
    """Skip distance on a frequency grid; MUF(range) is its inverse."""
    f = np.asarray(freqs_mhz, dtype=float)
    return f, skip_distances(_as_table(iono), f)


def plot_coverage(iono, freqs_mhz=None, max_range_km: float = 4000.0, bin_km: float = 40.0, ax=None):
    """Ray-landing density vs frequency and range: skip zone, caustic ridge, coverage limit."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7, 4.2), constrained_layout=True)
    prof = _as_table(iono)
    f = np.arange(2.0, 32.0, 0.5) if freqs_mhz is None else np.asarray(freqs_mhz)
    edges = np.arange(0, max_range_km + bin_km, bin_km)
    cov = coverage_map(prof, f, edges)
    mesh = ax.pcolormesh(edges, np.append(f, f[-1] + (f[-1] - f[-2])) - (f[1] - f[0]) / 2, np.ma.masked_equal(cov, 0),
                         cmap=DENSITY_CMAP, norm=LogNorm(vmin=1, vmax=max(cov.max(), 2)), shading="flat", rasterized=True)
    ax.set_facecolor("#f3f3f3")
    _, skips = skip_and_muf(prof, f)
    ok = np.isfinite(skips) & (skips > 0)
    ax.plot(skips[ok], f[ok], color=SERIES[1], lw=2, label="skip distance (MUF curve)")
    ax.axhline(prof.fmax_mhz, color=INK2, lw=0.8, ls=":")
    ax.text(max_range_km * 0.99, prof.fmax_mhz, "foF2 ", ha="right", va="bottom", fontsize=8, color=INK2)
    ax.set_xlabel("Ground range (km)")
    ax.set_ylabel("Frequency (MHz)")
    ax.set_xlim(0, max_range_km)
    ax.set_title("One-hop coverage: ray-landing density", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _style(ax)
    if own:
        cb = fig.colorbar(mesh, ax=ax, pad=0.01)
        cb.set_label("Rays per 40 km bin (uniform 0.25° fan)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        return fig
    return ax


def plot_muf_curves(ionospheres: dict, freqs_mhz=None, max_range_km: float = 4000.0, ax=None):
    """MUF vs ground range for several ionospheres (e.g. day vs night foF2)."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    f = np.arange(2.0, 40.0, 0.5) if freqs_mhz is None else np.asarray(freqs_mhz)
    for i, (name, io) in enumerate(ionospheres.items()):
        ff, sk = skip_and_muf(io, f)
        ok = np.isfinite(sk) & (sk > 0) & (sk <= max_range_km)
        ax.plot(sk[ok], ff[ok], color=SERIES[i % len(SERIES)], lw=2)
        if ok.any():
            j = np.nonzero(ok)[0][-1]
            ax.annotate(name, (sk[j], ff[j]), (4, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    ax.set_xlabel("Ground range (km)")
    ax.set_ylabel("MUF (MHz)")
    ax.set_xlim(0, max_range_km * 1.15)
    ax.set_title("Maximum usable frequency vs range (one hop)", fontsize=10, loc="left")
    _style(ax)
    return fig if own else ax


# ---------------------------------------------------------------------------
# Surface wave
# ---------------------------------------------------------------------------

def plot_ground_wave(freqs_mhz=(3.0, 5.0, 13.0, 25.0), max_km: float = 1000.0, ax=None, curved: bool = True):
    """Ground-wave field against distance over sea and dry land, and what the Earth's curvature takes away.

    Left: field strength for a 1 kW short monopole. Right: the loss the spherical Earth adds to the plane-Earth
    value over the sea. With ``ax`` given, or ``curved=False`` (plane Earth only), just the left panel is drawn.
    """
    own = ax is None
    two = own and curved
    if own:
        fig, axes = plt.subplots(1, 2 if two else 1, figsize=(11.5 if two else 6.5, 4.2), constrained_layout=True)
        ax = axes[0] if two else axes
    d = np.geomspace(1.0, max_km, 400)
    ax.plot(d, 109.5 - 20 * np.log10(d), color=INK2, lw=0.8, ls=":", label="perfect ground (1/d)")
    for i, f in enumerate(freqs_mhz):
        c = SERIES[i % len(SERIES)]
        ax.plot(d, ground_wave_field_dbuv(d, f, **SEA, curved=curved), color=c, lw=2, label=f"{f:g} MHz sea")
        ax.plot(d, ground_wave_field_dbuv(d, f, **DRY_GROUND, curved=curved), color=c, lw=1.2, ls="--",
                label=f"{f:g} MHz dry land")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Field strength (dBµV/m, 1 kW monopole)")
    ax.set_xlim(1.0, max_km)
    ax.set_ylim(-40, 115)
    ax.set_title("HF ground wave: sea vs dry land" + ("" if curved else " (plane Earth)"), fontsize=10, loc="left")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower left")
    _style(ax)
    if two:
        far = np.geomspace(10.0, max_km, 300)
        for i, f in enumerate(freqs_mhz):
            extra = 20 * np.log10(np.abs(sommerfeld_attenuation(far, f, **SEA))
                                  / np.abs(ground_wave_attenuation(far, f, **SEA)))
            axes[1].plot(far, extra, color=SERIES[i % len(SERIES)], lw=2, label=f"{f:g} MHz")
        axes[1].set_xscale("log")
        axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        axes[1].set_xlim(10.0, max_km)
        axes[1].set_ylim(0, 40)
        axes[1].set_xlabel("Distance over the sea (km)")
        axes[1].set_ylabel("Loss added by the Earth's curvature (dB, one way)")
        axes[1].set_title("Spherical Earth against plane Earth", fontsize=10, loc="left")
        axes[1].legend(fontsize=7, frameon=False, loc="upper left")
        _style(axes[1])
    return fig if own else ax


def plot_sea_echo(f_mhz: float = 13.4, radial_current_ms: float = 0.4, ax=None, seed: int = 0):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    fd, p = sea_echo_spectrum(f_mhz, radial_current_ms, seed=seed)
    fb = bragg_frequency_hz(f_mhz)
    shift = 2 * radial_current_ms * f_mhz * 1e6 / 299_792_458.0
    ax.plot(fd, p, color=SERIES[0], lw=0.9)
    for s in (+1, -1):
        ax.axvline(s * fb, color=INK2, lw=0.8, ls=":")
    ax.text(-fb, 0.02, " -f_B", transform=ax.get_xaxis_transform(), fontsize=8, color=INK2, va="bottom")
    ax.text(fb, 0.02, " +f_B (no current)", transform=ax.get_xaxis_transform(), fontsize=8, color=INK2, va="bottom")
    ytop = np.max(p) + 3
    ax.annotate("", (fb + shift, ytop), (fb, ytop), arrowprops=dict(arrowstyle="->", color=SERIES[1], lw=1.5))
    ax.text(fb - 0.05 * fb, ytop + 1.5, f"current shift {shift * 1e3:+.0f} mHz\n= {radial_current_ms:+.2f} m/s radial",
            ha="right", fontsize=8, color=INK)
    ax.set_xlabel("Doppler (Hz)")
    ax.set_ylabel("Power (dB, normalized)")
    ax.set_ylim(np.percentile(p, 1) - 3, np.max(p) + 12)
    ax.set_title(f"HF sea echo, {f_mhz:g} MHz: Bragg ±{fb:.3f} Hz (illustrative)", fontsize=10, loc="left")
    _style(ax)
    return fig if own else ax


def hf_dashboard(iono: Ionosphere, f_mhz: float = 14.0, ground_km: float = 1500.0):
    """One-page summary figure: ray fan, profile, ionograms, coverage, sea echo."""
    fig = plt.figure(figsize=(14, 10.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.45, 1, 1])
    plot_ray_fan(iono, f_mhz, ax=fig.add_subplot(gs[0, :]), max_range_km=3000.0, vex=5.0)
    plot_profile(iono, ax=fig.add_subplot(gs[1, 0]))
    plot_vertical_ionogram(iono, ax=fig.add_subplot(gs[1, 1]))
    plot_oblique_ionogram(iono, ground_km, ax=fig.add_subplot(gs[1, 2]))
    plot_coverage(iono, ax=fig.add_subplot(gs[2, 0:2]))
    plot_sea_echo(ax=fig.add_subplot(gs[2, 2]))
    fig.suptitle("ew_toolbox · HF propagation (generic quasi-parabolic ionosphere, no magnetic field)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    return fig
