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
from .raytrace import _as_table, coverage_map, oblique_ionogram, skip_distances, trace_fan, vertical_ionogram
from .surface import (
    DRY_GROUND,
    SEA,
    bragg_frequency_hz,
    ground_wave_field_dbuv,
    sea_echo_spectrum,
)

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ESCAPED = "#b3b3b3"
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

def _draw_background(ax, iono, max_range_km, vex):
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
    ax.fill_between(ex, ey, ey - 40 * vex, color="#d9d2c3", lw=0)
    ax.plot(ex, ey, color="#8a7f6a", lw=1.2)
    for hh in (100, 200, 300, 400):
        if hh < top:
            hx, hy = _xy(g, np.full_like(g, hh), re, vex)
            ax.plot(hx, hy, color=GRID, lw=0.5, zorder=1)
            ax.text(hx[0] - 0.01 * max_range_km, hy[0], f"{hh} km", fontsize=7, color=INK2, ha="right", va="center")
    ax.set_aspect("equal")
    ax.axis("off")
    return mesh


def plot_ray_fan(iono, f_mhz: float, elevations_deg=None, max_range_km: float = 3500.0,
                 vex: float = 3.0, ax=None, title: str | None = None):
    """Rays over a curved Earth, coloured by launch elevation; escaped rays dashed grey."""
    elev = np.arange(2, 62, 2.0) if elevations_deg is None else np.asarray(elevations_deg)
    fan = trace_fan(iono, f_mhz, elev, record_paths=True)
    prof = _as_table(iono)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(11, 4.2), constrained_layout=True)
    mesh = _draw_background(ax, prof, max_range_km, vex)
    norm = plt.Normalize(elev.min(), elev.max())
    for (g, h), e, ok in zip(fan.paths, fan.elevation_deg, fan.landed):
        keep = g <= max_range_km * 1.02
        x, y = _xy(g[keep], h[keep], prof.re_km, vex)
        if ok:
            ax.plot(x, y, color=RAY_CMAP(norm(e)), lw=1.0, zorder=3)
        else:
            ax.plot(x, y, color=ESCAPED, lw=0.8, ls=(0, (3, 2)), zorder=2)
    skip = np.nanmin(fan.ground_km) if fan.landed.any() else np.nan
    if np.isfinite(skip) and f_mhz > prof.fmax_mhz:
        sx, sy = _xy([skip], [0], prof.re_km, vex)
        ax.annotate(f"skip distance\n{skip:,.0f} km", (sx[0], sy[0]), (sx[0], sy[0] - 230 * vex / 3),
                    ha="center", fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_title(title or f"HF ray fan at {f_mhz:g} MHz (foF2 {prof.fmax_mhz:.1f} MHz, heights ×{vex:g})",
                 fontsize=10, color=INK, loc="left")
    if own:
        cb = fig.colorbar(mesh, ax=ax, shrink=0.6, pad=0.01)
        cb.set_label("Plasma frequency (MHz)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        sm = plt.cm.ScalarMappable(norm=norm, cmap=RAY_CMAP)
        cb2 = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.01)
        cb2.set_label("Launch elevation (°)", fontsize=8)
        cb2.ax.tick_params(labelsize=7)
        return fig
    return ax


def animate_frequency_sweep(iono, out_path: str, freqs_mhz=None, elevations_deg=None,
                            max_range_km: float = 3500.0, vex: float = 3.0, fps: int = 6):
    """GIF of the ray fan as frequency sweeps up: the skip zone opens and high rays escape."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    prof = _as_table(iono)
    freqs = np.arange(3.0, 30.5, 0.75) if freqs_mhz is None else np.asarray(freqs_mhz)
    elev = np.arange(2, 62, 2.0) if elevations_deg is None else np.asarray(elevations_deg)
    fans = [trace_fan(prof, float(f), elev, record_paths=True) for f in freqs]
    fig, ax = plt.subplots(figsize=(10, 3.8), dpi=100)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.02)
    _draw_background(ax, prof, max_range_km, vex)
    norm = plt.Normalize(elev.min(), elev.max())
    lines = [ax.plot([], [], lw=1.0)[0] for _ in elev]
    title = ax.set_title("", fontsize=10, loc="left", color=INK)
    skip_txt = ax.text(0.99, 0.95, "", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK)

    def update(i):
        fan = fans[i]
        for ln, (g, h), e, ok in zip(lines, fan.paths, fan.elevation_deg, fan.landed):
            keep = g <= max_range_km * 1.02
            x, y = _xy(g[keep], h[keep], prof.re_km, vex)
            ln.set_data(x, y)
            ln.set_color(RAY_CMAP(norm(e)) if ok else ESCAPED)
            ln.set_linestyle("-" if ok else (0, (3, 2)))
        skip = np.nanmin(fan.ground_km) if fan.landed.any() else np.nan
        title.set_text(f"Frequency sweep: {fan.f_mhz:5.2f} MHz   (foF2 {prof.fmax_mhz:.1f} MHz, heights ×{vex:g})")
        if fan.f_mhz <= prof.fmax_mhz:
            skip_txt.set_text("below foF2: no skip zone")
        elif np.isfinite(skip):
            skip_txt.set_text(f"skip distance {skip:,.0f} km")
        else:
            skip_txt.set_text("all rays escape")
        return lines + [title, skip_txt]

    anim = FuncAnimation(fig, update, frames=len(fans), blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps))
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

def plot_ground_wave(freqs_mhz=(3.0, 5.0, 13.0, 25.0), max_km: float = 150.0, ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    d = np.linspace(1, max_km, 400)
    for i, f in enumerate(freqs_mhz):
        c = SERIES[i % len(SERIES)]
        ax.plot(d, ground_wave_field_dbuv(d, f, **SEA), color=c, lw=2, label=f"{f:g} MHz sea")
        ax.plot(d, ground_wave_field_dbuv(d, f, **DRY_GROUND), color=c, lw=1.2, ls="--", label=f"{f:g} MHz dry land")
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Field strength (dBµV/m, 1 kW monopole)")
    ax.set_ylim(-40, 110)
    ax.set_title("HF ground wave: sea vs dry land (flat-earth Norton, valid to ~100 km)", fontsize=10, loc="left")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    _style(ax)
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
