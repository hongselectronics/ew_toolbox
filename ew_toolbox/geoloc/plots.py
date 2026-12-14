"""Figures for geolocation: isochrons, isodops, lines of bearing, ellipses, GDOP, CRLB and CAF."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .scenarios import Scene
from .solver import Fix, error_ellipse, gdop_map, whitened_residual

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
TRUTH = dict(marker="*", ms=15, color="#d62728", mec="white", mew=0.8, ls="none")
FIXM = dict(marker="x", ms=10, mew=2, color=INK, ls="none")
SENS = dict(marker="^", ms=9, color=INK, ls="none")


def _style(ax, equal: bool = True):
    ax.grid(color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=INK2, labelsize=8)
    if equal:
        ax.set_aspect("equal")


def _grid(scene: Scene, lo, hi, n):
    g = np.linspace(lo, hi, n)
    E, N = np.meshgrid(g, g)
    return E, N, scene.frame.ground(E, N, scene.h_m)


def plot_tdoa(scene: Scene, z, fix: Fix, extent_km=(-30, 40), ax=None):
    """Isochrons (one per TDOA pair) crossing at the emitter."""
    ax = ax or plt.subplots(figsize=(6.5, 6))[1]
    E, N, G = _grid(scene, *extent_km, 351)
    TD = scene.problem.model(G)
    for i in range(TD.shape[-1]):
        ax.contour(E, N, TD[..., i] * 1e6, levels=[z[i] * 1e6], colors=COLS[i % 5], linewidths=1.3,
                   linestyles="solid")
        ax.plot([], [], c=COLS[i % 5], label=f"isochron rx{i + 1} − rx0")
    ax.plot(*scene.sensors_en_km.T, **SENS, label="receivers")
    ax.plot(*scene.frame.en_km(scene.x_true), **TRUTH, label="emitter (truth)")
    ax.plot(*scene.frame.en_km(fix.ecef), **FIXM, label="fix")
    ax.set(xlabel="east (km)", ylabel="north (km)")
    ax.set_title("TDOA: isochrons intersect at the emitter", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, loc="lower right")
    _style(ax)
    return ax


def plot_fix_zoom(scene: Scene, fix: Fix, errs=None, coverage=None, ax=None, title="Fix, truth and 95% ellipse"):
    """Zoom on one fix: its 95 % ellipse, the truth, and optionally a Monte Carlo cloud of (truth − fix)."""
    ax = ax or plt.subplots(figsize=(6, 6))[1]
    if errs is not None:
        lab = "Monte Carlo fixes" + (f": {coverage * 100:.1f}% inside" if coverage is not None else "")
        ax.plot(errs[:, 0], errs[:, 1], ".", ms=2.5, alpha=0.5, color="#7f7f7f", label=lab)
        el = error_ellipse(fix.cov_en)
        ax.plot(el[0], el[1], color="#1f77b4", lw=2, label="predicted 95% ellipse")
    else:
        el = fix.ellipse()
        ax.plot(el[0], el[1], color="#1f77b4", lw=2, label="95% ellipse")
        ax.plot(*fix.offset_en(scene.x_true), **TRUTH, label="truth")
        ax.plot(0, 0, **FIXM, label="fix")
    ax.set(xlabel="east of fix (m)" if errs is None else "east error (m)",
           ylabel="north of fix (m)" if errs is None else "north error (m)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(fontsize=7.5)
    _style(ax)
    return ax


def plot_gdop(scene: Scene, half_km: float = 60.0, n: int = 121, ax=None):
    """Map of the 95 % ellipse major semi-axis vs emitter position: geometry only, no noise."""
    ax = ax or plt.subplots(figsize=(7, 6))[1]
    g, m = gdop_map(scene.problem, scene.frame, scene.h_m, half_km, n)
    cs = ax.contourf(g, g, np.log10(m), levels=np.linspace(1, 4, 25), cmap="viridis", extend="both")
    cb = plt.colorbar(cs, ax=ax, fraction=0.046, pad=0.03, ticks=[1, 2, 3, 4])
    cb.ax.set_yticklabels(["10 m", "100 m", "1 km", "10 km"], fontsize=8)
    cb.set_label("95% major semi-axis", fontsize=8)
    ax.plot(*scene.sensors_en_km.T, marker="^", ms=9, color="#d62728", mec="white", ls="none", label="receivers")
    ax.set(xlabel="east (km)", ylabel="north (km)")
    ax.set_title("Geometry is everything: accuracy vs emitter position", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, loc="lower right")
    _style(ax)
    return ax


def plot_fdoa_snapshot(scene: Scene, z, extent_km: float = 80.0, axes=None):
    """One TDOA+FDOA snapshot: isochron x isodop, and the cost surface (a long, narrow valley)."""
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(13, 6))
    E, N, G = _grid(scene, -extent_km, extent_km, 321)
    prob = scene.problem
    TF = prob.snapshot(G, prob.times[0])
    ax = axes[0]
    ax.contour(E, N, TF[..., 0] * 1e6, levels=[z[0] * 1e6], colors=COLS[0], linewidths=1.5, linestyles="solid")
    ax.contour(E, N, TF[..., 1], levels=[z[1]], colors=COLS[1], linewidths=1.5, linestyles="solid")
    ax.plot([], [], c=COLS[0], label="isochron (TDOA)")
    ax.plot([], [], c=COLS[1], label="isodop (FDOA)")
    for k, p in enumerate(prob.platforms):
        x0, y0 = np.asarray(p.start_en_m) / 1e3
        vx, vy = np.asarray(p.velocity_en_ms) / 20
        ax.arrow(x0, y0, vx, vy, width=0.8, color=INK)
        ax.text(x0 + 2, y0 - 6, f"aircraft {k}", fontsize=8)
    ax.plot(*scene.frame.en_km(scene.x_true), **TRUTH, label="emitter (truth)")
    ax.set(xlabel="east (km)", ylabel="north (km)")
    ax.set_title("One snapshot: isochron × isodop", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, loc="upper left")
    _style(ax)
    snap = type(prob)(prob.platforms, prob.f0, [prob.times[0]], *prob.sig)
    cost = np.sum(whitened_residual(snap, z[:2], G) ** 2, -1)
    ax = axes[1]
    im = ax.imshow(np.log10(cost + 1e-3), origin="lower", extent=[-extent_km, extent_km, -extent_km, extent_km],
                   cmap="magma_r")
    ax.plot(*scene.frame.en_km(scene.x_true), marker="*", ms=12, color="#17becf", ls="none")
    ax.set(xlabel="east (km)", ylabel="north (km)")
    ax.set_title("log10 cost: a long, narrow valley along the isochron", fontsize=10, loc="left")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    _style(ax)
    return axes


def plot_fdoa_snapshots(results, ax=None):
    """Ellipses for fixes from 1, 3, 10 ... snapshots, all plotted about the truth.

    ``results``: list of (n_snapshots, offset_m (truth->fix east/north), Fix).
    """
    ax = ax or plt.subplots(figsize=(6.5, 6))[1]
    for k, (ns, d, fix) in enumerate(results):
        el = fix.ellipse()
        ax.plot(el[0] + d[0], el[1] + d[1], color=COLS[k % 5], lw=1.6, label=f"{ns} snapshot{'s' if ns > 1 else ''}")
        ax.plot(d[0], d[1], marker="x", color=COLS[k % 5], ms=8, mew=2, ls="none")
    ax.plot(0, 0, **TRUTH, label="truth")
    ax.set(xlabel="east (m)  [axes not to scale]", ylabel="north (m)")
    ax.set_title("TDOA+FDOA: ellipses shrink as the aircraft fly", fontsize=10, loc="left")
    ax.legend(fontsize=7.5)
    _style(ax, equal=False)
    return ax


def plot_aoa(scene: Scene, z, fix: Fix, length_km: float = 40.0, ax=None):
    """Lines of bearing with +/-2 sigma wedges, truth and fix."""
    ax = ax or plt.subplots(figsize=(6.5, 6))[1]
    sig = scene.problem.sigma
    for k, (se, sn) in enumerate(scene.sensors_en_km):
        c = COLS[k % 5]
        for off, ls, lw in ((0, "-", 1.4), (-2 * sig, ":", 0.8), (2 * sig, ":", 0.8)):
            a = z[k] + off
            ax.plot([se, se + length_km * np.sin(a)], [sn, sn + length_km * np.cos(a)], c=c, ls=ls, lw=lw,
                    label=f"bearing, site {k}" if off == 0 else None)
    ax.plot(*scene.sensors_en_km.T, **SENS, label="DF sites")
    ax.plot(*scene.frame.en_km(scene.x_true), **TRUTH, label="emitter (truth)")
    ax.plot(*scene.frame.en_km(fix.ecef), **FIXM, label="fix")
    lo, hi = scene.sensors_en_km.min() - 5, scene.sensors_en_km.max() + 8
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="east (km)", ylabel="north (km)")
    ax.set_title("AOA: lines of bearing (dotted ±2σ)", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, loc="lower right")
    _style(ax)
    return ax


def plot_tdoa_crlb(res: dict, ax=None):
    """RMS TDOA error of cross-correlation vs SNR, against the Cramer-Rao bound."""
    ax = ax or plt.subplots(figsize=(7, 4.5))[1]
    ax.semilogy(res["snr_db"], res["rms_s"] * 1e9, "o-", color=COLS[0], label="cross-correlation + parabolic peak")
    ax.semilogy(res["snr_db"], res["crlb_s"] * 1e9, "k--", label="Cramér–Rao bound")
    ax.axhline(res["sample_s"] * 1e9, color=INK2, ls=":", lw=1, label=f"one sample ({res['sample_s'] * 1e9:.0f} ns)")
    ax.set(xlabel="per-receiver SNR (dB)", ylabel="RMS TDOA error (ns)")
    ax.set_title(f"TDOA accuracy: B_rms = {res['b_rms_hz'] / 1e3:.0f} kHz; below about −10 dB the peak "
                 f"is lost (threshold effect)", fontsize=10, loc="left")
    ax.legend(fontsize=8)
    _style(ax, equal=False)
    return ax


def plot_caf(lags, dopplers, power, fs_hz, tau_true, nu_true, window_hz: float = 60.0, axes=None):
    """|CAF|^2 around the peak and a Doppler cut through it."""
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    sel = np.abs(dopplers - nu_true) < window_hz
    pk = power.max()
    ax = axes[0]
    ax.imshow(10 * np.log10(power[:, sel] / pk), aspect="auto", origin="lower", cmap="viridis", vmin=-30,
              extent=[dopplers[sel][0], dopplers[sel][-1], lags[0] / fs_hz * 1e6, lags[-1] / fs_hz * 1e6])
    ax.plot(nu_true, tau_true * 1e6, "r+", ms=16, mew=2, label="truth")
    ax.set(xlabel="Doppler difference ν (Hz)", ylabel="delay τ (µs)")
    ax.set_title("|CAF|² (dB): one sharp peak at (TDOA, FDOA)", fontsize=10, loc="left")
    ax.legend(fontsize=8)
    _style(ax, equal=False)
    ax.grid(False)
    i = np.unravel_index(int(np.argmax(power)), power.shape)[0]
    ax = axes[1]
    ax.plot(dopplers[sel], 10 * np.log10(power[i, sel] / pk), color=COLS[0])
    ax.axvline(nu_true, color="#d62728", ls=":")
    ax.set(xlabel="ν (Hz)", ylabel="dB")
    ax.set_title("Doppler cut through the peak", fontsize=10, loc="left")
    _style(ax, equal=False)
    return axes


def plot_overview(tdoa: tuple, fdoa_results, aoa: tuple, tdoa_scene_: Scene):
    """Four-panel summary: TDOA isochrons, GDOP map, TDOA+FDOA snapshots, AOA bearings."""
    fig, ax = plt.subplots(2, 2, figsize=(13, 12), facecolor="white")
    plot_tdoa(*tdoa, ax=ax[0, 0])
    plot_gdop(tdoa_scene_, ax=ax[0, 1])
    plot_fdoa_snapshots(fdoa_results, ax=ax[1, 0])
    plot_aoa(*aoa, ax=ax[1, 1])
    fig.suptitle("Emitter geolocation on a WGS-84 Earth: TDOA, FDOA and AOA", x=0.06, ha="left", fontsize=14,
                 weight="bold", color=INK)
    fig.tight_layout()
    return fig
