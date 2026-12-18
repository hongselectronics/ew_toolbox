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


def zero_contour(ax, x, y, z) -> list[np.ndarray]:
    """Vertices of the z = 0 contour as a list of polylines (works across Matplotlib versions)."""
    cs = ax.contour(x, y, z, levels=[0.0])
    if hasattr(cs, "collections"):                              # Matplotlib < 3.10
        paths = [p for c in cs.collections for p in c.get_paths()]
        for c in cs.collections:
            c.remove()
    else:
        paths = list(cs.get_paths())
        cs.remove()
    return [v for p in paths for v in p.to_polygons(closed_only=False) if len(v) > 1]


def animate_tdoa(scene: Scene, z, fix: Fix, out_path, margin_km: float = 12.0, fps: int = 12, dpi: int = 80) -> int:
    """Animated GIF of a TDOA fix: one pulse spreads from the emitter and reaches each receiver at a different
    time; each time difference against receiver 0 puts the emitter on a hyperbola; the hyperbolas cross at the
    fix. ``z`` are the measured time differences and ``fix`` the solver's result, as from
    :func:`ew_toolbox.geoloc.demos.run_tdoa`. Returns the number of frames written.
    """
    from ..gif import animate_figure
    from .geodesy import C

    rx = np.asarray(scene.sensors_en_km, dtype=float)
    te, tn = scene.frame.en_km(scene.x_true)
    fe, fn = scene.frame.en_km(fix.ecef)
    arrive = np.linalg.norm(scene.problem.S - scene.x_true, axis=1) / C          # the pulse's true travel times
    order = np.argsort(arrive)
    pts = np.vstack([rx, [[te, tn]]])
    centre = 0.5 * (pts.max(0) + pts.min(0))
    half = 0.5 * np.ptp(pts, axis=0).max() + margin_km
    ge, gn = np.linspace(centre[0] - half, centre[0] + half, 351), np.linspace(centre[1] - half, centre[1] + half, 351)
    grid = scene.frame.ground(*np.meshgrid(ge, gn), scene.h_m)
    model = scene.problem.model(grid)
    n_pairs = model.shape[-1]

    fig, ax = plt.subplots(figsize=(6.6, 6.4), facecolor="white")
    curves = [[ax.plot(v[:, 0], v[:, 1], color=COLS[i % 5], lw=1.6, alpha=0.0)[0]
               for v in zero_contour(ax, ge, gn, model[..., i] - z[i])] for i in range(n_pairs)]
    ax.plot(rx[:, 0], rx[:, 1], "s", color=INK, ms=7, zorder=5)
    for k, (e, n) in enumerate(rx):
        ax.text(e, n - 0.06 * half, f"rx{k}", ha="center", va="top", fontsize=8, color=INK)
    ax.plot([te], [tn], "o", color=TRUTH["color"], ms=6, zorder=5)
    ax.text(te + 0.04 * half, tn + 0.05 * half, "emitter\n(position unknown)", ha="left", va="bottom", fontsize=8,
            color=TRUTH["color"])
    turn = np.linspace(0.0, 2 * np.pi, 181)
    front, = ax.plot([], [], color=TRUTH["color"], lw=1.6, alpha=0.75)
    flash = [ax.plot([e], [n], "o", ms=22, mfc="none", mec=TRUTH["color"], mew=2.0, alpha=0.0)[0] for e, n in rx]
    clock = [ax.text(e + 0.06 * half, n + 0.02 * half, "", ha="left", va="bottom", fontsize=8, color=INK2)
             for e, n in rx]
    mark, = ax.plot([fe], [fn], "x", color=INK, ms=11, mew=2.2, alpha=0.0, zorder=6)
    caption = ax.text(0.02, 0.98, "", transform=ax.transAxes, ha="left", va="top", fontsize=9.5, color=INK,
                      bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=3.0))
    ax.set_xlim(ge[0], ge[-1])
    ax.set_ylim(gn[0], gn[-1])
    ax.set_xlabel("east (km)")
    ax.set_ylabel("north (km)")
    ax.set_title(f"Locating an emitter from when one pulse reaches {len(rx)} receivers", fontsize=9.5, loc="left",
                 color=INK)
    _style(ax)
    fig.tight_layout()

    n_sweep, n_fade, n_hold = 48, 12, 30
    sweep_t = np.linspace(0.0, 1.12 * arrive.max(), n_sweep)
    total = n_sweep + n_pairs * n_fade + n_fade + n_hold
    major, minor, _ = fix.summary(0.95)
    error = float(np.hypot(*fix.offset_en(scene.x_true)))

    def update(i: int) -> None:
        t = sweep_t[min(i, n_sweep - 1)]
        radius = C * t / 1e3
        front.set_data(te + radius * np.sin(turn), tn + radius * np.cos(turn))
        front.set_alpha(0.75 if i < n_sweep else 0.0)
        heard = 0
        for k in range(len(rx)):
            since = t - arrive[k]
            flash[k].set_alpha(float(np.clip(1.0 - since / (0.12 * arrive.max()), 0.0, 1.0))
                               if since >= 0 and i < n_sweep else 0.0)
            if since >= 0:
                heard += 1
                late = 1e6 * (arrive[k] - arrive[0])
                clock[k].set_text("0 (reference)" if k == 0 else f"{late:+.1f} us")
            else:
                clock[k].set_text("")
        text = ("One pulse leaves the emitter" if heard == 0 else
                f"rx{order[0]} hears it first; the others follow\nmicroseconds later (shown against rx0)")
        j = i - n_sweep
        for p, lines in enumerate(curves):
            shown = float(np.clip((j - p * n_fade + 1) / n_fade, 0.0, 1.0)) if j >= 0 else 0.0
            for line in lines:
                line.set_alpha(shown)
            if j >= p * n_fade:
                dt = 1e6 * z[p]
                text = (f"rx{p + 1} heard it {abs(dt):.1f} us {'after' if dt > 0 else 'before'} rx0: the emitter is on\n"
                        f"the hyperbola where the two ranges differ by {abs(dt) * 1e-6 * C / 1e3:.2f} km")
        j -= n_pairs * n_fade
        mark.set_alpha(float(np.clip((j + 1) / n_fade, 0.0, 1.0)) if j >= 0 else 0.0)
        if j >= 0:
            text = (f"Fix where they cross: {error:.0f} m from the true position\n"
                    f"(95 % ellipse semi-axes {major:.0f} and {minor:.0f} m)")
        caption.set_text(text)

    animate_figure(fig, update, total, out_path, fps, dpi)
    plt.close(fig)
    return total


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


def plot_range_band(site_en_km, bearing_rad: float, sigma_rad: float, band_km, emitter_en_km, ax=None,
                    wide_band_km=None, title: str | None = None):
    """One site: its bearing with a +/-2 sigma wedge, and the stretch of it that the received power allows.

    ``band_km`` is (nearest, most likely, farthest) for the bounds on the transmitter's power;
    ``wide_band_km`` the same with shadowing allowed for, drawn lighter.
    """
    from matplotlib.patches import Wedge

    ax = ax or plt.subplots(figsize=(6.5, 6))[1]
    se, sn = site_en_km
    centre = 90.0 - np.degrees(bearing_rad)
    half = 2 * np.degrees(sigma_rad)
    for band, alpha, lab in ((wide_band_km, 0.18, "with 2 sigma of shadowing"), (band_km, 0.5, "power bounds alone")):
        if band is not None:
            ax.add_patch(Wedge((se, sn), band[2], centre - half, centre + half, width=band[2] - band[0], color=COLS[0],
                               alpha=alpha, lw=0, label=f"{lab}: {band[0]:.0f} to {band[2]:.0f} km"))
    reach = (wide_band_km or band_km)[2] * 1.08
    for off, ls, lw in ((0, "-", 1.4), (-2 * sigma_rad, ":", 0.8), (2 * sigma_rad, ":", 0.8)):
        a = bearing_rad + off
        ax.plot([se, se + reach * np.sin(a)], [sn, sn + reach * np.cos(a)], c=COLS[0], ls=ls, lw=lw,
                label="bearing (dotted \u00b12\u03c3)" if off == 0 else None)
    ax.plot(se + band_km[1] * np.sin(bearing_rad), sn + band_km[1] * np.cos(bearing_rad), **FIXM,
            label=f"most likely range, {band_km[1]:.0f} km")
    ax.plot(se, sn, **SENS, label="site")
    ax.plot(*emitter_en_km, **TRUTH, label="emitter (truth)")
    pts = np.array([[se, sn], [se + reach * np.sin(bearing_rad), sn + reach * np.cos(bearing_rad)]])
    lo, hi = pts.min() - 0.1 * reach, pts.max() + 0.1 * reach
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="east (km)", ylabel="north (km)")
    ax.set_title(title or "One site: a bearing, and a range band from received power", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, loc="lower right")
    _style(ax)
    return ax


def plot_fix_compare(truth_ecef, entries, ax=None, title: str = "95 % ellipses about the truth"):
    """Several fixes of one emitter, each as its 95 % ellipse, in km east and north of the truth.

    ``entries`` is a list of (label, Fix).
    """
    ax = ax or plt.subplots(figsize=(6, 6))[1]
    for k, (label, fix) in enumerate(entries):
        off = -fix.offset_en(truth_ecef) / 1e3
        el = np.asarray(fix.ellipse()) / 1e3
        maj, mnr, _ = fix.summary()
        ax.plot(off[0] + el[0], off[1] + el[1], color=COLS[k % 5], lw=1.8,
                label=f"{label}: {2 * maj / 1e3:.1f} x {2 * mnr / 1e3:.1f} km")
        ax.plot(*off, marker="x", ms=7, mew=1.6, color=COLS[k % 5], ls="none")
    ax.plot(0, 0, **TRUTH, label="emitter (truth)")
    ax.set(xlabel="east of the emitter (km)", ylabel="north of the emitter (km)")
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(fontsize=7.5, loc="upper right")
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
