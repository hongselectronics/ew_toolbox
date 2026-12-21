"""Worked scenes for ISAR of a ship. Each ``run_*`` returns ``(lines, figs, data)``."""

from __future__ import annotations

import numpy as np

from . import core as I

CROSS = "#1f5fa8"
ACCENT = "#d2287a"


def _cross_range_axis(f, e: I.Echoes, motion: I.Motion, u, start, window):
    """Doppler axis converted to metres of cross-range with the true mean rotation (for labelling only)."""
    t = np.arange(start, start + window, 0.01)
    w = np.linalg.norm(I.effective_rotation(motion, u, t).mean(axis=0))
    return f * e.radar.wavelength_m / (2 * w)


def run_windows(window_s: float = 2.0, duration_s: float = 30.0, bearing_deg: float = 60.0, elevation_deg: float = 2.0,
                seed: int = 1, plots: bool = True):
    """Score every imaging window of a rolling, pitching frigate two ways and check each against the known motion.

    The steadiness score (straight-line fits to the scatterers' Doppler tracks) is compared with image contrast,
    the usual autofocus measure; the truth is how much the rotation across the line of sight changes in the window.
    """
    ship, motion, radar = I.Ship.frigate(), I.Motion(), I.Radar()
    u = I.look(bearing_deg, elevation_deg)
    e = I.echoes(ship, motion, radar, u, duration_s, seed=seed)
    sc = I.window_scores(e, window_s)
    truth = np.array([I.truth_variation(motion, u, s, window_s) for s in sc["starts"]])
    var, sweep = truth[:, 0], truth[:, 1]
    pick_s = int(np.argmin(sc["steady"]))
    pick_c = int(np.argmax(sc["contrast"]))
    worst = int(np.argmax(var))
    rank = lambda x: np.argsort(np.argsort(x))                          # noqa: E731
    corr_s = float(np.corrcoef(rank(sc["steady"]), rank(var))[0, 1])
    corr_c = float(np.corrcoef(rank(-sc["contrast"]), rank(var))[0, 1])
    picks = dict(steady=pick_s, contrast=pick_c, worst=worst)
    lines = [f"ISAR of a {ship.length_m:.0f} m frigate rolling {motion.roll_deg:.0f} deg / {motion.roll_s:.0f} s, pitching "
             f"{motion.pitch_deg:.0f} deg / {motion.pitch_s:.0f} s, yawing {motion.yaw_deg:.1f} deg / {motion.yaw_s:.0f} s; "
             f"radar at {radar.freq_hz / 1e9:.1f} GHz, {radar.resolution_m:.1f} m range cells, {window_s:.1f} s windows",
             f"  rank correlation with the true change in rotation: steadiness {corr_s:+.2f}, image contrast {corr_c:+.2f}",
             f"  windows ranked by the truth: median change {np.median(var):.3f} of the mean rotation, best {var.min():.3f}"]
    for name, k in picks.items():
        label = dict(steady="steadiest by Doppler tracks", contrast="highest contrast", worst="worst (truth)")[name]
        lines.append(f"  {label:28s} starts {sc['starts'][k]:5.2f} s: change {var[k]:.3f}, sweeps {sweep[k]:.2f} deg")
    lines.append("  contrast tends to pick windows where the ship hardly turns: a few bright blobs score high but resolve nothing")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(12, 7.5), layout="constrained")
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25])
        a = fig.add_subplot(gs[0, :])
        a.plot(sc["starts"], var, color="0.2", lw=1.4, label="truth: change in rotation over its mean")
        s = sc["steady"] / np.nanmax(sc["steady"][np.isfinite(sc["steady"])]) * var.max()
        a.plot(sc["starts"], s, color=CROSS, lw=1.2, label="steadiness score (scaled)")
        c = sc["contrast"]
        a.plot(sc["starts"], (c.max() - c) / (c.max() - c.min()) * var.max(), color=ACCENT, lw=1.0, ls="--",
               label="contrast, inverted and scaled")
        for name, k, col in (("steady", pick_s, CROSS), ("contrast", pick_c, ACCENT)):
            a.axvline(sc["starts"][k], color=col, lw=0.8, alpha=0.6)
        a.set_xlabel("window start (s)")
        a.set_ylabel("lower is sharper")
        a.legend(fontsize=8, loc="upper right")
        a.grid(alpha=0.3)
        a.set_title(f"Choosing a {window_s:.0f} s imaging window", fontsize=10)
        for j, (name, title) in enumerate((("steady", "picked by Doppler tracks"), ("contrast", "picked by contrast"),
                                           ("worst", "worst window"))):
            k = picks[name]
            p, f = I.image(e, sc["starts"][k], window_s)
            db = 10 * np.log10(p / p.max() + 1e-12)
            xr = _cross_range_axis(f, e, motion, u, sc["starts"][k], window_s)
            ax = fig.add_subplot(gs[1, j])
            keep = np.abs(xr) < 45
            ax.pcolormesh(e.ranges_m, xr[keep], db[keep], vmin=-35, vmax=0, cmap="magma", shading="auto")
            ax.set_xlim(e.ranges_m[0], e.ranges_m[-1])
            ax.set_xlabel("range (m)")
            if j == 0:
                ax.set_ylabel("cross-range (m)")
            ax.set_title(f"{title}: {sc['starts'][k]:.1f} s, change {var[k]:.2f}, sweep {sweep[k]:.2f} deg", fontsize=9)
        figs["windows"] = fig
    return lines, figs, dict(starts=sc["starts"], steady=sc["steady"], contrast=sc["contrast"], truth=var, sweep=sweep,
                             picks=picks, corr_steady=corr_s, corr_contrast=corr_c)


def run_rotor(rpm: float = 24.0, duration_s: float = 20.0, bearing_deg: float = 60.0, seed: int = 1, plots: bool = True):
    """A search-radar antenna turning on the mast: its flashes and micro-Doppler, and its rate read from the echoes."""
    ship, motion, radar = I.Ship.frigate(), I.Motion(), I.Radar()
    u = I.look(bearing_deg, 2.0)
    rotor = dict(at=(6.0, 0.0, 26.0), radius_m=1.8, rpm=rpm)
    e = I.echoes(ship, motion, radar, u, duration_s, bins=192, rotor=rotor, seed=seed)
    rate = I.rotation_rate(e)
    r0 = -float(np.asarray(rotor["at"]) @ u)
    tip_hz = 2 * (2 * np.pi * rpm / 60) * rotor["radius_m"] / radar.wavelength_m
    lines = [f"Rotating antenna, {rotor['radius_m']:.1f} m radius at {rpm:.0f} rpm on a frigate's mast, seen at {radar.freq_hz / 1e9:.1f} GHz",
             f"  {len(I.flashes(e)[0])} flashes in {duration_s:.0f} s; rotation read from their times: {rate * 60:.2f} rpm (true {rpm:.2f})",
             f"  tip micro-Doppler swings to +/-{tip_hz:.0f} Hz, beyond the hull and mast; "
             f"PRF {radar.prf_hz:.0f} Hz folds it past +/-{radar.prf_hz / 2:.0f} Hz"]
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        b = int(np.argmin(np.abs(e.ranges_m - r0)))
        h = int(round(4 / (e.ranges_m[1] - e.ranges_m[0])))
        x = e.data[:, max(b - h, 0):b + h + 1]
        n = int(0.25 * radar.prf_hz)
        hop = n // 4
        starts = np.arange(0, len(x) - n, hop)
        w = np.hanning(n)
        spec = np.array([np.sum(np.abs(np.fft.fftshift(np.fft.fft(x[s:s + n] * w[:, None], 2 * n, axis=0), axes=0)) ** 2, axis=1)
                         for s in starts])
        f = np.fft.fftshift(np.fft.fftfreq(2 * n, 1 / radar.prf_hz))
        db = 10 * np.log10(spec / spec.max() + 1e-12)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained", gridspec_kw=dict(width_ratios=[2, 1]))
        ax[0].pcolormesh(e.times[starts + n // 2], f, db.T, vmin=-40, vmax=0, cmap="magma", shading="auto")
        ft, _ = I.flashes(e)
        ax[0].plot(ft, np.full(len(ft), f[-1] * 0.93), "v", color="white", ms=6, label="flashes found")
        ax[0].legend(fontsize=8, loc="lower right")
        ax[0].set_xlabel("time (s)")
        ax[0].set_ylabel("Doppler (Hz)")
        ax[0].set_title(f"Range cells around the mast: its roll swings the Doppler; the antenna flashes every {60 / rpm:.1f} s", fontsize=10)
        fr, score = I.rotation_spectrum(e)
        ax[1].plot(fr * 60, score, color=CROSS, lw=1.0)
        ax[1].axvline(rpm, color=ACCENT, lw=0.8, ls="--", label=f"true {rpm:.0f} rpm")
        ax[1].set_xlabel("rotation rate (rpm)")
        ax[1].set_ylabel("fit of the flash times (0 to 1)")
        ax[1].set_title(f"Rate from the flashes: {rate * 60:.1f} rpm", fontsize=10)
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
        figs["rotor"] = fig
    return lines, figs, dict(rate_hz=rate, true_hz=rpm / 60)
