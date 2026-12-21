"""Worked scenes for ships at sea in SAR images: along-track interferometry, azimuth ghosts, refocusing.

Each ``run_*`` returns ``(lines, figs, data)``: text to print, matplotlib figures by name, and the
result of the matching function in :mod:`.maritime`.
"""

from __future__ import annotations

import numpy as np

from . import maritime as mt


def _db(image, ref):
    return 10 * np.log10(np.abs(image) ** 2 / ref + 1e-12)


def _extent(x, y, x0=0.0, y0=0.0):
    return [x[0] - x0, x[-1] - x0, y[0] - y0, y[-1] - y0]


def run_ati(speed_kn: float = 15.0, heading_deg: float = 60.0, baseline_m: float = 5.0, sigma_v_ms: float = 0.6,
            plots: bool = True, **kw):
    r = mt.ati(speed_kn=speed_kn, heading_deg=heading_deg, baseline_m=baseline_m, sigma_v_ms=sigma_v_ms, **kw)
    pas = r["pas"]
    gx, gy = np.meshgrid(r["x"], r["y"])
    away = np.hypot(gx - r["drawn"][0], gy - r["drawn"][1]) > 150.0     # sea, clear of the ship's echo
    sea_simp = float(np.percentile(r["simp"][away], 99.9))
    lines = [f"Along-track interferometry: C-band pass at {pas.altitude_m / 1e3:g} km, slant range {pas.slant_m / 1e3:.0f} km, "
             f"receive baseline {baseline_m:g} m",
             f"  ship {speed_kn:g} kn on a heading {heading_deg:g} deg from the track: range rate {r['rate_true']:.2f} m/s",
             f"  expected phase 2 pi B v_r / (lambda V) = {r['phase_expected']:.3f} rad; measured {r['phase_found']:.3f} rad "
             f"-> range rate {r['rate_found']:.2f} m/s",
             f"  drawn {abs(r['shift_m']):.0f} m along the track from where it is (R v_r / V); the brightest pixel is "
             f"{np.hypot(*(r['drawn'] - r['truth'])):.0f} m from the ship's centre",
             f"  moved back by the measured range rate: {np.hypot(*(r['back'] - r['truth'])):.0f} m from the ship's centre "
             f"(the ship is 120 m long)",
             f"  sea: phase spread {r['sea_phase_std']:.3f} rad (orbital motion {sigma_v_ms:g} m/s) -> minimum detectable "
             f"range rate (3 sigma) {r['mdv_ms']:.2f} m/s; blind speed {r['blind_ms']:.0f} m/s",
             f"  SIMP metric: ship {np.max(r['simp']):.1f}, sea 99.9th percentile {sea_simp:.2f} "
             f"(more than 150 m from the ship)"]
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        x, y = r["x"], r["y"]
        x0, y0 = r["truth"]
        ext = _extent(x, y, x0, y0)
        ref = np.percentile(np.abs(r["fore"]) ** 2, 99.99)
        fig, ax = plt.subplots(1, 3, figsize=(16, 3.4), facecolor="white", layout="constrained")
        ax[0].imshow(_db(r["fore"], ref), extent=ext, origin="lower", cmap="gray", vmin=-45, vmax=0, aspect="equal")
        ax[0].set_title("Fore channel (dB)", fontsize=10)
        bright = r["power"] >= np.percentile(r["power"], 99)
        ph = np.ma.masked_where(~bright, np.angle(np.exp(1j * (r["psi"] - r["theta"]))))
        ax[1].imshow(np.zeros_like(r["power"]), extent=ext, origin="lower", cmap="gray", vmin=-1, vmax=1, aspect="equal")
        im = ax[1].imshow(ph, extent=ext, origin="lower", cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="equal",
                          interpolation="nearest")
        fig.colorbar(im, ax=ax[1], fraction=0.03, pad=0.01, label="phase re sea (rad)")
        ax[1].set_title("Interferometric phase of the brightest 1 % of pixels", fontsize=10)
        im = ax[2].imshow(r["simp"], extent=ext, origin="lower", cmap="magma", vmin=0, vmax=max(0.3, float(np.percentile(r["simp"], 99.99))),
                          aspect="equal")
        fig.colorbar(im, ax=ax[2], fraction=0.03, pad=0.01, label="SIMP")
        ax[2].set_title("SIMP metric: the moving ship stands out", fontsize=10)
        for a in ax:
            a.plot(0, 0, "o", mfc="none", mec="#3ad1ff", ms=14, mew=1.6, label="where the ship is")
            a.plot(r["drawn"][0] - x0, r["drawn"][1] - y0, "s", mfc="none", mec="#ffcc33", ms=12, mew=1.4, label="where it is drawn")
            a.plot(r["back"][0] - x0, r["back"][1] - y0, "+", color="#ff4fa0", ms=14, mew=2, label="moved back by ATI")
            a.set_xlabel("along track (m)")
        ax[0].set_ylabel("ground range (m)")
        ax[0].legend(loc="lower left", fontsize=7.5, framealpha=0.85)
        fig.suptitle(f"A ship at {speed_kn:g} kn, drawn {abs(r['shift_m']):.0f} m off its wake; its phase gives "
                     f"{r['rate_found']:.2f} m/s and puts it back", fontsize=11)
        figs["ati"] = fig
    return lines, figs, r


def run_ghosts(clutter: bool = True, plots: bool = True, **kw):
    g = mt.ghosts(clutter=clutter, **kw)
    pas = g["pas"]
    lines = [f"Azimuth ambiguities: PRF {g['prf_hz']:.0f} Hz for a {pas.antenna_m:g} m antenna at {pas.speed_ms / 1e3:g} km/s "
             f"(Doppler band {2 * pas.speed_ms / pas.antenna_m:.0f} Hz)",
             f"  ghosts {g['offset_m'] / 1e3:.2f} km along the track either side (lambda R PRF / 2V)",
             f"  ghost energy per side {g['ghost_db']:.1f} dB re the ship; azimuth-ambiguity-to-signal ratio per side "
             f"{g['aasr_db']:.1f} dB" + ("" if not clutter else " (the sea in each chip adds a little)"),
             f"  range drift across the sub-aperture looks (a ghost is expected to drift about {g['expected_drift_m']:.0f} m):"]
    for name, t in g["tests"].items():
        lines.append(f"    {name:7s} drift {t['drift_m']:6.1f} m   entropy drop when aligned {t['entropy_drop']:6.3f}   "
                     f"-> {'ghost' if t['ghost'] else 'real'}")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        ref = g["chips"]["ship"]["peak"]
        fig = plt.figure(figsize=(15, 5.2), facecolor="white")
        gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.15])
        order = ("ghost-", "ship", "ghost+")
        for k, name in enumerate(order):
            c = g["chips"][name]
            a = fig.add_subplot(gs[0, k])
            xc = 0.0 if name == "ship" else (g["offset_m"] if name == "ghost+" else -g["offset_m"])
            a.imshow(_db(c["image"], ref), extent=_extent(c["x"], c["y"], xc, pas.ground_range_m), origin="lower", cmap="gray",
                     vmin=-60, vmax=0, aspect="equal")
            t = g["tests"][name]
            a.set_title(f"{name}: {'ghost' if t['ghost'] else 'real'}, drift {t['drift_m']:.0f} m", fontsize=10)
            a.set_xlabel(f"along track (m) from {xc / 1e3:+.2f} km")
            if k == 0:
                a.set_ylabel("ground range (m)")
        a = fig.add_subplot(gs[0, 3])
        for name, col in zip(order, ("#d2287a", "#1f5fa8", "#e0a100")):
            off = g["tests"][name]["offsets_m"]
            a.plot(np.arange(1, len(off) + 1), off, "o-", color=col, label=name)
        a.axhspan(-15, 15, color="0.85", zorder=0, label="called real")
        a.set_xlabel("sub-aperture look")
        a.set_ylabel("range of the target's centre (m)")
        a.set_title("Ghosts drift in range from look to look", fontsize=10)
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
        fig.suptitle(f"A ship at anchor and its azimuth ambiguities ({g['ghost_db']:.0f} dB), same dB scale", fontsize=11)
        fig.tight_layout()
        figs["ghosts"] = fig
    return lines, figs, g


def run_refocus(speed_kn: float = 14.0, heading_deg: float = 15.0, plots: bool = True, **kw):
    r = mt.refocus(speed_kn=speed_kn, heading_deg=heading_deg, **kw)
    v = r["velocity"]
    lines = [f"Refocusing a moving ship: {speed_kn:g} kn, heading {heading_deg:g} deg from the track "
             f"(along-track {v[0]:.2f} m/s, range rate {r['pas'].range_rate(v):.2f} m/s), {r['coarse'][-1] - r['coarse'][0]:g} m/s searched",
             f"  image entropy {r['entropy_still']:.2f} as imaged for still ground, {r['entropy_sharp']:.2f} refocused",
             f"  along-track speed found {r['vx_found']:.2f} m/s (true {v[0]:.2f}); with the range rate: "
             f"{r['speed_found_kn']:.1f} kn on a heading of {r['heading_found_deg']:.1f} deg"]
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        ref = np.max(np.abs(r["sharp"]) ** 2)
        y0 = r["pas"].ground_range_m
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), facecolor="white", gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
        ax[0].imshow(_db(r["still"], ref), extent=_extent(r["x_drawn"], r["y"], 0, y0), origin="lower", cmap="gray", vmin=-40, vmax=0)
        ax[0].set_title(f"Imaged as if still (entropy {r['entropy_still']:.2f})", fontsize=10)
        ax[1].imshow(_db(r["sharp"], ref), extent=_extent(r["x"], r["y"], 0, y0), origin="lower", cmap="gray", vmin=-40, vmax=0)
        ax[1].set_title(f"Refocused at {r['vx_found']:.1f} m/s along track (entropy {r['entropy_sharp']:.2f})", fontsize=10)
        for a in ax[:2]:
            a.set_xlabel("along track (m)")
        ax[0].set_ylabel("ground range (m)")
        ax[2].plot(r["coarse"], r["coarse_entropy"], "o-", color="#1f5fa8", label="coarse search")
        ax[2].plot(r["fine"], r["fine_entropy"], ".-", color="#d2287a", label="fine search")
        ax[2].axvline(v[0], color="0.4", ls="--", lw=1, label="true along-track speed")
        ax[2].set_xlabel("along-track speed tried (m/s)")
        ax[2].set_ylabel("image entropy")
        ax[2].legend(fontsize=8)
        ax[2].grid(alpha=0.3)
        fig.suptitle("A ship moving along the track is smeared; the sharpest image gives its speed", fontsize=11)
        fig.tight_layout()
        figs["refocus"] = fig
    return lines, figs, r
