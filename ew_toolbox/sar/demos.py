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


# ---------------------------------------------------------------- ocean waves

def run_waves_bunching(resolution_frac: float = 0.1, plots: bool = True):
    """One azimuth-travelling wave imaged by velocity bunching alone, for growing shift amplitude ``kD``."""
    from . import waves as W

    kds = (0.6, 1.0, np.pi / 2, 2.5)
    images = {kd: W.single_wave_image(kd, resolution_frac=resolution_frac) for kd in kds}
    table = []
    for kd in np.round(np.arange(0.2, 3.21, 0.2), 2).tolist() + [round(np.pi / 2, 3)]:
        _, fine = W.single_wave_image(kd, resolution_frac=0.02)
        _, coarse = W.single_wave_image(kd, resolution_frac=resolution_frac)
        table.append((kd, W.peaks_per_wavelength(fine), W.peaks_per_wavelength(coarse), W.caustic_separation(kd),
                      float(coarse.max())))
    table.sort()
    lines = ["A single wave travelling in azimuth, imaged only by velocity bunching: x' = x + D sin(kx)",
             f"  peaks a wavelength at a resolution of 1/50 and 1/{1 / resolution_frac:.0f} of a wavelength, and the caustics' separation:"]
    for kd, pf, pc, sep, mx in table:
        if kd in (0.6, 1.0, 1.2, 1.4, 1.6, 2.0, 2.4, 3.0) or abs(kd - np.pi / 2) < 1e-3:
            name = "pi/2 (D = lambda/4)" if abs(kd - np.pi / 2) < 1e-3 else f"{kd:.1f}"
            lines.append(f"    kD {name:20s} {pf} peak{'s' if pf > 1 else ' '} / {pc} peak{'s' if pc > 1 else ' '}, caustics "
                         f"{sep:.3f} wavelengths apart, brightest {mx:4.1f} times the mean")
    lines.append("  at D = lambda/4 the two caustics are a tenth of a wavelength apart: one sharp peak at any coarser "
                 "resolution, as Yoshida found; by kD 2.5 they have split into two")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
        for kd, col in zip(kds, ("#1f5fa8", "#2a9d6f", "#d2287a", "#e08a1e")):
            x, img = images[kd]
            label = "kD = pi/2 (D = lambda/4)" if abs(kd - np.pi / 2) < 1e-6 else f"kD = {kd:.1f}"
            ax[0].plot(x, img, color=col, lw=1.3, label=label)
        ax[0].plot(x, 1 + 0.0 * x, color="0.6", lw=0.8, ls=":")
        ax[0].set_xlabel("azimuth (wavelengths)")
        ax[0].set_ylabel("image intensity / mean")
        ax[0].set_title(f"One wavelength of the image, resolution 1/{1 / resolution_frac:.0f} of a wavelength", fontsize=10)
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        kd_axis = [t[0] for t in table]
        ax[1].plot(kd_axis, [t[3] for t in table], "o-", ms=3, color="#1f5fa8", label="caustic separation (wavelengths)")
        ax[1].axhline(resolution_frac, color="#d2287a", ls="--", lw=0.9, label="resolution")
        ax[1].axvline(np.pi / 2, color="0.5", ls=":", lw=0.9)
        ax[1].set_xlabel("kD")
        ax[1].set_ylabel("wavelengths")
        ax[1].set_title("The fold's two caustics drift apart beyond kD = 1", fontsize=10)
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
        figs["bunching"] = fig
    return lines, figs, dict(table=table, images=images)


def run_waves_cutoff(betas=(0.0, 10.0, 20.0, 30.0, 45.0, 60.0, 80.0, 115.0), directions=(0.0, 30.0, 60.0, 90.0),
                     wind_ms: float = 12.0, seed: int = 2, plots: bool = True):
    """A random sea imaged at growing range-to-velocity ratio: how much of the image shows the waves, by direction."""
    from . import waves as W

    vis = {}
    seas = {}
    for d in directions:
        sea = W.Sea(n=256, dx=8.0, wind_ms=wind_ms, direction_deg=d, seed=seed)
        seas[d] = sea
        vis[d] = [W.wave_visibility(sea, W.sar_image(sea, b, resolution_m=16.0, looks=4, rng=1)) for b in betas]
    s0 = seas[directions[1]]
    kp = 2 * np.pi / s0.peak_wavelength()
    sig = W.radial_velocity_spread(s0)
    lines = [f"A wind sea, {wind_ms:.0f} m/s: significant height {s0.hs:.1f} m, peak wavelength {s0.peak_wavelength():.0f} m, "
             f"radial orbital speed {sig:.2f} m/s rms; image with tilt modulation, 16 m resolution, 4 looks",
             "  share of the image spectrum at the waves, by direction of travel (0 = along azimuth) and R/V:"]
    for d in directions:
        lines.append(f"    {d:4.0f} deg: " + ", ".join(f"R/V {b:.0f} s {v:.2f}" for b, v in zip(betas, vis[d])))
    lines.append(f"  quasi-linear cutoff scale beta sigma_u: {W.cutoff_xi(s0, 30.0):.0f} m at R/V 30 s (airborne), "
                 f"{W.cutoff_xi(s0, 115.0):.0f} m at 115 s (spaceborne); k_p xi = {kp * W.cutoff_xi(s0, 30.0):.1f} and "
                 f"{kp * W.cutoff_xi(s0, 115.0):.1f}")
    lines.append("  bunching first strengthens azimuth waves, then scrambles them once k xi passes about 1; waves "
                 "travelling in range stay visible throughout")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        sea = seas[directions[1]]
        fig = plt.figure(figsize=(13.5, 7.6), layout="constrained")
        gs = fig.add_gridspec(2, 4)
        ext = (0, sea.n * sea.dx / 1e3, 0, sea.n * sea.dx / 1e3)
        a0 = fig.add_subplot(gs[0, 0])
        a0.imshow(sea.elevation().T, origin="lower", extent=ext, cmap="RdBu_r")
        a0.set_title(f"Sea surface, waves at {directions[1]:.0f} deg", fontsize=10)
        for j, (b, ttl) in enumerate(((30.0, "airborne, R/V 30 s"), (115.0, "spaceborne, R/V 115 s"))):
            img = W.sar_image(sea, b, resolution_m=16.0, looks=4, rng=1)
            a = fig.add_subplot(gs[0, 1 + j])
            a.imshow(img.T, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=np.percentile(img, 99))
            a.set_title(f"SAR image, {ttl}", fontsize=10)
        for a in fig.axes:
            a.set_xlabel("azimuth (km)")
            a.set_ylabel("ground range (km)")
        a3 = fig.add_subplot(gs[0, 3])
        sp = np.fft.fftshift(W.image_spectrum(W.sar_image(sea, 115.0, resolution_m=16.0, looks=4, rng=1)))
        k1 = np.fft.fftshift(sea.kx[:, 0])
        a3.pcolormesh(k1, k1, np.log10(sp.T + 1e-9), cmap="magma", shading="auto")
        lim = 3 * kp
        a3.set_xlim(-lim, lim)
        a3.set_ylim(-lim, lim)
        a3.set_xlabel("k azimuth (rad/m)")
        a3.set_ylabel("k range (rad/m)")
        a3.set_title("Image spectrum at R/V 115 s: squeezed to small k azimuth", fontsize=10)
        a4 = fig.add_subplot(gs[1, :])
        for d, col in zip(directions, ("#d2287a", "#e08a1e", "#2a9d6f", "#1f5fa8")):
            a4.plot(betas, vis[d], "o-", color=col, lw=1.3, label=f"waves travelling {d:.0f} deg from azimuth")
        a4.set_xlabel("range over platform speed, R/V (s)")
        a4.set_ylabel("share of image spectrum at the waves")
        a4.set_title("How much of the image shows the waves", fontsize=10)
        a4.legend(fontsize=8)
        a4.grid(alpha=0.3)
        figs["cutoff"] = fig
    return lines, figs, dict(visibility=vis, betas=betas)


def run_waves_direction(betas=(30.0, 115.0), dt_s: float = 0.3, wind_ms: float = 12.0, plots: bool = True):
    """Telling which way the waves travel from two looks: the imaginary part of their cross spectrum, over twelve
    directions and two SAR geometries."""
    from . import waves as W

    dirs = np.arange(0, 360, 30)
    errs = {}
    for b in betas:
        e = []
        for d in dirs:
            sea = W.Sea(n=256, dx=8.0, wind_ms=wind_ms, direction_deg=float(d), seed=int(d))
            c = W.look_cross_spectrum(sea, b, dt_s, looks=1, seed=3, resolution_m=16.0)
            est = W.direction_from_cross(sea, c)
            e.append(float((est - d + 180) % 360 - 180))
        errs[b] = np.array(e)
    lines = [f"Wave direction from two single-look images {dt_s} s apart (Bao and Alpers): the image spectrum alone "
             "cannot tell a wave from its opposite; the cross spectrum's imaginary part can"]
    for b in betas:
        e = errs[b]
        lines.append(f"  R/V {b:.0f} s: right way round in {np.sum(np.abs(e) < 90)} of {len(e)}; direction error rms "
                     f"{np.sqrt(np.mean(e ** 2)):.0f} deg, worst {np.abs(e).max():.0f} deg")
    lines.append("  the spaceborne errors lean toward range: the azimuth cutoff removes the azimuth part of each wavenumber")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        sea = W.Sea(n=256, dx=8.0, wind_ms=wind_ms, direction_deg=60.0, seed=60)
        c = np.fft.fftshift(W.look_cross_spectrum(sea, betas[0], dt_s, looks=1, seed=3, resolution_m=16.0))
        k1 = np.fft.fftshift(sea.kx[:, 0])
        kp = 2 * np.pi / sea.peak_wavelength()
        fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained")
        for a, part, ttl in ((ax[0], np.real(c), "real part (symmetric)"), (ax[1], np.imag(c), "imaginary part (odd)")):
            v = np.abs(part).max()
            a.pcolormesh(k1, k1, part.T, cmap="RdBu_r", vmin=-v, vmax=v, shading="auto")
            a.set_xlim(-2.5 * kp, 2.5 * kp)
            a.set_ylim(-2.5 * kp, 2.5 * kp)
            a.arrow(0, 0, kp * np.cos(np.radians(60)), kp * np.sin(np.radians(60)), color="k", width=kp * 0.01,
                    length_includes_head=True)
            a.set_xlabel("k azimuth (rad/m)")
            a.set_ylabel("k range (rad/m)")
            a.set_title(f"Look cross spectrum, {ttl}; arrow: true travel", fontsize=9)
        for b, col in zip(betas, ("#1f5fa8", "#d2287a")):
            ax[2].plot(dirs, errs[b], "o-", color=col, label=f"R/V {b:.0f} s")
        ax[2].axhline(0, color="0.5", lw=0.8)
        ax[2].set_ylim(-180, 180)
        ax[2].set_xticks(range(0, 360, 60))
        ax[2].set_xlabel("true direction (deg from azimuth)")
        ax[2].set_ylabel("error (deg); 180 would be the ambiguity")
        ax[2].set_title("Recovered direction against the truth", fontsize=10)
        ax[2].legend(fontsize=8)
        ax[2].grid(alpha=0.3)
        figs["direction"] = fig
    return lines, figs, dict(errors=errs, dirs=dirs)
