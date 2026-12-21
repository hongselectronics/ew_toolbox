"""Worked scenes for the over-sea propagation tools: a link along a range, a coverage diagram, and fading.

Each ``run_*`` returns ``(lines, figs, data)``: text to print, matplotlib figures by name, and the
numbers behind them.
"""

from __future__ import annotations

import numpy as np

from . import pe, rays, refractivity

C = rays.C


def _km(x):
    return np.asarray(x) / 1e3


def run_link(freq_mhz: float = 5800.0, h1_m: float = 25.0, h2_m: float = 4.0, max_km: float = 40.0,
             wind_ms: float = 7.7, pol: str = "H", duct_m: float = 0.0, with_pe: bool = True, plots: bool = True):
    """Basic transmission loss over the sea along a range: free space, the textbook two rays, the
    curved rough-sea ray model with diffraction past the horizon, and the parabolic equation.

    The defaults are the land-to-ship geometry of Sun et al. (2026): 5.8 GHz from a 25 m rooftop to a
    4 m mast on a ship sailing out to 33 km in a 7.7 m/s wind.
    """
    f = freq_mhz * 1e6
    path = rays.SeaPath(f, h1_m, h2_m, pol=pol, wind_ms=wind_ms, duct_m=duct_m)
    d = np.linspace(200.0, max_km * 1e3, 4000)
    lam = C / f
    fspl = 20 * np.log10(4 * np.pi * d / lam)
    flat = rays.two_ray_flat_db(d, h1_m, h2_m, f)
    model = rays.path_loss_db(path, d)
    curves = {"free space": fspl, "two rays, flat perfect sea": flat, "rough curved sea + diffraction": model}
    if duct_m > 0:
        curves["rough curved sea + diffraction"] = rays.path_loss_db(rays.SeaPath(f, h1_m, h2_m, pol=pol, wind_ms=wind_ms), d)
        curves[f"three rays, {duct_m:g} m evaporation duct"] = model
    pe_cov = None
    if with_pe:
        prof = (lambda z: refractivity.evaporation(z, duct_m)) if duct_m > 0 else None
        pe_cov = pe.solve(f, h1_m, max_km * 1e3, max(60.0, 3 * max(h1_m, h2_m)), profile=prof, n_out_range=800)
        pe_db = np.array([np.interp(h2_m, pe_cov.height_m, row) for row in pe_cov.factor_db])
        pe_loss = 20 * np.log10(4 * np.pi * pe_cov.range_m / lam) - pe_db
        curves["parabolic equation (smooth sea)"] = np.where(pe_cov.range_m < 500.0, np.nan, pe_loss)   # skip the source's near field
    marks = {"outermost null": rays.first_null_m(h1_m, h2_m, f), "break distance": rays.break_distance_m(h1_m, h2_m, f),
             "0.6 Fresnel clearance lost": path.d06, "radio horizon": path.horizon}
    near = d < min(marks["break distance"], path.d06)
    null_at = float(d[near][np.argmax(model[near])]) if near.any() else float("nan")
    lines = [f"Over-sea link at {freq_mhz:g} MHz, antennas {h1_m:g} m and {h2_m:g} m, {pol} polarization, wind {wind_ms:g} m/s"
             + (f", evaporation duct {duct_m:g} m" if duct_m > 0 else ""),
             f"  wavelength {lam * 100:.2f} cm; sea wave height (1 sigma) {float(rays.surface.wave_height_m(wind_ms)):.2f} m",
             *(f"  {k:28s} {v / 1e3:7.2f} km" for k, v in marks.items()),
             f"  deepest null inside the break distance: {null_at / 1e3:.2f} km "
             f"(flat sea: {marks['outermost null'] / 1e3:.2f} km)",
             "",
             "  range km   free space   two rays flat   ray model" + ("   parabolic eq." if with_pe else "")]
    for km in [k for k in (1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100) if k <= max_km]:
        i = int(np.argmin(np.abs(d - km * 1e3)))
        row = f"  {km:8g}   {fspl[i]:10.1f}   {flat[i]:13.1f}   {model[i]:9.1f}"
        if with_pe:
            j = int(np.argmin(np.abs(pe_cov.range_m - km * 1e3)))
            row += f"   {curves['parabolic equation (smooth sea)'][j]:14.1f}"
        lines.append(row)
    lines.append("  (basic transmission loss in dB between isotropic antennas)")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(11, 5.6), facecolor="white")
        styles = {"free space": dict(color="0.55", lw=1.2, ls="--"),
                  "two rays, flat perfect sea": dict(color="#c9c3b4", lw=0.9),
                  "rough curved sea + diffraction": dict(color="#1f5fa8", lw=1.3),
                  "parabolic equation (smooth sea)": dict(color="#d2287a", lw=1.1, alpha=0.85)}
        for name, y in curves.items():
            x = _km(pe_cov.range_m) if name.startswith("parabolic") else _km(d)
            ax.plot(x, y, label=name, **styles.get(name, dict(color="#e0a100", lw=1.4)))
        for name, v in marks.items():
            if v <= max_km * 1e3:
                ax.axvline(v / 1e3, color="0.3", lw=0.7, ls=":")
                ax.text(v / 1e3, 0.02, " " + name, rotation=90, va="bottom", ha="right", fontsize=8, color="0.3",
                        transform=ax.get_xaxis_transform())
        ax.set_xlim(0, max_km)
        lo = np.nanpercentile(fspl, 2) - 10
        ends = [np.nanmax(y[np.isfinite(y)][-50:]) for y in curves.values()]
        ax.set_ylim(min(max(ends) + 10, 230), lo)
        ax.set_xlabel("range (km)")
        ax.set_ylabel("basic transmission loss (dB), larger is down")
        ax.set_title(f"{freq_mhz:g} MHz over the sea, antennas {h1_m:g} m and {h2_m:g} m, wind {wind_ms:g} m/s")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
        fig.tight_layout()
        figs["link"] = fig
    return lines, figs, {"range_m": d, "curves": curves, "marks": marks, "pe": pe_cov}


def run_coverage(freq_mhz: float = 10000.0, antenna_m: float = 10.0, max_km: float = 80.0, max_height_m: float = 120.0,
                 ducts_m=(0.0, 15.0), floor_db: float = -60.0, plots: bool = True):
    """Coverage diagrams from the parabolic equation: the propagation factor over range and height for
    a standard atmosphere and for evaporation ducts of the given heights."""
    f = freq_mhz * 1e6
    covs = {}
    for dm in ducts_m:
        prof = (lambda z, dm=dm: refractivity.evaporation(z, dm)) if dm > 0 else None
        covs[dm] = pe.solve(f, antenna_m, max_km * 1e3, max_height_m, profile=prof, n_out_range=500, n_out_height=300)
    lines = [f"Coverage at {freq_mhz:g} MHz from an antenna {antenna_m:g} m above the sea "
             f"(parabolic equation, horizontal polarization, smooth sea)",
             "  propagation factor in dB at the antenna's own height:",
             "  range km " + "".join(f"  {('standard' if dm == 0 else f'duct {dm:g} m'):>12s}" for dm in ducts_m)]
    for km in [k for k in (10, 20, 30, 40, 60, 80, 100, 150, 200) if k <= max_km]:
        row = f"  {km:8g} "
        for dm in ducts_m:
            c = covs[dm]
            i = int(np.argmin(np.abs(c.range_m - km * 1e3)))
            row += f"  {np.interp(antenna_m, c.height_m, c.factor_db[i]):12.1f}"
        lines.append(row)
    for dm in ducts_m:
        if dm > 0:
            fc = refractivity.trapped_cutoff_hz(lambda z, dm=dm: refractivity.evaporation(z, dm))
            lines.append(f"  a {dm:g} m evaporation duct traps frequencies above roughly {fc / 1e9:.1f} GHz")
    lines.append(f"  radio horizon for a target at the antenna's height: {rays.horizon_m(antenna_m, antenna_m) / 1e3:.1f} km")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        n = len(ducts_m)
        fig, axes = plt.subplots(n, 1, figsize=(11, 3.4 * n + 0.6), facecolor="white", sharex=True, squeeze=False)
        for ax, dm in zip(axes[:, 0], ducts_m):
            c = covs[dm]
            im = ax.pcolormesh(_km(c.range_m), c.height_m, np.clip(c.factor_db.T, floor_db, 15), shading="auto",
                               cmap="magma", vmin=floor_db, vmax=12)
            hor = np.sqrt(2 * 8.495e6 * antenna_m)
            rr = np.linspace(0, max_km * 1e3, 300)
            ax.plot(rr / 1e3, np.where(rr > hor, (rr - hor) ** 2 / (2 * 8.495e6), np.nan), color="white", lw=0.8, ls="--")
            ax.set_ylim(0, c.height_m[-1])
            ax.set_ylabel("height (m)")
            ax.set_title(("standard atmosphere" if dm == 0 else f"evaporation duct {dm:g} m")
                         + f"  |  {freq_mhz:g} MHz, antenna {antenna_m:g} m", fontsize=10, loc="left")
            fig.colorbar(im, ax=ax, pad=0.01, label="dB re free space")
        axes[-1, 0].set_xlabel("range (km); dashed: the horizon's shadow boundary in a standard atmosphere")
        fig.tight_layout()
        figs["coverage"] = fig
    return lines, figs, {"coverage": covs}


def run_fading(h1_m: float = 30.0, h2_m: float = 18.5, range_km: float = 25.0, jitter_cm: float = 0.39,
               hours: float = 4.0, walks: int = 8, snr_db: float = 20.0, seed: int = 3, plots: bool = True):
    """Small-scale fading at 1.39 and 4.5 GHz with Dahman et al.'s jittered two-ray model, against the
    fractions they measured within 1, 2 and 5 dB of the local mean. ``walks`` independent drifts of the
    path difference share the ``hours``, as the measurements came from many ship transits."""
    rng = np.random.default_rng(seed)
    fs = 10.0
    n = int(hours * 3600 * fs / walks)
    measured = {1.39e9: (83, 96, 99), 4.5e9: (32, 61, 93)}
    lines = [f"Small-scale fading over the sea: two rays with the path difference jittered by {jitter_cm:g} cm "
             f"(Dahman et al. 2019), {hours:g} h at {fs:g} samples/s, SNR {snr_db:g} dB",
             "  band        within 1 dB   2 dB   5 dB    (measured)"]
    series = {}
    for f, meas in measured.items():
        path = rays.SeaPath(f, h1_m, h2_m, wind_ms=0.0)
        geo_delta = float(np.nan_to_num(rays.geometry(range_km * 1e3, h1_m, h2_m).delta))
        parts = []
        for _ in range(walks):
            walk = rays.drift_walk(n, rng) - geo_delta
            p = rays.fading_series(path, range_km * 1e3, walk, jitter_cm / 100, snr_db=snr_db, rng=rng)
            parts.append(rays.small_scale_fading_db(p, int(60 * fs)))
        ssf = np.concatenate(parts)
        a = np.abs(ssf)
        got = [round(100 * float(np.mean(a <= t))) for t in (1, 2, 5)]
        series[f] = ssf
        lines.append(f"  {f / 1e9:4.2f} GHz   {got[0]:9d} %  {got[1]:4d} %  {got[2]:4d} %    "
                     f"({meas[0]} / {meas[1]} / {meas[2]} %)")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.6), facecolor="white")
        for (f, s), col in zip(series.items(), ("#1f5fa8", "#d2287a")):
            a = np.sort(np.abs(s))
            ax.plot(a, np.arange(1, a.size + 1) / a.size, color=col, lw=1.6, label=f"{f / 1e9:.2f} GHz, model")
            ax.plot([1, 2, 5], np.array(measured[f]) / 100, "o", color=col, ms=6, mfc="white", label=f"{f / 1e9:.2f} GHz, measured")
        ax.set_xlim(0, 8)
        ax.set_xlabel("|power - local mean| (dB)")
        ax.set_ylabel("fraction of time")
        ax.set_title("Small-scale fading over the sea: model and measurement")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        figs["fading"] = fig
    return lines, figs, {"ssf": series}
