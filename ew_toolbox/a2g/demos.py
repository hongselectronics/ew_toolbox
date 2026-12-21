"""Worked scenes for air-to-ground and UAV links. Each ``run_*`` returns ``(lines, figs, data)``."""

from __future__ import annotations

import numpy as np

from . import core as A

COLORS = {"suburban": "#1f5fa8", "urban": "#d2287a", "dense urban": "#2a9d6f", "high-rise urban": "#e08a1e"}

# Meng and Lee (2011), Fig. 2: least-squares lines L = n log10(d) + A (d in m), 45 to 95 km, 5.7 GHz
MENG_LEE_FITS = {1830.0: {7.65: (8.22, 96.7), 2.10: (1.43, 129.0)},
                 910.0: {7.65: (24.6, 19.0), 2.10: (13.5, 71.6)},
                 370.0: {7.65: (18.8, 45.1), 2.10: (17.3, 52.0)}}


def run_uav(freq_hz: float = 2.0e9, max_loss_db: float = 110.0, plots: bool = True):
    """Line of sight over the four P.1410 areas, the sigmoid fitted to each, and the altitude that covers the most."""
    rows = []
    for name, env in A.ENVIRONMENTS.items():
        ab = A.fit_sigmoid(env)
        th, p = A.los_curve(env)
        rms = float(np.sqrt(np.mean((A.sigmoid(th, *ab) - p) ** 2)))
        h, r = A.optimal_altitude_m(max_loss_db, freq_hz, env, ab)
        rows.append(dict(env=name, a=ab[0], b=ab[1], rms=rms, theta=A.optimal_elevation_deg(env, ab), h=h, r=r))
    th, p = A.los_curve("urban")
    pub_rms = float(np.sqrt(np.mean((A.sigmoid(th, *A.PUBLISHED_URBAN_SIGMOID) - p) ** 2)))
    pub_theta = A.optimal_elevation_deg("urban", A.PUBLISHED_URBAN_SIGMOID)
    lines = [f"Line of sight from the air over ITU-R P.1410 built-up areas; coverage for a {max_loss_db:.0f} dB budget at "
             f"{freq_hz / 1e9:.1f} GHz (excess loss 1 dB in sight, 20 dB out)"]
    for r in rows:
        lines.append(f"  {r['env']:16s} sigmoid a {r['a']:5.2f}, b {r['b']:.3f} (rms misfit {r['rms']:.3f}); best edge elevation "
                     f"{r['theta']:4.1f} deg: {r['h'] / 1e3:.2f} km up covers {r['r'] / 1e3:.2f} km")
    lines.append(f"  Al-Hourani's published urban pair (9.61, 0.16) misses the geometry by {pub_rms:.3f} rms and gives "
                 f"{pub_theta:.2f} deg, their published optimum")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
        for r in rows:
            th, p = A.los_curve(r["env"])
            col = COLORS[r["env"]]
            ax[0].plot(th, p, color=col, lw=2.2, alpha=0.35)
            ax[0].plot(th, A.sigmoid(th, r["a"], r["b"]), color=col, lw=1.0, label=r["env"])
        ax[0].plot(th, A.sigmoid(th, *A.PUBLISHED_URBAN_SIGMOID), color="0.2", lw=1, ls="--", label="published urban fit")
        ax[0].set_xlabel("elevation angle (deg)")
        ax[0].set_ylabel("probability of line of sight")
        ax[0].set_title("P.1410 geometry (wide) and fitted sigmoids (thin)", fontsize=10)
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        hs = np.linspace(50, 4000, 80)
        for r in rows:
            rad = A.coverage_radius_m(hs, max_loss_db, freq_hz, r["env"], (r["a"], r["b"]))
            ax[1].plot(hs / 1e3, rad / 1e3, color=COLORS[r["env"]], lw=1.2, label=r["env"])
            ax[1].plot(r["h"] / 1e3, r["r"] / 1e3, "o", color=COLORS[r["env"]], ms=5)
        ax[1].set_xlabel("altitude (km)")
        ax[1].set_ylabel("coverage radius (km)")
        ax[1].set_title(f"Radius inside a {max_loss_db:.0f} dB budget at {freq_hz / 1e9:.1f} GHz; dots: best altitude", fontsize=10)
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
        figs["uav"] = fig
    return lines, figs, dict(rows=rows, published_theta=pub_theta, published_rms=pub_rms)


def run_sea(freq_hz: float = 5.7e9, duct_m: float = 13.0, wind_ms: float = 2.1, plots: bool = True):
    """An aircraft at 1.83, 0.91 and 0.37 km flying in toward a coastal station over the sea, against Meng and Lee's
    measured loss lines; with and without an evaporation duct."""
    d = np.linspace(45e3, 95e3, 2001)
    rows = []
    for alt, stations in MENG_LEE_FITS.items():
        for st, (n, a0) in stations.items():
            meas = n * np.log10(d) + a0
            plain = A.sea_loss_db(d, alt, st, freq_hz, "V", wind_ms)
            duct = A.sea_loss_db(d, alt, st, freq_hz, "V", wind_ms, duct_m)
            fs = A.fspl_db(d, freq_hz)
            rows.append(dict(alt=alt, station=st, horizon_km=float(A.horizon_m(alt, st)) / 1e3,
                             plain_db=float(np.median(plain - meas)), duct_db=float(np.median(duct - meas)),
                             fspl_db=float(np.median(fs - meas)), d=d, meas=meas, plain=plain, duct=duct))
    tau = {alt: A.specular_delay_s(np.array([45e3, min(95e3, 0.95 * float(A.horizon_m(alt, 7.65)))]), alt, 7.65)
           for alt in MENG_LEE_FITS}
    lines = [f"Aircraft to a coastal station over the sea at {freq_hz / 1e9:.1f} GHz, 45 to 95 km, wind {wind_ms} m/s, "
             f"against Meng and Lee's measured lines (median of model minus measurement)"]
    for r in rows:
        lines.append(f"  {r['alt'] / 1e3:.2f} km up, station {r['station']:.2f} m (horizon {r['horizon_km']:5.1f} km): "
                     f"free space {r['fspl_db']:+5.1f} dB, two rays {r['plain_db']:+5.1f}, with a {duct_m:.0f} m duct "
                     f"{r['duct_db']:+5.1f}")
    lines.append("  every model loses more than was measured: the measurements sit 6 to 9 dB under free space, which the "
                 "authors put down to ducts")
    lines.append("  the sea reflection trails the direct ray by " +
                 ", ".join(f"{tau[a][1] * 1e9:.2f} to {tau[a][0] * 1e9:.2f} ns at {a / 1e3:.2f} km" for a in tau) +
                 ": far inside their 50 ns resolution, so the 20 to 480 ns delay spreads they measured are not it")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True, layout="constrained")
        for a, alt in zip(ax, MENG_LEE_FITS):
            for r in (x for x in rows if x["alt"] == alt):
                ls = "-" if r["station"] > 5 else ":"
                a.plot(d / 1e3, r["plain"], color="#1f5fa8", lw=0.7, ls=ls, alpha=0.8, label=f"two rays, {r['station']:.2f} m")
                a.plot(d / 1e3, r["duct"], color="#2a9d6f", lw=0.9, ls=ls, label=f"with {duct_m:.0f} m duct, {r['station']:.2f} m")
                a.plot(d / 1e3, r["meas"], color="#d2287a", lw=2.0, ls=ls, label=f"measured fit, {r['station']:.2f} m")
            a.plot(d / 1e3, A.fspl_db(d, freq_hz), color="0.3", lw=0.8, ls="--", label="free space")
            a.set_title(f"aircraft at {alt / 1e3:.2f} km", fontsize=10)
            a.set_xlabel("range (km)")
            a.set_ylim(115, 185)
            a.invert_yaxis()
            a.grid(alpha=0.3)
        ax[0].set_ylabel("loss (dB)")
        ax[0].legend(fontsize=7, loc="lower left")
        fig.suptitle("Air to ground over the sea at 5.7 GHz: models against Meng and Lee (2011)", fontsize=11)
        figs["sea"] = fig
    return lines, figs, dict(rows=rows, delays=tau)


def run_jam(altitudes_m=(60.0, 300.0, 1500.0), extent_km: float = 12.0, link: A.ControlLink | None = None,
            n: int = 161, plots: bool = True):
    """Where a ground jammer takes a UAV's control link, at three altitudes, against the free-space answer."""
    link = A.ControlLink() if link is None else link
    ab = A.fit_sigmoid(link.env)
    x = np.linspace(-extent_km, extent_km + link.jammer_xy_m[0] / 1e3, n) * 1e3
    y = np.linspace(-extent_km, extent_km, n) * 1e3
    X, Y = np.meshgrid(x, y)
    centre, radius = A.free_space_denial_circle(link)
    maps, rows = {}, []
    for h in altitudes_m:
        js = A.js_db(link, X, Y, h, ab)
        held = js <= -link.required_db
        cell = (x[1] - x[0]) * (y[1] - y[0])
        area = float(held.sum() * cell / 1e6)
        on_axis = np.where(held[n // 2] & (x <= link.jammer_xy_m[0]))[0]
        reach = float(x[on_axis].max() / 1e3) if on_axis.size else 0.0
        maps[h] = js
        rows.append(dict(h=h, area_km2=area, reach_km=reach))
    lines = [f"UAV control link at {link.freq_hz / 1e9:.1f} GHz over {link.env} ground: control station {link.gcs_eirp_dbw:.0f} dBW, "
             f"ground jammer {link.jammer_eirp_dbw:.0f} dBW {link.jammer_xy_m[0] / 1e3:.0f} km away; the link needs "
             f"{link.required_db:.0f} dB over the jamming",
             f"  free space, both paths alike: control holds inside a circle of {radius / 1e3:.2f} km radius "
             f"({np.pi * radius ** 2 / 1e6:.1f} km^2) around the station"]
    for r in rows:
        lines.append(f"  at {r['h']:5.0f} m: control holds over {r['area_km2']:6.1f} km^2, out to {r['reach_km']:.1f} km toward the jammer")
    lines.append("  climbing helps the defender here: the station's path turns steep and clear while the distant jammer's stays "
                 "shallow and behind buildings")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, len(altitudes_m), figsize=(4.4 * len(altitudes_m), 4.4), layout="constrained", sharey=True)
        for a, r in zip(np.atleast_1d(ax), rows):
            js = maps[r["h"]]
            im = a.pcolormesh(x / 1e3, y / 1e3, js + link.required_db, cmap="RdBu_r", vmin=-30, vmax=30, shading="auto")
            a.contour(x / 1e3, y / 1e3, js + link.required_db, levels=[0], colors="k", linewidths=1.2)
            t = np.linspace(0, 2 * np.pi, 200)
            a.plot((centre[0] + radius * np.cos(t)) / 1e3, (centre[1] + radius * np.sin(t)) / 1e3, color="0.3", ls="--", lw=0.9)
            a.plot(*np.asarray(link.gcs_xy_m) / 1e3, "s", color="#2a9d6f", ms=7, label="control station")
            a.plot(*np.asarray(link.jammer_xy_m) / 1e3, "^", color="#d2287a", ms=8, label="jammer")
            a.set_aspect("equal")
            a.set_xlabel("east (km)")
            a.set_title(f"UAV at {r['h']:.0f} m: {r['area_km2']:.0f} km^2 under control", fontsize=10)
        np.atleast_1d(ax)[0].set_ylabel("north (km)")
        np.atleast_1d(ax)[0].legend(fontsize=8, loc="lower left")
        fig.colorbar(im, ax=ax, shrink=0.8, label="J/S over the link's limit (dB); black: the edge; dashed: free space")
        figs["jam"] = fig
    return lines, figs, dict(rows=rows, circle=(centre, radius), maps=maps, x=x, y=y)
