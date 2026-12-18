"""Figures for the satellite link, rain and two-satellite geolocation."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..geoloc.plots import COLS, FIXM, GRID, INK, INK2, TRUTH, _style, zero_contour
from .link import BentPipe, Jammer
from .rain import rain_attenuation_db


def plot_link_jamming(bp: BentPipe, link: dict, eirps_dbw, bandwidths=((36e6, "barrage, whole transponder"),
                                                                        (2.4e6, "spot, on the carrier")), ax=None):
    """Eb/N0 of the link against the jammer's EIRP, with what each of the two effects would do alone."""
    ax = ax or plt.subplots(figsize=(7.2, 5), facecolor="white")[1]
    need = link.get("required_ebn0_db", 4.5)
    rate = 10 * np.log10(link["bit_rate_hz"])
    clear = bp.run(**link)
    for k, (bw, name) in enumerate(bandwidths):
        res = [bp.run(jammer=Jammer(e, bw), **link) for e in eirps_dbw]
        ax.plot(eirps_dbw, [r.ebn0_db for r in res], color=COLS[k], lw=2, label=f"{name}")
        if k == 0:
            relay = [10 * np.log10(1 / (10 ** (-clear.cn0_total_dbhz / 10) + 10 ** (-r.cj0_dbhz / 10))) - rate for r in res]
            rob = [10 * np.log10(1 / (10 ** (-r.cn0_up_dbhz / 10) + 10 ** (-r.cn0_down_dbhz / 10))) - rate for r in res]
            ax.plot(eirps_dbw, relay, color=COLS[k], lw=1, ls="--", label="  relayed jamming alone")
            ax.plot(eirps_dbw, rob, color=COLS[k], lw=1, ls=":", label="  power robbing alone")
        brk = bp.jammer_eirp_to_break_dbw(bw, **link)
        if np.isfinite(brk):
            ax.plot(brk, need, "o", color=COLS[k], ms=6)
            ax.annotate(f"{brk:.0f} dBW", (brk, need), textcoords="offset points", xytext=(6, 6), fontsize=8, color=COLS[k])
    ax.axhline(need, color=INK2, lw=1)
    ax.text(eirps_dbw[0], need - 0.4, f" {need:g} dB needed", fontsize=8, color=INK2, va="top")
    ax.axvline(link["eirp_dbw"], color=GRID, lw=3, zorder=0)
    ax.text(link["eirp_dbw"], -9.4, " the carrier's own EIRP", fontsize=7.5, color=INK2, rotation=90, va="bottom")
    ax.set(xlabel="jammer EIRP towards the satellite (dBW)", ylabel="Eb/N0 at the ground terminal (dB)",
           xlim=(eirps_dbw[0], eirps_dbw[-1]), ylim=(-10, clear.ebn0_db + 2))
    ax.set_title("A jammer on the uplink of a transparent transponder", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, loc="upper right")
    _style(ax, equal=False)
    return ax


def plot_rain(bands=((11.95, "11.95 GHz down"), (14.25, "14.25 GHz up"), (20.2, "20.2 GHz down"), (30.0, "30 GHz up")),
              elevation_deg: float = 35.0, r001_mm_h: float = 40.0, lat_deg: float = 40.0, ax=None, margin_db=None):
    """Rain attenuation exceeded against the percentage of an average year (P.618-13)."""
    ax = ax or plt.subplots(figsize=(6.6, 5), facecolor="white")[1]
    p = np.logspace(-3, np.log10(5.0), 120)
    for k, (f, name) in enumerate(bands):
        ax.loglog(p, rain_attenuation_db(f, elevation_deg, r001_mm_h, lat_deg, p), color=COLS[k % 5], lw=2, label=name)
    if margin_db is not None:
        ax.axhline(margin_db, color=INK2, lw=1)
        ax.text(p[0], margin_db * 1.06, f" this link's clear-sky margin, {margin_db:.1f} dB", fontsize=8, color=INK2)
    ax.set(xlabel="percentage of the year the attenuation is exceeded", ylabel="rain attenuation (dB)", xlim=(1e-3, 5),
           ylim=(0.1, 200))
    ax.set_title(f"Rain: {r001_mm_h:g} mm/h exceeded 0.01 % of the year, elevation {elevation_deg:.0f} deg",
                 fontsize=10, loc="left")
    ax.legend(fontsize=7.5, loc="upper right")
    _style(ax, equal=False)
    return ax


def plot_jammer_lines(scene, z, fix, half_km: float = 1500.0, n: int = 181, ax=None):
    """The line each measurement puts the transmitter on, over the search area, and where they cross."""
    ax = ax or plt.subplots(figsize=(6.4, 6), facecolor="white")[1]
    g = np.linspace(-half_km, half_km, n)
    E, N = np.meshgrid(g, g)
    resid = scene.problem.model(scene.frame.ground(E, N, scene.h_m)) - np.asarray(z, float)
    per = 2 * (len(scene.problem.platforms) - 1)
    for j, (name, col) in enumerate((("TDOA line", COLS[0]), ("FDOA line", COLS[1]))):
        for k in range(len(scene.problem.times)):
            label = name if k == 0 else None
            for v in zero_contour(ax, g, g, resid[..., k * per + j]):
                ax.plot(v[:, 0], v[:, 1], color=col, lw=1.6, alpha=1.0 if k == 0 else 0.45, label=label)
                label = None
    ax.plot(*scene.frame.en_km(scene.x_true), **TRUTH, label="transmitter (truth)")
    ax.plot(*scene.frame.en_km(fix.ecef), **FIXM, label="fix")
    ax.set(xlim=(-half_km, half_km), ylim=(-half_km, half_km), xlabel="east (km)", ylabel="north (km)")
    ax.set_title("Each measurement is a line on the Earth; they cross at the transmitter", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, loc="lower right")
    _style(ax)
    return ax


def plot_bias_table(rows, ax=None, title: str = "What an orbit error does to the fix"):
    """Horizontal bars: how far the fix moves for each stated error or remedy. ``rows`` is [(label, km)]."""
    ax = ax or plt.subplots(figsize=(6.4, 3.6), facecolor="white")[1]
    labels, vals = [r[0] for r in rows], [r[1] for r in rows]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, color=COLS[0], height=0.55)
    for yi, v in zip(y, vals):
        ax.text(v, yi, f" {v:.1f} km", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels, fontsize=8)
    ax.set(xlabel="fix error (km)", xlim=(0, max(vals) * 1.25))
    ax.set_title(title, fontsize=10, loc="left")
    _style(ax, equal=False)
    ax.grid(axis="y", visible=False)
    return ax
