"""Figures for the engagement model: a flight on the map with its timeline, and how the policies compare."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .model import ACTIONS, SEARCH, TRACK, Engagement, History, albersheim_snr_db

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ACTION_COLS = ("#9a9a9a", "#ff7f0e", "#9467bd")
TRACKED, STROBE, RADAR = "#d62728", "#f2c14e", "#1f77b4"


def _style(ax):
    ax.grid(color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=INK2, labelsize=8)


def plot_flight_map(eng: Engagement, hist: History, ax=None, title: str | None = None, legend: bool = True):
    """The flight coloured by what the jammer was doing, thick red where a radar tracked the aircraft."""
    ax = ax or plt.subplots(figsize=(9, 4.6), facecolor="white")[1]
    sc = eng.sc
    e, n, _ = sc.position(hist.t)
    pts = np.column_stack([e, n])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    tracked = hist.mode[:-1].sum(1) > 0
    if tracked.any():
        ax.add_collection(LineCollection(segs[tracked], colors=TRACKED, linewidths=7, alpha=0.35, capstyle="round"))
    ax.add_collection(LineCollection(segs, colors=[ACTION_COLS[a] for a in hist.action[:-1]], linewidths=2.4))
    th = np.linspace(0, 2 * np.pi, 181)
    for i, r in enumerate(sc.radars):
        see = r.detect_km * 10 ** ((r.snr_ref_db + 10 * np.log10(sc.rcs_m2) - float(albersheim_snr_db(0.5, r.pfa))) / 40)
        rings = ((see, "-", 1.0, "detects it half the time, unjammed"),
                 (sc.jammer.burn_through_km(r, sc.rcs_m2, sc.jammer.barrage_hz), "--", 0.9, "burn-through, barrage"),
                 (sc.jammer.burn_through_km(r, sc.rcs_m2, sc.jammer.spot_hz), ":", 0.9, "burn-through, spot"))
        for rad, ls, lw, lab in rings:
            ax.plot(r.en_km[0] + rad * np.cos(th), r.en_km[1] + rad * np.sin(th), color=RADAR, ls=ls, lw=lw,
                    label=lab if i == 0 else None)
        ax.plot(*r.en_km, "^", color=RADAR, ms=9)
        ax.annotate(r.name, r.en_km, textcoords="offset points", xytext=(7, 5), fontsize=9, color=RADAR)
    for a, name in enumerate(ACTIONS):
        ax.plot([], [], color=ACTION_COLS[a], lw=2.4, label=f"jammer {name}")
    ax.plot([], [], color=TRACKED, lw=7, alpha=0.35, label="tracked")
    ax.plot(e[0], n[0], "o", color=INK, ms=5)
    ax.annotate("start", (e[0], n[0]), textcoords="offset points", xytext=(4, 7), fontsize=8, color=INK2)
    north = [r.en_km[1] for r in sc.radars]
    ax.set(xlabel="east (km)", ylabel="north (km)", xlim=(e.min() - 8, e.max() + 8),
           ylim=(min(north) - 78 if legend else min(north) - 58, max(north) + 58))
    ax.set_aspect("equal")
    ax.set_title(title or f"Cost {hist.total:.0f}: {hist.tracked_s:.0f} radar-seconds tracked", fontsize=10, loc="left")
    if legend:
        ax.legend(fontsize=7, loc="lower left", ncol=4)
    _style(ax)
    return ax


def plot_timeline(eng: Engagement, hist: History, ax=None):
    """What each radar had on the aircraft, and what the jammer was doing, against time."""
    ax = ax or plt.subplots(figsize=(9, 2.6), facecolor="white")[1]
    dt = hist.t[1] - hist.t[0]
    rows = [r.name for r in eng.sc.radars]
    for i in range(len(rows)):
        y = len(rows) - i
        ax.broken_barh([(t, dt) for t in hist.t[eng.in_range[i]]], (y - 0.12, 0.24), color="#dddddd")
        ax.broken_barh([(t, dt) for t in hist.t[hist.strobe[:, i] & (hist.mode[:, i] == SEARCH)]], (y - 0.2, 0.4), color=STROBE)
        ax.broken_barh([(t, dt) for t in hist.t[hist.mode[:, i] == TRACK]], (y - 0.3, 0.6), color=TRACKED)
    for a in (1, 2):
        ax.broken_barh([(t, dt) for t in hist.t[hist.action == a]], (-0.3, 0.6), color=ACTION_COLS[a])
    ax.set_yticks([*range(len(rows), 0, -1), 0], [f"radar {r}" for r in rows] + ["jammer"], fontsize=8)
    ax.set(xlabel="time (s)", xlim=(hist.t[0], hist.t[-1] + dt), ylim=(-0.6, len(rows) + 0.6))
    for col, lab in (("#dddddd", "in range"), (STROBE, "strobe"), (TRACKED, "track"), (ACTION_COLS[1], "barrage"),
                     (ACTION_COLS[2], "spot")):
        ax.plot([], [], color=col, lw=6, label=lab)
    ax.legend(fontsize=7, loc="upper right", ncol=5)
    _style(ax)
    ax.grid(axis="y", visible=False)
    return ax


def plot_scores(scores: dict, ax=None):
    """Mean cost per flight of each policy on the test scenarios."""
    ax = ax or plt.subplots(figsize=(5.4, 3.4), facecolor="white")[1]
    names = list(scores)
    y = np.arange(len(names))[::-1]
    vals = [scores[k] for k in names]
    ax.barh(y, vals, color=[TRACKED if k == "learned" else "#9a9a9a" for k in names], height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v, yi, f" {v:.0f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, names, fontsize=8)
    ax.set(xlabel="mean cost per flight (lower is better)", xlim=(0, max(vals) * 1.15))
    ax.set_title("Policies on scenarios none of them trained on", fontsize=10, loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)
    return ax


def plot_training(curve, scores: dict, ax=None, window: int = 20):
    """Cost of each training flight (moving average), against the fixed policies' averages."""
    ax = ax or plt.subplots(figsize=(5.4, 3.4), facecolor="white")[1]
    curve = np.asarray(curve, float)
    w = min(window, len(curve))
    smooth = np.convolve(curve, np.ones(w) / w, mode="valid")
    ax.plot(np.arange(len(curve)), curve, ".", ms=2, color="#bbbbbb")
    ax.plot(np.arange(w - 1, len(curve)), smooth, color=TRACKED, lw=2, label=f"learner, average of {w} flights")
    for k, ls in (("always barrage", "--"), ("always spot", ":")):
        if k in scores:
            ax.axhline(scores[k], color=INK2, lw=1, ls=ls, label=k)
    ax.set(xlabel="training flight", ylabel="cost of the flight", xlim=(0, len(curve)), ylim=(0, np.percentile(curve, 97) * 1.1))
    ax.set_title("Learning: it explores less as it goes", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, loc="upper right")
    _style(ax)
    return ax
