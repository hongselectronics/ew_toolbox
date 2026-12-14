"""Figure for the ESM chain: map, PRI ambiguity, fixes with ellipses, and accuracy against pulses averaged."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..geoloc.geodesy import C
from .chain import ChainResult, ellipse_vs_dwell, ellipse_vs_pulses, toa_differences

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]


def _style(ax, equal: bool = False):
    ax.grid(color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    if equal:
        ax.set_aspect("equal")


def plot_chain(res: ChainResult, ambiguity_emitter: int | None = None):
    """Four panels summarizing one run of :func:`ew_toolbox.esm.run_chain`."""
    sc = res.scene
    fixes = sorted(res.fixes, key=lambda f: f.truth)
    fig = plt.figure(figsize=(13.5, 10.5), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.98, top=0.90, bottom=0.06, hspace=0.26, wspace=0.2)

    # (a) map
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(*sc.receivers_en_km.T, marker="^", ms=10, color=INK, ls="none", label="receivers")
    for k, (e, n) in enumerate(sc.receivers_en_km):
        ax.annotate(f"rx{k}", (e, n), (6, -12), textcoords="offset points", fontsize=8, color=INK2)
    for f in fixes:
        c = COLS[f.truth % len(COLS)]
        te, tn = sc.emitters_en_km[f.truth]
        fe, fn = sc.frame.en_km(f.fix.ecef)
        ax.plot(te, tn, marker="*", ms=16, color=c, mec="white", mew=0.8, ls="none")
        ax.plot(fe, fn, marker="x", ms=9, mew=2, color=INK, ls="none")
        ax.annotate(f"{sc.emitters[f.truth].name}\nerror {f.error_m:.0f} m", (te, tn), (10, 6),
                    textcoords="offset points", fontsize=8.5, color=c)
    ax.plot([], [], marker="*", ms=12, color=INK2, ls="none", label="emitters (truth)")
    ax.plot([], [], marker="x", ms=8, mew=2, color=INK, ls="none", label="fixes")
    ax.set(xlabel="east (km)", ylabel="north (km)")
    ax.set_title("Each emitter located from its own deinterleaved pulses", fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="lower left")
    ax.margins(0.18)
    _style(ax, equal=True)

    # (b) PRI ambiguity
    ax = fig.add_subplot(gs[0, 1])
    amb = [f for f in fixes if f.n_ambiguities > 1]
    f = next((x for x in fixes if x.truth == ambiguity_emitter), amb[0] if amb else fixes[0])
    ref, other = f.receivers[0], f.receivers[1]
    base_s = np.linalg.norm(sc.receivers_ecef[other] - sc.receivers_ecef[ref]) / C
    diff, _, _ = toa_differences(f.trains[other].toa, f.trains[ref].toa, base_s + 0.3e-6)
    ax.hist(diff * 1e6, bins=np.linspace(-base_s * 1e6 - 2, base_s * 1e6 + 2, 240), color=COLS[f.truth % len(COLS)])
    for s in (-1, 1):
        ax.axvline(s * base_s * 1e6, color=INK2, ls=":", lw=1)
    ax.axvline(f.tdoa_s[0] * 1e6, color=INK, lw=1, ls="--")
    ax.annotate("chosen: the only\ncombination whose\nhyperbolas meet", (f.tdoa_s[0] * 1e6, ax.get_ylim()[1] * 0.97),
                (8, -4), textcoords="offset points", fontsize=8.5, va="top", color=INK)
    ax.text(0.5, 0.5, "dotted lines: the longest delay\nthe baseline allows", transform=ax.transAxes, ha="center",
            fontsize=8, color=INK2)
    ax.set(xlabel=f"arrival-time difference, rx{other} − rx{ref} (µs)", ylabel="pulse pairs")
    ax.set_title(f"\"{sc.emitters[f.truth].name}\": PRI shorter than twice the baseline delay, so the\n"
                 f"TDOA is ambiguous by one PRI ({f.pri_s * 1e6:.0f} µs)", fontsize=10.5, loc="left")
    _style(ax)

    # (c) fixes relative to truth
    sub = gs[1, 0].subgridspec(2, 2, hspace=0.45, wspace=0.35)
    for k, f in enumerate(fixes[:4]):
        ax = fig.add_subplot(sub[k // 2, k % 2])
        c = COLS[f.truth % len(COLS)]
        d = -f.fix.offset_en(sc.emitters_ecef[f.truth])           # fix relative to truth
        el = f.fix.ellipse()
        ax.plot(el[0] + d[0], el[1] + d[1], color=c, lw=1.6)
        ax.plot(d[0], d[1], marker="x", ms=8, mew=2, color=INK, ls="none")
        ax.plot(0, 0, marker="*", ms=13, color=c, mec="white", ls="none")
        maj, mnr, _ = f.fix.summary()
        ax.set_title(f"{sc.emitters[f.truth].name}: {maj:.0f} × {mnr:.0f} m", fontsize=9, loc="left")
        ax.set_xlabel("east (m)", fontsize=8)
        ax.set_ylabel("north (m)", fontsize=8)
        lim = 1.15 * max(np.abs(el + d[:, None]).max(), 1.0)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
        _style(ax, equal=True)
    fig.text(0.06, 0.467, "Fix (×), truth (★) and 95 % ellipse; emitters outside the array get long, thin ellipses",
             fontsize=10.5, color=INK)

    # (d) accuracy against pulses averaged
    ax = fig.add_subplot(gs[1, 1])
    inside = int(np.argmin(np.linalg.norm(sc.emitters_en_km - sc.receivers_en_km.mean(0), axis=1)))
    n, with_clock, noise_only = ellipse_vs_pulses(sc, inside)
    ax.loglog(n, noise_only, color=INK2, ls="--", lw=1.4, label="TOA noise only (falls as 1/√N)")
    ax.loglog(n, with_clock, color=COLS[inside % len(COLS)], lw=2,
              label=f"with {sc.sigma_clock_s * 1e9:.0f} ns clock offsets (floor)")
    got = [f for f in fixes if f.truth == inside]
    if got:
        ax.plot(min(got[0].n_pairs), got[0].fix.summary()[0], "o", color=INK, ms=7, label="this run")
    ax.set(xlabel="pulses averaged per receiver pair", ylabel="95 % ellipse major semi-axis (m)")
    ax.set_title(f"\"{sc.emitters[inside].name}\": averaging pulses helps until the clocks limit it",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8)
    _style(ax)

    fig.suptitle("ESM chain: interleaved pulses at four receivers → deinterleave → pulse TDOAs → positions",
                 x=0.06, ha="left", fontsize=14, weight="bold", color=INK)
    return fig


BEFORE, AFTER = "#7f7f7f", "#d62728"


def plot_calibration(before: ChainResult, after: ChainResult):
    """What a calibration emitter buys: clock offsets, ellipse sizes, one fix up close, and accuracy against dwell."""
    sc, cal = after.scene, after.calibration
    targets = [i for i in range(len(sc.emitters)) if i not in sc.calibration]
    fb = {f.truth: f for f in before.fixes}
    fa = {f.truth: f for f in after.fixes}
    both = [i for i in targets if i in fb and i in fa]
    fig = plt.figure(figsize=(13.5, 9.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.07, right=0.975, top=0.9, bottom=0.07, hspace=0.34, wspace=0.24)

    # (a) clock offsets
    ax = fig.add_subplot(gs[0, 0])
    rx = np.arange(1, len(cal.offsets_s))
    true = (sc.clock_s - sc.clock_s[0])[1:] * 1e9
    ax.axhline(0, color=INK2, lw=0.8)
    ax.errorbar(rx, cal.offsets_s[1:] * 1e9, yerr=2 * cal.sigma_s[1:] * 1e9, fmt="o", color=AFTER, ms=7, capsize=5, lw=1.6,
                label="estimated from the calibration emitter (±2σ)")
    ax.plot(rx, true, "D", color=INK, ms=7, mfc="white", mew=1.6, label="true (unknown to the receiver)")
    for r, t in zip(rx, true):
        ax.text(r + 0.08, t, f"{t:+.1f} ns", va="center", fontsize=8.5, color=INK)
    ax.set_xticks(rx)
    ax.set_xticklabels([f"receiver {r}" for r in rx])
    ax.set(xlim=(0.5, rx[-1] + 0.6), ylabel="clock offset against receiver 0 (ns)")
    pairs = ", ".join(f"{k} pulse pairs" for k in cal.n_pairs) or "no calibration emitter found"
    ax.set_title(f"Step 1: measure the clock offsets ({pairs})", fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="best")
    _style(ax)

    # (b) ellipse size per emitter
    ax = fig.add_subplot(gs[0, 1])
    y = np.arange(len(both))[::-1]
    h = 0.38
    for off, col, fixes, lab in ((h / 2, BEFORE, fb, "clock offsets unknown"), (-h / 2, AFTER, fa, "after calibration")):
        vals = [fixes[i].fix.summary()[0] for i in both]
        ax.barh(y + off, vals, h * 0.94, color=col, label=lab)
        for yy, v in zip(y + off, vals):
            ax.text(v * 1.06, yy, f"{v:.1f} m", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([sc.emitters[i].name for i in both], fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(right=ax.get_xlim()[1] * 2.2)
    ax.set_xlabel("95 % ellipse major semi-axis (m)")
    ax.set_title("Step 2: locate the other emitters with the offsets removed", fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="lower right")
    _style(ax)
    ax.grid(axis="y", visible=False)

    # (c) one fix up close
    ax = fig.add_subplot(gs[1, 0])
    centre = sc.receivers_en_km.mean(0)
    show = min(both, key=lambda i: np.linalg.norm(sc.emitters_en_km[i] - centre))
    lim = 0.0
    for fixes, col, lab in ((fb, BEFORE, "clock offsets unknown"), (fa, AFTER, "after calibration")):
        f = fixes[show]
        d = -f.fix.offset_en(sc.emitters_ecef[show])
        el = f.fix.ellipse()
        ax.plot(el[0] + d[0], el[1] + d[1], color=col, lw=1.8, label=f"{lab}: error {f.error_m:.1f} m")
        ax.plot(d[0], d[1], marker="x", ms=9, mew=2.2, color=col, ls="none")
        lim = max(lim, np.abs(el + d[:, None]).max())
    ax.plot(0, 0, marker="*", ms=15, color=INK, mec="white", ls="none", label="true position")
    ax.set(xlim=(-1.6 * lim, 1.6 * lim), ylim=(-1.6 * lim, 1.6 * lim), xlabel="east (m)", ylabel="north (m)")
    ax.set_title(f"\"{sc.emitters[show].name}\": fix (×) and 95 % ellipse, before and after", fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="upper right")
    _style(ax, equal=True)

    # (d) accuracy against dwell
    ax = fig.add_subplot(gs[1, 1])
    t, unc, with_cal, perfect = ellipse_vs_dwell(sc, show)
    ax.loglog(t, unc, color=BEFORE, lw=2, label=f"clock offsets unknown ({sc.sigma_clock_s * 1e9:.0f} ns): a floor")
    ax.loglog(t, with_cal, color=AFTER, lw=2, label="after calibration: no floor")
    ax.loglog(t, perfect, color=INK, lw=1.2, ls="--", label="perfect clocks")
    ax.axvline(sc.duration_s, color=INK2, lw=0.8, ls=":")
    ax.text(sc.duration_s * 1.12, ax.get_ylim()[1] * 0.62, "this run", fontsize=8.5, color=INK2)
    ax.set(xlabel="dwell time (s)", ylabel="95 % ellipse major semi-axis (m)")
    ax.set_title(f"\"{sc.emitters[show].name}\": with calibration, a longer dwell keeps paying", fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="lower left")
    _style(ax)

    fig.suptitle("Calibration emitter: an emitter at a known position measures the receivers' clock offsets",
                 x=0.07, ha="left", fontsize=14, weight="bold", color=INK)
    return fig
