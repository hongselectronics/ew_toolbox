"""Figure for the ESM chain: map, PRI ambiguity, fixes with ellipses, and accuracy against pulses averaged."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..geoloc.geodesy import C
from .chain import ChainResult, ellipse_vs_pulses, toa_differences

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
