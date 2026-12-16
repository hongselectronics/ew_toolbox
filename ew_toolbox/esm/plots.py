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


def plot_scanloc(res, emitter: int | None = None):
    """Scan-timing geolocation: what the receivers see, the arcs and hyperbolas on the map, one fix up close,
    and the accuracy to expect anywhere on the map. ``res`` is a :class:`ew_toolbox.esm.scanloc.ScanResult`."""
    from ..geoloc.observables import TDOA, ScanAngle, Stacked
    from ..geoloc.solver import gdop_map, wrap_angle
    from .scanloc import passage_sigma_s

    sc = res.scene
    fixes = sorted(res.fixes, key=lambda f: f.truth)
    show = next((f for f in fixes if f.truth == emitter), fixes[0])
    em = sc.emitters[show.truth]
    col = COLS[show.truth % len(COLS)]
    rot = show.rotation
    sites = sc.receivers_ecef
    fig = plt.figure(figsize=(13.5, 10.8), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.065, right=0.975, top=0.9, bottom=0.06, hspace=0.3, wspace=0.22)

    # (a) what two receivers see: the shorter way round between the two passages
    ax = fig.add_subplot(gs[0, 0])
    ref, other = rot.receivers[0], rot.receivers[1]
    lag = float(rot.first_s[1] - rot.first_s[0])                   # receiver `other` after receiver `ref`
    first, second, gap = (ref, other, lag) if lag <= rot.period_s / 2 else (other, ref, rot.period_s - lag)
    t0 = rot.first_s[0 if first == ref else 1]
    t0 += rot.period_s * np.ceil((0.5 * rot.period_s - t0) / rot.period_s)
    lo, hi = t0 - 0.45 * gap, t0 + 1.45 * gap
    for r, c in ((first, INK), (second, col)):
        s = res.streams[r]
        m = (s.label == show.truth) & (s.toa > lo) & (s.toa < hi)
        ax.plot((s.toa[m] - t0) * 1e3, s.amp[m], ".", ms=3.5, color=c, label=f"receiver {r}", rasterized=True)
    for t, c in ((0.0, INK), (gap, col)):
        ax.axvline(t * 1e3, color=c, lw=1.0, ls="--")
    for level, text in ((sc.receiver.saturation_db, "saturation"), (sc.receiver.sensitivity_db, "sensitivity")):
        if level is not None:
            ax.axhline(level, color=INK2, lw=0.8, ls=":")
            ax.text((hi - t0) * 1e3, level + 0.8, text + " ", ha="right", fontsize=8, color=INK2)
    top = sc.receiver.saturation_db if sc.receiver.saturation_db is not None else float(res.streams[ref].amp.max())
    y = top - 0.22 * (top - sc.receiver.sensitivity_db)
    ax.annotate("", (gap * 1e3, y), (0.0, y), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.0))
    ax.text(0.5 * gap * 1e3, y + 1.0, f"{gap * 1e3:.2f} ms of a {rot.period_s:.3f} s turn = {360 * gap / rot.period_s:.2f}°",
            ha="center", fontsize=9, color=INK)
    ax.set(xlim=((lo - t0) * 1e3, (hi - t0) * 1e3), xlabel=f"time after the beam passes receiver {first} (ms)",
           ylabel="pulse amplitude (dB)")
    ax.set_title(f"\"{em.name}\": the beam sweeps past one receiver, then the other", fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="lower center", markerscale=2.5, ncol=2)
    _style(ax)

    # (b) map: one arc per scan angle, one hyperbola per TDOA
    ax = fig.add_subplot(gs[0, 1])
    pts = np.vstack([sc.receivers_en_km, sc.emitters_en_km])
    c0, half = 0.5 * (pts.max(0) + pts.min(0)) - np.array([0.0, 3.0]), 0.5 * np.ptp(pts, axis=0).max() + 11.0
    ge, gn = np.linspace(c0[0] - half, c0[0] + half, 321), np.linspace(c0[1] - half, c0[1] + half, 321)
    G = sc.frame.ground(*np.meshgrid(ge, gn))
    for f in fixes:
        c = COLS[f.truth % len(COLS)]
        scan = ScanAngle(sites[f.receivers], f.rotation.period_s, clockwise=f.clockwise)
        d = wrap_angle(scan.model(G) - f.rotation.angles_rad)
        for k in range(d.shape[-1]):
            ax.contour(ge, gn, np.where(np.abs(d[..., k]) < 1.0, d[..., k], np.nan), levels=[0.0], colors=[c], linewidths=1.3)
        if f.tdoa:
            td = TDOA(sites[[f.receivers[0], *f.tdoa_receivers]], 1e-9)
            dt = td.model(G) - np.array([q.tdoa_s for q in f.tdoa])
            for k in range(dt.shape[-1]):
                ax.contour(ge, gn, dt[..., k], levels=[0.0], colors=[c], linewidths=1.1, linestyles="--")
        te, tn = sc.frame.en_km(sc.emitter_ecef(f.truth, sc.duration_s / 2))
        fe, fn = sc.frame.en_km(f.fix.ecef)
        ax.plot(te, tn, marker="*", ms=15, color=c, mec="white", mew=0.8, ls="none", zorder=5)
        ax.plot(fe, fn, marker="x", ms=8, mew=2, color=INK, ls="none", zorder=6)
        ax.annotate(f"{sc.emitters[f.truth].name.split(':')[0]}: error {f.error_m:.0f} m", (te, tn), (9, 7),
                    textcoords="offset points", fontsize=8.5, color=c)
    ax.plot(*sc.receivers_en_km.T, marker="^", ms=10, color=INK, ls="none", zorder=6)
    for k, (e, n) in enumerate(sc.receivers_en_km):
        ax.annotate(f"rx{k}", (e, n), (-6, 9), textcoords="offset points", fontsize=8, color=INK2)
    ax.plot([], [], color=INK2, lw=1.3, label="arc: same scan angle")
    if any(f.tdoa for f in fixes):
        ax.plot([], [], color=INK2, lw=1.1, ls="--", label="hyperbola: same TDOA")
    ax.plot([], [], marker="*", ms=11, color=INK2, ls="none", label="truth")
    ax.plot([], [], marker="x", ms=7, mew=2, color=INK, ls="none", label="fix")
    ax.set(xlim=(ge[0], ge[-1]), ylim=(gn[0], gn[-1]), xlabel="east (km)", ylabel="north (km)")
    how = "an arc and a hyperbola" if any(f.tdoa for f in fixes) else "two arcs"
    ax.set_title(f"Each radar sits where {how} cross", fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    _style(ax, equal=True)

    # (c) one fix up close, with each measurement's one-sigma band
    ax = fig.add_subplot(gs[1, 0])
    x_true = sc.emitter_ecef(show.truth, sc.duration_s / 2)
    te, tn = sc.frame.en_km(x_true)
    maj = show.fix.summary()[0]
    lim = max(2.2 * maj, 1.6 * show.error_m, 20.0)
    g = np.linspace(-lim, lim, 161)
    L = sc.frame.ground(te + np.meshgrid(g, g)[0] / 1e3, tn + np.meshgrid(g, g)[1] / 1e3)
    scan = ScanAngle(sites[show.receivers], rot.period_s, clockwise=show.clockwise)
    d = wrap_angle(scan.model(L) - rot.angles_rad) / np.sqrt(np.diag(rot.cov))
    shades = [col, "#9467bd"]
    for k in range(d.shape[-1]):
        ax.contourf(g, g, d[..., k], levels=[-1, 1], colors=[shades[k % 2]], alpha=0.22)
        ax.contour(g, g, d[..., k], levels=[0.0], colors=[shades[k % 2]], linewidths=1.4)
    ax.plot([], [], color=col, lw=5, alpha=0.3, label="scan angle ± 1σ")
    if show.tdoa:
        td = TDOA(sites[[show.receivers[0], *show.tdoa_receivers]], 1e-9)
        sig = np.sqrt(np.array([q.var_s2 for q in show.tdoa]) + 2 * sc.sigma_clock_s ** 2)
        dt = (td.model(L) - np.array([q.tdoa_s for q in show.tdoa])) / sig
        for k in range(dt.shape[-1]):
            ax.contourf(g, g, dt[..., k], levels=[-1, 1], colors=[INK2], alpha=0.2)
            ax.contour(g, g, dt[..., k], levels=[0.0], colors=[INK2], linewidths=1.2, linestyles="--")
        ax.plot([], [], color=INK2, lw=5, alpha=0.3, label="TDOA ± 1σ (clock offsets included)")
    off = -show.fix.offset_en(x_true)
    el = show.fix.ellipse()
    ax.plot(el[0] + off[0], el[1] + off[1], color=INK, lw=1.8, label=f"95 % ellipse, {maj:.0f} × {show.fix.summary()[1]:.0f} m")
    ax.plot(off[0], off[1], marker="x", ms=10, mew=2.4, color=INK, ls="none", label=f"fix, {show.error_m:.0f} m from the truth")
    ax.plot(0, 0, marker="*", ms=17, color=col, mec="white", ls="none", label="truth")
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="east of the true position (m)", ylabel="north (m)")
    ax.set_title(f"\"{em.name}\" up close: the bands cross, and the ellipse is their overlap", fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="upper right")
    _style(ax, equal=True)

    # (d) accuracy to expect across the map
    ax = fig.add_subplot(gs[1, 1])
    turns = max(min(rot.n_passages), 1)
    sig_ang = 2 * np.pi / rot.period_s * passage_sigma_s(em.beamwidth_deg, em.scan_period_s, em.mean_pri,
                                                         sc.receiver.amp_noise_db) / np.sqrt(turns)
    prob = ScanAngle(sites[show.receivers], rot.period_s, sig_ang, clockwise=show.clockwise)
    if show.tdoa:
        m = len(show.tdoa)
        prob = Stacked([TDOA(sites[[show.receivers[0], *show.tdoa_receivers]], 0.0,
                             cov=sc.sigma_clock_s ** 2 * (np.eye(m) + 1.0)), prob])
    gk, semi = gdop_map(prob, sc.frame, half_km=float(half + abs(c0).max()), n=141)
    levels = [10, 20, 50, 100, 200, 500, 1000, 3000]
    clocks = f"{sc.sigma_clock_s * 1e9:.0f} ns" if sc.sigma_clock_s < 1e-6 else f"{sc.sigma_clock_s * 1e6:g} µs"
    cs = ax.contourf(gk, gk, np.clip(semi, levels[0], levels[-1]), levels=levels, cmap="Blues", norm=None,
                     extend="max")
    ln = ax.contour(gk, gk, semi, levels=levels[1:-1], colors=[INK2], linewidths=0.6)
    ax.clabel(ln, fmt="%d m", fontsize=7.5)
    ax.plot(*sc.receivers_en_km.T, marker="^", ms=10, color=INK, ls="none", zorder=6)
    for f in fixes:
        e, n = sc.frame.en_km(sc.emitter_ecef(f.truth, sc.duration_s / 2))
        ax.plot(e, n, marker="*", ms=13, color=COLS[f.truth % len(COLS)], mec="white", ls="none", zorder=6)
    ax.set(xlim=(ge[0], ge[-1]), ylim=(gn[0], gn[-1]), xlabel="east (km)", ylabel="north (km)")
    ax.set_title(f"Predicted 95 % ellipse major semi-axis for a radar like {em.name.split(':')[0]}, placed anywhere\n"
                 f"({turns} turns, {sc.receiver.amp_noise_db:.0f} dB amplitude noise, {clocks} clocks, steady rotation)",
                 fontsize=10.5, loc="left")
    fig.colorbar(cs, ax=ax, shrink=0.85, pad=0.02).set_label("metres", fontsize=8.5)
    _style(ax, equal=True)

    n_rx = len(sc.receivers_en_km)
    what = "scan timing + pulse TDOA" if any(f.tdoa for f in fixes) else "scan timing alone"
    fig.suptitle(f"Locating rotating radars from {n_rx} receivers: {what}", x=0.065, ha="left", fontsize=14,
                 weight="bold", color=INK)
    return fig


def _zero_contour(ax, x, y, z) -> list[np.ndarray]:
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


def animate_scanloc(res, out_path, emitter: int | None = None, fps: int = 12, dpi: int = 80) -> int:
    """Animated GIF of scan-timing geolocation for one emitter: the beam sweeps past two receivers, the time
    between the two passages becomes an angle, the angle becomes an arc on the map, the pulses' time difference
    adds a hyperbola, and the two cross at the fix. ``res`` is a :class:`ew_toolbox.esm.scanloc.ScanResult`.
    Returns the number of frames written.
    """
    from matplotlib.animation import FuncAnimation, PillowWriter

    from ..geoloc.observables import TDOA, ScanAngle
    from ..geoloc.solver import wrap_angle

    sc = res.scene
    fixes = sorted(res.fixes, key=lambda f: f.truth)
    show = next((f for f in fixes if f.truth == emitter), fixes[0])
    em = sc.emitters[show.truth]
    col = COLS[show.truth % len(COLS)]
    rot = show.rotation
    ref, other = rot.receivers[0], rot.receivers[1]
    period, angle = rot.period_s, float(rot.angles_rad[0])
    first, second, gap = (ref, other, angle) if angle <= np.pi else (other, ref, 2 * np.pi - angle)
    lag = gap / (2 * np.pi) * period                               # beam travel time, the shorter way round
    rx = sc.receivers_en_km
    te, tn = sc.frame.en_km(sc.emitter_ecef(show.truth, sc.duration_s / 2))
    fe, fn = sc.frame.en_km(show.fix.ecef)
    sense = 1.0 if show.clockwise else -1.0
    az_first = np.degrees(np.arctan2(rx[first, 0] - te, rx[first, 1] - tn))    # azimuth from the radar, from north

    pts = np.vstack([rx[[ref, other]], [[te, tn]]])
    centre = 0.5 * (pts.max(0) + pts.min(0))
    half = 0.5 * np.ptp(pts, axis=0).max() + 9.0
    ge, gn = np.linspace(centre[0] - half, centre[0] + half, 281), np.linspace(centre[1] - half, centre[1] + half, 281)
    grid = sc.frame.ground(*np.meshgrid(ge, gn))
    sites = sc.receivers_ecef

    fig, ax = plt.subplots(figsize=(6.6, 6.4), facecolor="white")
    d = wrap_angle(ScanAngle(sites[[ref, other]], period, clockwise=show.clockwise).model(grid)[..., 0] - angle)
    arc = [ax.plot(v[:, 0], v[:, 1], color=col, lw=1.8, alpha=0.0)[0]
           for v in _zero_contour(ax, ge, gn, np.where(np.abs(d) < 1.0, d, np.nan))]
    hyp = []
    if show.tdoa:
        k = show.tdoa_receivers[0]
        dt = TDOA(sites[[show.receivers[0], k]], 1e-9).model(grid)[..., 0] - show.tdoa[0].tdoa_s
        hyp = [ax.plot(v[:, 0], v[:, 1], color=INK, lw=1.3, ls="--", alpha=0.0)[0] for v in _zero_contour(ax, ge, gn, dt)]
    ax.plot(rx[[ref, other], 0], rx[[ref, other], 1], "s", color=INK, ms=7, zorder=5)
    for r, name in ((first, "receiver 1"), (second, "receiver 2")):
        ax.text(rx[r, 0], rx[r, 1] - 0.045 * 2 * half, name, ha="center", va="top", fontsize=8, color=INK)
    ax.plot([te], [tn], "o", color=col, ms=6, zorder=5)
    ax.text(te + 0.05 * half, tn + 0.14 * half, "rotating radar\n(position unknown)", ha="left", va="bottom",
            fontsize=8, color=col)
    beam, = ax.plot([], [], color=col, lw=2.2, alpha=0.75, solid_capstyle="round")
    flash = [ax.plot([rx[r, 0]], [rx[r, 1]], "o", ms=22, mfc="none", mec=col, mew=2.0, alpha=0.0)[0]
             for r in (first, second)]
    rays = [ax.plot([te, rx[r, 0]], [tn, rx[r, 1]], color=col, lw=0.9, ls=":", alpha=0.0)[0] for r in (first, second)]
    fix, = ax.plot([fe], [fn], "x", color=INK, ms=11, mew=2.2, alpha=0.0, zorder=6)
    major, minor, _ = show.fix.summary(0.95)
    caption = ax.text(0.02, 0.98, "", transform=ax.transAxes, ha="left", va="top", fontsize=9.5, color=INK,
                      bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=3.0))
    ax.set_xlim(ge[0], ge[-1])
    ax.set_ylim(gn[0], gn[-1])
    ax.set_xlabel("east (km)")
    ax.set_ylabel("north (km)")
    ax.set_title(f"Locating a rotating radar from when its beam passes two receivers ({em.name.split(':')[0]})",
                 fontsize=9.5, loc="left", color=INK)
    _style(ax, equal=True)
    fig.tight_layout()

    n_sweep, n_fade, n_hold = 54, 12, 26
    lead = 0.12 * period
    sweep_t = np.linspace(-lead, lag + 0.1 * period, n_sweep)     # time since the beam passed the first receiver
    total = n_sweep + (3 if hyp else 2) * n_fade + n_hold
    reach = 2.9 * half
    error = float(np.hypot(fe - te, fn - tn) * 1e3)

    def update(i):
        t = sweep_t[min(i, n_sweep - 1)]
        az = np.radians(az_first + sense * 360.0 * t / period)
        beam.set_data([te, te + reach * np.sin(az)], [tn, tn + reach * np.cos(az)])
        beam.set_alpha(0.75 if i < n_sweep else 0.0)
        for j, t_hit in enumerate((0.0, lag)):
            since = t - t_hit
            flash[j].set_alpha(float(np.clip(1.0 - since / (0.06 * period), 0.0, 1.0)) if since >= 0 and i < n_sweep else 0.0)
            rays[j].set_alpha(0.9 if since >= 0 else 0.0)
        if t < 0:
            text = "The beam turns once every %.2f s" % period
        elif t < lag:
            text = "Beam passes receiver 1 ... %.0f ms" % (1e3 * t)
        else:
            text = ("Receiver 2 sees it %.0f ms later:\n360 deg x %.0f ms / %.2f s = %.1f deg of rotation"
                    % (1e3 * lag, 1e3 * lag, period, np.degrees(gap)))
        j = i - n_sweep
        fade = float(np.clip((j + 1) / n_fade, 0.0, 1.0)) if j >= 0 else 0.0
        for line in arc:
            line.set_alpha(fade)
        if j >= 0:
            text = "The radar is somewhere the two receivers\nappear %.1f deg apart: on this arc" % np.degrees(gap)
        j -= n_fade
        if hyp:
            for line in hyp:
                line.set_alpha(float(np.clip((j + 1) / n_fade, 0.0, 1.0)) if j >= 0 else 0.0)
            if j >= 0:
                text = ("Each pulse reaches the receivers %.2f us apart:\nthe radar is also on this hyperbola"
                        % abs(1e6 * show.tdoa[0].tdoa_s))
            j -= n_fade
        shown = float(np.clip((j + 1) / n_fade, 0.0, 1.0)) if j >= 0 else 0.0
        fix.set_alpha(shown)
        if j >= 0:
            text = ("Fix where they cross: %.0f m from the true position\n"
                    "(%d s of data; 95 %% ellipse semi-axes %.0f and %.0f m)"
                    % (error, round(sc.duration_s), major, minor))
        caption.set_text(text)
        return [beam]

    FuncAnimation(fig, update, frames=total, blit=False).save(out_path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return total

