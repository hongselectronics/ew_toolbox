"""Figure for the channelized pulse detector."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .channelized import (
    ChannelizerConfig,
    channelize_uniform,
    detect_pulses_channelized,
)
from .detect import detect_pulses

INK, INK2 = "#191919", "#666666"
WIDE, CHAN = "#7f7f7f", "#d62728"


def find_overlap(truth, min_overlap_s: float = 1.5e-6, min_pw_s: float = 1.5e-6, min_sep_hz: float = 3e6):
    """Start and end time of the first pair of true pulses that overlap in time on well-separated carriers."""
    o = np.argsort(truth.toa)
    t0, t1, f = truth.toa[o], truth.toa[o] + truth.pw[o], truth.freq[o]
    for i in range(len(o) - 1):
        j = i + 1
        both_long = truth.pw[o][i] >= min_pw_s and truth.pw[o][j] >= min_pw_s
        if both_long and min(t1[i], t1[j]) - t0[j] >= min_overlap_s and abs(f[i] - f[j]) >= min_sep_hz:
            return float(t0[i]), float(max(t1[i], t1[j]))
    return None


def plot_channelized(iq, fs: float, window: tuple[float, float], truth=None, truth_offset_s: float = 0.0,
                     summary: dict | None = None, config: ChannelizerConfig | None = None):
    """One stretch of a capture seen by the wideband detector and by the channelized one, plus summary bars.

    ``summary`` maps a label (e.g. "8 emitters") to (wideband Pd, channelized Pd).
    """
    cfg = config or ChannelizerConfig()
    a, b = window
    pad = 4e-6
    i0, i1 = max(0, int((a - pad) * fs)), min(len(iq), int((b + pad) * fs))
    wide, _ = detect_pulses(iq, fs)
    chan, info = detect_pulses_channelized(iq, fs, channelizer=cfg)
    centers, y, fs_ch, delay = channelize_uniform(iq, fs, cfg)

    fig = plt.figure(figsize=(13.5, 7.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1], height_ratios=[1, 1.5], left=0.065, right=0.98, top=0.9,
                          bottom=0.13, hspace=0.32, wspace=0.2)
    us = 1e6
    ax = fig.add_subplot(gs[0, 0])
    t = np.arange(i0, i1) / fs
    p = 10 * np.log10(np.maximum(np.abs(iq[i0:i1]) ** 2, 1e-12))
    ax.plot((t - a) * us, p, color="#1f77b4", lw=0.8)
    top = p.max() + 3
    for k in np.flatnonzero((wide.toa < b + pad) & (wide.toa + wide.pw > a - pad)):
        ax.plot([(wide.toa[k] - a) * us, (wide.toa[k] + wide.pw[k] - a) * us], [top, top], color=INK, lw=3,
                solid_capstyle="butt")
        ax.text((wide.toa[k] + wide.pw[k] / 2 - a) * us, top + 1.5, f"one pulse, {wide.freq[k] / 1e6:+.2f} MHz",
                ha="center", fontsize=8.5, color=INK)
    ax.set(xlim=((-pad) * us, (b - a + pad) * us), ylim=(p.max() - 45, top + 7), ylabel="power (dBFS)")
    ax.set_title("One wideband channel: overlapping pulses come out as one", fontsize=10.5, loc="left")
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[1, 0], sharex=ax)
    j0, j1 = int((a - pad + delay) * fs_ch), int((b + pad + delay) * fs_ch)
    img = 10 * np.log10(np.maximum(np.abs(y[:, j0:j1]) ** 2, 1e-12))
    half = info.spacing_hz / 2e6
    ax.imshow(img, aspect="auto", origin="lower", cmap="Blues", vmin=img.max() - 45, vmax=img.max(),
              extent=[(j0 / fs_ch - delay - a) * us, (j1 / fs_ch - delay - a) * us, centers[0] / 1e6 - half,
                      centers[-1] / 1e6 + half], interpolation="nearest")
    raw, rch, fate = info.raw, info.raw_channel, info.raw_fate
    for k in np.flatnonzero((raw.toa < b + pad) & (raw.toa + raw.pw > a - pad) & (fate != 0)):
        ax.add_patch(Rectangle(((raw.toa[k] - a) * us, centers[rch[k]] / 1e6 - half * 0.86), raw.pw[k] * us, 1.72 * half,
                               fill=False, lw=1.0, ec=INK2, ls=":"))
    for k in np.flatnonzero((chan.toa < b + pad) & (chan.toa + chan.pw > a - pad)):       # at the measured carrier
        ax.add_patch(Rectangle(((chan.toa[k] - a) * us, chan.freq[k] / 1e6 - 0.55), chan.pw[k] * us, 1.1, fill=False,
                               lw=2.0, ec=CHAN))
        ax.text((chan.toa[k] + chan.pw[k] - a) * us + 0.25, chan.freq[k] / 1e6, f"{chan.freq[k] / 1e6:+.2f} MHz",
                color=CHAN, fontsize=8.5, va="center", weight="bold")
    if truth is not None:
        tt = truth.toa + truth_offset_s
        for k in np.flatnonzero((tt < b + pad) & (tt + truth.pw > a - pad)):
            ax.plot([(tt[k] - a) * us, (tt[k] + truth.pw[k] - a) * us], [truth.freq[k] / 1e6] * 2, color="#ff9f1c", lw=2.2)
        ax.plot([], [], color="#ff9f1c", lw=2.2, label="true pulse (time and carrier)")
    ax.plot([], [], color=CHAN, lw=2.0, label="detection kept (drawn at its measured carrier)")
    ax.plot([], [], color=INK2, lw=1.0, ls=":", label="dropped: the same pulse seen in another channel")
    for c in centers[:-1]:
        ax.axhline(c / 1e6 + half, color="white", lw=0.6)
    ax.set(xlabel="time (µs)", ylabel="frequency offset (MHz)")
    ax.set_title(f"{cfg.n_channels} channels of {info.spacing_hz / 1e6:g} MHz: each pulse is measured in its own",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=3, frameon=False)

    ax = fig.add_subplot(gs[:, 1])
    if summary:
        labels = list(summary)
        xpos = np.arange(len(labels))
        w = 0.38
        for off, col, name, idx in ((-w / 2, WIDE, "one wideband channel", 0), (w / 2, CHAN, "channelized", 1)):
            vals = [100 * summary[k][idx] for k in labels]
            bars = ax.bar(xpos + off, vals, w * 0.94, color=col, label=name)
            for r, v in zip(bars, vals):
                ax.text(r.get_x() + r.get_width() / 2, v + 1, f"{v:.0f}", ha="center", fontsize=9, color=INK)
        ax.set_xticks(xpos)
        ax.set_xticklabels(labels)
        ax.set(ylim=(0, 124), yticks=[0, 20, 40, 60, 80, 100], ylabel="pulses detected (%)")
        ax.set_title("Probability of detection", fontsize=10.5, loc="left")
        ax.legend(fontsize=8.5, loc="upper left", framealpha=0.95)
        ax.grid(alpha=0.3, axis="y")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    else:
        ax.axis("off")
    fig.suptitle("Channelized pulse detection: separating pulses that overlap in time", x=0.065, ha="left", fontsize=14,
                 weight="bold", color=INK)
    return fig
