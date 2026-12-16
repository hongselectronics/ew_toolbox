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


PRESET_STYLE = {"fft": (INK, "-", "FFT, Hann window, no quantization"),
                "fft-rect": (INK2, "--", "FFT, no window, no quantization"),
                "2bit-fft": ("#1f77b4", "-", "2-bit converter, exact kernel"),
                "tribit": ("#2ca02c", "-", "2-bit converter, 8-point kernel (tribit)"),
                "monobit": ("#d62728", "-", "2-bit converter, 4-point kernel (monobit)"),
                "limiter": ("#ff7f0e", "-", "1-bit converter, 4-point kernel")}


def monobit_example(fs: float = 20e6, weaker_db: float = 8.0, snr_db: float = 30.0, seed: int = 4):
    """Two pulses on different carriers, the second ``weaker_db`` down and starting while the first is still on.

    Returns (iq, [(start s, end s, frequency Hz, level dB), ...]).
    """
    rng = np.random.default_rng(seed)
    n = int(round(110e-6 * fs))
    t = np.arange(n) / fs
    pulses = [(15e-6, 55e-6, 2.3e6, 0.0), (40e-6, 90e-6, -3.1e6, -weaker_db)]
    x = np.zeros(n, complex)
    for t0, t1, f, lev in pulses:
        x += 10 ** (lev / 20) * ((t >= t0) & (t < t1)) * np.exp(2j * np.pi * (f * t + rng.uniform()))
    sig = 10 ** (-snr_db / 20) / np.sqrt(2)
    return (x + sig * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64), pulses


def plot_monobit(nfft: int = 64, snr_db: float = 15.0, n_frames: int = 2000, fs: float = 20e6, table: dict | None = None):
    """Where a monobit receiver's dynamic range goes: spurs of one tone, the two-signal test, capacity, an example.

    ``table`` optionally maps preset name -> (Pd of pulses that stand alone, Pd of pulses that overlap another,
    unmatched fraction), drawn as an inset table in the last panel's title line.
    """
    from .monobit import (
        PRESETS,
        MonobitConfig,
        capacity_test,
        dynamic_range_db,
        frame_reports,
        frame_spectra,
        tone_spurs,
        two_signal_test,
    )

    fig = plt.figure(figsize=(13.5, 10.4), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.065, right=0.975, top=0.9, bottom=0.065, hspace=0.3, wspace=0.2)

    def style(ax):
        ax.grid(color="#e6e6e6", lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)

    # (a) one tone through a hard limiter and a four-point kernel
    ax = fig.add_subplot(gs[0, 0])
    tone = 3
    k = (np.arange(nfft) + nfft // 2) % nfft - nfft // 2
    for cfg, c, lab, w in ((MonobitConfig(nfft=nfft, adc_bits=0, kernel="exact"), INK2, "exact transform", 0.9),
                           (MonobitConfig(nfft=nfft, adc_bits=1, kernel="monobit"), PRESET_STYLE["limiter"][0],
                            "1-bit converter, 4-point kernel", 0.5)):
        order, lev = tone_spurs(cfg, tone)
        p = np.full(nfft, -60.0)
        p[order] = np.maximum(lev, -60.0)
        ax.bar(k, p + 60.0, bottom=-60.0, width=w, color=c, label=lab)
    for lev, text in ((-9.54, "1/3 of the tone: −9.5 dB"), (-13.98, "1/5: −14.0 dB")):
        ax.axhline(lev, color=INK, lw=0.8, ls=":")
        ax.text(nfft / 2 - 0.5, lev + 0.7, text, ha="right", fontsize=8.5, color=INK)
    for h, name, lev in ((-3, "third harmonic (−3f)", -9.54), (5, "fifth (5f)", -13.98)):
        b = (h * tone + nfft // 2) % nfft - nfft // 2
        ax.annotate(name, (b, lev + 0.4), (b - 4, -2.5), ha="center", fontsize=8.5, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax.set(xlim=(-nfft / 2 - 1, nfft / 2), ylim=(-60, 3), xlabel="bin", ylabel="response (dB below the tone)")
    ax.set_title(f"One tone in bin {tone}: a limiter and a square-wave kernel answer in other bins too",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="lower right", framealpha=1.0)
    style(ax)

    # (b) two signals: how much weaker may the second one be?
    ax = fig.add_subplot(gs[0, 1])
    ratios = np.arange(0.0, 25.0, 1.0)
    dr = {}
    for name in PRESETS:
        c, ls, lab = PRESET_STYLE[name]
        cfg = MonobitConfig.preset(name, nfft=nfft)
        dr[name] = dynamic_range_db(cfg, snr_db, ratios=ratios, n_frames=n_frames)
        ax.plot(ratios, 100 * two_signal_test(cfg, ratios, snr_db, n_frames), color=c, ls=ls, lw=2,
                label=f"{lab}: {dr[name]:.0f} dB" + ("+" if dr[name] >= ratios[-1] else ""))
    ax.axhline(90, color=INK2, lw=0.8, ls=":")
    ax.set_xticks(np.arange(0, 25, 4))
    ax.set(xlim=(0, 52), ylim=(0, 102), xlabel="second signal weaker than the first by (dB)",
           ylabel="both signals are the two strongest bins (%)")
    ax.set_title(f"Two signals at once: instantaneous dynamic range (where each curve crosses 90 %)\n"
                 f"{nfft}-point frames, random frequencies, noise {snr_db:.0f} dB below the stronger signal",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="upper right")
    style(ax)

    # (c) how many equal signals at once
    ax = fig.add_subplot(gs[1, 0])
    counts = (1, 2, 3, 4, 5, 6, 7, 8)
    for name in PRESETS:
        c, ls, lab = PRESET_STYLE[name]
        ax.plot(counts, 100 * capacity_test(MonobitConfig.preset(name, nfft=nfft), counts, snr_db, n_frames), color=c, ls=ls,
                lw=2, marker="o", ms=4, label=lab)
    ax.set(ylim=(0, 102), xlabel="signals present at once, all the same strength",
           ylabel="all of them among the strongest bins (%)")
    ax.set_title("Equal signals are the easy case: every receiver holds two, the monobit about four",
                 fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="lower left")
    style(ax)

    # (d) two overlapping pulses, frame by frame
    iq, pulses = monobit_example(fs)
    sub = gs[1, 1].subgridspec(2, 1, hspace=0.12)
    for row, name in enumerate(("fft", "monobit")):
        ax = fig.add_subplot(sub[row])
        cfg = MonobitConfig.preset(name, nfft=nfft)
        power, start = frame_spectra(iq - iq.mean(), cfg)
        bins, _, ok, _ = frame_reports(power, cfg)
        t = (start + nfft / 2) / fs * 1e6
        f = ((bins + nfft // 2) % nfft - nfft // 2) * fs / nfft / 1e6
        for t0, t1, fc, _ in pulses:
            ax.add_patch(Rectangle((t0 * 1e6, fc / 1e6 - 0.5), (t1 - t0) * 1e6, 1.0, fc="#dddddd", ec=INK2, lw=0.8))
        tt = np.repeat(t[:, None], ok.shape[1], axis=1)
        ax.plot(tt[ok], f[ok], ".", ms=3.5, color=PRESET_STYLE[name][0])
        ax.set(xlim=(0, len(iq) / fs * 1e6), ylim=(-fs / 2e6, fs / 2e6), ylabel="frequency (MHz)")
        ax.text(0.99, 0.06, PRESET_STYLE[name][2], transform=ax.transAxes, ha="right", fontsize=8.5,
                color=PRESET_STYLE[name][0])
        style(ax)
        if row == 0:
            ax.set_xticklabels([])
            ax.set_title(f"Two overlapping pulses, the second {-pulses[1][3]:.0f} dB weaker (grey bars): bins reported per frame",
                         fontsize=10.5, loc="left")
        else:
            ax.set_xlabel("time (µs)")
    fig.suptitle("Monobit receiver: a multiplier-free FFT, and what it costs in dynamic range", x=0.065, ha="left",
                 fontsize=14, weight="bold", color=INK)
    return fig, dr
