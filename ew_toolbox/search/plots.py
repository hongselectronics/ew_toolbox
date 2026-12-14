"""Summary figure for the search receiver."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from .channel import CTCSS_TONES
from .pipeline import SearchResult

INK, INK2 = "#191919", "#666666"


def plot_search(res: SearchResult, truth=None, lockouts=None, slice_s: float | None = None, threshold_db: float = 6.0):
    """Waterfall with detections, one PSD slice with floor and threshold, and CTCSS tone power over time."""
    d = res.detection
    fig = plt.figure(figsize=(13.5, 9.5), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], left=0.06, right=0.98, top=0.93, bottom=0.07, hspace=0.28,
                          wspace=0.2)
    ax = fig.add_subplot(gs[0, :])
    nfr, nb = d.p_db.shape
    step, tstep = max(1, nb // 1024), max(1, nfr // 1500)        # a screen cannot show more than this
    img = d.p_db[: nfr // tstep * tstep: tstep, : nb // step * step]
    img = img.reshape(img.shape[0], -1, step).max(2).T           # keep the peak of each group so carriers stay visible
    ax.imshow(img, aspect="auto", origin="lower", cmap="viridis", interpolation="nearest",
              extent=[d.times[0], d.times[-1], d.freqs[0] / 1e3, d.freqs[-1] / 1e3],
              vmin=np.percentile(img, 5), vmax=np.percentile(img, 99.9))
    for lk in lockouts or []:
        ax.axhspan(lk.f1 / 1e3, lk.f2 / 1e3, color="white", alpha=0.12, lw=0)
        ax.text(d.times[-1], lk.f2 / 1e3, f" lockout: {lk.mode} ", color="white", fontsize=7.5, ha="right", va="bottom")
    for s in truth or []:
        ax.plot([s.t1, s.t2], [s.fc_hz / 1e3] * 2, color="#7fd3ff", lw=1.2, ls="--")
        ax.text(max(s.t1, d.times[0]) + 0.02, s.fc_hz / 1e3 + 18, s.name, color="#7fd3ff", fontsize=10, weight="bold")
    kept = {id(e) for e in res.events}
    for e in d.events:
        col = "#9e9e9e" if id(e) not in kept else ("#ff9f1c" if e.priority == 0 else "#ff3b30")
        pad = max(e.bw, 6e3)                         # draw narrow signals with a visible box
        ax.add_patch(Rectangle((e.t1, (e.fc - pad / 2) / 1e3), e.t2 - e.t1, pad / 1e3, fill=False, lw=1.6, ec=col))
    for col, lab in (("#ff3b30", "detected"), ("#ff9f1c", "detected, deprioritized"), ("#9e9e9e", "discarded by lockout"),
                     ("#7fd3ff", "truth")):
        ax.plot([], [], color=col, lw=1.6, ls="--" if lab == "truth" else "-", label=lab)
    ax.legend(fontsize=8, loc="upper left", ncol=4, framealpha=0.85)
    ax.set(xlabel="time (s)", ylabel="offset (kHz)", xlim=(d.times[0], d.times[-1]))
    ax.set_title(f"Averaged spectrum over time (RBW {d.rbw_hz:.0f} Hz) with detected events", fontsize=10.5, loc="left")

    ax = fig.add_subplot(gs[1, 0])
    if slice_s is None:                                  # the busiest frame shows the floor under the most signal
        skip = min(30, len(d.times) - 1)                 # the average is still settling before that
        hot = [int((d.p_db[j] > d.floor_db[j] + threshold_db).sum()) for j in range(skip, len(d.times))]
        k = skip + int(np.argmax(hot))
    else:
        k = min(int(np.searchsorted(d.times, slice_s)), len(d.times) - 1)
    ax.plot(d.freqs / 1e3, d.p_db[k], color="#1f77b4", lw=0.6, label="averaged PSD")
    ax.plot(d.freqs / 1e3, d.floor_db[k], color=INK, lw=1.4, label="estimated noise floor")
    ax.plot(d.freqs / 1e3, d.floor_db[k] + threshold_db, color="#d62728", lw=1.2, ls="--",
            label=f"threshold (+{threshold_db:g} dB)")
    ax.set(xlabel="offset (kHz)", ylabel="PSD (dB)")
    ax.set_title(f"One look at t = {d.times[k]:.2f} s: the floor ignores the signals", fontsize=10.5, loc="left")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)

    sub = gs[1, 1].subgridspec(2, 1, hspace=0.8)
    ax = fig.add_subplot(sub[0])
    locked = [(i, c) for i, c in res.ctcss.items() if c.tone_hz is not None]
    for n, (i, c) in enumerate(locked[:3]):
        col = ["#1f77b4", "#d62728", "#2ca02c"][n]
        mean_db = c.power_db.mean(0) - c.power_db.mean(0).max()
        ax.vlines(CTCSS_TONES + (n - 0.5) * 0.8, -60, mean_db, color=col, lw=1.6,
                  label=f"event at {res.events[i].fc / 1e3:.0f} kHz: {c.tone_hz:.1f} Hz")
    ax.set(xlabel="CTCSS tone (Hz)", ylabel="power (dB)", ylim=(-60, 30), yticks=[-60, -40, -20, 0])
    ax.set_title("After FM demodulation: power at each of the 50 standard tones", fontsize=10.5, loc="left")
    if locked:
        ax.legend(fontsize=8, loc="upper right", ncol=3)
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(sub[1])
    flips = [(i, c) for i, c in locked if c.reverse_burst_s is not None and i in res.audio]
    if flips:
        i, c = flips[0]
        t0, audio, fs_a = res.audio[i]
        t = t0 + np.arange(len(audio)) / fs_a
        k = max(3, int(fs_a / 15))
        box = np.ones(k) / k
        z = np.convolve(np.convolve(audio * np.exp(-2j * np.pi * c.tone_hz * (t - t0)), box, "same"), box, "same")
        sel = (t > c.reverse_burst_s - 1.0) & (t < res.events[i].t2 - 0.02)
        sel &= np.abs(z) > 0.5 * np.median(np.abs(z))            # the phase means nothing once the tone is gone
        ph = np.degrees(np.unwrap(np.angle(z[sel])))
        ax.plot(t[sel], ph - ph[0], color="#1f77b4", lw=1.4)
        ax.axvline(c.reverse_burst_s, color="#d62728", ls="--", lw=1.2)
        ax.set(xlabel="time (s)", ylabel="tone phase (deg)")
        ax.set_title(f"Event at {res.events[i].fc / 1e3:.0f} kHz: the tone's phase flips 180° before key-up ends "
                     f"(reverse burst)", fontsize=10.5, loc="left")
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "no reverse burst found", ha="center", va="center", color=INK2)
        ax.axis("off")
    fig.suptitle("Wideband search receiver: detect, lock out, lease a channel, demodulate", x=0.06, ha="left",
                 fontsize=14, weight="bold", color=INK)
    return fig


def plot_sensitivity(snr_db, curves: dict, thresholds_db, measured_pfa, alpha: float = 0.2, bins_tested: int = 0):
    """Detection probability against carrier level, and false alarms against threshold (measured and gamma law)."""
    from .spectrum import pfa_ema, pfa_gamma

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor="white")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.13, wspace=0.24)
    for (label, pd), col in zip(curves.items(), ("#1f77b4", "#d62728")):
        a1.plot(snr_db, 100 * np.asarray(pd), "-o", color=col, lw=2, ms=4.5, label=label)
    a1.set(xlabel="carrier-to-noise ratio in one resolution bandwidth (dB)", ylabel="key-ups detected (%)",
           ylim=(-4, 104))
    a1.set_title("Sensitivity: 1 s unmodulated key-ups at random frequencies", fontsize=10.5, loc="left")
    a1.legend(fontsize=9, loc="lower right", title="a run must span")
    a1.grid(alpha=0.3)

    k_formula = int(round((2 - alpha) / alpha))
    t = np.linspace(min(thresholds_db), max(thresholds_db), 21)
    a2.semilogy(t, [pfa_gamma(v, k_formula) for v in t], color=INK2, ls="--", lw=1.6,
                label=f"gamma law, K = {k_formula} (same variance)")
    a2.semilogy(t, [pfa_ema(v, alpha) for v in t], color=INK, lw=1.6, label="exact law for an exponential average")
    m = np.asarray(measured_pfa, float)
    ok = m * max(bins_tested, 1) >= 10 if bins_tested else m > 0     # leave out points that rest on a few counts
    a2.semilogy(np.asarray(thresholds_db)[ok], m[ok], "o", color="#d62728", ms=6, label="measured on noise")
    a2.set(xlabel="threshold above the estimated floor (dB)", ylabel="false-alarm probability per bin")
    note = f" ({bins_tested / 1e6:.0f} million bin-looks)" if bins_tested else ""
    a2.set_title("False alarms: heavier tail than the gamma law" + note, fontsize=10.5, loc="left")
    a2.legend(fontsize=9, loc="lower left")
    a2.grid(alpha=0.3, which="both")
    fig.suptitle("Search receiver: measured sensitivity and false-alarm rate", x=0.07, ha="left", fontsize=13.5,
                 weight="bold", color=INK)
    return fig
