"""Figures for the HF radar analyser: the list of signals heard, and one signal's analysis (one period folded, the
paths in delay and Doppler, and its pulse timing against an even clock)."""

from __future__ import annotations

import numpy as np

COLUMNS = ("#", "Middle MHz", "Width kHz", "Rate / s", "Period ms", "Pulse ms", "Sweep kHz/s", "Waveform", "SNR dB",
           "Heard", "Probable type")


def table_rows(signals: list) -> list:
    """The list's rows as text, one tuple per signal (see ``COLUMNS``)."""
    rows = []
    for s in signals:
        m = s.m
        rows.append((str(s.number), f"{m.centre_hz / 1e6:.4f}", f"{m.width_hz / 1e3:.1f}", f"{m.rate_hz:.4f}",
                     f"{m.period_s * 1e3:.4f}", f"{m.pulse_s * 1e3:.2f}",
                     f"{m.sweep_rate / 1e3:+.0f}" if m.kind in ("fmop", "fmcw") else "",
                     m.waveform, f"{m.snr_db:.0f}", str(s.heard), s.match.label))
    return rows


def table_text(signals: list) -> str:
    rows = [COLUMNS] + table_rows(signals)
    w = [max(len(r[i]) for r in rows) for i in range(len(COLUMNS))]
    return "\n".join("  ".join(c.rjust(w[i]) if i < 7 or i == 8 or i == 9 else c.ljust(w[i]) for i, c in enumerate(r))
                     for r in rows)


def plot_signal(sig, title: str | None = None):
    """One signal's analysis, laid out like the analyser's lower half: text on the left; one period folded, the
    paths, and the pulse timing on the right."""
    import matplotlib.pyplot as plt

    m = sig.m
    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1.2, 1.2], height_ratios=[1.25, 1], hspace=0.42, wspace=0.3,
                          left=0.015, right=0.95, top=0.86, bottom=0.08)
    fig.suptitle(title or f"#{sig.number}  {sig.match.label}:  {m.waveform},  {m.rate_hz:.4f} a second", x=0.02,
                 ha="left", fontsize=13, fontweight="bold")
    tx = fig.add_subplot(gs[:, 0])
    tx.axis("off")
    lines = [f"Radar           #{sig.number}  {sig.match.label}"] + m.lines()
    if sig.match.radar is not None:
        lines += ["", f"Why: {sig.match.why}"]
    tx.text(0, 1, "\n".join(lines), family="monospace", fontsize=7.2, va="top", ha="left", transform=tx.transAxes)

    a1 = fig.add_subplot(gs[0, 1])
    if m.folded is not None:
        F = m.folded - np.percentile(m.folded, 50)
        lead = int(round(0.05 * F.shape[0]))                 # a little of the gap before the pulse
        F = np.roll(F, lead, axis=0)
        T = m.period_s * 1e3
        a1.imshow(F.T, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=max(6.0, np.percentile(F, 99.7)),
                  extent=[-0.05 * T, 0.95 * T, m.folded_f[0] / 1e3, m.folded_f[-1] / 1e3], interpolation="bilinear")
    a1.set_title("One period, averaged over the recording", fontsize=10, loc="left")
    a1.set_xlabel("ms")
    a1.set_ylabel("kHz")
    a1.ticklabel_format(axis="y", useOffset=False)

    a2 = fig.add_subplot(gs[0, 2])
    if m.dd_map is not None:
        # zoom to the paths: Doppler a few times their spread (at least 2 Hz), delay from 2 ms before to 3 ms after
        spread = max([abs(p.doppler_hz) for p in m.paths] + [0.0])
        lim = float(min(np.max(np.abs(m.dd_doppler_hz)), max(2.0, 4 * spread)))
        last = max([p.delay_s for p in m.paths] + [0.0]) - (m.paths[[p.gain_db for p in m.paths].index(0.0)].delay_s
                                                          if m.paths and 0.0 in [p.gain_db for p in m.paths] else 0.0)
        d = m.dd_delay_s * 1e3
        a2.pcolormesh(d, m.dd_doppler_hz, m.dd_map, cmap="turbo", vmin=-35, vmax=0, shading="auto")
        a2.set_ylim(-lim, lim)
        a2.set_xlim(max(d[0], -2.0), min(d[-1], max(4.0, last * 1e3 + 3.0)))
        sec = a2.secondary_xaxis("top", functions=(lambda ms: ms * 299.792458, lambda km: km / 299.792458))
        sec.set_xlabel("km more path", fontsize=8)
        sec.tick_params(labelsize=8)
        a2.set_title("Paths: Doppler against delay", fontsize=10, loc="left", pad=30)
    else:
        a2.text(0.5, 0.5, "paths need a known waveform\n(this one is coded)", ha="center", va="center",
                transform=a2.transAxes)
        a2.set_title("Paths", fontsize=10, loc="left")
    a2.set_xlabel("ms after the strongest path")
    a2.set_ylabel("Doppler Hz")

    a3 = fig.add_subplot(gs[1, 1:])
    if len(m.timing_t):
        a3.plot(m.timing_t, m.timing_res_s * 1e6, ".", ms=3, color="#e0a800", label="early (-) or late against an even clock")
        a3.set_ylabel("us")
        lim = np.percentile(np.abs(m.timing_res_s * 1e6), 98) * 1.3 + 1
        a3.set_ylim(-lim, lim)
        b = a3.twinx()
        b.plot(m.timing_t, m.timing_db, lw=0.8, color="#3a7bd5", label="strength")
        b.set_ylabel("dB")
        a3.legend(loc="upper left", fontsize=8, frameon=False)
        b.legend(loc="upper right", fontsize=8, frameon=False)
    a3.set_xlabel("s")
    a3.set_title("Each period's strongest arrival", fontsize=10, loc="left")
    return fig


def plot_overview(signals: list, headline: str):
    """The list of signals as a table, with each one's frequency and when it was heard."""
    import matplotlib.pyplot as plt

    rows = table_rows(signals)
    h = 1.2 + 0.28 * max(1, len(rows))
    fig = plt.figure(figsize=(14, h + 2.4))
    fig.suptitle(headline, x=0.01, ha="left", fontsize=13, fontweight="bold")
    ax = fig.add_axes([0.01, 2.4 / (h + 2.4), 0.98, (h - 0.9) / (h + 2.4)])
    ax.axis("off")
    if rows:
        t = ax.table(cellText=rows, colLabels=COLUMNS, loc="upper left", cellLoc="left", colLoc="left")
        t.auto_set_font_size(False)
        t.set_fontsize(8)
        t.auto_set_column_width(list(range(len(COLUMNS))))
        t.scale(1, 1.25)
    tl = fig.add_axes([0.06, 0.12 * 2.4 / (h + 2.4) + 0.02, 0.9, 1.6 / (h + 2.4)])
    cmap = plt.get_cmap("tab10")
    for s in signals:
        for t0, f in s.history:
            tl.plot([t0, t0 + s.m.duration_s], [f / 1e6] * 2, lw=3, color=cmap((s.system - 1) % 10), solid_capstyle="butt")
            tl.annotate(f"#{s.number}", (t0 + s.m.duration_s, f / 1e6), fontsize=7, xytext=(3, 0),
                        textcoords="offset points", va="center")
    tl.set_xlabel("s")
    tl.set_ylabel("MHz")
    tl.set_title("When each was heard: one colour, probably one system", fontsize=9, loc="left")
    return fig
