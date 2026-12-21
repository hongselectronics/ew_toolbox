"""Worked scenes for the DRFM and interrupted-sampling jamming. Each ``run_*`` returns ``(lines, figs, data)``."""

from __future__ import annotations

import numpy as np

from . import core as D


def run_spurs(tone: float = 0.0137, n: int = 8192, plots: bool = True):
    """Spectra of a tone through phase DRFMs of 1 to 4 bits, against Pace's ``-20 log10 |1 + m 2^n|``."""
    x = np.exp(2j * np.pi * tone * np.arange(n))
    rows, spectra = [], {}
    for bits in (1, 2, 3, 4):
        f, s = D.spectrum_dbc(D.phase_quantise(x, bits))
        spectra[bits] = (f, s)
        expect = D.phase_spurs_dbc(bits, 4)
        worst_k = next(k for k in expect if k != -1) if bits > 1 else -1
        if bits == 1:                                                  # one bit: the image at -f is as strong as the tone
            worst_k = 3
        fk = ((worst_k * tone + 0.5) % 1) - 0.5
        i = int(np.argmin(np.abs(f - fk)))
        rows.append(dict(bits=bits, harmonic=worst_k, expect_db=expect[worst_k], measured_db=float(s[max(i - 3, 0):i + 4].max()),
                         snr_db=float(-10 * np.log10(np.mean(np.abs(D.phase_quantise(x, bits) - x) ** 2)))))
    lines = ["Phase DRFM on a tone: spurs at (1 + m 2^n) times its frequency, the k-th 20 log10|k| dB down (Pace, eq. 2.1)"]
    for r in rows:
        lines.append(f"  {r['bits']} bit{'s' if r['bits'] > 1 else ' '}: strongest spur harmonic {r['harmonic']:+d}, "
                     f"{r['expect_db']:.1f} dBc expected, {r['measured_db']:.1f} measured; signal over quantisation error {r['snr_db']:.1f} dB")
    lines.append("  (one bit also mirrors the tone at -f at full strength: a binary phase cannot tell up from down)")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey=True, layout="constrained")
        for a, bits in zip(ax.ravel(), (1, 2, 3, 4)):
            f, s = spectra[bits]
            a.plot(f, s, color="#1f5fa8", lw=0.8)
            for k, v in D.phase_spurs_dbc(bits, 4).items():
                a.plot(((k * tone + 0.5) % 1) - 0.5, v, "o", mfc="none", mec="#d2287a", ms=6)
            a.set_title(f"{bits}-bit phase DRFM", fontsize=10)
            a.set_ylim(-70, 3)
            a.grid(alpha=0.3)
        for a in ax[1]:
            a.set_xlabel("frequency (cycles per sample)")
        for a in ax[:, 0]:
            a.set_ylabel("dB re the tone")
        fig.suptitle("Spurs of a phase-quantised tone; circles: Pace's prediction", fontsize=11)
        figs["spurs"] = fig
    return lines, figs, dict(rows=rows)


def run_isrj(period_us: float = 5.0, width_us: float = 1.0, repeats: int = 1, snr_db: float = 5.0, js_db: float = 20.0,
             seed: int = 1, plots: bool = True):
    """A linear-FM radar, a target and an interrupted-sampling repeater on it; then the slices blanked."""
    rng = np.random.default_rng(seed)
    ch = D.Chirp()
    p = ch.samples()
    fs, n = ch.fs_hz, ch.n
    N, d0 = 6 * n, 2 * n
    Ts, tw = period_us * 1e-6, width_us * 1e-6
    echo = np.zeros(N, complex)
    echo[d0:d0 + n] = p * 10 ** (snr_db / 20)
    jam = np.zeros(N, complex)
    jam[d0:d0 + n] = D.isrj(p, fs, Ts, tw, repeats) * 10 ** ((snr_db + js_db) / 20)
    noise = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2)
    rx = echo + jam + noise
    ref = float(np.abs(D.matched_filter(echo, p)).max())
    db = lambda y: 20 * np.log10(np.abs(y) / ref + 1e-9)  # noqa: E731
    raw = db(D.matched_filter(rx, p))
    clean, keep = D.blank_slices(rx, fs)
    blanked = db(D.matched_filter(clean, p))
    echo_only = db(D.matched_filter(echo * keep, p))           # what blanking does to the echo by itself
    jam_only = db(D.matched_filter(jam * keep, p))
    rng_m = (np.arange(N) - d0) / fs * D.C / 2
    fts = D.false_targets(ch, Ts, tw, 3, repeats)
    at = lambda arr, delay: float(arr[d0 + int(round(delay * fs)) - 2:d0 + int(round(delay * fs)) + 3].max())  # noqa: E731
    strongest = max(fts, key=lambda q: q["db"] + (-99 if abs(q["delay_s"]) < 0.5 / fs else 0))
    lines = [f"Linear-FM pulse: {ch.bandwidth_hz / 1e6:g} MHz in {ch.width_s * 1e6:g} us ({ch.resolution_m:.0f} m); "
             f"repeater samples {width_us:g} us of every {period_us:g} us and sends it back {'once' if repeats == 1 else f'{repeats} times'}",
             f"  false targets every {1 / (ch.rate * Ts) * 1e6:.2f} us = {D.C / (2 * ch.rate * Ts):.0f} m; the strongest "
             f"{width_us:g} us ({width_us * 1e-6 * D.C / 2:.0f} m) behind the target, {-20 * np.log10(tw / Ts):.1f} dB below a full repeat",
             f"  echo {snr_db:g} dB over noise per sample, jamming {js_db:g} dB over the echo per sample:"]
    for q in fts:
        if q["repeat"] == 1:
            lines.append(f"    order {q['order']:+d}: {q['range_m'] + 0.0:+7.0f} m, expected {q['db'] + js_db:+6.1f} dB re the echo, "
                         f"measured {at(raw, q['delay_s']):+6.1f}" + ("  (on the echo itself)" if abs(q["delay_s"]) < 0.5 / fs else ""))
    lines += [f"  blanking where the envelope jumps keeps {keep[d0:d0 + n].mean() * 100:.0f} % of the pulse: the echo loses "
              f"{-at(echo_only, 0.0):.1f} dB",
              f"  at the strongest false target ({strongest['range_m']:+.0f} m): {at(raw, strongest['delay_s']):+.1f} dB before, "
              f"{at(blanked, strongest['delay_s']):+.1f} after; of that, the jamming left {at(jam_only, strongest['delay_s']):+.1f} "
              f"and the blanking's own comb on the echo {at(echo_only, strongest['delay_s']):+.1f}"]
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, layout="constrained")
        span = (rng_m > -900) & (rng_m < 1500)
        ax[0].plot(rng_m[span], raw[span], color="#d2287a", lw=1.2, label="received: echo and repeater")
        ax[0].plot(rng_m[span], db(D.matched_filter(echo, p))[span], color="#1f5fa8", lw=1, alpha=0.7, label="the echo alone")
        for q in fts:
            if q["repeat"] == 1:
                ax[0].plot(q["range_m"], q["db"] + js_db, "v", color="#e0a100", ms=7)
        ax[0].plot([], [], "v", color="#e0a100", label="predicted false targets")
        ax[1].plot(rng_m[span], blanked[span], color="#1f5fa8", lw=1.2, label="slices blanked")
        ax[1].plot(rng_m[span], echo_only[span], color="0.55", lw=0.9, label="blanking's effect on the echo alone")
        for a in ax:
            a.axvline(0, color="0.4", ls=":", lw=1)
            a.set_ylim(-45, max(12, js_db - 5))
            a.set_ylabel("dB re the echo")
            a.legend(fontsize=8, loc="upper right")
            a.grid(alpha=0.3)
        ax[1].set_xlabel("range from the target (m)")
        ax[0].set_title(f"Interrupted-sampling repeater: {width_us:g} us of every {period_us:g} us, J/S {js_db:g} dB", fontsize=10)
        ax[1].set_title("Blanking the repeater's slices: the false targets go, the echo pays for the gaps", fontsize=10)
        figs["isrj"] = fig
    return lines, figs, dict(raw=raw, blanked=blanked, echo_only=echo_only, jam_only=jam_only, range_m=rng_m, targets=fts,
                             keep=keep[d0:d0 + n].mean(), at=at)
