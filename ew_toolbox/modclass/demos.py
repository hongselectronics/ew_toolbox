"""Worked scenes for modulation classification. Each ``run_*`` returns ``(lines, figs, data)``."""

from __future__ import annotations

import numpy as np

from . import core as M

COLORS = dict(zip(M.NAMES, ("#1f5fa8", "#e08a1e", "#2a9d6f", "#7a4fb5", "#d2287a", "#8c6d1f")))


def run_classify(n_symbols: int = 1024, snr_db: float = 10.0, trials: int = 200, seed: int = 1, plots: bool = True):
    """Estimates in the (|C40|, C42) plane, accuracy against SNR for three record lengths, a confusion matrix, and a
    residual carrier offset with and without its removal."""
    rng = np.random.default_rng(seed)
    clouds = {}
    for n in M.NAMES:
        pts = []
        for _ in range(trials):
            c = M.cumulants(M.symbols(n, n_symbols, snr_db, rng=rng), 10 ** (-snr_db / 10))
            pts.append((abs(c["c40"]), c["c42"]))
        clouds[n] = np.array(pts)
    snrs = np.arange(-4.0, 21.0, 2.0)
    lengths = (256, 1024, 4096)
    acc = {N: np.array([np.diag(M.confusion(s, N, trials // 2, rng=rng)).mean() for s in snrs]) for N in lengths}
    conf = M.confusion(5.0, n_symbols, trials, rng=rng)
    off = {corr: np.diag(M.confusion(snr_db, n_symbols, trials // 2, rng=rng, freq_offset=0.01, correct_offset=corr))
           for corr in (False, True)}

    def snr_for(y, level=0.9):
        i = np.where(y >= level)[0]
        return float(snrs[i[0]]) if i.size else np.nan

    lines = ["Modulation classification from fourth-order cumulants (Swami and Sadler), symbols at one sample each, "
             "unknown carrier phase, noise power known"]
    lines.append("  theory |C40|, C42: " + "; ".join(f"{n} {abs(t[0]):.3f}, {t[1]:.3f}" for n, t in M.THEORY.items()))
    for N in lengths:
        lines.append(f"  {N:5d} symbols: 90 % right over the six from {snr_for(acc[N]):.0f} dB; "
                     f"at 20 dB {acc[N][-1] * 100:.0f} %")
    lines.append(f"  at 5 dB, {n_symbols} symbols: " + ", ".join(f"{n} {conf[i, i] * 100:.0f} %" for i, n in enumerate(M.NAMES)))
    lines.append(f"  16-QAM against 64-QAM is the hard pair: their points are {np.hypot(*np.subtract(M.THEORY['16QAM'], M.THEORY['64QAM'])):.3f} apart")
    lines.append(f"  a carrier offset of 0.01 cycles a symbol at {snr_db:.0f} dB: right {off[False].mean() * 100:.0f} % as is (all read as 8-PSK), "
                 f"{off[True].mean() * 100:.0f} % after removing it from the 2nd- or 4th-power line "
                 f"(64-QAM {off[True][-1] * 100:.0f} %)")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained", gridspec_kw=dict(width_ratios=[1.1, 1.1, 1]))
        for n, pts in clouds.items():
            ax[0].plot(pts[:, 0], pts[:, 1], ".", ms=2, alpha=0.4, color=COLORS[n])
            t = M.THEORY[n]
            ax[0].plot(t[0], t[1], "o", mfc="white", mec=COLORS[n], ms=8, mew=2, label=n)
        ax[0].set_xlim(-0.1, 2.2)
        ax[0].set_ylim(-2.2, -0.45)
        ax[0].set_xlabel("|C40|")
        ax[0].set_ylabel("C42")
        ax[0].set_title(f"Estimates from {n_symbols} symbols at {snr_db:.0f} dB; rings: theory", fontsize=10)
        ax[0].legend(fontsize=7, loc="lower left")
        ax[0].grid(alpha=0.3)
        for N, ls in zip(lengths, (":", "-", "--")):
            ax[1].plot(snrs, acc[N] * 100, ls, color="#1f5fa8", lw=1.5, label=f"{N} symbols")
        ax[1].set_xlabel("SNR (dB)")
        ax[1].set_ylabel("right, averaged over the six (%)")
        ax[1].set_title("Accuracy against SNR and record length", fontsize=10)
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
        im = ax[2].imshow(conf * 100, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(M.NAMES)):
            for j in range(len(M.NAMES)):
                if conf[i, j] > 0.005:
                    ax[2].text(j, i, f"{conf[i, j] * 100:.0f}", ha="center", va="center", fontsize=8,
                               color="white" if conf[i, j] > 0.6 else "black")
        ax[2].set_xticks(range(len(M.NAMES)), M.NAMES, rotation=45, fontsize=8)
        ax[2].set_yticks(range(len(M.NAMES)), M.NAMES, fontsize=8)
        ax[2].set_xlabel("classified as")
        ax[2].set_ylabel("sent")
        ax[2].set_title(f"At 5 dB, {n_symbols} symbols (%)", fontsize=10)
        fig.colorbar(im, ax=ax[2], shrink=0.8)
        figs["modclass"] = fig
    return lines, figs, dict(clouds=clouds, snrs=snrs, accuracy=acc, confusion=conf, offset=off)
