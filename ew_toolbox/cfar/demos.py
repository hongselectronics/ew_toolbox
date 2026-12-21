"""Worked scenes for detection in sea clutter. Each ``run_*`` returns ``(lines, figs, data)``."""

from __future__ import annotations

import numpy as np

from . import _special as special
from . import core as F

SHAPES = (np.inf, 4.0, 1.0, 0.5)
COLORS = {"edt_tight": "#7aa6d6", "edt_loose": "#1f5fa8", "single": "#e08a1e", "sum": "#d2287a"}


def run_clutter(pfa: float = 1e-4, cells: int = 1_000_000, seed: int = 2, plots: bool = True):
    """False alarms of CA- and OS-CFAR in K clutter of four shapes, with the texture changing every cell or held
    over 1000 cells, against a threshold set from the K distribution itself."""
    rng = np.random.default_rng(seed)
    rows = []
    for nu in SHAPES:
        t = F.k_threshold(pfa, nu)
        for tc in (1, 1000):
            x = F.k_clutter(nu, cells, texture_cells=tc, rng=rng)
            rows.append(dict(shape=nu, texture=tc, ca=float(F.ca_cfar(x, 2, 16, pfa)[0].mean()),
                             os=float(F.os_cfar(x, 2, 16, pfa)[0].mean()), k=float(np.mean(x > t)), k_threshold=t))
    lines = [f"CFAR in K-distributed sea clutter, designed for Pfa {pfa:g} (32 training cells, 2 guard cells each side)"]
    for r in rows:
        name = "Gaussian" if np.isinf(r["shape"]) else f"K, shape {r['shape']:g}"
        lines.append(f"  {name:14s} texture over {r['texture']:4d} cell{'s' if r['texture'] > 1 else ' '}: CA {r['ca']:.1e}, "
                     f"OS {r['os']:.1e}, K-law threshold ({10 * np.log10(r['k_threshold']):.1f} dB over the mean) {r['k']:.1e}")
    lines.append("  spikes that change from cell to cell defeat the averaging; a sea whose texture changes slowly is followed "
                 "by the training cells")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
        t = np.logspace(-1, 2, 400)
        for nu, col in zip(SHAPES, ("0.2", "#1f5fa8", "#2a9d6f", "#d2287a")):
            ax[0].semilogy(10 * np.log10(t), F.k_pfa(t, nu), color=col, lw=1.3,
                           label="exponential (Gaussian)" if np.isinf(nu) else f"K, shape {nu:g}")
        ax[0].axhline(pfa, color="0.5", ls=":", lw=0.8)
        ax[0].set_ylim(1e-7, 1)
        ax[0].set_xlabel("threshold over the mean clutter power (dB)")
        ax[0].set_ylabel("probability of exceeding")
        ax[0].set_title("Spikier sea needs a higher threshold for the same false alarms", fontsize=10)
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3, which="both")
        labels = ["Gaussian" if np.isinf(nu) else f"K {nu:g}" for nu in SHAPES]
        xs = np.arange(len(SHAPES))
        for k, (tc, ls) in enumerate(((1, "-"), (1000, "--"))):
            sel = [r for r in rows if r["texture"] == tc]
            ax[1].semilogy(xs, [r["ca"] for r in sel], "o" + ls, color="#1f5fa8", label=f"CA, texture over {tc}")
            ax[1].semilogy(xs, [r["os"] for r in sel], "s" + ls, color="#e08a1e", label=f"OS, texture over {tc}")
        ax[1].semilogy(xs, [r["k"] for r in rows if r["texture"] == 1], "^-", color="#2a9d6f", label="K-law threshold")
        ax[1].axhline(pfa, color="0.3", ls=":", lw=1, label="design")
        ax[1].set_xticks(xs, labels)
        ax[1].set_ylabel("measured false-alarm rate")
        ax[1].set_title("Measured false alarms against the design", fontsize=10)
        ax[1].legend(fontsize=7, ncol=2)
        ax[1].grid(alpha=0.3, which="both")
        figs["clutter"] = fig
    return lines, figs, dict(rows=rows)


def run_edt(L: int = 64, pfa: float = 1e-6, trials: int = 2000, seed: int = 3, clutter: F.GGD | None = None,
            fractions=(1.0, 0.25, 1 / 16), snrs_db=None, plots: bool = True):
    """A weak ship trace along ``L`` pulses in one range cell: the extended double threshold against one threshold
    per cell and against summing the whole window, at the same false-alarm rate per range cell."""
    rng = np.random.default_rng(seed)
    g = F.GGD(2.0, 1.0, 1.0) if clutter is None else clutter
    snrs = np.arange(-3.0, 13.5, 1.5) if snrs_db is None else np.asarray(snrs_db, float)
    p_c = float(np.mean(g.sample(400_000, rng) ** 2))
    tight, loose = F.EDT.design(g, L, pfa, 5e-3), F.EDT.design(g, L, pfa, 0.2)
    t_single = g.threshold(1 - (1 - pfa) ** (1.0 / L))
    t_sum = special.gammainccinv(L * g.kappa, pfa)
    # the false-alarm rate of the double threshold, at a looser design so it can be counted
    check = F.EDT.design(g, L, 1e-4, 5e-3)
    fa = sum(int(check.detect(g.sample((L, 50_000), rng)).sum()) for _ in range(10)) / 500_000
    curves = {}
    for frac in fractions:
        n = max(1, int(round(frac * L)))
        out = {k: [] for k in ("edt_tight", "edt_loose", "single", "sum")}
        for snr in snrs:
            amp = np.sqrt(p_c * 10 ** (snr / 10))
            c = g.sample((L, trials), rng) * np.exp(2j * np.pi * rng.uniform(size=(L, trials)))
            c[:n] += amp * np.exp(2j * np.pi * rng.uniform(size=(1, trials)))
            a = np.abs(c)
            out["edt_tight"].append(float(tight.detect(a).mean()))
            out["edt_loose"].append(float(loose.detect(a).mean()))
            out["single"].append(float((a.max(axis=0) > t_single).mean()))
            out["sum"].append(float((g.to_gamma(a).sum(axis=0) > t_sum).mean()))
        curves[n] = {k: np.array(v) for k, v in out.items()}

    def snr_at(pd, y):
        i = np.where(y >= pd)[0]
        if not i.size:
            return np.nan
        j = i[0]
        if j == 0:
            return float(snrs[0])
        return float(np.interp(pd, [y[j - 1], y[j]], [snrs[j - 1], snrs[j]]))

    lines = [f"A ship trace in one range cell of {L} pulses, clutter amplitude {g}, Pfa {pfa:g} per range cell",
             f"  the double threshold's false-alarm rate, designed for 1e-4: measured {fa:.2e}",
             "  signal-to-clutter per pulse needed for Pd 0.5:"]
    for n, cv in curves.items():
        lines.append(f"    trace on {n:2d} of {L} pulses: double threshold {snr_at(0.5, cv['edt_tight']):5.1f} dB (Pfa1 0.005), "
                     f"{snr_at(0.5, cv['edt_loose']):5.1f} dB (Pfa1 0.2); one threshold per cell {snr_at(0.5, cv['single']):5.1f}; "
                     f"whole-window sum {snr_at(0.5, cv['sum']):5.1f}")
    lines.append("  when the trace fills the window, summing every cell wins; the double threshold wins when the trace is short")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, len(curves), figsize=(4.3 * len(curves), 4.2), sharey=True, layout="constrained")
        names = {"edt_tight": "double threshold, Pfa1 0.005", "edt_loose": "double threshold, Pfa1 0.2",
                 "single": "one threshold per cell", "sum": "sum of the window"}
        for a, (n, cv) in zip(np.atleast_1d(ax), curves.items()):
            for k, y in cv.items():
                a.plot(snrs, y, "o-", ms=3, lw=1.2, color=COLORS[k], label=names[k])
            a.set_title(f"trace on {n} of {L} pulses", fontsize=10)
            a.set_xlabel("signal to clutter per pulse (dB)")
            a.grid(alpha=0.3)
        np.atleast_1d(ax)[0].set_ylabel("probability of detection")
        np.atleast_1d(ax)[0].legend(fontsize=7, loc="upper left")
        fig.suptitle(f"Detecting a weak ship trace at Pfa {pfa:g} per range cell", fontsize=11)
        figs["edt"] = fig
    return lines, figs, dict(curves=curves, snrs=snrs, measured_pfa=fa)
