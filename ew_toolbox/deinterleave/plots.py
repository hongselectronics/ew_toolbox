"""Figures for PDW streams, deinterleaving diagnostics and benchmark results."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .algorithms import DeinterleaveConfig, difference_histogram, histogram_threshold, pri_transform
from .benchmark import SWEEPS, summarize
from .pdw import PDWs

_METHOD_LABEL = {"cdif": "CDIF", "sdif": "SDIF", "pri_transform": "PRI transform"}
_METHOD_COLOR = {"cdif": "#1f77b4", "sdif": "#d62728", "pri_transform": "#2ca02c"}
# Hollow, larger CDIF markers stay visible where CDIF and SDIF coincide
_METHOD_MARKER = {"cdif": dict(marker="o", ms=8, mfc="none", mew=1.5),
                  "sdif": dict(marker="s", ms=4),
                  "pri_transform": dict(marker="^", ms=5)}
_METRIC_LABEL = {
    "recovery": "Emitter recovery (F1 ≥ 0.8)",
    "pulse_accuracy": "Pulse accuracy",
    "ari": "Adjusted Rand index",
    "pri_rel_err": "PRI relative error",
    "runtime_s": "Runtime (s)",
}


# tab10 without its grey (index 7), which would look like "unassigned"
_CLUSTER_COLORS = [plt.get_cmap("tab10")(i) for i in (0, 1, 2, 3, 4, 5, 6, 8, 9)]


def _label_colors(labels: np.ndarray):
    k = len(_CLUSTER_COLORS)
    return [_CLUSTER_COLORS[int(l) % k] if l >= 0 else (0.6, 0.6, 0.6, 0.5) for l in labels]


def plot_pdws(pdws: PDWs, labels: np.ndarray | None = None, title: str = "PDW stream",
              freq_scale: float = 1e9, freq_label: str = "Frequency (GHz)"):
    """Three panels: frequency vs TOA, PW vs TOA, and successive delta-TOA vs TOA."""
    lab = pdws.label if labels is None else labels
    col = _label_colors(lab)
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True, constrained_layout=True)
    t_ms = pdws.toa * 1e3
    ax[0].scatter(t_ms, pdws.freq / freq_scale, c=col, s=6)
    ax[0].set_ylabel(freq_label)
    ax[1].scatter(t_ms, pdws.pw * 1e6, c=col, s=6)
    ax[1].set_ylabel("Pulse width (µs)")
    ax[1].set_yscale("log")
    if len(pdws) > 1:
        ax[2].scatter(t_ms[1:], np.diff(pdws.toa) * 1e6, c=col[1:], s=6)
    ax[2].set_ylabel("ΔTOA to previous (µs)")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("Time of arrival (ms)")
    ax[0].set_title(f"{title} — {len(pdws)} pulses (grey = spurious/unassigned)")
    return fig


def plot_difference_histograms(pdws: PDWs, levels: int = 4, cfg: DeinterleaveConfig | None = None, max_pri_s: float | None = None):
    """SDIF-style difference histograms with the detection threshold, one panel per level."""
    cfg = cfg or DeinterleaveConfig()
    toa = np.sort(pdws.toa)
    fig, axes = plt.subplots(levels, 1, figsize=(9, 2.2 * levels), sharex=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    x_max = 0.0
    for c, ax in enumerate(axes, start=1):
        centers, counts = difference_histogram(toa, c, cfg)
        thr = histogram_threshold(centers, toa.size, c, cfg)
        nz = np.nonzero(counts)[0]
        if nz.size:
            x_max = max(x_max, centers[nz[-1]])
        ax.plot(centers * 1e6, counts, lw=0.8, color="#333333", label=f"level {c}")
        ax.plot(centers * 1e6, thr, lw=1.2, color="#d62728", ls="--", label="threshold")
        ax.set_ylabel("Count")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
    axes[-1].set_xlabel("TOA difference (µs)")
    axes[-1].set_xlim(0, (max_pri_s or 1.1 * x_max or cfg.max_pri_s) * 1e6)
    axes[0].set_title("Sequential difference histograms (integrated over the PRI window)")
    return fig


def plot_pri_transform(pdws: PDWs, cfg: DeinterleaveConfig | None = None, max_pri_s: float | None = None):
    cfg = cfg or DeinterleaveConfig()
    centers, mag, cnt, _ = pri_transform(np.sort(pdws.toa), cfg)
    fig, ax = plt.subplots(figsize=(9, 3.2), constrained_layout=True)
    ax.plot(centers * 1e6, cnt, lw=0.7, color="#bbbbbb", label="pair count C(τ) (plain histogram)")
    ax.plot(centers * 1e6, mag, lw=0.9, color="#2ca02c", label="|D(τ)| PRI transform")
    ax.set_xlabel("PRI (µs)")
    ax.set_ylabel("Magnitude")
    if max_pri_s:
        ax.set_xlim(0, max_pri_s * 1e6)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("PRI transform: sub-harmonics suppressed relative to the pair histogram")
    return fig


def plot_benchmark(rows: list[dict], sweep: str, metrics: tuple[str, ...] = ("recovery", "pulse_accuracy")):
    """One panel per metric; solid = presort, dashed = no presort; band = ±1 std."""
    axis_label = SWEEPS[sweep][0] if sweep in SWEEPS else sweep
    sub = [r for r in rows if r["sweep"] == sweep]
    n_trials = len({r["trial"] for r in sub})
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, metric in zip(axes, metrics):
        for (method, presort), (x, m, s) in summarize(sub, metric).items():
            color = _METHOD_COLOR.get(method, "k")
            ls = "-" if presort else "--"
            name = f"{_METHOD_LABEL.get(method, method)}{' + presort' if presort else ''}"
            ax.plot(x, m, ls, color=color, label=name, lw=1.6 if presort else 1.1,
                    **_METHOD_MARKER.get(method, dict(marker="o", ms=4)))
            if presort:  # spread bands only for the presort curves, to limit clutter
                lo, hi = m - s, m + s
                if metric in ("recovery", "pulse_accuracy", "ari"):
                    lo, hi = np.clip(lo, 0, 1), np.clip(hi, 0, 1)
                ax.fill_between(x, lo, hi, color=color, alpha=0.07, lw=0)
        ax.set_xlabel(axis_label)
        ax.set_ylabel(_METRIC_LABEL.get(metric, metric))
        if metric in ("recovery", "pulse_accuracy", "ari"):
            ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Deinterleaving benchmark — sweep: {sweep} ({n_trials} random scenarios per point; "
                 f"solid = presort, dashed = none; band = ±1σ)", fontsize=10)
    return fig
