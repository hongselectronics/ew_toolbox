"""Figures for PDW streams, deinterleaving diagnostics and benchmark results."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .algorithms import (
    DeinterleaveConfig,
    difference_histogram,
    histogram_threshold,
    pri_transform,
)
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


# ---------------------------------------------------------------------------
# Streaming deinterleaver
# ---------------------------------------------------------------------------

def plot_stream(pdws: PDWs, result, title: str = "Streaming deinterleaver", names: dict | None = None):
    """Bearing vs time and frequency vs bearing, coloured by intercept; declarations marked."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True, facecolor="white")
    un = result.labels < 0
    ax[0].plot(pdws.toa[un], pdws.aoa[un], ".", color="0.8", ms=1.5, label="unassigned")
    ax[1].plot(pdws.aoa[un], pdws.freq[un] / 1e9, ".", color="0.8", ms=1.5)
    for k, it in enumerate(result.intercepts):
        c = _CLUSTER_COLORS[k % len(_CLUSTER_COLORS)]
        lab = (names or {}).get(it.id, f"#{it.id}")
        ax[0].plot(pdws.toa[it.indices], pdws.aoa[it.indices], ".", color=c, ms=2, label=lab)
        ax[0].plot(it.declared_at, pdws.aoa[it.indices[0]], marker="v", color=c, mec="k", mew=0.6, ms=7, ls="none")
        ax[1].plot(pdws.aoa[it.indices], pdws.freq[it.indices] / 1e9, ".", color=c, ms=2)
    ax[0].set(xlabel="time (s)", ylabel="bearing (deg)", ylim=(0, 360))
    ax[0].set_title(f"{title}: bearing vs time (▼ = declared)", fontsize=10, loc="left")
    ax[0].legend(markerscale=5, fontsize=7.5, ncol=4, loc="upper right")
    ax[1].set(xlabel="bearing (deg)", ylabel="frequency (GHz)", xlim=(0, 360))
    ax[1].set_title("frequency vs bearing", fontsize=10, loc="left")
    for a in ax:
        a.grid(alpha=0.3)
    return fig


def animate_stream(pdws: PDWs, out_path, config=None, frame_s: float = 0.025, emitter_names=None,
                   fps: int = 10, dpi: int = 80) -> int:
    """Animated GIF of the streaming deinterleaver at work: pulses arrive in time order and are fed to
    :class:`ew_toolbox.deinterleave.streaming.StreamingDeinterleaver` one by one, and every ``frame_s`` seconds of
    the recording the picture shows what it holds at that moment. Pulses are grey until their cluster is declared
    and then take its colour; clusters that merge take one colour. With truth labels in ``pdws`` and
    ``emitter_names`` (one per true emitter), each cluster is tagged with the emitter most of its pulses come
    from. Returns the number of frames written.
    """
    from ..gif import animate_figure
    from .streaming import StreamConfig, StreamingDeinterleaver

    cfg = config or StreamConfig()
    if not pdws.has_aoa and cfg.aoa_mode != "none":
        cfg = StreamConfig(**{**cfg.__dict__, "aoa_mode": "none"})
    order = np.argsort(pdws.toa, kind="stable")
    toa, freq, pw, aoa = (np.asarray(a)[order] for a in (pdws.toa, pdws.freq, pdws.pw, pdws.aoa))
    t0, t1 = float(toa[0]), float(toa[-1])
    edges = np.arange(t0 + frame_s, t1 + frame_s, frame_s)
    sd = StreamingDeinterleaver(cfg)
    snaps, fed = [], 0
    for edge in edges:                               # what the deinterleaver holds at the end of each frame
        while fed < toa.size and toa[fed] <= edge:
            sd.push(float(toa[fed]), float(freq[fed]), float(pw[fed]), float(aoa[fed]))
            fed += 1
        snaps.append((fed, {c.id: (np.asarray(c.idx, dtype=int), c.declared_at) for c in sd.clusters()}))
    ids = sorted({cid for _, held in snaps for cid in held})
    colour = {cid: _CLUSTER_COLORS[k % len(_CLUSTER_COLORS)] for k, cid in enumerate(ids)}

    fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.6), facecolor="white",
                           gridspec_kw=dict(left=0.07, right=0.985, top=0.8, bottom=0.12, wspace=0.2))
    grey = [a.plot([], [], ".", color="0.78", ms=1.5)[0] for a in ax]
    dots = {cid: [ax[0].plot([], [], ".", color=colour[cid], ms=2.2)[0],
                  ax[1].plot([], [], ".", color=colour[cid], ms=2.2)[0]] for cid in ids}
    flags = {cid: ax[0].plot([], [], marker="v", color=colour[cid], mec="k", mew=0.6, ms=7, ls="none")[0]
             for cid in ids}
    ink = "#191919"
    tags = {cid: ax[1].text(0, 0, "", fontsize=7.5, color=ink, ha="left", va="center") for cid in ids}
    now = ax[0].axvline(t0, color=ink, lw=0.9)
    truth = np.asarray(pdws.label)[order] if emitter_names is not None and (pdws.label >= 0).any() else None

    def tag(cid: int, idx: np.ndarray) -> str:
        if truth is None:
            return f"#{cid}"
        values, counts = np.unique(truth[idx], return_counts=True)
        k = int(values[np.argmax(counts)])
        return emitter_names[k] if 0 <= k < len(emitter_names) else "false alarms"

    ax[0].set(xlabel="time (s)", ylabel="bearing (deg)", xlim=(t0, t1), ylim=(0, 360))
    ax[0].set_title("Bearing against time (▼ = emitter declared)", fontsize=9.5, loc="left", color=ink)
    ax[1].set(xlabel="bearing (deg)", ylabel="frequency (GHz)", xlim=(0, 360),
              ylim=(freq.min() / 1e9 - 0.05 * np.ptp(freq) / 1e9, freq.max() / 1e9 + 0.05 * np.ptp(freq) / 1e9))
    ax[1].set_title("Frequency against bearing", fontsize=9.5, loc="left", color=ink)
    for a in ax:
        a.grid(alpha=0.3)
        a.tick_params(labelsize=8)
    fig.text(0.012, 0.955, "Streaming deinterleaver: pulses sorted into emitters as they arrive", fontsize=11,
             color=ink, weight="bold", va="center")
    status = fig.text(0.012, 0.895, "", fontsize=9.5, color=ink, va="center")
    hold = int(round(1.5 * fps))

    def put(line, x, y) -> None:                     # only finite points: Matplotlib 3.7 cannot draw a line whose x is all NaN
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        line.set_data(x[ok], y[ok])

    def update(i: int) -> None:
        k = min(i, len(snaps) - 1)
        fed, held = snaps[k]
        taken = np.zeros(fed, dtype=bool)
        for cid in ids:
            idx, declared = held.get(cid, (np.zeros(0, dtype=int), None))
            taken[idx] = True
            put(dots[cid][0], toa[idx], aoa[idx])
            put(dots[cid][1], aoa[idx], freq[idx] / 1e9)
            if idx.size:
                put(flags[cid], [declared], [aoa[idx[0]]])
                last = idx[-min(idx.size, 20):]
                tags[cid].set_position((float(np.degrees(np.angle(np.exp(1j * np.radians(aoa[last])).mean())) % 360) + 6,
                                        float(np.median(freq[idx])) / 1e9))
                tags[cid].set_text(tag(cid, idx))
            else:
                flags[cid].set_data([], [])
                tags[cid].set_text("")
        loose = np.nonzero(~taken)[0]
        put(grey[0], toa[loose], aoa[loose])
        put(grey[1], aoa[loose], freq[loose] / 1e9)
        now.set_xdata([edges[k], edges[k]])
        status.set_text(f"{edges[k] - t0:.2f} s: {fed:,} pulses in, {len(held)} emitter{'s' if len(held) != 1 else ''} "
                        f"declared, {loose.size:,} pulses not assigned to one")

    frames = animate_figure(fig, update, len(snaps) + hold, out_path, fps, dpi)
    plt.close(fig)
    return frames


def plot_bearing_trackers(toa, aoa_meas, aoa_true, burst_s: float = 0.03, every_s: float = 0.5, config=None):
    """One moving emitter, three bearing estimators: every pulse (left) and short bursts (right)."""
    from .streaming import track_bearing, wrap_deg

    toa, aoa_meas, aoa_true = (np.asarray(x, float) for x in (toa, aoa_meas, aoa_true))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), constrained_layout=True, facecolor="white")
    burst = (toa % every_s) < burst_s
    out = {}
    for a, sel, ttl in ((ax[0], np.ones(toa.size, bool), "every pulse"),
                        (ax[1], burst, f"{burst_s * 1e3:.0f} ms bursts every {every_s:g} s (a scanning emitter)")):
        t, m, tr = toa[sel], aoa_meas[sel], aoa_true[sel]
        first = np.r_[True, np.diff(t) > 0.1]
        a.plot(t, wrap_deg(m), ".", color="0.75", ms=2.5, label="measurements")
        a.plot(toa, wrap_deg(aoa_true), "k", lw=1, label="truth")
        for mode, c in (("naive", "#d62728"), ("circular", "#ff7f0e"), ("kalman", "#2ca02c")):
            est = track_bearing(t, m, mode, config)
            err = np.abs(wrap_deg(est - tr))
            if sel.all():
                val = float(np.percentile(err, 95))
                lab = f"{mode}: 95th-percentile error {val:.1f}°"
            else:
                val = float(np.median(err[first][1:]))
                lab = f"{mode}: error at burst start {val:.1f}° (median)"
            out[(mode, bool(sel.all()))] = val
            a.plot(t, wrap_deg(est), color=c, lw=1.4, label=lab)
        a.set(xlabel="time (s)", ylabel="bearing (deg, signed)", ylim=(-200, 200))
        a.set_title(ttl, fontsize=10, loc="left")
        a.legend(fontsize=7.5, loc="lower right")
        a.grid(alpha=0.3)
    return fig, out


# ---------------------------------------------------------------------------
# ELINT emitter analysis
# ---------------------------------------------------------------------------

def plot_emitter_report(pdws: PDWs, reports, max_emitters: int = 8):
    """The analyst's view: interval vs time for each emitter (its PRI signature), plus the scan of the scanner."""
    reports = list(reports)[:max_emitters]
    scanner = next((r for r in reports if r.scan.kind == "scanning"), None)
    n = len(reports) + (1 if scanner is not None else 0)
    ncols = 3 if n > 4 else 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.1 * nrows), constrained_layout=True,
                             facecolor="white", squeeze=False)
    flat = list(axes.ravel())
    for k, (ax, r) in enumerate(zip(flat, reports)):
        t = pdws.toa[r.indices]
        d = np.diff(t) * 1e6
        c = _CLUSTER_COLORS[k % len(_CLUSTER_COLORS)]
        ax.plot(t[1:] * 1e3, d, ".", ms=2.5, color=c)
        top = 2.3 * np.median(d)
        ax.set_ylim(0, top)
        ax.set_xlabel("time (ms)", fontsize=8)
        ax.set_ylabel("interval to previous pulse (µs)", fontsize=8)
        ax.set_title(f"{r.freq_hz / 1e9:.2f} GHz: {r.pri.describe()}", fontsize=8.5, loc="left", wrap=True)
        if k == 0 and r.pri.missed_frac > 0.01:
            ax.text(0.99, 0.04, "points above the main band: a pulse was missed", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=7.5, color="0.35")
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    used = len(reports)
    if scanner is not None:
        ax = flat[used]
        used += 1
        t, a = pdws.toa[scanner.indices], pdws.amp[scanner.indices]
        ax.plot(t * 1e3, a, ".", ms=2.5, color="0.35")
        for tc in scanner.scan.centers_s:
            ax.axvline(tc * 1e3, color="#d62728", ls=":", lw=1)
        ax.set_xlabel("time (ms)", fontsize=8)
        ax.set_ylabel("amplitude (dB)", fontsize=8)
        ax.set_title(f"{scanner.freq_hz / 1e9:.2f} GHz: {scanner.scan.describe()}", fontsize=8.5, loc="left", wrap=True)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    for ax in flat[used:]:
        ax.axis("off")
    fig.suptitle("PRI signatures: what each emitter's pulse intervals do over time", x=0.01, ha="left",
                 fontsize=12, weight="bold")
    return fig
