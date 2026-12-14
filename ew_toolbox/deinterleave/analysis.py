"""ELINT emitter analysis: PRI-type classification, antenna-scan analysis and the emitter report.

Deinterleaving says *which pulses belong together*. This module says *what the
emitter is doing*, from one emitter's pulses:

* :func:`classify_pri` names the PRI type and measures its parameters:

  ============  =====================================================================
  constant      one interval; PRI refined by a least-squares line through the TOAs
  jitter        one interval with random spread; mean and +/- fraction
  stagger       a short repeating pattern of intervals; the pattern and frame period
  dwell_switch  a few PRIs, each held for many pulses; the PRIs and the dwell length
  sliding       a PRI that ramps and resets; its limits and pulses per sweep
  ============  =====================================================================

  It works from the intervals between consecutive pulses. Stable types put the
  intervals on a few sharp *levels*; a missed pulse makes an interval that is the
  sum of two levels, which is recognized and set aside. What separates the
  types is the *order* of the intervals: a stagger changes level every pulse,
  dwell-and-switch holds a level for a run, a sliding PRI changes smoothly, and
  jitter has no memory.
* :func:`analyze_scan` finds main-beam illuminations in amplitude against time
  and returns the scan period and the beamwidth (illumination time / period x 360).
* :func:`emitter_report` runs the chain: cluster the stream on frequency, pulse
  width and bearing (:mod:`.streaming`), classify each cluster, and fall back to
  PRI deinterleaving for clusters that hold more than one emitter.

Clustering first matters. PRI-based deinterleavers break up dwell-and-switch
and sliding emitters, but their pulses share a frequency and a pulse width, so
a cluster keeps them whole and the classifier can read the pattern.

Reference: R. G. Wiley, *ELINT: The Interception and Analysis of Radar Signals*,
Artech House, 2006.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from .pdw import PDWs
from .scenario import Emitter, Receiver, Scenario

PRI_KINDS = ("constant", "jitter", "stagger", "dwell_switch", "sliding", "unknown")


# ---------------------------------------------------------------------------
# PRI type
# ---------------------------------------------------------------------------

@dataclass
class PRIAnalysis:
    kind: str                       # one of PRI_KINDS
    pri_s: float = float("nan")     # constant: fitted PRI; stagger: frame period; otherwise the mean interval
    values_s: list[float] = field(default_factory=list)  # stagger pattern, dwell PRIs, or [min, max] of a slide
    jitter_frac: float = float("nan")
    dwell_pulses: float = float("nan")   # pulses per dwell (dwell_switch) or per sweep (sliding)
    fit_rms_s: float = float("nan")      # constant: rms of the TOAs about t0 + n * PRI
    missed_frac: float = 0.0             # share of intervals that span at least one missed pulse
    n_intervals: int = 0

    def describe(self) -> str:
        us = 1e6
        if self.kind == "constant":
            return f"constant PRI {self.pri_s * us:.3f} us (fit rms {self.fit_rms_s * 1e9:.0f} ns)"
        if self.kind == "jitter":
            return f"jittered PRI {self.pri_s * us:.1f} us +/-{self.jitter_frac * 100:.1f}%"
        if self.kind == "stagger":
            pat = "/".join(f"{v * us:.0f}" for v in self.values_s)
            return f"{len(self.values_s)}-position stagger {pat} us (frame {self.pri_s * us:.1f} us)"
        if self.kind == "dwell_switch":
            pris = ", ".join(f"{v * us:.0f}" for v in self.values_s)
            return f"dwell & switch: PRIs {pris} us, about {self.dwell_pulses:.0f} pulses per dwell"
        if self.kind == "sliding":
            return (f"sliding PRI {self.values_s[0] * us:.0f} to {self.values_s[1] * us:.0f} us, "
                    f"about {self.dwell_pulses:.0f} pulses per sweep")
        return "irregular (too few pulses, or more than one emitter)"


def _levels(d: np.ndarray, level_tol: float, abs_tol: float, min_share: float):
    """Tight clusters of interval values: [(mean, count)], ascending."""
    ds = np.sort(d)
    cuts = np.nonzero(np.diff(ds) > np.maximum(level_tol * ds[:-1], abs_tol))[0] + 1
    out = []
    for g in np.split(ds, cuts):
        if g.size >= max(3, min_share * d.size) and (g[-1] - g[0]) <= max(3 * level_tol * g.mean(), 4 * abs_tol):
            out.append((float(g.mean()), int(g.size)))
    return out


def _is_sum(value: float, base: list[float], tol: float) -> bool:
    """True when ``value`` is a sum of 2-4 base intervals (a pulse train with missed pulses)."""
    for k in (2, 3, 4):
        for combo in itertools.combinations_with_replacement(base, k):
            if abs(sum(combo) - value) <= tol:
                return True
    return False


def _runs(labels: np.ndarray):
    """Runs of equal labels, ignoring -1 entries: [(label, first index, last index)]."""
    runs = []
    for i, lab in enumerate(labels):
        if lab < 0:
            continue
        if runs and runs[-1][0] == lab:
            runs[-1][2] = i
        else:
            runs.append([int(lab), i, i])
    return runs


def _stagger_pattern(labels: np.ndarray, n_levels: int, max_len: int = 16) -> list[int] | None:
    """Shortest repeating pattern of interval labels, read from stretches without missed pulses."""
    bad = np.nonzero(labels < 0)[0]
    segs = [s for s in np.split(labels, bad) if s.size]
    segs = [s[1:] if s[0] < 0 else s for s in segs]
    segs = [s for s in segs if s.size >= 2]
    if not segs:
        return None
    for length in range(n_levels, max_len + 1):
        agree = total = 0
        for s in segs:
            if s.size > length:
                agree += int(np.count_nonzero(s[length:] == s[:-length]))
                total += s.size - length
        if total >= 2 * length and agree >= 0.9 * total:
            long = max(segs, key=len)
            if long.size < length:
                return None
            pat = [int(x) for x in long[:length]]
            k = int(np.argmin(pat))                       # a stagger is cyclic: start at the shortest interval
            return pat[k:] + pat[:k]
    return None


def classify_pri(toa, toa_noise_s: float = 50e-9, level_tol: float = 0.003, min_intervals: int = 16) -> PRIAnalysis:
    """Classify the PRI type of one emitter's pulse train and measure its parameters."""
    t = np.sort(np.asarray(toa, dtype=float))
    d = np.diff(t)
    d = d[d > 0]
    n = d.size
    if n < min_intervals:
        return PRIAnalysis("unknown", n_intervals=n)
    abs_tol = 6.0 * toa_noise_s
    levels = _levels(d, level_tol, abs_tol, min_share=0.03)
    base: list[float] = []
    n_sum = 0
    for m, c in levels:
        if base and _is_sum(m, base, max(2 * level_tol * m, abs_tol)):
            n_sum += c
        else:
            base.append(m)
    lab = np.full(n, -1)
    for k, m in enumerate(base):
        lab[np.abs(d - m) <= max(2 * level_tol * m, abs_tol)] = k
    n_base = int(np.count_nonzero(lab >= 0))

    if base and len(base) <= 8 and n_base + n_sum >= 0.75 * n and n_base >= 0.5 * n:
        missed = 1.0 - n_base / n
        if len(base) == 1:
            p0 = float(d[lab == 0].mean())
            idx = np.round((t - t[0]) / p0)
            pri, t0 = np.polyfit(idx, t, 1)
            return PRIAnalysis("constant", float(pri), [float(pri)], fit_rms_s=float(np.std(t - (t0 + idx * pri))),
                               missed_frac=missed, n_intervals=n)
        runs = _runs(lab)
        mean_run = n_base / max(len(runs), 1)
        if mean_run >= 3.0:
            seen = list(dict.fromkeys(r[0] for r in runs))
            k0 = seen.index(min(seen))                    # switching order is cyclic: start at the shortest PRI
            seen = seen[k0:] + seen[:k0]
            # pulses in a dwell = its duration / its PRI (counts pulses that were missed, too)
            length = [(t[r[2] + 1] - t[r[1]]) / base[r[0]] for r in runs[1:-1]] or \
                     [(t[r[2] + 1] - t[r[1]]) / base[r[0]] for r in runs]
            return PRIAnalysis("dwell_switch", float(d[lab >= 0].mean()), [base[k] for k in seen],
                               dwell_pulses=float(np.round(np.median(length))), missed_frac=missed, n_intervals=n)
        pat = _stagger_pattern(lab, len(base))
        if pat is not None:
            vals = [base[k] for k in pat]
            return PRIAnalysis("stagger", float(sum(vals)), vals, missed_frac=missed, n_intervals=n)
        return PRIAnalysis("unknown", float(d[lab >= 0].mean()), sorted(base), missed_frac=missed, n_intervals=n)

    # No sharp levels: a jittered or a sliding PRI. Intervals that span a missed pulse sit above a
    # gap in the sorted values (singles end at PRI_max, doubles start at 2 PRI_min); cut at that gap.
    ds, med = np.sort(d), float(np.median(d))
    gaps = np.nonzero((ds[:-1] > 0.9 * med) & (ds[:-1] < 2.5 * med) & (ds[1:] > 1.10 * ds[:-1]))[0]
    single = d <= (ds[gaps[0]] if gaps.size else 1.6 * med)
    s = d[single]
    if s.size < min_intervals:
        return PRIAnalysis("unknown", n_intervals=n)
    missed = 1.0 - s.size / n
    mean = float(s.mean())
    lo, hi = np.percentile(s, [1, 99])
    pair = single[:-1] & single[1:]
    step = d[1:][pair] - d[:-1][pair]
    # A sliding PRI changes a little every pulse; jitter has no memory, so most of its steps are large.
    spread = float(np.subtract(*np.percentile(s, [95, 5])))
    smooth = np.abs(step) < 0.2 * spread
    if step.size >= 8 and smooth.mean() > 0.6:
        up = np.median(step[smooth]) > 0
        typical = float(np.median(np.abs(step[smooth])))
        per_sweep = float(np.round((hi - lo) / typical)) + 1 if typical > 0 else float("nan")
        return PRIAnalysis("sliding", mean, [float(lo), float(hi)] if up else [float(hi), float(lo)],
                           dwell_pulses=per_sweep, missed_frac=missed, n_intervals=n)
    jit = float((hi - lo) / 2 / mean)
    if jit > 0.3:
        return PRIAnalysis("unknown", mean, missed_frac=missed, n_intervals=n)
    return PRIAnalysis("jitter", mean, [mean], jitter_frac=jit, missed_frac=missed, n_intervals=n)


# ---------------------------------------------------------------------------
# Antenna scan
# ---------------------------------------------------------------------------

@dataclass
class ScanAnalysis:
    kind: str                          # "steady", "scanning" or "unknown"
    period_s: float = float("nan")
    illumination_s: float = float("nan")   # -3 dB width of a main-beam illumination
    beamwidth_deg: float = float("nan")    # illumination / period x 360 (assumes a circular scan)
    n_illuminations: int = 0
    depth_db: float = 0.0                  # amplitude range, peak to floor
    centers_s: list[float] = field(default_factory=list)

    def describe(self) -> str:
        if self.kind == "steady":
            return "steady (no scan modulation)"
        if self.kind != "scanning":
            return "scan not determined"
        if np.isnan(self.period_s):
            return f"scanning, {self.illumination_s * 1e3:.2f} ms illumination, period longer than the collection"
        return (f"scan period {self.period_s * 1e3:.1f} ms, illumination {self.illumination_s * 1e3:.2f} ms, "
                f"beamwidth about {self.beamwidth_deg:.1f} deg")


def analyze_scan(toa, amp_db, min_depth_db: float = 8.0, fit_db: float = 9.0) -> ScanAnalysis:
    """Scan period and beamwidth from amplitude against time.

    Main-beam illuminations are groups of pulses within 6 dB of the strongest. Each is fitted
    with a parabola in dB (a Gaussian beam), which gives its centre and -3 dB width through
    the amplitude noise.
    """
    order = np.argsort(toa)
    t, a = np.asarray(toa, float)[order], np.asarray(amp_db, float)[order]
    if t.size < 20:
        return ScanAnalysis("unknown")
    peak, floor = np.percentile(a, 99.5), np.percentile(a, 10)
    depth = float(peak - floor)
    if depth < min_depth_db:
        return ScanAnalysis("steady", depth_db=depth)
    main = np.nonzero(a > peak - 6.0)[0]
    gap = 20.0 * float(np.median(np.diff(t)))
    centers, widths = [], []
    for g in np.split(main, np.nonzero(np.diff(t[main]) > gap)[0] + 1):
        if g.size < 4:
            continue
        tc = float(np.sum(t[g] * 10 ** (a[g] / 10)) / np.sum(10 ** (a[g] / 10)))
        near = np.nonzero((np.abs(t - tc) < 3 * (t[g[-1]] - t[g[0]] + gap / 20)) & (a > a[g].max() - fit_db))[0]
        if near.size < 5:
            continue
        c2, c1, _ = np.polyfit(t[near] - tc, a[near], 2)
        if c2 >= 0:
            continue
        centre = tc - c1 / (2 * c2)
        if not (t[0] < centre < t[-1]):
            continue
        centers.append(float(centre))
        widths.append(float(2 * np.sqrt(3.0 / -c2)))
    if not centers:
        return ScanAnalysis("unknown", depth_db=depth)
    ill = float(np.median(widths))
    if len(centers) < 2:
        return ScanAnalysis("scanning", illumination_s=ill, n_illuminations=1, depth_db=depth, centers_s=centers)
    period = float(np.median(np.diff(centers)))
    return ScanAnalysis("scanning", period, ill, ill / period * 360.0, len(centers), depth, centers)


# ---------------------------------------------------------------------------
# Emitter report
# ---------------------------------------------------------------------------

@dataclass
class EmitterReport:
    indices: np.ndarray
    n_pulses: int
    t_first: float
    t_last: float
    freq_hz: float
    freq_spread_hz: float          # half the 5-95 % range (large for a frequency-agile emitter)
    pw_s: float
    amp_peak_db: float
    aoa_deg: float
    pri: PRIAnalysis
    scan: ScanAnalysis
    source: str = "cluster"        # "cluster" or "pri split"

    def line(self) -> str:
        aoa = f"{self.aoa_deg:5.0f}" if np.isfinite(self.aoa_deg) else "    -"
        return (f"{self.freq_hz / 1e9:7.3f} {self.pw_s * 1e6:6.2f} {aoa} {self.n_pulses:6d} "
                f"{self.pri.describe()}; {self.scan.describe()}")


def analyze_emitter(pdws: PDWs, indices, toa_noise_s: float = 50e-9, source: str = "cluster") -> EmitterReport:
    """PRI type, scan and summary parameters of the pulses ``indices`` (one emitter)."""
    idx = np.asarray(indices)
    idx = idx[np.argsort(pdws.toa[idx], kind="stable")]
    toa, f, aoa = pdws.toa[idx], pdws.freq[idx], pdws.aoa[idx]
    lo, hi = np.percentile(f, [5, 95])
    fin = np.isfinite(aoa)
    bearing = float("nan")
    if fin.any():
        r = np.radians(aoa[fin])
        bearing = float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360.0)
    return EmitterReport(idx, int(idx.size), float(toa[0]), float(toa[-1]), float(np.median(f)), float((hi - lo) / 2),
                         float(np.median(pdws.pw[idx])), float(np.percentile(pdws.amp[idx], 99)), bearing,
                         classify_pri(toa, toa_noise_s), analyze_scan(toa, pdws.amp[idx]), source)


def emitter_report(pdws: PDWs, toa_noise_s: float = 50e-9, stream_config=None, method: str = "sdif") -> list[EmitterReport]:
    """Cluster the stream, classify each cluster, and PRI-deinterleave the clusters that look like several emitters."""
    from .algorithms import DeinterleaveConfig, deinterleave
    from .streaming import stream_deinterleave

    cells = stream_deinterleave(pdws, stream_config)
    out: list[EmitterReport] = []
    for it in cells.intercepts:
        rep = analyze_emitter(pdws, it.indices, toa_noise_s)
        if rep.pri.kind != "unknown" or it.n_pulses < 32:
            out.append(rep)
            continue
        res = deinterleave(pdws.subset(it.indices), method, DeinterleaveConfig())
        parts = [tr for tr in res.trains if tr.indices.size >= 16]
        if not parts:
            out.append(rep)
            continue
        out += [analyze_emitter(pdws, it.indices[tr.indices], toa_noise_s, "pri split") for tr in parts]
    return sorted(out, key=lambda r: (r.freq_hz, r.t_first))


def report_lines(reports: list[EmitterReport]) -> list[str]:
    head = f"{'f GHz':>7} {'PW us':>6} {'AOA':>5} {'pulses':>6} PRI and scan"
    return [head] + [r.line() for r in reports]


def demo_scenario(seed: int = 5, duration_s: float = 0.4, miss_prob: float = 0.05,
                  spurious_rate_hz: float = 200.0) -> Scenario:
    """One generic emitter of every PRI type (the first one scanning), plus two that share a frequency."""
    em = [
        Emitter("constant, scanning", "constant", [250e-6], 3.10e9, 1.0e-6, scan_period_s=0.1, beamwidth_deg=8.0),
        Emitter("jitter 8%", "jitter", [500e-6], 5.40e9, 2.0e-6, jitter_frac=0.08),
        Emitter("stagger 300/360/420", "stagger", [300e-6, 360e-6, 420e-6], 6.20e9, 2.0e-6),
        Emitter("dwell & switch", "dwell_switch", [400e-6, 520e-6, 650e-6], 8.80e9, 0.8e-6, pulses_per_dwell=24),
        Emitter("sliding 500-800", "sliding", [500e-6, 800e-6], 9.60e9, 0.5e-6, pulses_per_dwell=40),
        Emitter("constant 700 (shared cell)", "constant", [700e-6], 15.0e9, 1.5e-6),
        Emitter("constant 930 (shared cell)", "constant", [930e-6], 15.0e9, 1.5e-6),
    ]
    return Scenario(em, Receiver(miss_prob=miss_prob, spurious_rate_hz=spurious_rate_hz), duration_s=duration_s, seed=seed)
