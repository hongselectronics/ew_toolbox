"""A medium-PRF search dwell end to end, and the radar's pulse train as an ESM receiver hears it.

:func:`run` puts targets over the ground, makes one folded range-Doppler map per PRF (clutter, noise and Swerling 1
targets, as powers drawn cell by cell), detects against a clutter map (each cell's mean over earlier dwells, as a
radar keeps one; an order-statistic CFAR along Doppler if there is none), with the main-lobe clutter notch and
eclipsed gates blanked, and resolves range and speed across the PRFs with the
m-of-n rule (:func:`ew_toolbox.pdradar.resolve.resolve_2d`). It reports which targets were found, which resolved
points are ghosts, and the false detections.

:func:`pulse_train` lists the pulses the radar sends over a dwell: each PRF for one CPI plus the fill pulses that
fill the range ambiguities, then the next PRF. Fed to the toolbox's PRI classifier
(:func:`ew_toolbox.deinterleave.analysis.classify_pri`), a medium-PRF dwell reads as dwell-and-switch with the
radar's PRIs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..cfar.core import ca_alpha, os_cfar
from .core import (
    PDRadar,
    blind_speed,
    clutter_map,
    clutter_patches,
    doppler,
    mainlobe_clutter,
    target_snr,
    unambiguous_range,
)
from .resolve import resolve_2d


@dataclass
class Target:
    range_m: float
    closing_ms: float
    rcs_m2: float = 5.0


@dataclass
class SimResult:
    targets: list
    detections: list                    # per PRF: array of (apparent range m, apparent closing m/s)
    resolved: list                      # Resolved2D
    found: list                         # per target: the resolved point that matches it, or None
    ghosts: list                        # resolved points that match no target
    maps: list = field(default_factory=list)     # per PRF: (FoldedMap, drawn power / noise)

    def lines(self) -> list:
        out = []
        for t, f in zip(self.targets, self.found):
            got = (f"found at {f.range_m / 1e3:6.2f} km, {f.closing_ms:+6.0f} m/s ({f.support} PRFs)" if f else
                   "missed")
            out.append(f"  target {t.range_m / 1e3:6.2f} km {t.closing_ms:+6.0f} m/s {t.rcs_m2:4.1f} m2: {got}")
        for g in self.ghosts:
            out.append(f"  ghost  {g.range_m / 1e3:6.2f} km {g.closing_ms:+6.0f} m/s ({g.support} PRFs)")
        n = sum(len(d) for d in self.detections)
        out.append(f"  {n} detections over {len(self.detections)} PRFs, {len(self.resolved)} resolved points, "
                   f"{len(self.ghosts)} ghosts")
        return out


def draw_map(radar: PDRadar, prf: float, targets, patches=None, rng=None):
    """One PRF's folded map as drawn powers over noise (exponential per cell: clutter + noise + targets) and its
    :class:`ewtoolbox.pdradar.core.FoldedMap`."""
    rng = np.random.default_rng(rng)
    fm = clutter_map(radar, prf, patches)
    mean = 1.0 + fm.cnr
    for t in targets:
        g, b = fm.cell(t.range_m, doppler(radar, t.closing_ms))
        if not fm.eclipsed[g]:
            mean[g, b] += radar.pulses * target_snr(radar, t.range_m, t.rcs_m2) * rng.exponential()
    power = rng.exponential(mean)
    power[fm.eclipsed] = 0.0
    return fm, power


def clutter_history(fm, dwells: int = 16, rng=None) -> np.ndarray:
    """The mean power of each cell over ``dwells`` earlier dwells of clutter and noise alone (a clutter map)."""
    rng = np.random.default_rng(rng)
    mean = 1.0 + fm.cnr
    return sum(rng.exponential(mean) for _ in range(dwells)) / dwells


def detect(radar: PDRadar, fm, power, pfa: float = 1e-6, guard: int = 2, train: int = 12, history=None,
           dwells: int = 16) -> np.ndarray:
    """(apparent range, apparent closing speed) of the cells that cross the threshold and are a local peak, with
    the main-lobe notch and eclipsed gates left out. The threshold is the clutter map ``history`` (each cell's mean
    over ``dwells`` earlier dwells) times the cell-averaging multiplier for ``dwells`` samples, or without a
    history an OS-CFAR along Doppler."""
    nb = power.shape[1]
    f_mlc, half = mainlobe_clutter(radar)
    fc = (np.arange(nb) + 0.5) * fm.bin_hz
    off = (fc - f_mlc + fm.prf / 2) % fm.prf - fm.prf / 2
    notch = np.abs(off) <= half + fm.bin_hz / 2
    out = []
    alpha = ca_alpha(dwells, pfa)
    for g in np.flatnonzero(~fm.eclipsed):
        row = power[g]
        if history is not None:
            hit = row > alpha * history[g]
        else:
            hit, _ = os_cfar(row, guard=guard, train=train, pfa=pfa)
        hit &= ~notch
        for b in np.flatnonzero(hit):
            if row[b] >= row[(b - 1) % nb] and row[b] >= row[(b + 1) % nb]:
                above = power[g - 1, b] if g > 0 else 0.0
                below = power[g + 1, b] if g + 1 < power.shape[0] else 0.0
                if row[b] >= above and row[b] >= below:
                    out.append(((g + 0.5) * fm.gate_m, radar.wavelength / 2 * fc[b]))
    return np.array(out).reshape(-1, 2)


def run(radar: PDRadar, prfs, targets, m: int = 3, pfa: float = 1e-6, speed_span=(-400.0, 1000.0), seed: int = 0,
        match_km: float = 0.6, match_ms: float = 15.0) -> SimResult:
    """One dwell over all the PRFs: draw, detect, resolve, and score against the targets."""
    rng = np.random.default_rng(seed)
    patches = clutter_patches(radar)
    dets, maps = [], []
    for prf in prfs:
        fm, power = draw_map(radar, prf, targets, patches, rng)
        dets.append(detect(radar, fm, power, pfa, history=clutter_history(fm, 16, rng)))
        maps.append((fm, power))
    v0, v1 = speed_span
    # apparent speeds as the filter centre in [0, blind speed); resolve_2d unfolds them over the span
    vb = [float(blind_speed(radar, p)) for p in prfs]
    res = resolve_2d(dets, [float(unambiguous_range(p)) for p in prfs], vb, radar.gate_m,
                     [radar.wavelength / 2 * p / radar.pulses for p in prfs], radar.max_range_m, speed_span, m)
    found, used = [], set()
    for t in targets:
        best = None
        for k, r in enumerate(res):
            if abs(r.range_m - t.range_m) <= match_km * 1e3 and abs(r.closing_ms - t.closing_ms) <= match_ms:
                if best is None or r.support > res[best].support:
                    best = k
        found.append(res[best] if best is not None else None)
        if best is not None:
            used.add(best)
    ghosts = [r for k, r in enumerate(res) if k not in used]
    return SimResult(list(targets), dets, res, found, ghosts, maps)


def pulse_train(radar: PDRadar, prfs, dwells: int = 2, fill: int | None = None, freqs_hz=None, amp_db: float = 0.0,
                toa_noise_s: float = 10e-9, start_s: float = 0.0, seed: int = 0):
    """The pulses of ``dwells`` passes through the PRF set, as :class:`ew_toolbox.deinterleave.pdw.PDWs`: each
    PRF for ``pulses + fill`` pulses (fill: enough to fill the range ambiguities out to ``max_range_m``), on the
    carrier ``freqs_hz[k]`` for the k-th CPI if given."""
    from ..deinterleave.pdw import PDWs
    rng = np.random.default_rng(seed)
    toa, freq = [], []
    t = start_s
    k = 0
    for _ in range(dwells):
        for prf in prfs:
            nf = fill if fill is not None else int(np.ceil(radar.max_range_m / unambiguous_range(prf)))
            n = radar.pulses + nf
            ts = t + np.arange(n) / prf
            toa.append(ts)
            f = radar.freq_hz if freqs_hz is None else freqs_hz[k % len(freqs_hz)]
            freq.append(np.full(n, f))
            t = ts[-1] + 1 / prf
            k += 1
    toa = np.concatenate(toa)
    toa = toa + rng.normal(0, toa_noise_s, toa.size)
    n = toa.size
    return PDWs(toa, np.concatenate(freq), np.full(n, radar.pw_s), amp_db + rng.normal(0, 0.5, n), np.zeros(n, int))
