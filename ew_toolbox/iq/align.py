"""Match detected PDWs to the transmitted ground truth.

The radio adds an unknown TX-to-RX latency and the waveform is played
cyclically, so a detected pulse at capture time ``t`` corresponds to truth
time ``(t - offset) mod period``. The offset is found as the mode of all
frequency-compatible (detected - truth) differences, after which each
detection is labelled with the truth pulse it matches (or -1).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..deinterleave.pdw import PDWs


@dataclass
class AlignmentReport:
    offset_s: float
    n_detected: int
    n_matched: int
    n_expected: int  # truth pulses that fall inside the capture window
    pd: float  # probability of detection = unique truth pulses matched / expected
    false_frac: float  # detections not matching any truth pulse
    toa_err_ns_median: float
    freq_err_khz_median: float
    pw_err_pct_median: float
    cfo_hz: float  # median frequency offset (radio LO mismatch)

    def as_dict(self) -> dict:
        return asdict(self)


def align(detected: PDWs, truth: PDWs, period_s: float, capture_s: float,
          toa_tol_s: float = 1e-6, freq_tol_hz: float = 300e3, bin_s: float = 0.25e-6) -> tuple[np.ndarray, AlignmentReport]:
    """Return (labels per detected pulse, report). Labels are truth emitter ids."""
    nd = len(detected)
    labels = np.full(nd, -1, dtype=int)
    if nd == 0 or len(truth) == 0:
        return labels, AlignmentReport(0.0, nd, 0, 0, 0.0, 1.0 if nd else 0.0, np.nan, np.nan, np.nan, 0.0)
    # Coarse CFO: median of nearest-frequency differences, so one radio's LO
    # offset doesn't push every pulse outside freq_tol.
    tf = np.sort(np.unique(truth.freq))
    j = np.clip(np.searchsorted(tf, detected.freq), 1, tf.size - 1)
    near = np.where(np.abs(detected.freq - tf[j - 1]) < np.abs(detected.freq - tf[j]), tf[j - 1], tf[j])
    cfo = float(np.median(detected.freq - near))
    dfreq = detected.freq - cfo
    # Offset by histogram of circular TOA differences over freq-compatible pairs
    counts = np.zeros(int(np.ceil(period_s / bin_s)) + 1)
    for f in np.unique(truth.freq):
        tt = truth.toa[truth.freq == f]
        dd = detected.toa[np.abs(dfreq - f) < freq_tol_hz]
        if tt.size == 0 or dd.size == 0:
            continue
        diff = np.mod(dd[:, None] - tt[None, :], period_s).ravel()
        np.add.at(counts, (diff / bin_s).astype(int), 1)
    k = int(np.argmax(counts))
    lo, hi = max(k - 2, 0), min(k + 3, counts.size)
    w = counts[lo:hi]
    offset = float(np.sum((np.arange(lo, hi) + 0.5) * bin_s * w) / max(w.sum(), 1))
    # Label: nearest truth pulse (circular time) with compatible frequency.
    # Two passes: the second uses an offset refined to the median residual of
    # the first pass's matches, removing the histogram-bin quantization.
    order = np.argsort(truth.toa)
    t_sorted = truth.toa[order]
    for _pass in range(2):
        rel = np.mod(detected.toa - offset, period_s)
        matched_truth = np.full(nd, -1)
        resid = np.full(nd, np.nan)
        for i in range(nd):
            c = np.searchsorted(t_sorted, rel[i])
            best, best_d = -1, np.inf
            for cand in (c - 2, c - 1, c, c + 1):
                q = order[cand % t_sorted.size]
                d = (rel[i] - truth.toa[q] + period_s / 2) % period_s - period_s / 2
                if abs(d) < abs(best_d) and abs(dfreq[i] - truth.freq[q]) < freq_tol_hz:
                    best, best_d = q, d
            if best >= 0 and abs(best_d) <= toa_tol_s:
                matched_truth[i] = best
                resid[i] = best_d
        ok = matched_truth >= 0
        if _pass == 0 and ok.any():
            offset = float((offset + np.median(resid[ok])) % period_s)
    labels[ok] = truth.label[matched_truth[ok]]
    toa_err = list(np.abs(resid[ok]))
    f_err = list(np.abs(dfreq[ok] - truth.freq[matched_truth[ok]]))
    pw_err = list(np.abs(detected.pw[ok] - truth.pw[matched_truth[ok]]) / truth.pw[matched_truth[ok]])
    # Truth pulses expected inside the capture (cyclic coverage)
    full, rem = divmod(capture_s, period_s)
    start = (-offset) % period_s  # truth time at capture t=0
    end = start + rem
    in_rem = ((truth.toa >= start) & (truth.toa < end)) | ((end > period_s) & (truth.toa < end - period_s))
    n_expected = int(full * len(truth) + in_rem.sum())
    # Unique matches: count (truth index, cycle) pairs
    cyc = np.floor((detected.toa - offset - truth.toa[np.maximum(matched_truth, 0)]) / period_s + 0.5)
    uniq = {(int(m), int(c)) for m, c in zip(matched_truth, cyc) if m >= 0}
    n_matched = int(np.count_nonzero(labels >= 0))
    return labels, AlignmentReport(
        offset_s=offset,
        n_detected=nd,
        n_matched=n_matched,
        n_expected=n_expected,
        pd=len(uniq) / n_expected if n_expected else 0.0,
        false_frac=1.0 - n_matched / nd,
        toa_err_ns_median=float(np.median(toa_err) * 1e9) if toa_err else np.nan,
        freq_err_khz_median=float(np.median(f_err) / 1e3) if f_err else np.nan,
        pw_err_pct_median=float(np.median(pw_err) * 100) if pw_err else np.nan,
        cfo_hz=cfo,
    )


def overlapped(truth: PDWs) -> np.ndarray:
    """Mask of true pulses that overlap another true pulse in time (any carrier)."""
    o = np.argsort(truth.toa, kind="stable")
    t, end = truth.toa[o], truth.toa[o] + truth.pw[o]
    over = np.zeros(len(truth), bool)
    if len(truth) > 1:
        over[o[1:]] |= t[1:] < np.maximum.accumulate(end)[:-1]
        over[o[:-1]] |= np.minimum.accumulate(t[::-1])[::-1][1:] < end[:-1]
    return over


def truth_hits(detected: PDWs, truth: PDWs, period_s: float, offset_s: float, cfo_hz: float = 0.0,
               toa_tol_s: float = 1e-6, freq_tol_hz: float = 300e3) -> np.ndarray:
    """Mask of true pulses that some detection matches (same tolerances as :func:`align`), for a capture that
    covers one period of the waveform."""
    hit = np.zeros(len(truth), bool)
    if len(detected) == 0 or len(truth) == 0:
        return hit
    order = np.argsort(truth.toa, kind="stable")
    ts = truth.toa[order]
    rel = np.mod(detected.toa - offset_s, period_s)
    lo = np.searchsorted(ts, rel - toa_tol_s, side="left")
    hi = np.searchsorted(ts, rel + toa_tol_s, side="right")
    for i in np.nonzero(hi > lo)[0]:
        q = order[lo[i]:hi[i]]
        hit[q[np.abs(truth.freq[q] - (detected.freq[i] - cfo_hz)) < freq_tol_hz]] = True
    return hit
