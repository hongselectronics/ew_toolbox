"""Reference radar pulse deinterleaving algorithms (open literature).

Implemented methods
-------------------
* **CDIF** - cumulative difference histogram.
  H. K. Mardia, "New techniques for the deinterleaving of repetitive
  sequences," IEE Proc. F, vol. 136, no. 4, 1989.
* **SDIF** - sequential difference histogram.
  D. J. Milojevic and B. M. Popovic, "Improved algorithm for the
  deinterleaving of radar pulses," IEE Proc. F, vol. 139, no. 1, 1992.
* **PRI transform** - complex-valued autocorrelation-like transform that
  suppresses sub-harmonics.
  K. Nishiguchi and M. Kobayashi, "Improved algorithm for estimating pulse
  repetition intervals," IEEE Trans. AES, vol. 36, no. 2, 2000.

All three only *propose* candidate PRIs. Pulses are assigned by a shared
**sequence search** that follows a candidate PRI through the TOA list,
tolerating missed pulses. Extracted pulses are removed and the process
repeats on the residual. An optional **presort** step first clusters pulses
by frequency and pulse width, the usual first stage of a real ESM processor.

These are straightforward reference implementations meant as benchmark
baselines, not optimized production code. Threshold constants are exposed
as parameters; defaults were chosen empirically on the generic scenarios in
:mod:`ew_toolbox.deinterleave.scenario`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .pdw import PDWs

METHODS = ("cdif", "sdif", "pri_transform")


@dataclass
class DeinterleaveConfig:
    max_pri_s: float = 8e-3
    bin_s: float = 1e-6
    tol_ladder_rel: tuple[float, ...] = (0.004, 0.02, 0.07)  # tried tight -> loose
    tol_abs_s: float = 0.5e-6
    hist_window_rel: float = 0.03  # histogram integration half-width, fraction of PRI
    max_candidates: int = 8  # candidate PRIs tried per histogram level
    max_level: int = 8  # highest difference order (CDIF/SDIF); 2x a 4-position stagger frame
    min_pulses: int = 6  # shortest accepted pulse train
    min_pulses_loose: int = 16  # shortest train accepted at a loose (jitter) tolerance
    min_coverage: float = 0.55  # found / expected pulses over a train's span
    max_consecutive_miss: int = 4
    # CDIF / SDIF threshold  x * (E - c) * exp(-tau / (k * N))
    hist_x: float = 0.12
    hist_k: float = 0.3
    # PRI transform thresholds  max(alpha*C_k, beta*T/tau_k, gamma*sqrt(T*rho^2*b))
    prit_alpha: float = 0.35
    prit_beta: float = 0.15
    prit_gamma: float = 4.0
    prit_segment_s: float | None = 0.02  # None = original single coherent transform
    max_iterations: int = 40
    merge_trains: bool = True  # merge same-PRI trains (stagger positions)
    presort: bool = False
    presort_freq_gap_hz: float = 15e6
    presort_pw_gap_frac: float = 0.25
    # "gap": split where consecutive sorted values differ by > gap.
    # "density": split at gap-wide histogram bins holding <= presort_outlier_frac
    # of the pulses, so a few overlap-corrupted pulses cannot bridge two emitters.
    presort_mode: str = "gap"
    presort_outlier_frac: float = 0.01


@dataclass
class Train:
    indices: np.ndarray
    pri_s: float
    kind: str = "periodic"  # or "stagger"
    n_positions: int = 1


@dataclass
class DeinterleaveResult:
    labels: np.ndarray  # cluster id per input pulse, -1 = unassigned
    trains: list[Train] = field(default_factory=list)

    @property
    def n_emitters(self) -> int:
        return len(self.trains)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def deinterleave(pdws: PDWs, method: str = "sdif", config: DeinterleaveConfig | None = None) -> DeinterleaveResult:
    """Deinterleave a PDW stream; returns a label per pulse (input order)."""
    cfg = config or DeinterleaveConfig()
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    n = len(pdws)
    labels = np.full(n, -1, dtype=int)
    if n == 0:
        return DeinterleaveResult(labels)
    groups = presort(pdws, cfg) if cfg.presort else [np.arange(n)]
    trains: list[Train] = []
    for g in groups:
        order = g[np.argsort(pdws.toa[g], kind="stable")]
        for tr in _deinterleave_sorted(pdws, order, method, cfg):
            labels[tr.indices] = len(trains)
            trains.append(tr)
    return DeinterleaveResult(labels, trains)


def presort(pdws: PDWs, cfg: DeinterleaveConfig) -> list[np.ndarray]:
    """Gap-based clustering on frequency, then on log pulse width."""
    split = _gap_split if cfg.presort_mode == "gap" else (
        lambda v, i, g: _density_split(v, i, g, cfg.presort_outlier_frac))
    groups = []
    for fg in split(pdws.freq, np.arange(len(pdws)), cfg.presort_freq_gap_hz):
        groups.extend(split(np.log(np.maximum(pdws.pw, 1e-12)), fg, np.log1p(cfg.presort_pw_gap_frac)))
    return groups


def _density_split(values: np.ndarray, idx: np.ndarray, width: float, outlier_frac: float) -> list[np.ndarray]:
    """Split at sparse histogram bins; pulses inside sparse bins form their own groups."""
    if idx.size == 0:
        return []
    v = values[idx]
    lo = v.min()
    b = ((v - lo) / width).astype(int)
    counts = np.bincount(b)
    sparse = counts <= max(1, outlier_frac * idx.size)
    # label runs of dense bins; each sparse bin is its own (small) group
    run_id = np.cumsum(np.concatenate([[1], (sparse[1:] | sparse[:-1]).astype(int)]))
    gid = run_id[b]
    order = np.argsort(gid, kind="stable")
    breaks = np.nonzero(np.diff(gid[order]))[0] + 1
    return np.split(idx[order], breaks)


def _gap_split(values: np.ndarray, idx: np.ndarray, gap: float) -> list[np.ndarray]:
    if idx.size == 0:
        return []
    order = idx[np.argsort(values[idx], kind="stable")]
    breaks = np.nonzero(np.diff(values[order]) > gap)[0] + 1
    return np.split(order, breaks)


# ---------------------------------------------------------------------------
# Core loop
# ---------------------------------------------------------------------------

def _deinterleave_sorted(pdws: PDWs, order: np.ndarray, method: str, cfg: DeinterleaveConfig) -> list[Train]:
    remaining = order.copy()
    trains: list[Train] = []
    for _ in range(cfg.max_iterations):
        if remaining.size < cfg.min_pulses:
            break
        found = _one_pass(pdws.toa, remaining, method, cfg)
        if not found:
            break
        for tr in found:
            trains.append(tr)
        taken = np.concatenate([t.indices for t in found])
        remaining = remaining[~np.isin(remaining, taken)]
    if cfg.merge_trains:
        trains = _merge_trains(pdws, trains, cfg)
    return trains


def _one_pass(toa_all: np.ndarray, remaining: np.ndarray, method: str, cfg: DeinterleaveConfig) -> list[Train]:
    """Find candidate PRIs on the residual and extract trains for the first that works."""
    toa = toa_all[remaining]
    if method == "pri_transform":
        cands = pri_transform_candidates(toa, cfg)
        for pri in cands[: cfg.max_candidates]:
            trains = _extract(toa, remaining, refine_pri(toa, pri, cfg.max_level, cfg), cfg)
            if trains:
                return trains
        return []
    cumulative = method == "cdif"
    acc = None
    for level in range(1, cfg.max_level + 1):
        centers, counts = difference_histogram(toa, level, cfg)
        acc = counts if (acc is None or not cumulative) else acc + counts
        thr = histogram_threshold(centers, toa.size, level, cfg)
        cands = _peaks_above(centers, acc, thr, cfg)
        if cumulative and level == 1:
            # Mardia: a level-1 peak must be confirmed by its 2x at level 2
            continue
        if cumulative:
            cands = [p for p in cands if _value_at(centers, acc - thr, 2 * p) > 0 or 2 * p > cfg.max_pri_s]
        for pri in cands[: cfg.max_candidates]:  # ascending: smallest first avoids harmonics
            trains = _extract(toa, remaining, refine_pri(toa, pri, level, cfg), cfg)
            if trains:
                return trains
    return []


# ---------------------------------------------------------------------------
# Histograms and the PRI transform
# ---------------------------------------------------------------------------

def difference_histogram(toa: np.ndarray, level: int, cfg: DeinterleaveConfig) -> tuple[np.ndarray, np.ndarray]:
    """Histogram of level-``c`` TOA differences, integrated over the search tolerance.

    Raw counts use fine bins of ``cfg.bin_s``; each output value is the count
    within +/- tol of the bin centre, so jittered PRIs form one peak instead
    of being spread over many bins.
    """
    edges = np.arange(0.0, cfg.max_pri_s + cfg.bin_s, cfg.bin_s)
    centers = 0.5 * (edges[:-1] + edges[1:])
    if toa.size <= level:
        return centers, np.zeros(centers.size)
    d = toa[level:] - toa[:-level]
    raw, _ = np.histogram(d, edges)
    cs = np.concatenate([[0], np.cumsum(raw)])
    half = np.maximum(_tol(centers, cfg), cfg.bin_s / 2)
    lo = np.clip(np.searchsorted(edges, centers - half), 0, raw.size)
    hi = np.clip(np.searchsorted(edges, centers + half), 0, raw.size)
    return centers, (cs[hi] - cs[lo]).astype(float)


def histogram_threshold(centers: np.ndarray, n_pulses: int, level: int, cfg: DeinterleaveConfig) -> np.ndarray:
    n_bins = centers.size
    tau_bins = np.arange(n_bins)
    return cfg.hist_x * max(n_pulses - level, 0) * np.exp(-tau_bins / (cfg.hist_k * n_bins))


def pri_transform(toa: np.ndarray, cfg: DeinterleaveConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return (bin centres, |D(tau)|, pair counts C(tau), number of segments).

    D(tau_k) = sum over pulse pairs with t_n - t_m in bin k of
    exp(2*pi*i * t_n / (t_n - t_m)). Pairs belonging to a periodic train add
    in phase at its true PRI and cancel at multiples of it.

    With ``cfg.prit_segment_s`` set (default), the phase reference restarts
    every segment and segment magnitudes are summed non-coherently. This is a
    variant added in this toolbox (not part of the published algorithm): over
    a long record, t_n / tau reaches thousands of cycles and ordinary TOA
    noise destroys the coherence of high-PRF trains. Set it to ``None`` for
    the original single-coherent transform.
    """
    edges = np.arange(0.0, cfg.max_pri_s + cfg.bin_s, cfg.bin_s)
    centers = 0.5 * (edges[:-1] + edges[1:])
    t = toa - toa[0] if toa.size else toa
    seg_len = cfg.prit_segment_s or (float(t[-1]) + 1.0 if t.size else 1.0)
    n_seg = int(np.floor(t[-1] / seg_len)) + 1 if t.size else 1
    acc = np.zeros((n_seg, centers.size), dtype=complex)
    cnt = np.zeros(centers.size)
    for lag in range(1, toa.size):
        d = t[lag:] - t[:-lag]
        ok = d < cfg.max_pri_s
        if not ok.any():
            break
        d = d[ok]
        tn = t[lag:][ok]
        seg = np.minimum((tn // seg_len).astype(int), n_seg - 1)
        k = np.minimum((d / cfg.bin_s).astype(int), centers.size - 1)
        np.add.at(acc, (seg, k), np.exp(2j * np.pi * (tn - seg * seg_len) / np.maximum(d, 1e-15)))
        np.add.at(cnt, k, 1.0)
    return centers, np.abs(acc).sum(axis=0), cnt, n_seg


def pri_transform_candidates(toa: np.ndarray, cfg: DeinterleaveConfig) -> list[float]:
    if toa.size < cfg.min_pulses:
        return []
    centers, mag, cnt, n_seg = pri_transform(toa, cfg)
    # Integrate over the PRI tolerance like the histograms (adjacent bins)
    w = max(1, int(round(cfg.tol_abs_s / cfg.bin_s)))
    kernel = np.ones(2 * w + 1)
    mag_s = np.convolve(mag, kernel, mode="same")
    cnt_s = np.convolve(cnt, kernel, mode="same")
    obs = float(toa[-1] - toa[0]) or 1.0
    rho = toa.size / obs
    thr = np.maximum.reduce([
        cfg.prit_alpha * cnt_s,
        cfg.prit_beta * obs / np.maximum(centers, cfg.bin_s),
        np.full(centers.size, cfg.prit_gamma * np.sqrt(n_seg * obs * rho**2 * cfg.bin_s * kernel.size)),
    ])
    return _peaks_above(centers, mag_s, thr, cfg)


def _peaks_above(centers: np.ndarray, values: np.ndarray, thr: np.ndarray, cfg: DeinterleaveConfig) -> list[float]:
    """Above-threshold local maxima with non-maximum suppression.

    A bin is kept only if it is the largest value within +/- 2x the histogram
    window around it, so one broad (integrated or jittered) peak yields one
    candidate. Returned in ascending PRI order.
    """
    above = np.nonzero((values > thr) & (centers >= 2 * cfg.bin_s))[0]
    if above.size == 0:
        return []
    half = 2 * _tol(centers[above], cfg)
    lo = np.searchsorted(centers, centers[above] - half, "left")
    hi = np.searchsorted(centers, centers[above] + half, "right")
    peaks: list[float] = []
    for i, a, b in zip(above, lo, hi):
        seg = values[a:b]
        if values[i] < seg.max():
            continue
        if values[i] == seg.max() and i != a + int(np.argmax(seg)):
            continue  # plateau: keep only its first bin
        peaks.append(float(centers[i]))
    return peaks


def _value_at(centers: np.ndarray, values: np.ndarray, x: float) -> float:
    i = int(np.searchsorted(centers, x))
    if i >= centers.size:
        return -np.inf
    lo, hi = max(i - 2, 0), min(i + 3, centers.size)
    return float(values[lo:hi].max())


def _tol(pri, cfg: DeinterleaveConfig, rel: float | None = None):
    r = cfg.hist_window_rel if rel is None else rel
    return np.maximum(cfg.tol_abs_s, r * np.asarray(pri))


# ---------------------------------------------------------------------------
# Sequence search
# ---------------------------------------------------------------------------

def sequence_search(toa: np.ndarray, pri: float, cfg: DeinterleaveConfig, tol_rel: float) -> list[np.ndarray]:
    """Extract every qualifying pulse train with the given PRI.

    Follows ``pri`` forward from each unused start pulse, accepting the
    closest pulse within tolerance and skipping up to
    ``max_consecutive_miss`` missed pulses. Returns index arrays into ``toa``
    (which must be sorted).
    """
    tol = float(_tol(pri, cfg, tol_rel))
    used = np.zeros(toa.size, dtype=bool)
    trains = []
    # Vectorized pre-check: a start is only worth following if pulses exist
    # near at least 2 of the next 3 predicted positions.
    hits = np.zeros(toa.size, dtype=int)
    for k in (1, 2, 3):
        w = tol * k ** 0.5
        lo = np.searchsorted(toa, toa + k * pri - w, "left")
        hi = np.searchsorted(toa, toa + k * pri + w, "right")
        hits += (hi > lo).astype(int)
    starts = np.nonzero(hits >= 2)[0]
    for start in starts:
        if used[start]:
            continue
        chain = [start]
        t_last = toa[start]
        step = 1
        while True:
            target = t_last + step * pri
            if target - tol > toa[-1]:
                break
            lo = int(np.searchsorted(toa, target - tol * step ** 0.5, "left"))
            hi = int(np.searchsorted(toa, target + tol * step ** 0.5, "right"))
            cand = [j for j in range(lo, hi) if not used[j] and j > chain[-1]]
            if cand:
                j = min(cand, key=lambda q: abs(toa[q] - target))
                chain.append(j)
                t_last = toa[j]
                step = 1
            else:
                step += 1
                if step > cfg.max_consecutive_miss + 1:
                    break
        if len(chain) < cfg.min_pulses:
            continue
        span = toa[chain[-1]] - toa[chain[0]]
        expected = round(span / pri) + 1
        cov = len(chain) / expected
        if cov >= cfg.min_coverage and (cov > 0.9 or _steps_random(toa[chain], pri)):
            idx = np.asarray(chain)
            used[idx] = True
            trains.append(idx)
    return trains


def _extract(toa: np.ndarray, remaining: np.ndarray, pri: float, cfg: DeinterleaveConfig) -> list[Train]:
    """Run the sequence search over the tolerance ladder and keep the best step.

    Steps are tried tight -> loose; a looser step replaces the current best
    only if it captures at least 15 % more pulses. A tight window stops random
    pulses from forming false trains around a stable PRI; the looser steps
    only win for jittered emitters.
    """
    best: list[np.ndarray] = []
    best_n = 0
    for step, rel in enumerate(cfg.tol_ladder_rel):
        chains = sequence_search(toa, pri, cfg, rel)
        if step > 0:
            # Loose windows must earn their keep: long enough to test, and random
            chains = [c for c in chains if c.size >= cfg.min_pulses_loose and _residuals_random(toa[c], pri)]
        n = sum(c.size for c in chains)
        if n > 1.15 * best_n:
            best, best_n = chains, n
    return [Train(remaining[c], _estimate_pri(toa[c], pri)) for c in best]


def _steps_random(toa: np.ndarray, pri: float, max_lag: int = 3) -> bool:
    """Reject trains whose missed-pulse pattern repeats.

    Following a stagger at one of its sub-intervals can produce chains that
    alternate 1-step and 2-step gaps (e.g. 302 us, then 354+252 = 2x302 us).
    Real missed pulses are random. The test uses the indicator "this gap is a
    single PRI step", which is robust to occasional genuine misses, and a
    threshold that scales with chain length (max(0.5, 2.5/sqrt(n))) so short
    random chains are not rejected by chance.
    """
    s = (np.round(np.diff(toa) / pri) <= 1).astype(float)
    n = s.size
    if s.std() == 0:
        return True
    if n < 8:
        return False  # too short to tell a gappy train from a stagger artefact
    r = s - s.mean()
    var = float(np.dot(r, r))
    limit = max(0.5, 2.5 / np.sqrt(n))
    for lag in range(1, max_lag + 1):
        if abs(float(np.dot(r[lag:], r[:-lag]))) / var > limit:
            return False
    return True


def _residuals_random(toa: np.ndarray, pri: float, max_lag: int = 4, limit: float = 0.6,
                      cluster_bin_s: float = 0.25e-6, cluster_frac: float = 0.6) -> bool:
    """Accept a loose-tolerance train only if its timing residuals look like jitter.

    A chain that follows a partial sum of a staggered sequence (e.g. alternating
    561/594 us inside a +/-7 % window) has residuals that (a) repeat with a short
    period and (b) collapse onto a handful of discrete values. Uniform PRI jitter
    does neither. Two tests, either of which rejects:

    * autocorrelation of residuals above ``limit`` at any lag <= ``max_lag``
    * more than ``cluster_frac`` of residuals inside the 4 fullest bins of width
      ``cluster_bin_s`` (robust to the gaps left by missed pulses). Partial-sum
      residuals are exact to within TOA noise (tens of ns), so an absolute bin
      of a fraction of a microsecond separates them from jitter of any size
      that the tolerance ladder is meant to track.
    """
    iv = np.diff(toa)
    if iv.size < 3 * max_lag:
        return True
    r = iv - np.maximum(np.round(iv / pri), 1) * pri  # residual from nearest PRI multiple
    width = cluster_bin_s
    if np.ptp(r) > 4 * width:
        counts = np.bincount(((r - r.min()) / width).astype(int))
        if np.sort(counts)[-4:].sum() > cluster_frac * r.size:
            return False
    r = r - r.mean()
    var = float(np.dot(r, r))
    if var == 0:
        return True
    for lag in range(1, max_lag + 1):
        if abs(float(np.dot(r[lag:], r[:-lag]))) / var > limit:
            return False
    return True


def refine_pri(toa: np.ndarray, pri: float, max_level: int, cfg: DeinterleaveConfig) -> float:
    """Median of all TOA differences (orders 1..max_level) inside the peak window."""
    half = float(_tol(pri, cfg, max(cfg.tol_ladder_rel)))
    vals = []
    for c in range(1, min(max_level, toa.size - 1) + 1):
        d = toa[c:] - toa[:-c]
        vals.append(d[np.abs(d - pri) <= half])
    v = np.concatenate(vals) if vals else np.zeros(0)
    return float(np.median(v)) if v.size >= 3 else pri


def _estimate_pri(toa: np.ndarray, pri_guess: float) -> float:
    """Least-squares PRI from a train with possible missing pulses."""
    k = np.round((toa - toa[0]) / pri_guess)
    if k[-1] == 0:
        return pri_guess
    return float(np.polyfit(k, toa, 1)[0])


def _merge_trains(pdws: PDWs, trains: list[Train], cfg: DeinterleaveConfig) -> list[Train]:
    """Merge trains sharing a PRI and RF/PW signature (stagger positions)."""
    merged: list[Train] = []
    for tr in sorted(trains, key=lambda t: t.pri_s):
        f, w = np.median(pdws.freq[tr.indices]), np.median(pdws.pw[tr.indices])
        for m in merged:
            if abs(m.pri_s - tr.pri_s) > _tol(m.pri_s, cfg, max(cfg.tol_ladder_rel)):
                continue
            fm, wm = np.median(pdws.freq[m.indices]), np.median(pdws.pw[m.indices])
            if abs(f - fm) <= cfg.presort_freq_gap_hz * 4 and abs(np.log(w / wm)) <= np.log1p(cfg.presort_pw_gap_frac):
                n_m, n_t = m.indices.size, tr.indices.size
                m.indices = np.sort(np.concatenate([m.indices, tr.indices]))
                m.pri_s = (m.pri_s * n_m + tr.pri_s * n_t) / (n_m + n_t)
                if _interleaved(pdws.toa, m.indices.size - n_t, tr.indices, m.indices):
                    m.n_positions += 1
                    m.kind = "stagger"
                break
        else:
            merged.append(Train(tr.indices.copy(), tr.pri_s))
    merged = _merge_harmonic(pdws, merged, cfg)
    for m in merged:
        _collapse_uniform_stagger(pdws.toa, m, cfg)
    return merged


def _merge_harmonic(pdws: PDWs, trains: list[Train], cfg: DeinterleaveConfig) -> list[Train]:
    """Merge concurrent same-signature trains whose PRIs are integer multiples.

    Two cases produce them from one emitter:

    * a stagger whose pairwise sub-interval sums are (nearly) equal - e.g.
      101.7+130.6 ~ 144.8+87.1 ~ 232 us - so half its pulses form a genuinely
      periodic train at frame/2 while the rest are found at the frame;
    * a periodic emitter partly extracted at 2x its PRI.

    The merged train keeps the larger PRI when that train is a stagger (its
    frame), otherwise the smaller one.
    """
    out = sorted(trains, key=lambda t: t.pri_s)
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(out):
            for j in range(i + 1, len(out)):
                b = out[j]
                k = round(b.pri_s / a.pri_s)
                if k < 2 or k > 4 or abs(b.pri_s - k * a.pri_s) > _tol(b.pri_s, cfg, cfg.tol_ladder_rel[1]):
                    continue
                if not (_same_signature(pdws, a, b, cfg) and _concurrent(pdws.toa, a, b)):
                    continue
                keep_b = b.kind == "stagger"
                a.indices = np.sort(np.concatenate([a.indices, b.indices]))
                a.pri_s = b.pri_s if keep_b else a.pri_s
                a.kind = "stagger" if keep_b else a.kind
                a.n_positions = b.n_positions + 1 if keep_b else a.n_positions
                del out[j]
                changed = True
                break
            if changed:
                break
    return out


def _same_signature(pdws: PDWs, a: Train, b: Train, cfg: DeinterleaveConfig) -> bool:
    fa, fb = np.median(pdws.freq[a.indices]), np.median(pdws.freq[b.indices])
    wa, wb = np.median(pdws.pw[a.indices]), np.median(pdws.pw[b.indices])
    return abs(fa - fb) <= cfg.presort_freq_gap_hz * 4 and abs(np.log(wa / wb)) <= np.log1p(cfg.presort_pw_gap_frac)


def _concurrent(toa: np.ndarray, a: Train, b: Train) -> bool:
    a0, a1 = toa[a.indices].min(), toa[a.indices].max()
    b0, b1 = toa[b.indices].min(), toa[b.indices].max()
    return min(a1, b1) - max(a0, b0) > 0.5 * min(a1 - a0, b1 - b0)


def _collapse_uniform_stagger(toa_all: np.ndarray, tr: Train, cfg: DeinterleaveConfig) -> None:
    """Turn an n-position "stagger" with evenly spaced positions into a periodic train.

    A candidate at an integer multiple of the true PRI (common for the PRI
    transform on jittered emitters) makes the sequence search return n
    interleaved sub-trains, which the merge step would otherwise report as a
    stagger whose frame is n x the PRI.
    """
    if tr.kind != "stagger" or tr.n_positions < 2:
        return
    toa = np.sort(toa_all[tr.indices])
    p_sub = tr.pri_s / tr.n_positions
    iv = np.diff(toa)
    resid = np.abs(iv - np.maximum(np.round(iv / p_sub), 1) * p_sub)
    if np.median(resid) < 0.5 * max(cfg.tol_ladder_rel) * p_sub and _residuals_random(toa, p_sub):
        tr.kind, tr.n_positions = "periodic", 1
        tr.pri_s = _estimate_pri(toa, p_sub)


def _interleaved(toa: np.ndarray, n_before: int, new: np.ndarray, merged: np.ndarray) -> bool:
    """True if a merged train ran concurrently (a stagger position) rather than
    being a later fragment of the same sequence."""
    old = np.setdiff1d(merged, new)
    if old.size == 0:
        return False
    a0, a1 = toa[old].min(), toa[old].max()
    b0, b1 = toa[new].min(), toa[new].max()
    overlap = min(a1, b1) - max(a0, b0)
    return overlap > 0.5 * min(a1 - a0, b1 - b0)
