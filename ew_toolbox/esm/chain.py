"""ESM chain: from interleaved pulses at several receivers to emitter positions.

Each receiver hears every emitter, delayed by its own range, as one
interleaved pulse stream. The chain is::

    per receiver   deinterleave the stream into pulse trains          (deinterleave/)
    across sites   match the trains that belong to the same emitter   (PRI, frequency, pulse width)
    per site pair  pair up pulses and average their arrival-time differences -> one TDOA
    per emitter    solve the TDOAs for a position and an error ellipse (geoloc/)

Three things make the middle steps interesting.

* **Averaging.** One pulse pair gives a TDOA good to sqrt(2) sigma_TOA.
  Averaging N pairs improves that by sqrt(N), until a floor that averaging
  cannot touch: the receivers' clock offsets, which are the same for every
  pulse. The covariance used for the fix carries both terms.
* **PRI ambiguity.** If the PRI is shorter than twice the delay across a
  baseline, a pulse at one site can be paired with more than one pulse at the
  other, and the TDOA is only known up to a multiple of the PRI. Each
  candidate is tried; with four or more receivers the wrong ones are
  rejected because their hyperbolas do not meet at a point (large chi-square).
* **Honest covariance.** All TDOAs of an emitter share the reference
  receiver's pulses, so they are correlated; the covariance is built from the
  actual pulse counts and the pulses the pairs have in common.

Everything is generic and synthetic. Emitter height is assumed known.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from ..deinterleave import Emitter, PDWs, Receiver, deinterleave
from ..deinterleave.algorithms import DeinterleaveConfig
from ..geoloc.geodesy import C, LocalFrame
from ..geoloc.observables import TDOA
from ..geoloc.solver import Fix, locate

# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

@dataclass
class ChainScene:
    """Emitters on the ground and time-synchronized receivers, in a local east/north frame."""

    emitters: list[Emitter]
    emitters_en_km: np.ndarray            # (M, 2)
    receivers_en_km: np.ndarray           # (K, 2)
    receiver: Receiver = field(default_factory=lambda: Receiver(toa_noise_s=30e-9))
    sigma_clock_s: float = 10e-9          # per-receiver clock offset (does not average down)
    duration_s: float = 0.1
    seed: int = 0
    frame: LocalFrame = field(default_factory=lambda: LocalFrame(35.0, -106.5, 1600.0))
    mast_m: float = 10.0

    def __post_init__(self) -> None:
        self.emitters_en_km = np.atleast_2d(np.asarray(self.emitters_en_km, dtype=float))
        self.receivers_en_km = np.atleast_2d(np.asarray(self.receivers_en_km, dtype=float))
        fr = self.frame
        self.emitters_ecef = fr.ground(self.emitters_en_km[:, 0], self.emitters_en_km[:, 1])
        self.receivers_ecef = fr.ground(self.receivers_en_km[:, 0], self.receivers_en_km[:, 1], fr.h + self.mast_m)
        self.clock_s = np.zeros(len(self.receivers_ecef))

    def generate(self) -> list[PDWs]:
        """One PDW stream per receiver. ``label`` is the true emitter index (-1 = false alarm)."""
        rng = np.random.default_rng(self.seed)
        k_rx = len(self.receivers_ecef)
        self.clock_s = rng.normal(0.0, self.sigma_clock_s, k_rx)
        parts: list[list[PDWs]] = [[] for _ in range(k_rx)]
        for idx, (em, pos) in enumerate(zip(self.emitters, self.emitters_ecef)):
            toa, freq, pw, amp = em.generate(self.duration_s, rng)
            rng_m = np.linalg.norm(self.receivers_ecef - pos, axis=1)
            for k in range(k_rx):
                parts[k].append(PDWs(toa + rng_m[k] / C + self.clock_s[k], freq, pw,
                                     amp - 20 * np.log10(rng_m[k] / 10e3), np.full(toa.size, idx)))
        return [_observe(PDWs.concatenate(parts[k]), self.emitters, self.receiver, self.duration_s, rng)
                for k in range(k_rx)]


def _observe(p: PDWs, emitters: list[Emitter], rx: Receiver, duration_s: float, rng) -> PDWs:
    """Receiver impairments (false alarms, measurement noise, misses), as in ``Scenario.generate``."""
    n_spur = rng.poisson(rx.spurious_rate_hz * duration_s) if rx.spurious_rate_hz > 0 else 0
    if n_spur:
        pws = [e.pw_s for e in emitters] or [1e-6]
        p = PDWs.concatenate([p, PDWs(rng.uniform(0, duration_s, n_spur), rng.uniform(*rx.band_hz, n_spur),
                                      rng.uniform(min(pws) * 0.5, max(pws) * 1.5, n_spur),
                                      rng.uniform(rx.sensitivity_db, 0.0, n_spur), np.full(n_spur, -1))])
    p = p.sorted()
    n = len(p)
    if n == 0:
        return p
    toa = p.toa + rng.normal(0, rx.toa_noise_s, n)
    freq = p.freq + rng.normal(0, rx.freq_noise_hz, n)
    pw = np.abs(p.pw * (1.0 + rng.normal(0, rx.pw_noise_frac, n)))
    amp = p.amp + rng.normal(0, rx.amp_noise_db, n)
    keep = (amp >= rx.sensitivity_db) & (rng.random(n) >= rx.miss_prob)
    return PDWs(toa, freq, pw, amp, p.label).subset(keep).sorted()


def demo_scene(seed: int = 7, duration_s: float = 0.1, sigma_toa_ns: float = 30.0, sigma_clock_ns: float = 10.0,
               miss_prob: float = 0.05, spurious_rate_hz: float = 500.0) -> ChainScene:
    """Four receivers about 20 km apart and four generic emitters (one inside the array, three outside)."""
    em = [
        Emitter("constant 1 ms", "constant", [1000e-6], 3.05e9, 4.0e-6),
        Emitter("3-position stagger", "stagger", [700e-6, 850e-6, 920e-6], 5.60e9, 1.0e-6),
        Emitter("high PRF 90 µs", "constant", [90e-6], 9.40e9, 0.5e-6),
        Emitter("5% jitter", "jitter", [500e-6], 9.20e9, 0.8e-6, jitter_frac=0.05),
    ]
    rx = Receiver(toa_noise_s=sigma_toa_ns * 1e-9, miss_prob=miss_prob, spurious_rate_hz=spurious_rate_hz)
    return ChainScene(em, [(9.0, 9.0), (25.0, -8.0), (-5.0, 14.0), (-25.0, 30.0)],
                      [(0.0, 0.0), (18.0, 4.0), (6.0, 20.0), (-12.0, 10.0)], rx, sigma_clock_ns * 1e-9,
                      duration_s, seed)


# ---------------------------------------------------------------------------
# Step 1: pulse trains per receiver
# ---------------------------------------------------------------------------

@dataclass
class TrainInfo:
    receiver: int
    indices: np.ndarray        # into that receiver's stream, in time order
    toa: np.ndarray
    pri_s: float
    freq_hz: float
    pw_s: float
    kind: str = "periodic"
    truth: int = -1            # majority true label (-1 when unknown)
    purity: float = float("nan")


def _train(stream: PDWs, k: int, idx: np.ndarray, pri: float, kind: str) -> TrainInfo:
    idx = idx[np.argsort(stream.toa[idx], kind="stable")]
    lab = stream.label[idx]
    vals, cnt = np.unique(lab, return_counts=True)
    return TrainInfo(k, idx, stream.toa[idx], float(pri), float(np.median(stream.freq[idx])),
                     float(np.median(stream.pw[idx])), kind, int(vals[np.argmax(cnt)]), float(cnt.max() / idx.size))


def extract_trains(streams: list[PDWs], method: str = "sdif", config: DeinterleaveConfig | None = None,
                   use_truth: bool = False) -> list[list[TrainInfo]]:
    """Deinterleave every receiver's stream. ``use_truth`` skips deinterleaving and uses the labels."""
    cfg = config or DeinterleaveConfig(presort=True)
    out = []
    for k, s in enumerate(streams):
        if use_truth:
            # median interval: the same value at every receiver, also for a stagger
            trains = [_train(s, k, np.nonzero(s.label == e)[0], float(np.median(np.diff(s.toa[s.label == e]))), "truth")
                      for e in np.unique(s.label[s.label >= 0]) if np.count_nonzero(s.label == e) > 3]
        else:
            res = deinterleave(s, method, cfg)
            trains = [_train(s, k, tr.indices, tr.pri_s, tr.kind) for tr in res.trains]
        out.append(trains)
    return out


# ---------------------------------------------------------------------------
# Step 2: the same emitter at different receivers
# ---------------------------------------------------------------------------

def signature_distance(a: TrainInfo, b: TrainInfo, freq_tol_hz: float = 3e6, pw_tol: float = 0.25,
                       pri_tol: float = 0.02) -> float:
    """Normalized mismatch of two trains' frequency, pulse width and PRI (< 1 means "same emitter")."""
    d = max(abs(a.freq_hz - b.freq_hz) / freq_tol_hz, abs(a.pw_s - b.pw_s) / (pw_tol * max(a.pw_s, b.pw_s)))
    if np.isfinite(a.pri_s) and np.isfinite(b.pri_s):
        d = max(d, abs(a.pri_s - b.pri_s) / (pri_tol * max(a.pri_s, b.pri_s)))
    return float(d)


def associate(trains: list[list[TrainInfo]], **tol) -> list[dict[int, TrainInfo]]:
    """Group trains across receivers; each group maps receiver index -> train (at most one per receiver)."""
    used = [np.zeros(len(t), bool) for t in trains]
    groups = []
    for r, mine in enumerate(trains):
        for i in np.argsort([-t.indices.size for t in mine]):
            if used[r][i]:
                continue
            group = {r: mine[i]}
            used[r][i] = True
            for s in range(r + 1, len(trains)):
                d = [signature_distance(mine[i], t, **tol) if not used[s][j] else np.inf for j, t in enumerate(trains[s])]
                if d and min(d) < 1.0:
                    j = int(np.argmin(d))
                    group[s] = trains[s][j]
                    used[s][j] = True
            if len(group) >= 2:
                groups.append(group)
    return groups


# ---------------------------------------------------------------------------
# Step 3: TDOA from pulse arrival times
# ---------------------------------------------------------------------------

@dataclass
class TDOACandidate:
    tdoa_s: float
    n: int                     # pulse pairs averaged
    std_s: float               # spread of the paired differences (about sqrt(2) sigma_TOA)
    ref_pulses: np.ndarray     # which reference pulses took part (for the covariance)


def toa_differences(toa: np.ndarray, toa_ref: np.ndarray, max_s: float):
    """All differences toa[i] - toa_ref[j] with |difference| <= max_s. Returns (diff, i, j)."""
    lo = np.searchsorted(toa_ref, toa - max_s, side="left")
    hi = np.searchsorted(toa_ref, toa + max_s, side="right")
    cnt = hi - lo
    ia = np.repeat(np.arange(toa.size), cnt)
    ir = np.repeat(lo, cnt) + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    return toa[ia] - toa_ref[ir], ia, ir


def tdoa_candidates(toa: np.ndarray, toa_ref: np.ndarray, max_s: float, sigma_toa_s: float, rel: float = 0.6,
                    max_candidates: int = 6) -> list[TDOACandidate]:
    """TDOA candidates from two trains of the same emitter.

    The true TDOA is where the pairwise differences pile up. A short PRI gives several piles,
    one PRI apart; every pile at least ``rel`` as tall as the tallest is returned.
    """
    diff, _, ir = toa_differences(toa, toa_ref, max_s)
    if diff.size < 3:
        return []
    order = np.argsort(diff)
    d, ir = diff[order], ir[order]
    width = 8.0 * np.sqrt(2.0) * sigma_toa_s
    count = np.searchsorted(d, d + width, side="right") - np.arange(d.size)
    free = np.ones(d.size, bool)
    out: list[TDOACandidate] = []
    while len(out) < max_candidates:
        c = np.where(free, count, 0)
        i = int(np.argmax(c))
        n = int(c[i])
        if n < 3 or (out and n < rel * out[0].n):
            break
        m = d[i:i + n]
        out.append(TDOACandidate(float(m.mean()), n, float(m.std()), ir[i:i + n]))
        free &= np.abs(d - m.mean()) > width
    return out


def tdoa_covariance(cands: list[TDOACandidate], sigma_toa_s: float, sigma_clock_s: float) -> np.ndarray:
    """Covariance of an emitter's averaged TDOAs (all against one reference receiver).

    Var_i = 2 sigma^2 / n_i + 2 sigma_c^2;  Cov_ij = sigma^2 n_ij / (n_i n_j) + sigma_c^2,
    where n_ij counts reference pulses used by both pairs.
    """
    m = len(cands)
    cov = np.full((m, m), sigma_clock_s ** 2)
    for i, a in enumerate(cands):
        cov[i, i] = 2 * sigma_toa_s ** 2 / a.n + 2 * sigma_clock_s ** 2
        for j in range(i + 1, m):
            n_ij = np.intersect1d(a.ref_pulses, cands[j].ref_pulses).size
            cov[i, j] = cov[j, i] = sigma_toa_s ** 2 * n_ij / (a.n * cands[j].n) + sigma_clock_s ** 2
    return cov


# ---------------------------------------------------------------------------
# Step 4: position
# ---------------------------------------------------------------------------

@dataclass
class EmitterFix:
    receivers: list[int]                 # reference first
    trains: dict[int, TrainInfo]
    tdoa_s: np.ndarray
    n_pairs: list[int]
    n_ambiguities: int                   # candidate combinations tried (1 = unambiguous)
    resolved: bool                       # False when ambiguous and no redundancy to decide
    fix: Fix
    chi2_runner_up: float = float("nan")
    truth: int = -1
    error_m: float = float("nan")
    inside: bool | None = None

    @property
    def pri_s(self) -> float:
        return self.trains[self.receivers[0]].pri_s

    @property
    def freq_hz(self) -> float:
        return self.trains[self.receivers[0]].freq_hz


@dataclass
class ChainResult:
    scene: ChainScene
    streams: list[PDWs]
    trains: list[list[TrainInfo]]
    fixes: list[EmitterFix]
    skipped: list[str] = field(default_factory=list)


def locate_group(scene: ChainScene, group: dict[int, TrainInfo], sigma_toa_s: float | None = None,
                 sigma_clock_s: float | None = None, search_km: float = 80.0) -> EmitterFix | None:
    """TDOAs and a surface fix for one associated emitter; None when fewer than three receivers pair up."""
    sig = scene.receiver.toa_noise_s if sigma_toa_s is None else sigma_toa_s
    sig_c = scene.sigma_clock_s if sigma_clock_s is None else sigma_clock_s
    rxs = sorted(group)
    ref = rxs[0]
    used, cand_lists = [ref], []
    for r in rxs[1:]:
        base_s = np.linalg.norm(scene.receivers_ecef[r] - scene.receivers_ecef[ref]) / C
        cands = tdoa_candidates(group[r].toa, group[ref].toa, base_s + 6 * (sig + sig_c), sig)
        if cands:
            used.append(r)
            cand_lists.append(cands)
    if len(used) < 3:
        return None
    sites = scene.receivers_ecef[used]
    best, runner, n_combo = None, np.inf, 0
    for combo in itertools.islice(itertools.product(*cand_lists), 128):
        n_combo += 1
        z = np.array([c.tdoa_s for c in combo])
        prob = TDOA(sites, sig, cov=tdoa_covariance(list(combo), sig, sig_c))
        fix = locate(prob, z, scene.frame, half_km=search_km)
        if best is None or fix.chi2 < best[0].chi2:
            if best is not None:
                runner = best[0].chi2
            best = (fix, combo, z)
        else:
            runner = min(runner, fix.chi2)
    fix, combo, z = best
    resolved = n_combo == 1 or (len(used) >= 4 and runner > max(4 * fix.chi2, 20.0))
    truth = group[ref].truth
    out = EmitterFix(used, {r: group[r] for r in used}, z, [c.n for c in combo], n_combo, resolved, fix,
                     float(runner) if n_combo > 1 else float("nan"), truth)
    if 0 <= truth < len(scene.emitters_ecef):
        x = scene.emitters_ecef[truth]
        out.error_m = float(np.hypot(*fix.offset_en(x)))
        out.inside = fix.contains(x)
    return out


def run_chain(scene: ChainScene, method: str = "sdif", config: DeinterleaveConfig | None = None,
              use_truth: bool = False, streams: list[PDWs] | None = None) -> ChainResult:
    """Generate (or take) the per-receiver streams and run all four steps."""
    streams = scene.generate() if streams is None else streams
    trains = extract_trains(streams, method, config, use_truth)
    fixes, skipped = [], []
    for group in associate(trains):
        ef = locate_group(scene, group)
        if ef is None:
            t = next(iter(group.values()))
            skipped.append(f"train near {t.freq_hz / 1e9:.3f} GHz seen at only {len(group)} receiver(s)")
        else:
            fixes.append(ef)
    return ChainResult(scene, streams, trains, fixes, skipped)


def ellipse_vs_pulses(scene: ChainScene, emitter: int, n_pulses=(1, 3, 10, 30, 100, 300, 1000, 3000)):
    """95 % ellipse major semi-axis (m) against the number of pulses averaged, with and without clock error.

    With the same N pulses in every pair the TDOA covariance is (sigma^2/N + sigma_c^2)(I + 11^T),
    so the ellipse simply scales with sqrt(sigma^2/N + sigma_c^2).
    """
    x = scene.emitters_ecef[emitter]
    unit = TDOA(scene.receivers_ecef, 1e-9)
    per_ns = locate(unit, unit.model(x), scene.frame, x0=x).summary()[0]
    n = np.asarray(n_pulses, dtype=float)
    sig, sig_c = scene.receiver.toa_noise_s * 1e9, scene.sigma_clock_s * 1e9
    return n, per_ns * np.sqrt(sig ** 2 / n + sig_c ** 2), per_ns * sig / np.sqrt(n)


def report_lines(res: ChainResult) -> list[str]:
    sc = res.scene
    head = (f"{len(sc.receivers_ecef)} receivers, {len(sc.emitters)} emitters, {sc.duration_s * 1e3:.0f} ms; "
            f"TOA noise {sc.receiver.toa_noise_s * 1e9:.0f} ns per pulse, clock offsets {sc.sigma_clock_s * 1e9:.0f} ns")
    counts = ("pulses per receiver: " + ", ".join(str(len(s)) for s in res.streams)
              + "; trains found: " + ", ".join(str(len(t)) for t in res.trains))
    cols = (f"{'emitter':<20} {'f GHz':>6} {'PRI us':>8} {'rx':>3} {'pairs':>6} {'ambig':>6} {'error m':>8} "
            f"{'95% ellipse m':>15} {'in':>3} {'chi2':>6}")
    lines = [head, counts, cols]
    for f in sorted(res.fixes, key=lambda f: f.truth):
        name = sc.emitters[f.truth].name if 0 <= f.truth < len(sc.emitters) else "?"
        maj, mnr, _ = f.fix.summary()
        amb = "no" if f.n_ambiguities == 1 else (f"{f.n_ambiguities} ok" if f.resolved else f"{f.n_ambiguities} ??")
        lines.append(f"{name:<20} {f.freq_hz / 1e9:6.3f} {f.pri_s * 1e6:8.1f} {len(f.receivers):3d} "
                     f"{min(f.n_pairs):6d} {amb:>6} {f.error_m:8.1f} {maj:8.1f} x {mnr:4.1f} "
                     f"{'yes' if f.inside else 'NO':>3} {f.fix.chi2:6.2f}")
    lines += [f"skipped: {s}" for s in res.skipped]
    return lines
