"""Streaming (online) pulse deinterleaving with bearing tracking.

The batch algorithms in :mod:`.algorithms` collect every pulse, then analyse
PRI. A real-time receiver cannot wait: pulses arrive continuously, emitters
appear and disappear, platforms move, and an answer is needed within
milliseconds. This module is the streaming counterpart::

    PDW stream -> gate against live clusters (frequency, pulse width, predicted AOA)
               -> update the winner's running statistics and its AOA tracker
               -> or start a new tentative cluster
    every 10 ms -> decay weights, merge converged clusters, declare / age off
    afterwards  -> split clusters that swallowed two emitters (Gaussian mixture + BIC),
                   or split them by PRI with the batch deinterleaver

* **Gate.** A normalized distance in frequency, log pulse width and bearing,
  ``d2 = (df/sf)^2 + (dlnPW/sp)^2 + (wrap(dAOA)/sa)^2``; a pulse joins the
  closest live cluster inside the gate, else it starts a new one.
* **Bearings live on a circle.** The mean of 359 deg and 1 deg is 0 deg, not
  180 deg. The tracker is a constant-velocity Kalman filter on
  (sin theta, cos theta), so a cluster follows a moving platform through
  north and predicts where the bearing will be after a gap. Two simpler modes
  are kept for comparison: ``circular`` (running mean of sin/cos) and
  ``naive`` (running mean of raw degrees, which breaks at north).
* **Declare, merge, age off.** A cluster's weight grows by one per pulse and
  decays with time constant ``weight_tau_s``. It is declared when the weight
  passes ``declare_weight``, so isolated false alarms never become emitters.
  Declared clusters that have converged are merged; silent ones age off.

Works without bearings too (``aoa_mode="none"`` is selected automatically for
streams with no AOA), but then only frequency and pulse width separate
emitters.

The method follows standard ESM practice (cell clustering on monopulse
parameters, then PRI analysis per cell); see R. G. Wiley, *ELINT: The
Interception and Analysis of Radar Signals*, Artech House, 2006.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .algorithms import DeinterleaveConfig, DeinterleaveResult, Train, deinterleave
from .pdw import PDWs
from .scenario import Emitter, Receiver, Scenario

AOA_MODES = ("kalman", "circular", "naive", "none")


def wrap_deg(a):
    """Wrap degrees to [-180, 180)."""
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def circular_mean_deg(a) -> float:
    r = np.radians(np.asarray(a, dtype=float))
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360.0)


@dataclass
class StreamConfig:
    sigma_freq_hz: float = 2e6        # per-pulse frequency measurement noise
    sigma_log_pw: float = math.log(1.05)  # per-pulse pulse-width noise (5 %)
    sigma_aoa_deg: float = 3.0        # per-pulse bearing noise
    aoa_mode: str = "kalman"          # one of AOA_MODES
    kalman_q: float = 2e-3            # process noise: how fast the bearing rate may change
    gate: float = 16.0                # max normalized distance^2 (~99.9 % of chi-square, 3 dof)
    alpha_min: float = 0.02           # floor on the running-average gain (forgets old pulses)
    mean_alpha: float = 0.05          # gain of the "circular" / "naive" bearing averages
    weight_tau_s: float = 0.25        # decay time constant of a cluster's weight
    declare_weight: float = 12.0      # weight needed to declare a cluster an emitter
    merge_threshold: float = 4.0      # normalized distance^2 below which declared clusters merge
    age_off_s: float = 0.3            # silence after which a cluster is closed
    housekeeping_s: float = 0.01      # period of the decay / merge / age-off tick

    def __post_init__(self) -> None:
        if self.aoa_mode not in AOA_MODES:
            raise ValueError(f"aoa_mode must be one of {AOA_MODES}")


# ---------------------------------------------------------------------------
# Bearing trackers
# ---------------------------------------------------------------------------

class AOAKalman:
    """Constant-velocity Kalman filter on (sin, cos) of the bearing.

    The sin and cos channels share one model and one covariance, so the
    4-state filter separates exactly into two 2-state filters with a common
    2x2 covariance [[p11, p12], [p12, p22]]; this is that filter in scalars.
    """

    __slots__ = ("c", "dc", "ds", "p11", "p12", "p22", "q", "r", "s", "t")

    def __init__(self, aoa_deg: float, t: float, sigma_deg: float = 3.0, q: float = 2e-3):
        th = math.radians(aoa_deg)
        self.s, self.c, self.ds, self.dc = math.sin(th), math.cos(th), 0.0, 0.0
        self.r = math.radians(sigma_deg) ** 2
        self.p11, self.p12, self.p22 = self.r, 0.0, 0.05
        self.q, self.t = q, t

    def _predict(self, t: float):
        dt = max(t - self.t, 0.0)
        q = self.q
        p11 = self.p11 + 2 * dt * self.p12 + dt * dt * self.p22 + q * dt ** 3 / 3
        p12 = self.p12 + dt * self.p22 + q * dt * dt / 2
        p22 = self.p22 + q * dt
        return self.s + self.ds * dt, self.c + self.dc * dt, p11, p12, p22

    def aoa(self, t: float) -> tuple[float, float]:
        """Predicted bearing (deg) and the standard deviation (deg) of a new measurement about it."""
        s, c, p11, _, _ = self._predict(t)
        return math.degrees(math.atan2(s, c)) % 360.0, math.degrees(math.sqrt(p11 + self.r))

    def update(self, t: float, aoa_deg: float) -> None:
        s, c, p11, p12, p22 = self._predict(t)
        th = math.radians(aoa_deg)
        k1, k2 = p11 / (p11 + self.r), p12 / (p11 + self.r)
        es, ec = math.sin(th) - s, math.cos(th) - c
        self.s, self.c = s + k1 * es, c + k1 * ec
        self.ds, self.dc = self.ds + k2 * es, self.dc + k2 * ec
        self.p11, self.p12, self.p22 = (1 - k1) * p11, (1 - k1) * p12, p22 - k2 * p12
        self.t = t

    @property
    def rate_dps(self) -> float:
        """Bearing rate (deg/s) from the state: d(atan2(s, c))/dt."""
        return math.degrees((self.c * self.ds - self.s * self.dc) / (self.s ** 2 + self.c ** 2))


class AOAMean:
    """Non-tracking bearing estimates: ``circular`` (running mean of sin/cos) or ``naive`` (of raw degrees)."""

    __slots__ = ("alpha", "c", "mode", "s", "sigma", "v")
    rate_dps = 0.0

    def __init__(self, aoa_deg: float, t: float, mode: str, sigma_deg: float = 3.0, alpha: float = 0.05):
        self.mode, self.alpha, self.sigma = mode, alpha, 1.2 * sigma_deg
        th = math.radians(aoa_deg)
        self.s, self.c, self.v = math.sin(th), math.cos(th), aoa_deg

    def aoa(self, t: float) -> tuple[float, float]:
        if self.mode == "circular":
            return math.degrees(math.atan2(self.s, self.c)) % 360.0, self.sigma
        return self.v, self.sigma

    def update(self, t: float, aoa_deg: float) -> None:
        if self.mode == "circular":
            th = math.radians(aoa_deg)
            self.s += self.alpha * (math.sin(th) - self.s)
            self.c += self.alpha * (math.cos(th) - self.c)
        else:  # no wrap: 359 -> 1 drags the mean through 180
            self.v += self.alpha * (aoa_deg - self.v)


def track_bearing(toa, aoa_deg, mode: str = "kalman", config: StreamConfig | None = None) -> np.ndarray:
    """Run one tracker over a single emitter's pulses; returns the predicted bearing before each update."""
    cfg = config or StreamConfig()
    toa, aoa_deg = np.asarray(toa, float), np.asarray(aoa_deg, float)
    trk = _make_tracker(float(aoa_deg[0]), float(toa[0]), mode, cfg)
    est = np.empty(toa.size)
    for i, (t, a) in enumerate(zip(toa.tolist(), aoa_deg.tolist())):
        est[i] = trk.aoa(t)[0]
        trk.update(t, a)
    return est


def _make_tracker(aoa: float, t: float, mode: str, cfg: StreamConfig):
    if mode == "kalman":
        return AOAKalman(aoa, t, cfg.sigma_aoa_deg, cfg.kalman_q)
    return AOAMean(aoa, t, mode, cfg.sigma_aoa_deg, cfg.mean_alpha)


# ---------------------------------------------------------------------------
# Clusters and the streaming loop
# ---------------------------------------------------------------------------

class _Cluster:
    __slots__ = (
        "declared_at",
        "id",
        "idx",
        "mu_f",
        "mu_p",
        "n",
        "res",
        "sf",
        "sp",
        "t_first",
        "t_last",
        "trk",
        "var_f",
        "var_p",
        "w",
    )

    def __init__(self, cid: int, f: float, lpw: float, aoa: float, t: float, i: int, cfg: StreamConfig):
        self.id = cid
        self.mu_f, self.mu_p = f, lpw
        self.var_f, self.var_p = cfg.sigma_freq_hz ** 2, cfg.sigma_log_pw ** 2
        self.sf, self.sp = cfg.sigma_freq_hz, cfg.sigma_log_pw
        self.trk = _make_tracker(aoa, t, cfg.aoa_mode, cfg) if (cfg.aoa_mode != "none" and not math.isnan(aoa)) else None
        self.n, self.w = 1, 1.0
        self.t_first = self.t_last = t
        self.idx, self.res = [i], [0.0]
        self.declared_at: float | None = None

    def d2(self, f: float, lpw: float, aoa: float, t: float) -> float:
        d = ((f - self.mu_f) / self.sf) ** 2 + ((lpw - self.mu_p) / self.sp) ** 2
        if self.trk is not None and not math.isnan(aoa):
            a_hat, a_sig = self.trk.aoa(t)
            d += (_wrap(aoa - a_hat) / a_sig) ** 2
        return d

    def add(self, f: float, lpw: float, aoa: float, t: float, i: int, cfg: StreamConfig) -> None:
        if not math.isnan(aoa):
            if self.trk is None:
                if cfg.aoa_mode != "none":
                    self.trk = _make_tracker(aoa, t, cfg.aoa_mode, cfg)
                self.res.append(0.0)
            else:
                self.res.append(_wrap(aoa - self.trk.aoa(t)[0]))
                self.trk.update(t, aoa)
        else:
            self.res.append(0.0)
        self.n += 1
        a = max(1.0 / self.n, cfg.alpha_min)
        df, dp = f - self.mu_f, lpw - self.mu_p
        self.mu_f += a * df
        self.mu_p += a * dp
        self.var_f = (1 - a) * (self.var_f + a * df * df)
        self.var_p = (1 - a) * (self.var_p + a * dp * dp)
        self.sf = max(math.sqrt(self.var_f), cfg.sigma_freq_hz)
        self.sp = max(math.sqrt(self.var_p), cfg.sigma_log_pw)
        self.w += 1.0
        self.t_last = t
        self.idx.append(i)

    def absorb(self, other: _Cluster, cfg: StreamConfig) -> None:
        nb, ns = self.n, other.n
        self.mu_f = (nb * self.mu_f + ns * other.mu_f) / (nb + ns)
        self.mu_p = (nb * self.mu_p + ns * other.mu_p) / (nb + ns)
        self.var_f = (nb * self.var_f + ns * other.var_f) / (nb + ns)
        self.var_p = (nb * self.var_p + ns * other.var_p) / (nb + ns)
        self.sf = max(math.sqrt(self.var_f), cfg.sigma_freq_hz)
        self.sp = max(math.sqrt(self.var_p), cfg.sigma_log_pw)
        self.n += ns
        self.w += other.w
        self.idx += other.idx
        self.res += other.res
        self.t_first, self.t_last = min(self.t_first, other.t_first), max(self.t_last, other.t_last)


@dataclass
class Intercept:
    """One emitter as the streaming deinterleaver saw it."""

    id: int
    indices: np.ndarray            # pulses (positions in the input PDWs), in time order
    t_first: float
    t_last: float
    declared_at: float             # time the cluster was declared (latency = declared_at - t_first)
    freq_hz: float
    pw_s: float
    aoa_deg: float                 # bearing at the end of the intercept (NaN without AOA)
    aoa_rate_dps: float
    pri_s: float                   # NaN when too few pulses
    pri_spread: float              # half the 5-95 % spread of the intervals near the PRI, as a fraction
    aoa_residual_deg: np.ndarray = field(repr=False, default=None)  # type: ignore[assignment]

    @property
    def n_pulses(self) -> int:
        return int(self.indices.size)


@dataclass
class StreamResult:
    labels: np.ndarray             # intercept id per input pulse, -1 = unassigned
    intercepts: list[Intercept] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)   # {"t", "kind": declare|merge|age_off, "id", ...}

    @property
    def n_emitters(self) -> int:
        return len(self.intercepts)

    def as_deinterleave_result(self) -> DeinterleaveResult:
        """Relabel 0..n-1 in intercept order, for :func:`ew_toolbox.deinterleave.metrics.score`."""
        labels = np.full(self.labels.size, -1, dtype=int)
        trains = []
        for k, it in enumerate(self.intercepts):
            labels[it.indices] = k
            trains.append(Train(it.indices, it.pri_s))
        return DeinterleaveResult(labels, trains)


def estimate_pri(toa, min_pri_s: float = 20e-6, max_pri_s: float = 8e-3, bin_s: float = 5e-6) -> tuple[float, float]:
    """PRI of a single pulse train from its first differences: histogram peak, refined by the mean nearby.

    Returns (pri_s, spread); spread is half the 5-95 % width of the intervals near the peak, as a
    fraction of the PRI (about 0 for a stable PRI, about the jitter fraction for a jittered one).
    """
    d = np.diff(np.sort(np.asarray(toa, dtype=float)))
    d = d[(d > min_pri_s) & (d < max_pri_s)]
    if d.size < 10:
        return float("nan"), float("nan")
    h, e = np.histogram(d, bins=np.arange(min_pri_s, max_pri_s + bin_s, bin_s))
    pk = e[int(np.argmax(h))] + bin_s / 2
    for _ in range(2):  # a jittered PRI has a flat-topped histogram: re-centre on the median before averaging
        pk = float(np.median(d[np.abs(d - pk) < 0.25 * pk]))
    near = d[np.abs(d - pk) < 0.2 * pk]
    lo, hi = np.percentile(near, [5, 95])
    return float(near.mean()), float((hi - lo) / 2 / near.mean())


class StreamingDeinterleaver:
    """Feed pulses one at a time with :meth:`push` (in time order); call :meth:`finish` for the result."""

    def __init__(self, config: StreamConfig | None = None):
        self.cfg = config or StreamConfig()
        self.live: list[_Cluster] = []
        self.done: list[_Cluster] = []
        self.events: list[dict] = []
        self._next_id = 0
        self._t_hk: float | None = None
        self._i = 0
        self._decay = math.exp(-self.cfg.housekeeping_s / self.cfg.weight_tau_s)

    def push(self, toa: float, freq: float, pw: float, aoa: float = float("nan")) -> None:
        cfg = self.cfg
        if self._t_hk is None:
            self._t_hk = toa
        while toa >= self._t_hk + cfg.housekeeping_s:
            self._t_hk += cfg.housekeeping_s
            self._housekeep(self._t_hk)
        lpw = math.log(pw)
        best, bd = None, cfg.gate
        for c in self.live:
            if abs(freq - c.mu_f) > 4.5 * c.sf:       # cheap pre-check: skip far-off clusters
                continue
            d = c.d2(freq, lpw, aoa, toa)
            if d < bd:
                best, bd = c, d
        if best is None:
            self.live.append(_Cluster(self._next_id, freq, lpw, aoa, toa, self._i, cfg))
            self._next_id += 1
        else:
            best.add(freq, lpw, aoa, toa, self._i, cfg)
        self._i += 1

    def _housekeep(self, t: float) -> None:
        cfg = self.cfg
        for c in self.live:
            c.w *= self._decay
            if c.declared_at is None and c.w >= cfg.declare_weight:
                c.declared_at = t
                self.events.append({"t": t, "kind": "declare", "id": c.id})
        # merge converged clusters (the larger absorbs the smaller); only declared clusters take part
        dec = sorted((c for c in self.live if c.declared_at is not None), key=lambda c: -c.n)
        k = 0
        while k < len(dec):
            j = k + 1
            while j < len(dec):
                a, b = dec[k], dec[j]
                dm = ((a.mu_f - b.mu_f) ** 2 / (a.sf ** 2 + b.sf ** 2) + (a.mu_p - b.mu_p) ** 2 / (a.sp ** 2 + b.sp ** 2))
                if a.trk is not None and b.trk is not None:
                    dm += _wrap(a.trk.aoa(t)[0] - b.trk.aoa(t)[0]) ** 2 / (2 * cfg.sigma_aoa_deg ** 2)
                if dm < cfg.merge_threshold:
                    self.events.append({"t": t, "kind": "merge", "id": b.id, "into": a.id})
                    a.absorb(b, cfg)
                    dec.pop(j)
                    self.live.remove(b)
                else:
                    j += 1
            k += 1
        keep = []
        for c in self.live:
            if t - c.t_last > cfg.age_off_s:
                if c.declared_at is not None:
                    self.done.append(c)
                    self.events.append({"t": t, "kind": "age_off", "id": c.id, "n": c.n})
            else:
                keep.append(c)
        self.live = keep

    def clusters(self) -> list[_Cluster]:
        """Declared clusters so far (closed ones first)."""
        return self.done + [c for c in self.live if c.declared_at is not None]


def _intercept(pdws: PDWs, idx: np.ndarray, cid: int, declared_at: float, res: np.ndarray,
               rate: float = float("nan")) -> Intercept:
    order = np.argsort(pdws.toa[idx], kind="stable")
    idx, res = idx[order], np.asarray(res, dtype=float)[order]
    toa = pdws.toa[idx]
    pri, spread = estimate_pri(toa)
    aoa = pdws.aoa[idx]
    fin = np.isfinite(aoa)
    aoa_end = circular_mean_deg(aoa[fin][-20:]) if fin.any() else float("nan")
    if math.isnan(rate) and fin.sum() >= 40 and toa[-1] > toa[0]:
        # bearing rate from a line fit to the unwrapped bearing
        un = np.degrees(np.unwrap(np.radians(_smooth_circular(aoa[fin]))))
        rate = float(np.polyfit(toa[fin], un, 1)[0])
    return Intercept(cid, idx, float(toa[0]), float(toa[-1]), float(declared_at), float(np.median(pdws.freq[idx])),
                     float(np.exp(np.median(np.log(pdws.pw[idx])))), aoa_end, float(rate), pri, spread, res)


def _smooth_circular(a_deg: np.ndarray, k: int = 15) -> np.ndarray:
    """Moving circular mean, so noise cannot fake a 360-degree wrap when unwrapping."""
    r = np.radians(a_deg)
    w = np.ones(min(k, r.size)) / min(k, r.size)
    return np.degrees(np.arctan2(np.convolve(np.sin(r), w, "same"), np.convolve(np.cos(r), w, "same")))


def stream_deinterleave(pdws: PDWs, config: StreamConfig | None = None) -> StreamResult:
    """Run the streaming deinterleaver over a PDW set (pulses are fed in TOA order)."""
    cfg = config or StreamConfig()
    if not pdws.has_aoa and cfg.aoa_mode != "none":
        cfg = StreamConfig(**{**cfg.__dict__, "aoa_mode": "none"})
    order = np.argsort(pdws.toa, kind="stable")
    sd = StreamingDeinterleaver(cfg)
    for t, f, p, a in zip(pdws.toa[order].tolist(), pdws.freq[order].tolist(), pdws.pw[order].tolist(),
                          pdws.aoa[order].tolist()):
        sd.push(t, f, p, a)
    labels = np.full(len(pdws), -1, dtype=int)
    intercepts = []
    for c in sorted(sd.clusters(), key=lambda c: c.t_first):
        idx = order[np.asarray(c.idx, dtype=int)]
        rate = c.trk.rate_dps if isinstance(c.trk, AOAKalman) else float("nan")
        it = _intercept(pdws, idx, c.id, c.declared_at, np.asarray(c.res), rate)
        labels[it.indices] = it.id
        intercepts.append(it)
    return StreamResult(labels, intercepts, sd.events)


# ---------------------------------------------------------------------------
# Repairing merges: Gaussian mixture + BIC, and PRI
# ---------------------------------------------------------------------------

def gmm_em(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 200, restarts: int = 5) -> dict:
    """Diagonal-covariance Gaussian mixture by expectation-maximization; returns log-likelihood and BIC."""
    n, d = x.shape
    best = None
    for _ in range(restarts):
        mu = x[rng.choice(n, k, replace=False)]
        var = np.tile(x.var(0) + 1e-6, (k, 1))
        pi = np.full(k, 1.0 / k)
        ll = -np.inf
        for _ in range(iters):
            logp = -0.5 * np.sum((x[:, None, :] - mu) ** 2 / var + np.log(2 * np.pi * var), axis=2) + np.log(pi)
            m = logp.max(1, keepdims=True)
            ll_new = float((m[:, 0] + np.log(np.exp(logp - m).sum(1))).sum())
            r = np.exp(logp - m)
            r /= r.sum(1, keepdims=True)
            nk = r.sum(0) + 1e-9
            mu = (r.T @ x) / nk[:, None]
            var = (r.T @ x ** 2) / nk[:, None] - mu ** 2 + 1e-6
            pi = nk / n
            if abs(ll_new - ll) < 1e-7 * max(1.0, abs(ll_new)):
                ll = ll_new
                break
            ll = ll_new
        if best is None or ll > best["ll"]:
            best = {"ll": ll, "mu": mu, "var": var, "pi": pi, "resp": r}
    best["bic"] = -2 * best["ll"] + (k * 2 * d + (k - 1)) * np.log(n)
    return best


def split_merged(pdws: PDWs, result: StreamResult, config: StreamConfig | None = None, max_k: int = 3,
                 min_pulses: int = 60, min_weight: float = 0.05, seed: int = 0) -> StreamResult:
    """Ask each intercept "one Gaussian, or several?" and split it when BIC prefers several.

    Features: frequency, log pulse width and the bearing residual about the cluster's own track
    (so a moving emitter does not look like two), each scaled by its measurement noise.
    """
    cfg = config or StreamConfig()
    rng = np.random.default_rng(seed)
    out: list[Intercept] = []
    events = list(result.events)
    next_id = max((it.id for it in result.intercepts), default=-1) + 1
    for it in result.intercepts:
        idx = it.indices
        if idx.size < min_pulses:
            out.append(it)
            continue
        cols = [pdws.freq[idx] / cfg.sigma_freq_hz, np.log(pdws.pw[idx]) / cfg.sigma_log_pw]
        if np.isfinite(pdws.aoa[idx]).all():
            cols.append(it.aoa_residual_deg / cfg.sigma_aoa_deg)
        x = np.column_stack(cols)
        x = x - x.mean(0)
        fits = {k: gmm_em(x, k, rng) for k in range(1, max_k + 1)}
        k = min(fits, key=lambda j: fits[j]["bic"])
        if k == 1 or fits[k]["pi"].min() <= min_weight:
            out.append(it)
            continue
        comp = fits[k]["resp"].argmax(1)
        for j in range(k):
            sel = comp == j
            if not sel.any():
                continue
            new = _intercept(pdws, idx[sel], next_id, it.declared_at, it.aoa_residual_deg[sel])
            events.append({"t": it.t_last, "kind": "split", "id": new.id, "from": it.id, "by": "gmm"})
            out.append(new)
            next_id += 1
    return _relabel(pdws, out, events)


def split_by_pri(pdws: PDWs, result: StreamResult, method: str = "sdif", config: DeinterleaveConfig | None = None,
                 min_fraction: float = 0.15) -> StreamResult:
    """Run the batch PRI deinterleaver inside each intercept and split it when it holds several pulse trains.

    This is the classic two-stage ESM chain: cluster on monopulse parameters, then PRI analysis per cell.
    Pulses of a split intercept that follow none of its trains become unassigned.
    """
    cfg = config or DeinterleaveConfig()
    out: list[Intercept] = []
    events = list(result.events)
    next_id = max((it.id for it in result.intercepts), default=-1) + 1
    for it in result.intercepts:
        idx = it.indices
        trains = []
        if idx.size >= 2 * cfg.min_pulses_loose:
            res = deinterleave(pdws.subset(idx), method, cfg)
            trains = [tr for tr in res.trains if tr.indices.size >= max(cfg.min_pulses_loose, min_fraction * idx.size)]
        if len(trains) < 2:
            out.append(it)
            continue
        for tr in trains:
            new = _intercept(pdws, idx[tr.indices], next_id, it.declared_at, it.aoa_residual_deg[tr.indices])
            events.append({"t": it.t_last, "kind": "split", "id": new.id, "from": it.id, "by": "pri"})
            out.append(new)
            next_id += 1
    return _relabel(pdws, out, events)


def _relabel(pdws: PDWs, intercepts: list[Intercept], events: list[dict]) -> StreamResult:
    labels = np.full(len(pdws), -1, dtype=int)
    for it in intercepts:
        labels[it.indices] = it.id
    return StreamResult(labels, sorted(intercepts, key=lambda it: it.t_first), events)


# ---------------------------------------------------------------------------
# Scoring helpers and the demo scene
# ---------------------------------------------------------------------------

def purity_completeness(truth: np.ndarray, result: StreamResult, n_emitters: int) -> tuple[dict, dict]:
    """Purity per intercept (share of its pulses from its dominant emitter) and completeness per emitter
    (share of its pulses in its main intercept)."""
    truth = np.asarray(truth)
    purity = {}
    for it in result.intercepts:
        vals, cnt = np.unique(truth[it.indices], return_counts=True)
        purity[it.id] = (int(vals[np.argmax(cnt)]), float(cnt.max() / it.n_pulses))
    comp = {}
    for e in range(n_emitters):
        sel = truth == e
        lab = result.labels[sel]
        lab = lab[lab >= 0]
        comp[e] = float(np.unique(lab, return_counts=True)[1].max() / sel.sum()) if lab.size else 0.0
    return purity, comp


def declare_latency(truth: np.ndarray, pdws: PDWs, result: StreamResult, n_emitters: int) -> dict:
    """Seconds from each emitter's first pulse to the declaration of the intercept that holds most of it."""
    truth = np.asarray(truth)
    out = {}
    for e in range(n_emitters):
        sel = truth == e
        best, n_best = None, 0
        for it in result.intercepts:
            n = int(np.count_nonzero(truth[it.indices] == e))
            if n > n_best:
                best, n_best = it, n
        out[e] = float(best.declared_at - pdws.toa[sel].min()) if best is not None and sel.any() else float("nan")
    return out


def demo_scenario(seed: int = 21, duration_s: float = 2.0, aoa_noise_deg: float = 3.0, miss_prob: float = 0.1,
                  spurious_rate_hz: float = 300.0) -> Scenario:
    """Six generic emitters that exercise every part of the streaming chain.

    E1/E2 share frequency and pulse width (separable only by bearing or PRI); E3 is a moving
    platform whose bearing crosses north; E4 is on for only 0.6 s; E5/E6 are close in every
    parameter (3 deg and 8 MHz apart).
    """
    em = [
        Emitter("E1", "constant", [1000e-6], 9.400e9, 1.0e-6, aoa_deg=30.0),
        Emitter("E2", "constant", [1200e-6], 9.400e9, 1.0e-6, aoa_deg=120.0),
        Emitter("E3", "jitter", [400e-6], 9.200e9, 0.5e-6, jitter_frac=0.05, aoa_deg=350.0, aoa_rate_dps=15.0),
        Emitter("E4", "constant", [2000e-6], 3.000e9, 10.0e-6, aoa_deg=200.0, on_s=[0.4 * duration_s, 0.7 * duration_s]),
        Emitter("E5", "constant", [800e-6], 3.050e9, 4.0e-6, aoa_deg=250.0),
        Emitter("E6", "constant", [1100e-6], 3.058e9, 4.0e-6, aoa_deg=253.0),
    ]
    rx = Receiver(toa_noise_s=50e-9, freq_noise_hz=2e6, pw_noise_frac=0.05, miss_prob=miss_prob,
                  spurious_rate_hz=spurious_rate_hz, band_hz=(2.9e9, 9.5e9), aoa_noise_deg=aoa_noise_deg)
    return Scenario(em, rx, duration_s=duration_s, seed=seed)


def compare_modes(pdws: PDWs, modes=("naive", "circular", "kalman"), config: StreamConfig | None = None) -> list[dict]:
    """Ablation: each bearing mode, raw and after each split check, plus the batch deinterleaver.

    Needs ground-truth labels. ARI is computed on true-emitter pulses only.
    """
    from .metrics import adjusted_rand_index

    real = pdws.label >= 0
    base = (config or StreamConfig()).__dict__

    def ari(labels):
        return float(adjusted_rand_index(pdws.label[real], labels[real]))

    rows = []
    for mode in modes:
        cfg = StreamConfig(**{**base, "aoa_mode": mode})
        r = stream_deinterleave(pdws, cfg)
        g, q = split_merged(pdws, r, cfg), split_by_pri(pdws, r)
        rows.append({"method": f"stream, {mode} bearing", "ari": ari(r.labels), "n": r.n_emitters,
                     "ari_gmm": ari(g.labels), "n_gmm": g.n_emitters, "ari_pri": ari(q.labels), "n_pri": q.n_emitters})
    b = deinterleave(pdws, "sdif", DeinterleaveConfig(presort=True))
    rows.append({"method": "batch SDIF + presort (all pulses at once)", "ari": ari(b.labels), "n": b.n_emitters})
    return rows


def moving_emitter_track(seed: int = 21, duration_s: float = 6.0, rate_dps: float = 15.0, aoa_noise_deg: float = 3.0):
    """One emitter whose bearing crosses north: (toa, measured bearing, true bearing) for tracker comparisons."""
    em = Emitter("mover", "jitter", [400e-6], 9.2e9, 0.5e-6, jitter_frac=0.05, aoa_deg=350.0, aoa_rate_dps=rate_dps)
    p = Scenario([em], Receiver(miss_prob=0.1, aoa_noise_deg=aoa_noise_deg), duration_s=duration_s, seed=seed).generate()
    return p.toa, p.aoa, em.bearing(p.toa)
