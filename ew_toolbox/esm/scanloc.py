"""Locate a rotating radar from the moment its beam sweeps past each receiver.

A radar that turns at a steady rate sweeps its beam past one receiver, then the
next. The delay between the two, as a fraction of the rotation period, is the
angle the two receivers subtend at the radar. Every point that sees two
receivers under the same angle lies on a circular arc through both, so one
delay puts the radar on an arc. A second measurement finishes the fix:

* **Two receivers with synchronized clocks.** The time difference of arrival of
  individual pulses puts the radar on a hyperbola, which crosses the arc. A
  TDOA fix on its own needs three receivers.
* **Three receivers, clocks good to ten microseconds.** Two arcs cross. No pulse
  TDOA is used: a beam passage is timed to a fraction of a millisecond, so the
  clocks can be a thousand times looser than TDOA needs, and no
  direction-finding antenna is involved. This is the surveyor's three-point
  resection problem with the radar as the unknown station.

The chain, per receiver and then across receivers::

    sort pulses into emitters        frequency and pulse-width cells
    beam passages                    a parabola (in dB) through each main-beam burst -> its centre time
    rotation                         one period and one phase per receiver, by least squares over all turns
    scan angles                      phase differences as angles, with their covariance
    pulse TDOA (optional)            pulses seen by both receivers: main beam at one, sidelobes at the other
    fix                              scan angles (+ TDOA) -> position and error ellipse   (geoloc/)

What limits it, most important first:

* **Rotation that is not steady.** A rate that varies once per turn (wind on the
  antenna) shifts the angle by up to ``2 x ripple x sin(angle / 2)``, the same way
  on every turn, so averaging does not remove it and two receivers cannot see
  it. ``assumed_ripple`` widens the ellipse to cover a stated amount.
* **Sense of rotation.** The arc lies on one side of the baseline for a clockwise
  antenna and on the other for an anticlockwise one. With no redundancy the two
  answers fit equally well, so the sense has to be known (``clockwise``) or more
  measurements added; with ``clockwise=None`` both are solved and the better
  fit is reported.
* **Sidelobes for the TDOA.** The two receivers are never in the main beam
  together (unless they are closer than a beamwidth), so a pulse seen by both
  is in a sidelobe at one of them. Weak emitters give scan angles but no TDOA.
* **Motion.** The fix is the emitter's mean position over the dwell.

The idea of combining rotation phase with TDOA for two receivers is described
in one paragraph of G. Hoye and E. J. Opland, "Pulse Descriptor Word (PDW)
simulator - Version 1.0", FFI-rapport 2013/00048 (section 5.1), which gives no
equations; the measurement model, estimator and error analysis here are
written from the geometry. Everything is generic and synthetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..deinterleave import Emitter, PDWs, Receiver
from ..deinterleave.algorithms import DeinterleaveConfig, presort
from ..geoloc.geodesy import C, LocalFrame, azimuth
from ..geoloc.observables import TDOA, ScanAngle, Stacked
from ..geoloc.solver import Fix, locate
from .chain import toa_differences

# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

@dataclass
class ScanScene:
    """Rotating emitters and receivers in a local east/north frame; either may move in a straight line.

    Each emitter's ``scan_period_s`` is its rotation period. Received amplitude is the emitter's
    ``amp_db`` (its level in the main beam at 10 km) less the range loss, plus the antenna
    pattern towards that receiver at that instant.
    """

    emitters: list[Emitter]
    emitters_en_km: np.ndarray                    # (M, 2) at t = 0
    receivers_en_km: np.ndarray                   # (K, 2) at t = 0
    receiver: Receiver = field(default_factory=lambda: Receiver(
        toa_noise_s=30e-9, amp_noise_db=1.0, pw_noise_frac=0.05, spurious_rate_hz=200.0,
        detect_width_db=1.0, saturation_db=-10.0, toa_knee_db=30.0))
    sigma_clock_s: float = 10e-9                  # per-receiver clock offset
    clock_drift: float = 0.0                      # per-receiver clock rate error (1 sigma, s per s)
    duration_s: float = 20.0
    seed: int = 0
    emitters_vel_ms: np.ndarray | None = None     # (M, 2) east/north m/s
    receivers_vel_ms: np.ndarray | None = None    # (K, 2)
    frame: LocalFrame = field(default_factory=lambda: LocalFrame(35.0, -106.5, 1600.0))
    mast_m: float = 10.0

    def __post_init__(self) -> None:
        self.emitters_en_km = np.atleast_2d(np.asarray(self.emitters_en_km, dtype=float))
        self.receivers_en_km = np.atleast_2d(np.asarray(self.receivers_en_km, dtype=float))
        zero = lambda a, like: np.zeros_like(like) if a is None else np.atleast_2d(np.asarray(a, dtype=float))  # noqa: E731
        self.emitters_vel_ms = zero(self.emitters_vel_ms, self.emitters_en_km)
        self.receivers_vel_ms = zero(self.receivers_vel_ms, self.receivers_en_km)
        if any(e.scan_period_s <= 0 for e in self.emitters):
            raise ValueError("every emitter in a ScanScene needs a rotation period (scan_period_s)")
        k = len(self.receivers_en_km)
        self.clock_s, self.drift = np.zeros(k), np.zeros(k)
        self.phase_deg = np.zeros(len(self.emitters))

    def emitter_ecef(self, i: int, t=0.0):
        en = self.emitters_en_km[i] + np.multiply.outer(np.asarray(t, dtype=float), self.emitters_vel_ms[i]) / 1e3
        return self.frame.ground(en[..., 0], en[..., 1])

    def receiver_ecef(self, k: int, t=0.0):
        en = self.receivers_en_km[k] + np.multiply.outer(np.asarray(t, dtype=float), self.receivers_vel_ms[k]) / 1e3
        return self.frame.ground(en[..., 0], en[..., 1], self.frame.h + self.mast_m)

    @property
    def receivers_ecef(self) -> np.ndarray:
        """Receiver positions at mid-dwell, which is what the solver uses."""
        return np.array([self.receiver_ecef(k, self.duration_s / 2) for k in range(len(self.receivers_en_km))])

    def generate(self) -> list[PDWs]:
        """One PDW stream per receiver. ``label`` is the true emitter index (-1 = false alarm)."""
        rng = np.random.default_rng(self.seed)
        rx, k_rx = self.receiver, len(self.receivers_en_km)
        self.clock_s = rng.normal(0.0, self.sigma_clock_s, k_rx)
        self.drift = rng.normal(0.0, self.clock_drift, k_rx)
        parts: list[list[PDWs]] = [[] for _ in range(k_rx)]
        for i, em in enumerate(self.emitters):
            t, freq, pw, amp = em.emit(self.duration_s, rng)
            self.phase_deg[i] = rng.uniform(0, 360)
            if em.on_s is not None:
                on = (t >= em.on_s[0]) & (t < em.on_s[1])
                t, freq, pw, amp = t[on], freq[on], pw[on], amp[on]
            x = self.emitter_ecef(i, t)
            for k in range(k_rx):
                s = self.receiver_ecef(k, t)
                rng_m = np.linalg.norm(s - x, axis=-1)
                gain = em.scan_gain_db(t, np.degrees(azimuth(x, s)), self.phase_deg[i])
                arrive = t + rng_m / C
                parts[k].append(PDWs(arrive + self.clock_s[k] + self.drift[k] * arrive, freq, pw,
                                     amp - 20 * np.log10(rng_m / 10e3) + gain, np.full(t.size, i)))
        out = []
        for k in range(k_rx):
            p = PDWs.concatenate(parts[k])
            n_spur = rng.poisson(rx.spurious_rate_hz * self.duration_s) if rx.spurious_rate_hz > 0 else 0
            if n_spur:
                pws = [e.pw_s for e in self.emitters]
                fr = [e.freq_hz for e in self.emitters]
                p = PDWs.concatenate([p, PDWs(rng.uniform(0, self.duration_s, n_spur),
                                              rng.uniform(min(fr) - 50e6, max(fr) + 50e6, n_spur),
                                              rng.uniform(min(pws) * 0.5, max(pws) * 1.5, n_spur),
                                              rx.sensitivity_db + rng.exponential(3.0, n_spur), np.full(n_spur, -1))])
            n = len(p)
            real = p.label >= 0
            toa = p.toa + rng.normal(0, rx.toa_noise_s, n) * rx.toa_factor(p.amp)
            freq = p.freq + rng.normal(0, rx.freq_noise_hz, n)
            pw = np.abs(p.pw * (1.0 + rng.normal(0, rx.pw_noise_frac, n)))
            amp = p.amp + rng.normal(0, rx.amp_noise_db, n) * real
            keep = rx.detected(p.amp, amp, rng.random(n)) | ~real
            out.append(PDWs(toa, freq, pw, rx.clip(amp), p.label).subset(keep).sorted())
        return out


def demo_scene(seed: int = 1, n_receivers: int = 2, duration_s: float = 20.0, sigma_clock_ns: float = 10.0,
               ripple: float = 0.0, level_db: float = 0.0, moving: bool = False) -> ScanScene:
    """Three generic rotating radars 20 to 45 km from two receivers 10 km apart (or three, 12 km apart).

    ``level_db`` raises or lowers every emitter. At 0 the main beams are 45 to 55 dB above the
    receiver's sensitivity and most sidelobe pulses are detected. ``ripple`` is the fraction by
    which each antenna's rotation rate varies once per turn. ``moving`` gives the third radar 8 m/s.
    """
    def radar(name, pri, freq, pw, period, bw, pattern, floor, **kw):
        return Emitter(name, "jitter", [pri], freq, pw, amp_db=level_db, jitter_frac=0.02, scan_period_s=period,
                       beamwidth_deg=bw, sidelobe_db=floor, pattern=pattern, scan_ripple=ripple, **kw)

    em = [radar("A: 9.410 GHz, 2.5 s turn", 1.0e-3, 9.410e9, 0.8e-6, 2.5, 1.8, "cosine", -38.0, scan_ripple_deg=40.0),
          radar("B: 9.375 GHz, 2.0 s turn", 0.6e-3, 9.375e9, 0.3e-6, 2.0, 1.2, "sinc", -35.0, scan_ripple_deg=200.0),
          radar("C: 3.050 GHz, 4.0 s turn", 1.5e-3, 3.050e9, 1.2e-6, 4.0, 2.5, "cosine", -36.0, scan_ripple_deg=300.0)]
    rx_km = [(-5.0, 0.0), (5.0, 0.0)] if n_receivers == 2 else [(-6.0, 0.0), (6.0, 0.0), (0.0, 10.0)][:n_receivers]
    vel = [(0.0, 0.0), (0.0, 0.0), (-6.0, -5.3)] if moving else None
    return ScanScene(em, [(8.0, 25.0), (-14.0, 18.0), (20.0, 38.0)], rx_km, sigma_clock_s=sigma_clock_ns * 1e-9,
                     duration_s=duration_s, seed=seed, emitters_vel_ms=vel)


# ---------------------------------------------------------------------------
# Step 1: sort pulses into emitters
# ---------------------------------------------------------------------------

def sort_cells(p: PDWs, freq_gap_hz: float = 5e6, pw_gap_frac: float = 0.4, sparse_frac: float = 5e-4,
               min_pulses: int = 40) -> list[np.ndarray]:
    """Pulses grouped by frequency, then pulse width, each list in time order.

    The density presort of :mod:`ew_toolbox.deinterleave.algorithms`: histogram bins that hold few
    pulses separate the groups, so scattered false alarms do not bridge two emitters. "Few" is
    ``sparse_frac`` of the stream, or five times the typical bin when that is more (the typical bin
    of a wide band holds only false alarms). Emitters that share both frequency and pulse width need
    bearing or PRI to separate.
    """
    if len(p) < min_pulses:
        return []
    counts = np.bincount(((p.freq - p.freq.min()) / freq_gap_hz).astype(int))
    background = float(np.median(counts)) if counts.size >= 20 else 0.0
    cfg = DeinterleaveConfig(presort=True, presort_mode="density", presort_freq_gap_hz=freq_gap_hz,
                             presort_pw_gap_frac=pw_gap_frac,
                             presort_outlier_frac=max(sparse_frac, (5.0 * background + 5.0) / len(p)))
    return [c[np.argsort(p.toa[c], kind="stable")] for c in presort(p, cfg) if c.size >= min_pulses]


# ---------------------------------------------------------------------------
# Step 2: beam passages
# ---------------------------------------------------------------------------

@dataclass
class Passages:
    """Main-beam passages of one emitter at one receiver."""

    t: np.ndarray            # centre time of each passage
    sigma_s: np.ndarray      # its standard error
    width_s: np.ndarray      # -3 dB width of the passage
    peak_db: np.ndarray      # amplitude at the centre, from the fit (read through any saturation)
    n: np.ndarray            # pulses used
    noise_db: float = float("nan")   # scatter of the amplitudes about the fits

    def __len__(self) -> int:
        return int(self.t.size)


def _running_median(a: np.ndarray, k: int = 5) -> np.ndarray:
    if a.size < k:
        return np.full(a.shape, np.median(a))
    return np.median(np.lib.stride_tricks.sliding_window_view(a, k), axis=1)


def _fit_top(t, a, ok, g, level: float, fit_db: float, min_pulses: int):
    """Parabola in dB through an unclipped beam. Returns (centre, unit sigma, -3 dB width, top, n, rss, dof) or None."""
    w_lin = 10 ** (a[g] / 10)
    tc = float(np.sum(t[g] * w_lin) / w_lin.sum())
    span = t[g[-1]] - t[g[0]]
    sel = g[ok[g] & (a[g] > level)]
    out = None
    for _ in range(3):
        tau = t[sel] - tc
        if sel.size < min_pulses or np.count_nonzero(tau < 0) < 2 or np.count_nonzero(tau > 0) < 2:
            return None
        scale = float(np.abs(tau).max())
        A = np.column_stack([np.ones(sel.size), tau / scale, (tau / scale) ** 2])
        coef, *_ = np.linalg.lstsq(A, a[sel], rcond=None)
        shift = -coef[1] / (2 * coef[2]) * scale if coef[2] < 0 else np.inf
        if abs(shift) > 2 * span:
            return None
        _, unit = _vertex(A, coef, 1, 2, -0.5)                        # for unit amplitude noise, in scaled time
        c2 = coef[2] / scale ** 2
        out = (tc + shift, unit * scale, 2 * np.sqrt(3.0 / -c2), coef[0] - coef[1] ** 2 / (4 * coef[2]), sel.size,
               float(np.sum((a[sel] - A @ coef) ** 2)), sel.size - 3)
        tc = tc + shift
        sel = np.nonzero((np.abs(t - tc) <= np.sqrt(fit_db / -c2)) & ok)[0]   # chosen by time: noise cannot bias it
    return out


def _vertex(A, coef, num: int, den: int, sign: float):
    """Value and unit-noise standard error of ``sign x coef[num] / coef[den]`` from a least-squares fit."""
    cov = np.linalg.inv(A.T @ A)
    d1, d2 = sign / coef[den], -sign * coef[num] / coef[den] ** 2
    var = d1 * d1 * cov[num, num] + d2 * d2 * cov[den, den] + 2 * d1 * d2 * cov[num, den]
    return sign * coef[num] / coef[den], float(np.sqrt(max(var, 0.0)))


def _fit_clipped(t, a, ok, g, ceiling: float, fit_db: float, min_pulses: int, max_clip_db: float = 10.0):
    """Centre of a beam whose top is clipped at the receiver's saturation level, from its two skirts.

    The skirts are the pulses just outside the clipped run, taken outward until the amplitude has
    fallen ``fit_db`` below the saturation level, so the first sidelobes are never reached. Two
    symmetric models are fitted to them and the tighter result kept: a parabola in dB (which also
    uses any unclipped pulses inside the run), and two mirrored lines,
    ``amp = p0 - p1 |t - centre|``, with a common curvature when there are enough pulses. The centre
    must fall inside the clipped run. A beam whose top is estimated to be more than ``max_clip_db``
    above the saturation level is not timed: its skirts are then too steep to hold enough pulses.
    """
    hit = g[~ok[g]]
    lo, hi = int(hit[0]), int(hit[-1])
    reach = max(2 * (t[hi] - t[lo]), t[g[-1]] - t[g[0]])

    def walk(i: int, step: int) -> list[int]:
        got = []
        while 0 <= i < t.size and a[i] > ceiling - fit_db and abs(t[i] - t[lo if step < 0 else hi]) <= reach:
            got.append(i)
            i += step
        return got

    left, right = walk(lo - 1, -1), walk(hi + 1, 1)
    if min(len(left), len(right)) < 2 or len(left) + len(right) < min_pulses:
        return None
    t0, half_run = 0.5 * (t[lo] + t[hi]), 0.5 * (t[hi] - t[lo])
    skirts = np.array(left + right)
    scale = float(np.abs(t[skirts] - t0).max())
    best = None
    # (a) parabola through the skirts and the unclipped pulses between them
    sel = np.concatenate([skirts, np.arange(lo, hi + 1)[ok[lo:hi + 1]]])
    x = (t[sel] - t0) / scale
    A = np.column_stack([np.ones(sel.size), x, x * x])
    coef, *_ = np.linalg.lstsq(A, a[sel], rcond=None)
    if coef[2] < 0:
        centre, unit = _vertex(A, coef, 1, 2, -0.5)
        depth = coef[0] - coef[1] ** 2 / (4 * coef[2]) - ceiling
        if abs(centre) * scale <= half_run and depth <= max_clip_db:
            best = (t0 + centre * scale, unit * scale, float(2 * scale * np.sqrt(3.0 / -coef[2])), float(depth + ceiling),
                    sel.size, float(np.sum((a[sel] - A @ coef) ** 2)), sel.size - 3)
    # (b) mirrored lines through the skirts
    if min(len(left), len(right)) >= 3:
        x = (t[skirts] - t0) / scale
        side = np.concatenate([-np.ones(len(left)), np.ones(len(right))])
        curved = min(len(left), len(right)) >= 5
        centre = 0.0
        for _ in range(3 if curved else 1):
            A = np.column_stack([np.ones(skirts.size), -side, side * x] + ([(x - centre) ** 2] if curved else []))
            coef, *_ = np.linalg.lstsq(A, a[skirts], rcond=None)
            if coef[2] >= 0:                                          # amplitude must fall away from the centre
                break
            centre, unit = _vertex(A, coef, 1, 2, 1.0)
        # for a parabolic beam the top is (skirt slope x half the clipped time) / 2 above the saturation level
        if coef[2] < 0 and abs(centre) * scale <= half_run and -coef[2] / scale * 0.5 * half_run <= max_clip_db:
            if best is None or unit * scale < best[1]:
                best = (t0 + centre * scale, unit * scale, float("nan"), float("nan"), skirts.size,
                        float(np.sum((a[skirts] - A @ coef) ** 2)), skirts.size - A.shape[1])
    return best


def beam_passages(toa, amp_db, saturation_db: float | None = None, window_db: float = 10.0, fit_db: float = 9.0,
                  min_pulses: int = 6) -> Passages:
    """Centre time of every main-beam passage in one emitter's pulses, from amplitude against time.

    Bursts of pulses within ``window_db`` of the strongest are the main beam. An unclipped burst is
    fitted with a parabola in dB (exact for a Gaussian beam, close for any main lobe): first through
    its strongest pulses, then twice more through every pulse inside the time span where the fitted
    beam is less than ``fit_db`` below its top. Choosing pulses by time, not by amplitude, keeps the
    noise from biasing the choice. A burst with three or more pulses at the receiver's saturation
    level is timed from its two skirts instead (:func:`_fit_clipped`). The standard error of each
    centre comes from the scatter of the amplitudes about the fits.
    """
    order = np.argsort(toa, kind="stable")
    t, a = np.asarray(toa, dtype=float)[order], np.asarray(amp_db, dtype=float)[order]
    empty = Passages(*(np.zeros(0) for _ in range(5)))
    if t.size < min_pulses:
        return empty
    ok = np.ones(t.size, bool) if saturation_db is None else a < saturation_db - 0.25
    peak = float(_running_median(a).max())
    hot = np.nonzero(a > peak - window_db)[0]
    gap = 30.0 * float(np.median(np.diff(t)))
    rows = []
    for g in np.split(hot, np.nonzero(np.diff(t[hot]) > gap)[0] + 1):
        if g.size < min_pulses:
            continue
        if np.count_nonzero(~ok[g]) >= 3:
            fit = _fit_clipped(t, a, ok, g, saturation_db, fit_db, min_pulses)
        else:
            fit = _fit_top(t, a, ok, g, peak - 0.6 * window_db, fit_db, min_pulses)
        if fit is not None:
            rows.append(fit)
    if not rows:
        return empty
    r = np.array(rows)
    dof = r[:, 6].sum()
    noise = float(np.sqrt(r[:, 5].sum() / dof)) if dof > 0 else float("nan")
    return Passages(r[:, 0], r[:, 1] * (noise if np.isfinite(noise) else 1.0), r[:, 2], r[:, 3], r[:, 4].astype(int), noise)


def passage_sigma_s(beamwidth_deg: float, period_s: float, pri_s: float, amp_noise_db: float = 1.0,
                    fit_db: float = 9.0) -> float:
    """Predicted standard error of one beam-passage centre time.

    For a beam ``-12 (t / t3)^2`` dB with -3 dB dwell ``t3``, pulses every ``pri_s`` and amplitude
    noise ``sigma`` dB, fitting out to ``fit_db`` down: ``sigma x t3 / (4 sqrt(N fit_db))``, with N the
    pulses in the fit. One degree of beamwidth and a hundred pulses give about a hundredth of the dwell.
    """
    t3 = beamwidth_deg / 360.0 * period_s
    n = 2 * t3 * np.sqrt(fit_db / 12.0) / pri_s
    return float(amp_noise_db * t3 / (4.0 * np.sqrt(n * fit_db)))


# ---------------------------------------------------------------------------
# Step 3: rotation period and the angle between receivers
# ---------------------------------------------------------------------------

@dataclass
class Rotation:
    receivers: list[int]           # reference first
    period_s: float
    sigma_period_s: float
    first_s: np.ndarray            # time of each receiver's passage on turn 0
    angles_rad: np.ndarray         # beam travel from the reference to each other receiver, 0 to 2 pi
    cov: np.ndarray                # covariance of the angles, rad^2
    n_passages: list[int]
    rms_s: float                   # scatter of the passage times about a steady rotation
    chi2: float
    dof: int

    @property
    def sigma_deg(self) -> np.ndarray:
        return np.degrees(np.sqrt(np.diag(self.cov)))


def fit_rotation(passages: dict[int, Passages], min_passages: int = 2) -> Rotation | None:
    """One rotation period and one phase per receiver, fitted to every beam passage at once.

    ``passage time = first_r + turn x period``. The turn numbers are integers found from a first
    estimate of the period. The angle from the reference receiver to receiver r is
    ``2 pi (first_r - first_ref) / period``. If the passages scatter more than their own error bars
    say (a rotation rate that wanders), the covariance is scaled up to match.
    """
    rxs = sorted(r for r, p in passages.items() if len(p) >= min_passages)
    if len(rxs) < 2:
        return None
    most = max(rxs, key=lambda r: len(passages[r]))
    d = np.diff(passages[most].t)
    period = float(np.median(d))
    period = float(np.mean(d / np.maximum(np.round(d / period), 1)))       # use the gaps that span missed turns too
    ref = rxs[0]
    t0 = float(passages[ref].t[0])
    sol = cov = None
    for _ in range(3):
        rows, obs, wts = [], [], []
        for j, r in enumerate(rxs):
            p = passages[r]
            first = p.t[0] - np.round((p.t[0] - t0) / period) * period if sol is None else sol[1 + j]
            turn = np.round((p.t - first) / period)
            a = np.zeros((len(p), 1 + len(rxs)))
            a[:, 0], a[:, 1 + j] = turn, 1.0
            rows.append(a)
            obs.append(p.t)
            wts.append(1.0 / np.maximum(p.sigma_s, 1e-9))
        A, y, w = np.vstack(rows), np.concatenate(obs), np.concatenate(wts)
        cov = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None]))
        sol = cov @ (A * w[:, None]).T @ (y * w)
        period = float(sol[0])
    res = (y - A @ sol) * w
    dof = y.size - sol.size
    chi2 = float(res @ res)
    if dof >= 3:
        cov = cov * max(1.0, chi2 / dof)
    lag = sol[1:] - sol[1]                                           # each receiver's passage after the reference's
    J = np.zeros((len(rxs) - 1, sol.size))
    for i in range(len(rxs) - 1):
        J[i, 0] = -2 * np.pi * lag[1 + i] / period ** 2
        J[i, 1], J[i, 2 + i] = -2 * np.pi / period, 2 * np.pi / period
    first = sol[1:] - np.floor(lag / period) * period                # bring every receiver into the reference's turn
    ang = 2 * np.pi * (first[1:] - first[0]) / period
    return Rotation(rxs, period, float(np.sqrt(cov[0, 0])), first, ang, J @ cov @ J.T, [len(passages[r]) for r in rxs],
                    float(np.sqrt(np.mean((y - A @ sol) ** 2))), chi2, dof)


def ripple_cov(angles_rad, ripple: float) -> np.ndarray:
    """Covariance (rad^2) of the scan angles caused by a once-per-turn rotation-rate ripple of unknown phase.

    A fractional rate ripple ``a`` moves the pointing by ``a sin(angle - phase)`` radians. The error of the
    angle from the reference to receiver j is the difference of that between two pointings; averaged
    over the unknown phase, ``C_jk = a^2 / 2 (cos(th_j - th_k) - cos th_j - cos th_k + 1)``.
    """
    th = np.atleast_1d(np.asarray(angles_rad, dtype=float))
    return 0.5 * ripple ** 2 * (np.cos(th[:, None] - th[None, :]) - np.cos(th)[:, None] - np.cos(th)[None, :] + 1.0)


# ---------------------------------------------------------------------------
# Step 4: TDOA from the pulses both receivers saw
# ---------------------------------------------------------------------------

@dataclass
class PairedTDOA:
    tdoa_s: float
    var_s2: float                 # measurement noise only (no clock term)
    n: int
    chi2_per_dof: float
    mean_time_s: float


def pair_tdoa(toa, amp_db, toa_ref, amp_ref_db, max_s: float, rx: Receiver, min_pairs: int = 8) -> PairedTDOA | None:
    """Weighted mean arrival-time difference of the pulses seen at both receivers.

    Each pulse is weighted by its own timing error, which the receiver model gives from its amplitude:
    a pulse in the main beam at one receiver and in a sidelobe at the other is a common case. Returns
    None when too few pulses are shared, or when the PRI is short enough that a pulse has more than
    one possible partner (use :func:`ew_toolbox.esm.run_chain` for that case).
    """
    diff, ia, ir = toa_differences(np.asarray(toa), np.asarray(toa_ref), max_s)
    if diff.size < min_pairs:
        return None
    if np.unique(ia).size < 0.98 * ia.size or np.unique(ir).size < 0.98 * ir.size:
        return None
    var = rx.toa_noise_s ** 2 * (rx.toa_factor(np.asarray(amp_db)[ia]) ** 2 + rx.toa_factor(np.asarray(amp_ref_db)[ir]) ** 2)
    keep = np.abs(diff - np.median(diff)) < 5.0 * np.sqrt(var)
    if keep.sum() < min_pairs:
        return None
    w = 1.0 / var[keep]
    mean = float(np.sum(w * diff[keep]) / w.sum())
    chi2 = float(np.sum(w * (diff[keep] - mean) ** 2) / max(keep.sum() - 1, 1))
    return PairedTDOA(mean, float(max(chi2, 1.0) / w.sum()), int(keep.sum()), chi2,
                      float(np.mean(np.asarray(toa_ref)[ir][keep])))


# ---------------------------------------------------------------------------
# Step 5: position
# ---------------------------------------------------------------------------

@dataclass
class ScanFix:
    receivers: list[int]                 # reference first
    rotation: Rotation
    tdoa: list[PairedTDOA]               # one per non-reference receiver that shared pulses (may be empty)
    tdoa_receivers: list[int]
    clockwise: bool
    fix: Fix
    other: Fix | None = None             # the fix for the opposite sense of rotation, when both were solved
    sense_resolved: bool = True          # False: both senses fit and nothing decides between them
    freq_hz: float = float("nan")
    pw_s: float = float("nan")
    n_pulses: list[int] = field(default_factory=list)
    truth: int = -1
    error_m: float = float("nan")
    inside: bool | None = None

    @property
    def method(self) -> str:
        return f"scan + TDOA({len(self.tdoa)})" if self.tdoa else "scan only"


def scan_problem(sites, rot: Rotation, clockwise: bool, tdoas: list[PairedTDOA] | None = None, tdoa_sites=None,
                 sigma_clock_s: float = 0.0, clock_drift: float = 0.0, assumed_ripple: float = 0.0):
    """The measurement vector and the problem for :func:`ew_toolbox.geoloc.locate`.

    ``sites`` are the receivers of ``rot`` (reference first). With ``tdoas`` (against the same reference,
    at ``tdoa_sites``) the TDOAs come first in the vector. Their covariance adds the clock terms: every
    TDOA shares the reference receiver's clock.
    """
    k = len(rot.angles_rad)
    rate = 2 * np.pi / rot.period_s
    cov = rot.cov + (rate * sigma_clock_s) ** 2 * (np.eye(k) + 1.0)      # a clock offset moves a passage time too
    if assumed_ripple:
        cov = cov + ripple_cov(rot.angles_rad, assumed_ripple)
    scan = ScanAngle(sites, rot.period_s, clockwise=clockwise, cov=cov)
    if not tdoas:
        return rot.angles_rad.copy(), scan
    m = len(tdoas)
    t_mean = np.array([c.mean_time_s for c in tdoas])
    clock = sigma_clock_s ** 2 + clock_drift ** 2 * np.outer(t_mean, t_mean)
    tcov = np.diag([c.var_s2 for c in tdoas]) + clock + np.diag(np.diag(clock))
    td = TDOA(tdoa_sites, 0.0, cov=tcov.reshape(m, m))
    return np.concatenate([[c.tdoa_s for c in tdoas], rot.angles_rad]), Stacked([td, scan])


def locate_scanning(scene: ScanScene, cells: dict[int, np.ndarray], streams: list[PDWs], clockwise: bool | None = True,
                    use_tdoa: bool = True, assumed_ripple: float = 0.0, search_km: float = 80.0) -> ScanFix | str:
    """Fix for one emitter from its pulses at each receiver (``cells`` maps receiver -> pulse indices).

    Returns the reason as a string when there is too little for a fix.
    """
    rx = scene.receiver
    passages = {r: beam_passages(streams[r].toa[i], streams[r].amp[i], rx.saturation_db) for r, i in cells.items()}
    rot = fit_rotation(passages)
    if rot is None:
        return "fewer than two receivers timed two beam passages each"
    ref, sites_all = rot.receivers[0], scene.receivers_ecef
    tdoas, trx = [], []
    if use_tdoa:
        worst = rx.toa_noise_s * float(rx.toa_factor(rx.sensitivity_db))
        for r in rot.receivers[1:]:
            base_s = np.linalg.norm(sites_all[r] - sites_all[ref]) / C
            c = pair_tdoa(streams[r].toa[cells[r]], streams[r].amp[cells[r]], streams[ref].toa[cells[ref]],
                          streams[ref].amp[cells[ref]], base_s + 6 * (worst + scene.sigma_clock_s) + scene.clock_drift
                          * scene.duration_s, rx)
            if c is not None:
                tdoas.append(c)
                trx.append(r)
    sites = sites_all[rot.receivers]
    n_meas = len(rot.angles_rad) + len(tdoas)
    if n_meas < 2:
        return ("one scan angle but no pulses seen by both receivers (sidelobes below sensitivity); a third receiver "
                "would give a fix from scan timing alone" if use_tdoa else
                "one scan angle and no TDOA: scan timing alone needs three receivers")

    def solve(cw: bool) -> Fix:
        z, prob = scan_problem(sites, rot, cw, tdoas, sites_all[[ref, *trx]], scene.sigma_clock_s, scene.clock_drift,
                               assumed_ripple)
        return locate(prob, z, scene.frame, half_km=search_km)

    if clockwise is None:
        a, b = solve(True), solve(False)
        cw = a.chi2 <= b.chi2
        best, other = (a, b) if cw else (b, a)
        resolved = n_meas > 2 and other.chi2 > max(4 * best.chi2, 20.0)
    else:
        cw, best, other, resolved = bool(clockwise), solve(bool(clockwise)), None, True
    s0 = streams[ref]
    out = ScanFix(rot.receivers, rot, tdoas, trx, cw, best, other, resolved, float(np.median(s0.freq[cells[ref]])),
                  float(np.median(s0.pw[cells[ref]])), [int(cells[r].size) for r in rot.receivers])
    lab = s0.label[cells[ref]]
    vals, cnt = np.unique(lab[lab >= 0], return_counts=True)
    if vals.size:
        out.truth = int(vals[np.argmax(cnt)])
        x = scene.emitter_ecef(out.truth, scene.duration_s / 2)
        out.error_m = float(np.hypot(*best.offset_en(x)))
        out.inside = best.contains(x)
    return out


@dataclass
class ScanResult:
    scene: ScanScene
    streams: list[PDWs]
    fixes: list[ScanFix]
    skipped: list[str] = field(default_factory=list)


def associate_cells(streams: list[PDWs], cells: list[list[np.ndarray]], freq_tol_hz: float = 3e6,
                    pw_tol: float = 0.25) -> list[dict[int, np.ndarray]]:
    """The same emitter at different receivers: cells whose median frequency and pulse width agree."""
    sig = [[(float(np.median(s.freq[c])), float(np.median(s.pw[c]))) for c in cs] for s, cs in zip(streams, cells)]
    used = [np.zeros(len(c), bool) for c in cells]
    groups = []
    for r in range(len(streams)):
        for i in np.argsort([-c.size for c in cells[r]]):
            if used[r][i]:
                continue
            used[r][i] = True
            f, w = sig[r][i]
            group = {r: cells[r][i]}
            for s in range(r + 1, len(streams)):
                d = [max(abs(f - g) / freq_tol_hz, abs(w - v) / (pw_tol * max(w, v))) if not used[s][j] else np.inf
                     for j, (g, v) in enumerate(sig[s])]
                if d and min(d) < 1.0:
                    j = int(np.argmin(d))
                    group[s] = cells[s][j]
                    used[s][j] = True
            groups.append(group)
    return groups


def run_scanloc(scene: ScanScene, streams: list[PDWs] | None = None, clockwise: bool | None = True, use_tdoa: bool = True,
                assumed_ripple: float = 0.0, use_truth: bool = False) -> ScanResult:
    """Generate (or take) the per-receiver streams and locate every rotating emitter in them.

    ``use_truth`` sorts the pulses by their true labels instead of by frequency and pulse width.
    """
    streams = scene.generate() if streams is None else streams
    if use_truth:
        cells = [[np.nonzero(s.label == e)[0] for e in np.unique(s.label[s.label >= 0])] for s in streams]
    else:
        cells = [sort_cells(s) for s in streams]
    fixes, skipped = [], []
    for group in associate_cells(streams, cells):
        r0 = min(group)
        tag = f"emitter near {np.median(streams[r0].freq[group[r0]]) / 1e9:.3f} GHz"
        if len(group) < 2:
            skipped.append(f"{tag}: seen at one receiver only")
            continue
        f = locate_scanning(scene, group, streams, clockwise, use_tdoa, assumed_ripple)
        if isinstance(f, str):
            skipped.append(f"{tag}: {f}")
        else:
            fixes.append(f)
    return ScanResult(scene, streams, fixes, skipped)


def report_lines(res: ScanResult) -> list[str]:
    sc = res.scene
    clocks = f"{sc.sigma_clock_s * 1e9:.0f} ns" if sc.sigma_clock_s < 1e-6 else f"{sc.sigma_clock_s * 1e6:g} us"
    lines = [f"{len(sc.receivers_en_km)} receivers, {len(sc.emitters)} rotating emitters, {sc.duration_s:.0f} s; "
             f"clock offsets {clocks}, amplitude noise {sc.receiver.amp_noise_db:.1f} dB",
             "pulses per receiver: " + ", ".join(str(len(s)) for s in res.streams),
             f"{'emitter':<25} {'period s':>9} {'turns':>5} {'scan angle deg':>40} {'TDOA pairs':>12} {'method':>14} "
             f"{'error m':>8} {'95% ellipse m':>15} {'in':>3}"]
    for f in sorted(res.fixes, key=lambda f: f.truth):
        name = sc.emitters[f.truth].name if 0 <= f.truth < len(sc.emitters) else "?"
        maj, mnr, _ = f.fix.summary()
        ang = ", ".join(f"{np.degrees(a):.3f} +/- {s:.3f}" for a, s in zip(f.rotation.angles_rad, f.rotation.sigma_deg))
        pairs = ",".join(str(c.n) for c in f.tdoa) or "-"
        lines.append(f"{name:<25} {f.rotation.period_s:9.5f} {min(f.rotation.n_passages):5d} {ang:>40} {pairs:>12} "
                     f"{f.method:>14} {f.error_m:8.1f} {maj:8.1f} x {mnr:4.1f} {'yes' if f.inside else 'NO':>3}"
                     + ("" if f.sense_resolved else "  (sense of rotation not resolved)"))
    lines += [f"skipped: {s}" for s in res.skipped]
    return lines
