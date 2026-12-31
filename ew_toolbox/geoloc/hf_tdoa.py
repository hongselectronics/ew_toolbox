"""Locate any HF transmitter from GNSS-timed recordings at receivers far apart (KiwiSDR, UberSDR).

Each receiver stamps its samples with GNSS time, so the same signal recorded at two of them gives a time difference
of arrival (TDOA). Every pair of recordings is cross-correlated; a grid over the Earth then asks where a transmitter
would have to be for skywave delays (hops off a layer about 300 km up, :func:`..hfradar.locate.skywave_delay_s`) to
explain all the pair delays at once.

Two ways of getting the pair delays are compared:

* **One correlation per pair** (``method="single"``): each pair correlated once over the whole recording, and every
  pair weighted the same. This is the simple way, and the way SignalAssassin describes the KiwiSDR TDoA service as
  working; it is not a copy of that service.
* **Searched and checked** (``method="searched"``), after the approach SignalAssassin (Isaac Gerg, gergltd.com)
  describes: a pair is correlated over a grid of frequency differences as well as delays before the delay is
  accepted, each pair is weighted by how sharp and strong its peak is, and pairs whose delays don't add up with the
  rest are dropped. Receivers whose delays still disagree with the fix (a stale GNSS time, say) are dropped after.

Why the frequency search matters: the ionosphere moves, so the signal reaches each receiver with its own Doppler
shift of a fraction of a hertz, and receivers' tuning is not perfect either. Two recordings 0.5 Hz apart turn five
times against each other over ten seconds, and a single correlation over the whole recording adds those turns up to
almost nothing. The search uses short segments (a quarter of a second by default), correlates each, and sums them
across segments with a Fourier transform, which is the cross-ambiguity function at a frequency resolution of one
over the recording's length (Stein, 1981).

Why the checks matter: a pair delay is the difference of two arrival times, so for three receivers the delays must
add up: ``t_ab + t_bc = t_ac``. A pair that locked on the wrong propagation mode, or on a noise peak, breaks that
sum; a least-squares fit of one arrival time per receiver finds it.

The weak part, as for the HF radar locator, is the skywave model: the real layer height and the number of hops are
unknown, so each delay carries a model error (``model_sigma_s``, 0.15 ms by default) on top of the timing error. The
fix comes with circles that should hold the transmitter half (CEP50) and nine tenths (CEP90) of the time, drawn from
the area within the matching chi-square contours.

:func:`scene` simulates a test: a transmitter, receivers, a skywave channel per path (true layer height different
for each, a second mode, its own Doppler and drift), clock rate errors and, if asked, a receiver with a stale GNSS
time. :func:`compare` runs both methods on many scenes; the docs give the results.

References
----------
* S. Stein, "Algorithms for ambiguity function processing," *IEEE Trans. Acoust., Speech, Signal Process.*, 29(3),
  588-599, 1981.
* SignalAssassin, I. Gerg, https://gergltd.com/signalassassin/ (section 04, geolocation): the frequency search and
  the dropping of disagreeing pairs. No code is taken from it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..hfradar.locate import great_circle_km, skywave_delay_s
from ..sources.base import Capture, Receiver

C_KM_S = 299792.458
SEG_S = 0.25                    # segment length for the frequency search: +-2 Hz at 0.25 s
FS_DEFAULT = 12000.0

# Generic receiver sites for the demo (city positions only; any real receiver list can be used instead).
DEMO_RECEIVERS = [("Lisbon", 38.7, -9.1), ("Madrid", 40.4, -3.7), ("Toulouse", 43.6, 1.4), ("Turin", 45.1, 7.7),
                  ("Munich", 48.1, 11.6), ("Utrecht", 52.1, 5.1), ("Cardiff", 51.5, -3.2), ("Copenhagen", 55.7, 12.6),
                  ("Oslo", 59.9, 10.8), ("Prague", 50.1, 14.4), ("Vienna", 48.2, 16.4), ("Warsaw", 52.2, 21.0),
                  ("Budapest", 47.5, 19.0), ("Rome", 41.9, 12.5), ("Helsinki", 60.2, 24.9), ("Dublin", 53.3, -6.3)]
DEMO_TRANSMITTERS = [("site A", 50.0, 8.0), ("site B", 44.0, -1.0), ("site C", 56.5, 15.0), ("site D", 47.0, 25.5)]


# ------------------------------------------------------------------ putting recordings on one time grid

def _interp(x: np.ndarray, idx: np.ndarray, half: int = 8) -> np.ndarray:
    """``x`` at fractional sample positions ``idx``, by a Blackman-windowed sinc ``2 half`` taps long (zero outside)."""
    i0 = np.floor(idx).astype(np.int64)
    frac = idx - i0
    out = np.zeros(len(idx), complex)
    n = len(x)
    for k in range(-half + 1, half + 1):
        u = frac - k
        w = np.sinc(u) * (0.42 + 0.5 * np.cos(np.pi * u / half) + 0.08 * np.cos(2 * np.pi * u / half))
        j = i0 + k
        ok = (j >= 0) & (j < n)
        out += np.where(ok, x[np.clip(j, 0, n - 1)], 0) * w
    return out


def align(captures: list, fs: float | None = None) -> tuple:
    """Every capture resampled onto one GNSS time grid over the stretch they all cover, and moved to the first one's
    tuning. Returns (matrix of samples, one row per capture; the grid's start time; its sample rate)."""
    if not captures:
        raise ValueError("no recordings")
    fs = float(fs or min(c.fs for c in captures))
    t0 = max(c.t0_s for c in captures)
    t1 = min(c.time_of(len(c.x) - 1) for c in captures)
    n = int((t1 - t0) * fs) - 32
    if n < int(2 * SEG_S * fs):
        raise ValueError("the recordings overlap by less than half a second of GNSS time")
    t = t0 + 16 / fs + np.arange(n) / fs
    f_ref = captures[0].tuned_hz
    rows = []
    for c in captures:
        y = _interp(np.asarray(c.x, complex), (t - c.t0_s) * c.fs_measured)
        if c.tuned_hz != f_ref:
            y = y * np.exp(2j * np.pi * (c.tuned_hz - f_ref) * (t - t0))
        rows.append(y)
    return np.array(rows), float(t[0]), fs


# ------------------------------------------------------------------ one pair

@dataclass
class Pair:
    i: int
    j: int
    tau_s: float                # arrival at i minus arrival at j
    nu_hz: float                # frequency at i minus frequency at j (0 for the single correlation)
    snr_db: float               # the peak over the median of the correlation surface
    sigma_s: float              # timing error expected from the peak's width and strength
    kept: bool = True


def segment_correlations(xa: np.ndarray, xb: np.ndarray, fs: float, max_lag: int, seg_s: float = SEG_S) -> tuple:
    """The cross-correlation of each segment: ``R[k, lag]`` for lags -max_lag..max_lag, with ``xa[n] ~ xb[n - lag]``
    peaking at a positive lag when the signal reaches ``a`` later. Returns (R, segment centre times, lags)."""
    seg = int(round(seg_s * fs))
    L = int(max_lag)
    nfft = 1 << int(math.ceil(math.log2(seg + 2 * L + 1)))
    starts = np.arange(L, len(xa) - seg - L, seg)
    U = np.zeros((len(starts), nfft), complex)
    V = np.zeros((len(starts), nfft), complex)
    for r, s in enumerate(starts):
        ua, vb = xa[s:s + seg], xb[s - L:s + seg + L]
        U[r, L:L + seg] = ua - ua.mean()                  # a carrier carries no delay: take it out
        V[r, :seg + 2 * L] = vb - vb.mean()
    c = np.fft.ifft(np.fft.fft(U, axis=1) * np.conj(np.fft.fft(V, axis=1)), axis=1)
    lags = np.arange(-L, L + 1)
    R = c[:, lags % nfft]
    return R, (starts + seg / 2) / fs, lags


def _parabola(y0, y1, y2) -> float:
    den = y0 - 2 * y1 + y2
    return 0.0 if den == 0 else float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))


def _rms_bandwidth(xa, xb, fs) -> float:
    s = np.abs(np.fft.fft(xa[: 1 << 14])) * np.abs(np.fft.fft(xb[: 1 << 14]))
    f = np.fft.fftfreq(len(s), 1 / fs)
    return float(np.sqrt(np.sum(f ** 2 * s) / max(np.sum(s), 1e-30)))


def pair_delay(xa: np.ndarray, xb: np.ndarray, fs: float, max_lag_s: float, search: bool = True,
               seg_s: float = SEG_S, timing_sigma_s: float = 0.0) -> tuple:
    """The delay of ``a`` after ``b``. With ``search``, over delays and frequency differences up to ``1/(2 seg_s)``;
    without, one correlation over the whole stretch. Returns (tau_s, nu_hz, snr_db, sigma_s, surface) where surface
    is (lags_s, freqs_hz, |A|^2)."""
    L = max(4, int(math.ceil(max_lag_s * fs)))
    R, tk, lags = segment_correlations(xa, xb, fs, L, seg_s)
    K = len(tk)
    if search:
        M = 1 << int(math.ceil(math.log2(8 * K)))
        A = np.fft.fftshift(np.fft.fft(R, M, axis=0), axes=0)
        freqs = np.fft.fftshift(np.fft.fftfreq(M, seg_s))
        # the FFT over segments runs from the first segment; that only rotates the phase, not |A|
    else:
        A = R.sum(axis=0, keepdims=True)
        freqs = np.zeros(1)
    P = np.abs(A) ** 2
    q, k = np.unravel_index(int(np.argmax(P)), P.shape)
    # the peak is only a sample or two wide, so a parabola through three samples is biased by up to a tenth of a
    # sample; the band-limited correlation is interpolated instead
    off = np.linspace(-1, 1, 201)
    fine = np.abs(_interp(A[q], k + off)) if 2 < k < P.shape[1] - 3 else np.array([1.0])
    dk = float(off[int(np.argmax(fine))]) if fine.size > 1 else 0.0
    dq = _parabola(P[q - 1, k], P[q, k], P[q + 1, k]) if 0 < q < P.shape[0] - 1 else 0.0
    tau = (lags[k] + dk) / fs
    nu = float(freqs[q] + dq * (freqs[1] - freqs[0])) if search else 0.0
    floor = float(np.median(P))
    snr = P[q, k] / max(floor, 1e-30)
    b = max(_rms_bandwidth(xa, xb, fs), 10.0)
    sigma = 1.0 / (2 * math.pi * math.sqrt(2) * b * math.sqrt(max(snr - 1, 1e-3)))
    sigma = math.hypot(sigma, 0.1 / fs, math.sqrt(2) * timing_sigma_s)
    return float(tau), nu, float(10 * math.log10(snr)), float(sigma), (lags / fs, freqs, P)


def max_lag_s(a: Receiver, b: Receiver, extra_s: float = 4e-3) -> float:
    """How far apart two arrivals can be: the skywave delay over the distance between the receivers, and some."""
    d = float(great_circle_km(a.lat, a.lon, b.lat, b.lon))
    return float(skywave_delay_s(d)) + extra_s


def all_pairs(X: np.ndarray, fs: float, receivers: list, search: bool = True, seg_s: float = SEG_S,
              timing_sigma_s: float = 5e-6) -> list:
    out = []
    n = len(receivers)
    for i in range(n):
        for j in range(i + 1, n):
            tau, nu, snr, sig, _ = pair_delay(X[i], X[j], fs, max_lag_s(receivers[i], receivers[j]), search, seg_s,
                                              timing_sigma_s)
            out.append(Pair(i, j, tau, nu, snr, sig))
    return out


# ------------------------------------------------------------------ do the delays add up?

def arrival_fit(pairs: list, n: int) -> tuple:
    """One arrival time per receiver (their mean taken as zero) fitted to the kept pairs, weighted. Returns (arrival
    times, normalised residual of every pair, a list of receivers left with no kept pair)."""
    kept = [p for p in pairs if p.kept]
    A = np.zeros((len(kept) + 1, n))
    y = np.zeros(len(kept) + 1)
    w = np.ones(len(kept) + 1)
    for r, p in enumerate(kept):
        A[r, p.i], A[r, p.j], y[r], w[r] = 1, -1, p.tau_s, 1 / p.sigma_s
    A[-1] = 1.0
    w[-1] = 1e3 / max(min((p.sigma_s for p in kept), default=1.0), 1e-9)
    a = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
    z = np.array([(p.tau_s - (a[p.i] - a[p.j])) / p.sigma_s for p in pairs])
    used = {p.i for p in kept} | {p.j for p in kept}
    return a, z, [k for k in range(n) if k not in used]


def check_pairs(pairs: list, n: int, k_sigma: float = 4.0, floor_s: float = 3e-5, iterations: int = 40) -> list:
    """Mark as not kept every pair whose delay breaks the sums. One arrival time per receiver is fitted to all pairs
    by least absolute deviations (iteratively reweighted), so that a few wrong pairs can't pull it the way they
    pull a least-squares fit; pairs more than ``k_sigma`` of their error (with a floor of ``floor_s``) from it are
    dropped. If most of one receiver's pairs locked on the same wrong mode, those agree with each other and the
    receiver looks like one with a late clock: the fix's own check (:func:`locate`) deals with that."""
    m = len(pairs)
    A = np.zeros((m + 1, n))
    y = np.zeros(m + 1)
    sig = np.array([math.hypot(p.sigma_s, floor_s) for p in pairs])
    for r, p in enumerate(pairs):
        A[r, p.i], A[r, p.j], y[r] = 1, -1, p.tau_s
    A[-1] = 1.0
    w = np.append(1 / sig, 1e3 / sig.min())
    for _ in range(iterations):
        a = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
        res = np.abs(y[:m] - A[:m] @ a)
        w[:m] = 1 / (sig * np.maximum(res, 0.1 * sig)) ** 0.5     # sqrt for the weighted rows: L1 in the end
    z = res / sig
    for p, zi in zip(pairs, z):
        p.kept = bool(zi <= k_sigma)
    deg = np.bincount([q.i for q in pairs if q.kept] + [q.j for q in pairs if q.kept], minlength=n)
    for k in np.where(deg < 2)[0]:                  # a receiver left with fewer than two pairs takes no part
        for p in pairs:
            if k in (p.i, p.j):
                p.kept = False
    return pairs


# ------------------------------------------------------------------ the fix

@dataclass
class Fix:
    lat: float
    lon: float
    cep50_km: float
    cep90_km: float
    used: list                  # receivers used in the end
    dropped_rx: list            # receivers dropped because the fix disagrees with them
    pairs: list
    grid_lat: np.ndarray = field(repr=False, default=None)
    grid_lon: np.ndarray = field(repr=False, default=None)
    chi2: np.ndarray = field(repr=False, default=None)
    method: str = ""

    def miss_km(self, lat: float, lon: float) -> float:
        return float(great_circle_km(self.lat, self.lon, lat, lon))


def _chi2(pairs, receivers, LA, LO, model_sigma_s, layer_km, weighted) -> np.ndarray:
    d = {}
    out = np.zeros(LA.shape)
    for p in pairs:
        if not p.kept:
            continue
        for k in (p.i, p.j):
            if k not in d:
                r = receivers[k]
                d[k] = skywave_delay_s(great_circle_km(LA, LO, r.lat, r.lon), layer_km)
        s2 = (p.sigma_s ** 2 if weighted else 0.0) + 2 * model_sigma_s ** 2
        out += (p.tau_s - (d[p.i] - d[p.j])) ** 2 / s2
    return out


def _search(pairs, receivers, model_sigma_s, layer_km, weighted, region, step=0.5):
    lats = np.arange(region[0], region[1] + 1e-9, step)
    lons = np.arange(region[2], region[3] + 1e-9, step)
    LA, LO = np.meshgrid(lats, lons, indexing="ij")
    cost = _chi2(pairs, receivers, LA, LO, model_sigma_s, layer_km, weighted)
    i, j = np.unravel_index(int(np.argmin(cost)), cost.shape)
    fl = np.arange(lats[i] - 3 * step, lats[i] + 3 * step + 1e-9, step / 20)
    fo = np.arange(lons[j] - 3 * step, lons[j] + 3 * step + 1e-9, step / 20)
    FA, FO = np.meshgrid(fl, fo, indexing="ij")
    fc = _chi2(pairs, receivers, FA, FO, model_sigma_s, layer_km, weighted)
    k = np.unravel_index(int(np.argmin(fc)), fc.shape)
    return float(FA[k]), float(FO[k]), lats, lons, cost, float(fc[k])


def _cep(pairs, receivers, lat, lon, model_sigma_s, layer_km, weighted, n_used) -> tuple:
    """Radii of the areas within the 50 % and 90 % chi-square contours (two parameters), the chi-square scaled by
    its minimum over the degrees of freedom when that is above one."""
    half = 6.0
    for _ in range(4):
        la = np.linspace(max(-89.0, lat - half), min(89.0, lat + half), 161)
        lo = np.linspace(lon - half * 1.5, lon + half * 1.5, 161)
        LA, LO = np.meshgrid(la, lo, indexing="ij")
        c = _chi2(pairs, receivers, LA, LO, model_sigma_s, layer_km, weighted)
        dof = max(1, n_used - 1 - 2)
        c = (c - c.min()) / max(1.0, c.min() / dof)
        cell = (la[1] - la[0]) * 111.2 * (lo[1] - lo[0]) * 111.2 * np.cos(np.radians(LA))
        a50, a90 = float(cell[c <= 1.386].sum()), float(cell[c <= 4.605].sum())
        edge = c[[0, -1], :].min() <= 4.605 or c[:, [0, -1]].min() <= 4.605
        small = a90 < 40 * cell.mean()
        if edge and half < 30:
            half *= 2.5
        elif small and half > 0.05:
            half /= 4
        else:
            break
    return math.sqrt(a50 / math.pi), math.sqrt(a90 / math.pi)


def _agrees(pairs, receivers, lat, lon, model_sigma_s, layer_km) -> bool:
    """Every receiver's arrival within four model errors of what a transmitter at (lat, lon) would give."""
    n = len(receivers)
    used = sorted({p.i for p in pairs if p.kept} | {p.j for p in pairs if p.kept})
    a, _, _ = arrival_fit(pairs, n)
    r = np.array([a[k] - float(skywave_delay_s(great_circle_km(lat, lon, receivers[k].lat, receivers[k].lon), layer_km))
                  for k in used])
    return bool(np.max(np.abs(r - np.median(r))) <= 4 * model_sigma_s)


def _leave_out(pairs, receivers, used, size, model_sigma_s, layer_km, weighted, region):
    """The set of ``size`` receivers whose absence leaves the smallest chi-square per pair: (score, set, whether the
    rest then agree), or None if none can go."""
    from itertools import combinations
    best = None
    for drop in combinations(used, size):
        trial = [Pair(p.i, p.j, p.tau_s, p.nu_hz, p.snr_db, p.sigma_s, p.kept and p.i not in drop and p.j not in drop)
                 for p in pairs]
        kept = [p for p in trial if p.kept]
        if len({p.i for p in kept} | {p.j for p in kept}) < 4:
            continue
        la, lo, *_, ck = _search(kept, receivers, model_sigma_s, layer_km, weighted, region)
        score = ck / max(1, len(kept) - 2)
        if best is None or score < best[0]:
            best = (score, drop, la, lo, trial)
    if best is None:
        return None
    return best[0], best[1], _agrees(best[4], receivers, best[2], best[3], model_sigma_s, layer_km)


def search_region(receivers: list, margin_deg: float = 20.0) -> tuple:
    """The receivers' area and ``margin_deg`` around it (lat0, lat1, lon0, lon1). Searching the whole globe invites
    a fit near the far side of the Earth, where the delay differences can be bent to match when some are wrong."""
    la = [r.lat for r in receivers]
    lo = [r.lon for r in receivers]
    return (max(-80.0, min(la) - margin_deg), min(85.0, max(la) + margin_deg),
            max(-180.0, min(lo) - 1.4 * margin_deg), min(180.0, max(lo) + 1.4 * margin_deg))


def locate(pairs: list, receivers: list, method: str = "searched", model_sigma_s: float = 1.5e-4,
           layer_km: float = 300.0, region: tuple | None = None) -> Fix:
    """The place whose skywave delays best explain the kept pair delays. With ``method="searched"`` each pair is
    weighted by its own error, and while the fix disagrees with some receiver by more than four model errors, the
    receiver (or, from seven on, the two) whose absence lets the rest agree best is dropped, keeping at least four;
    with ``"single"``, every pair counts the same and nothing is dropped."""
    weighted = method == "searched"
    n = len(receivers)
    dropped_rx = []
    if region is None:
        region = search_region(receivers)
    while True:
        lat, lon, lats, lons, cost, _ = _search(pairs, receivers, model_sigma_s, layer_km, weighted, region)
        if not weighted:
            break
        used = sorted({p.i for p in pairs if p.kept} | {p.j for p in pairs if p.kept})
        if len(used) <= 4:
            break
        a, _, _ = arrival_fit(pairs, n)
        d = np.array([float(skywave_delay_s(great_circle_km(lat, lon, receivers[k].lat, receivers[k].lon), layer_km))
                      for k in range(n)])
        r = np.array([a[k] - d[k] for k in used])
        r = r - np.median(r)
        if np.max(np.abs(r)) <= 4 * model_sigma_s:
            break
        # which receiver, left out, lets the rest agree best? (the residuals of a fit pulled by a bad receiver can
        # point at a good one.) If no single one will do and enough are left, try two at once: a stale clock and a
        # receiver locked on its second mode together can mislead a one-at-a-time search.
        best = _leave_out(pairs, receivers, used, 1, model_sigma_s, layer_km, weighted, region)
        if best is not None and not best[2] and len(used) >= 7:
            two = _leave_out(pairs, receivers, used, 2, model_sigma_s, layer_km, weighted, region)
            if two is not None and two[2]:
                best = two
        if best is None:
            break
        for bad in best[1]:
            dropped_rx.append(bad)
            for p in pairs:
                if bad in (p.i, p.j):
                    p.kept = False
    used = sorted({p.i for p in pairs if p.kept} | {p.j for p in pairs if p.kept})
    c50, c90 = _cep(pairs, receivers, lat, lon, model_sigma_s, layer_km, weighted, len(used))
    return Fix(lat, lon, c50, c90, used, dropped_rx, pairs, lats, lons, cost, method)


def locate_captures(captures: list, method: str = "searched", model_sigma_s: float = 1.5e-4, **kw) -> Fix:
    """From GNSS-timed captures (with receiver positions) to a fix, by either method."""
    caps = [c for c in captures if c.timestamped and c.receiver is not None and np.isfinite(c.receiver.lat)]
    if len(caps) < 3:
        raise ValueError("need at least three GNSS-timed recordings from receivers with known positions")
    X, _, fs = align(caps)
    rx = [c.receiver for c in caps]
    timing = float(np.nanmedian([c.timing_rms_s for c in caps])) if any(np.isfinite(c.timing_rms_s) for c in caps) \
        else 5e-6
    pairs = all_pairs(X, fs, rx, search=method == "searched", timing_sigma_s=min(timing, 1e-4))
    if method == "searched":
        check_pairs(pairs, len(rx))
    return locate(pairs, rx, method, model_sigma_s, **kw)


# ------------------------------------------------------------------ simulation

@dataclass
class Scene:
    lat: float
    lon: float
    captures: list
    truth: dict                 # receiver name -> {delay_s, doppler_hz, stamp_error_s, ...}
    kind: str


def _signal(kind: str, n: int, fs: float, rng) -> np.ndarray:
    """A band-limited test signal at ``fs``: ``am`` (carrier and speech-like sidebands, 80 % depth, 5 kHz),
    ``psk`` (2400 Bd QPSK, root-raised-cosine) or ``noise`` (8 kHz of noise, as a wideband modem might look)."""
    t = np.arange(n) / fs
    if kind == "psk":
        from ..modclass.blind import rrc_taps
        sps = int(round(fs / 2400))
        sym = (rng.choice([-1, 1], n // sps + 1) + 1j * rng.choice([-1, 1], n // sps + 1)) / math.sqrt(2)
        up = np.zeros(len(sym) * sps, complex)
        up[::sps] = sym
        return np.convolve(up, rrc_taps(sps, 0.35), "same")[:n]
    spec = np.fft.fft(rng.standard_normal(n) + 1j * rng.standard_normal(n))
    f = np.fft.fftfreq(n, 1 / fs)
    if kind == "noise":
        return np.fft.ifft(spec * (np.abs(f) < 4000)) * math.sqrt(fs / 8000)
    if kind == "am":
        env = np.real(np.fft.ifft(spec * ((np.abs(f) > 100) & (np.abs(f) < 2500)) * np.exp(-np.abs(f) / 800)))
        env = env / (3 * env.std())
        return (1 + 0.8 * np.clip(env, -1, 1)) * np.exp(0j * t)
    raise ValueError(f"unknown signal kind {kind!r}")


def scene(lat: float, lon: float, receivers: list | None = None, n_rx: int = 8, kind: str = "psk",
          seconds: float = 10.0, fs: float = FS_DEFAULT, doppler_sigma_hz: float = 0.4, tuning_sigma_hz: float = 0.2,
          snr_db: tuple = (3.0, 20.0), second_mode: bool = True, bad_clock: int = 1, layer_km: tuple = (230, 370),
          stamp_sigma_s: float = 5e-6, seed: int = 0) -> Scene:
    """Simulated GNSS-timed recordings of a transmitter at (lat, lon) at the ``n_rx`` receivers nearest it among
    ``receivers`` ((name, lat, lon); the demo sites if None). Each path has its own layer height (the locator assumes
    300 km), Doppler shift and drift; each receiver its own clock rate, tuning error, noise and start time; and
    ``bad_clock`` of them stamp their samples several milliseconds late (a GNSS fix gone stale)."""
    rng = np.random.default_rng(seed)
    pool = receivers or DEMO_RECEIVERS
    pool = sorted(pool, key=lambda r: float(great_circle_km(lat, lon, r[1], r[2])))[:n_rx]
    up = 4
    fs_hi = fs * up
    n_hi = int((seconds + 0.6) * fs_hi)
    s = _signal(kind, n_hi, fs_hi, rng)
    s = s / math.sqrt(np.mean(np.abs(s) ** 2))
    caps, truth = [], {}
    bad = set(rng.choice(len(pool), size=min(bad_clock, len(pool)), replace=False).tolist()) if bad_clock else set()
    for k, (name, la, lo) in enumerate(pool):
        dist = float(great_circle_km(lat, lon, la, lo))
        h = rng.uniform(*layer_km)
        tau = float(skywave_delay_s(dist, h))
        fs_true = fs * (1 + rng.normal(0, 2e-6))
        start = rng.uniform(0.05, 0.25)
        n = int(seconds * fs)
        t = start + np.arange(n) / fs_true                # GNSS time of each sample (emission starts at 0)
        modes = [(1.0, tau, rng.normal(0, doppler_sigma_hz), rng.uniform(-0.03, 0.03))]
        if second_mode:
            modes.append((rng.uniform(0.3, 0.8), tau + rng.uniform(0.4e-3, 1.5e-3), rng.normal(0, doppler_sigma_hz),
                          rng.uniform(-0.03, 0.03)))
        tune = rng.normal(0, tuning_sigma_hz)
        x = np.zeros(n, complex)
        for amp, d, nu, drift in modes:
            ph = rng.uniform(0, 2 * np.pi)
            x += amp * _interp(s, (t - d) * fs_hi) * np.exp(1j * (ph + 2 * np.pi * ((nu + tune) * t + 0.5 * drift * t ** 2)))
        snr = rng.uniform(*snr_db)
        p = np.mean(np.abs(x) ** 2) / 10 ** (snr / 10)
        x += math.sqrt(p / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        err = rng.uniform(2e-3, 6e-3) * rng.choice([-1, 1]) if k in bad else 0.0
        stamp = rng.normal(0, stamp_sigma_s)
        rx = Receiver(name=name, lat=la, lon=lo, gps=True)
        cap = Capture(x.astype(np.complex64), fs, 10e6, rx, fs_measured=fs_true, t0_s=start + err + stamp,
                      timing_rms_s=stamp_sigma_s, source="simulated")
        caps.append(cap)
        truth[name] = {"delay_s": tau, "layer_km": h, "doppler_hz": modes[0][2] + tune, "stamp_error_s": err,
                       "snr_db": snr, "distance_km": dist}
    return Scene(lat, lon, caps, truth, kind)


def compare(trials: int = 8, kind: str = "psk", seed: int = 1, **kw) -> dict:
    """Both methods on ``trials`` simulated captures (the demo transmitters in turn). Returns the miss distances and
    how often the truth lay inside each circle."""
    out = {"single": [], "searched": [], "in50": {"single": 0, "searched": 0}, "in90": {"single": 0, "searched": 0},
           "sites": [], "cep90": {"single": [], "searched": []}}
    for t in range(trials):
        name, la, lo = DEMO_TRANSMITTERS[t % len(DEMO_TRANSMITTERS)]
        sc = scene(la, lo, kind=kind, seed=seed + t, **kw)
        for m in ("single", "searched"):
            fx = locate_captures(sc.captures, m)
            d = fx.miss_km(la, lo)
            out[m].append(d)
            out["in50"][m] += d <= fx.cep50_km
            out["in90"][m] += d <= fx.cep90_km
            out["cep90"][m].append(fx.cep90_km)
        out["sites"].append(name)
    out["median"] = {m: float(np.median(out[m])) for m in ("single", "searched")}
    out["median_cep90"] = {m: float(np.median(out["cep90"][m])) for m in ("single", "searched")}
    out["trials"] = trials
    return out


# ------------------------------------------------------------------ figure and command

def figure(sc: Scene, fixes: dict, cmp: dict | None = None):
    """Map of one capture with both fixes and their circles; the correlation surface of the pair with the largest
    frequency difference; and, with ``cmp``, the miss of each method over many captures."""
    import matplotlib.pyplot as plt

    from ..hf.area import world_outlines
    ncol = 3 if cmp else 2
    fig, axes = plt.subplots(1, ncol, figsize=(5.2 * ncol + 1, 4.8))
    ax = axes[0]
    for seg in world_outlines():
        ax.plot(seg[:, 0], seg[:, 1], lw=0.5, color="0.65")
    rx = [c.receiver for c in sc.captures]
    fs_ = fixes["searched"]
    for k, r in enumerate(rx):
        good = k in fs_.used
        ax.plot(r.lon, r.lat, "^", color="#1c7ed6" if good else "#adb5bd", ms=6, mec="w")
        ax.annotate(r.name, (r.lon, r.lat), fontsize=6.5, xytext=(3, 3), textcoords="offset points",
                    color="0.2" if good else "0.6")
    colours = {"single": "#e03131", "searched": "#1c7ed6"}
    names = {"single": "one correlation per pair", "searched": "searched and checked"}
    th = np.linspace(0, 2 * np.pi, 100)
    for m, fx in fixes.items():
        for r_km, ls in ((fx.cep50_km, "-"), (fx.cep90_km, "--")):
            ax.plot(fx.lon + r_km / (111.2 * np.cos(np.radians(fx.lat))) * np.cos(th), fx.lat + r_km / 111.2 * np.sin(th),
                    ls, color=colours[m], lw=0.9)
        ax.plot(fx.lon, fx.lat, "o", color=colours[m], ms=6, mec="w",
                label=f"{names[m]}: {fx.miss_km(sc.lat, sc.lon):.0f} km off, CEP90 {fx.cep90_km:.0f} km")
    ax.plot(sc.lon, sc.lat, "kx", ms=10, mew=2, label="transmitter")
    lo = [r.lon for r in rx] + [sc.lon]
    la = [r.lat for r in rx] + [sc.lat]
    ax.set_xlim(min(lo) - 4, max(lo) + 4)
    ax.set_ylim(min(la) - 3, max(la) + 3)
    ax.set_aspect(1 / np.cos(np.radians(np.mean(la))))
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Fixes with CEP50 (solid) and CEP90 (dashed)", fontsize=9, loc="left")
    # the pair with the largest frequency difference
    X, _, fs = align(sc.captures)
    pairs = [p for p in fs_.pairs]
    p = max(pairs, key=lambda q: abs(q.nu_hz))
    _, _, _, _, (lags, freqs, P) = pair_delay(X[p.i], X[p.j], fs, max_lag_s(rx[p.i], rx[p.j]), True)
    ax = axes[1]
    ax.imshow(10 * np.log10(P / P.max() + 1e-6), aspect="auto", origin="lower", cmap="magma", vmin=-25, vmax=0,
              extent=[lags[0] * 1e3, lags[-1] * 1e3, freqs[0], freqs[-1]])
    ax.axhline(0, color="w", lw=0.6, ls=":")
    ax.plot(p.tau_s * 1e3, p.nu_hz, "o", mfc="none", mec="c", ms=12)
    ax.set_xlabel("delay, ms")
    ax.set_ylabel("frequency difference, Hz")
    ax.set_title(f"{rx[p.i].name} against {rx[p.j].name}: the peak sits {p.nu_hz:+.2f} Hz off zero;\n"
                 "a single correlation sees only the dotted line", fontsize=9, loc="left")
    if cmp:
        ax = axes[2]
        k = np.arange(cmp["trials"])
        ax.semilogy(k, cmp["single"], "o", color=colours["single"],
                    label=f"one correlation per pair (median {cmp['median']['single']:.0f} km)")
        ax.semilogy(k, cmp["searched"], "s", color=colours["searched"],
                    label=f"searched and checked (median {cmp['median']['searched']:.0f} km)")
        ax.set_xticks(k)
        ax.set_xticklabels([f"{s}\n#{i + 1}" for i, s in enumerate(cmp["sites"])], fontsize=6.5)
        ax.set_ylabel("distance from the transmitter, km")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
        ax.set_title("Miss on each simulated capture", fontsize=9, loc="left")
    fig.tight_layout()
    return fig


def _print_fix(fx: Fix, rx: list, truth: tuple | None = None) -> None:
    where = f"{abs(fx.lat):.2f} {'N' if fx.lat >= 0 else 'S'}, {abs(fx.lon):.2f} {'E' if fx.lon >= 0 else 'W'}"
    miss = f", {fx.miss_km(*truth):.0f} km from the transmitter" if truth else ""
    kept = sum(p.kept for p in fx.pairs)
    print(f"  {fx.method:9s} {where}{miss}; CEP50 {fx.cep50_km:.0f} km, CEP90 {fx.cep90_km:.0f} km; "
          f"{kept} of {len(fx.pairs)} pairs" + (f"; dropped {', '.join(rx[k].name for k in fx.dropped_rx)}"
                                                if fx.dropped_rx else ""))


def command(args) -> int:
    import matplotlib.pyplot as plt

    if args.input:
        from pathlib import Path

        from ..hfradar.app import _receiver_for
        from ..sources.kiwi import read_kiwi_wav
        pos = {}
        for spec in args.receiver or []:
            name, la, lo = spec.rsplit(",", 2)
            pos[name] = (float(la), float(lo))
        caps = [read_kiwi_wav(p, _receiver_for(Path(p), pos)) for p in args.input]
        rx = [c.receiver for c in caps]
        for m in ("single", "searched"):
            fx = locate_captures([c for c in caps], m)
            _print_fix(fx, [c.receiver for c in caps if c.timestamped and np.isfinite(c.receiver.lat)])
        del rx
        return 0
    name, la, lo = DEMO_TRANSMITTERS[args.site % len(DEMO_TRANSMITTERS)]
    sc = scene(la, lo, n_rx=args.receivers, kind=args.kind, doppler_sigma_hz=args.doppler, bad_clock=args.bad_clock,
               seed=args.seed)
    rx = [c.receiver for c in sc.captures]
    print(f"{args.kind} transmitter at {name} ({la:.1f}, {lo:.1f}), {len(rx)} receivers, {args.doppler} Hz of "
          f"Doppler spread, {args.bad_clock} receiver(s) with a stale GNSS time")
    fixes = {}
    for m in ("single", "searched"):
        fixes[m] = locate_captures(sc.captures, m)
        _print_fix(fixes[m], rx, (la, lo))
    stale = [n for n, t in sc.truth.items() if t["stamp_error_s"]]
    if stale:
        print(f"  (stale GNSS time in the simulation: {', '.join(stale)})")
    cmp = None
    if args.compare:
        cmp = compare(args.trials, kind=args.kind, seed=args.seed, n_rx=args.receivers, doppler_sigma_hz=args.doppler,
                      bad_clock=args.bad_clock)
        print(f"over {cmp['trials']} simulated captures: median miss {cmp['median']['single']:.0f} km with one "
              f"correlation per pair, {cmp['median']['searched']:.0f} km searched and checked; truth inside CEP50 "
              f"{cmp['in50']['single']}/{cmp['trials']} and {cmp['in50']['searched']}/{cmp['trials']}, inside CEP90 "
              f"{cmp['in90']['single']}/{cmp['trials']} and {cmp['in90']['searched']}/{cmp['trials']} (median CEP90 "
              f"{cmp['median_cep90']['single']:.0f} and {cmp['median_cep90']['searched']:.0f} km)")
    fig = figure(sc, fixes, cmp)
    fig.savefig(args.out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out}")
    return 0
