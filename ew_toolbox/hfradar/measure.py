"""Measure one HF radar signal from its IQ: how often it repeats, how it sweeps, how long each pulse is, what kind of
waveform it is, how wide it is, the ionospheric paths it arrives on, and how evenly its pulses keep time.

The steps, on a channel that holds one signal (see :func:`.band.channel`):

1. The averaged spectrum gives the centre, the widths at 3, 20 and 40 dB down, and the SNR.
2. A spectrogram's autocorrelation along time gives a first period. Folding the spectrogram at that period and
   aligning each period to the fold gives a better one.
3. The folded spectrogram's ridge gives the sweep (Hz per second) and the folded envelope the pulse length; together
   they name the waveform: swept pulses (FMOP), continuous sweep (FMCW), plain pulses or coded pulses. A strong line
   in the envelope's spectrum shows a sweep switched on and off quickly, as ocean radars do.
4. A matched filter built from those numbers compresses each period. The strongest peak of each gives the pulse
   timing; a straight line through them gives the rate to a few parts in a million and the scatter about it.
5. Lining the compressed periods up on that clock and taking a spectrum across periods gives delay against Doppler:
   the paths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .synth import C, Waveform, _one_period

KINDS = {"fmop": "swept pulses (FMOP)", "fmcw": "continuous sweep (FMCW)", "pulse": "plain pulses",
         "coded": "coded pulses"}


@dataclass
class PathEstimate:
    delay_s: float           # after the first path
    gain_db: float           # against the strongest
    doppler_hz: float        # against the strongest path (the radar's exact frequency isn't known)


@dataclass
class Measurement:
    """Everything measured about one signal. Times are seconds, frequencies Hz, unless the name says otherwise."""

    centre_hz: float                     # absolute, when the channel's tuning is known (else from the channel centre)
    width_hz: float                      # occupied: above the floor by 6 dB
    widths_hz: tuple                     # at 3, 20 and 40 dB down (nan where the floor is reached first)
    snr_db: float                        # in the occupied width
    rate_hz: float
    rate_sigma_hz: float
    period_s: float
    pulse_s: float
    duty: float
    kind: str                            # fmop, fmcw, pulse, coded
    sweep_rate: float                    # Hz/s while sweeping, signed
    sweep_from_hz: float                 # absolute
    sweep_to_hz: float
    ridge_r2: float                      # share of the period's rows that lie on the straight sweep
    gate_hz: float = 0.0
    gate_duty: float = 0.0
    timing_rms_s: float = math.nan
    timing_t: np.ndarray = field(default_factory=lambda: np.zeros(0))      # each period's time, seconds from the start
    timing_res_s: np.ndarray = field(default_factory=lambda: np.zeros(0))  # early (-) or late against the even clock
    timing_db: np.ndarray = field(default_factory=lambda: np.zeros(0))     # each period's strength
    paths: list = field(default_factory=list)
    folded: np.ndarray | None = None     # spectrogram folded over one period: rows time, columns frequency
    folded_t: np.ndarray | None = None
    folded_f: np.ndarray | None = None   # absolute Hz
    dd_map: np.ndarray | None = None     # delay-Doppler, dB: rows Doppler, columns delay
    dd_delay_s: np.ndarray | None = None  # after the strongest path
    dd_doppler_hz: np.ndarray | None = None
    duration_s: float = 0.0
    phase_coherent: bool | None = None

    # ---------- what the numbers mean for the radar
    @property
    def waveform(self) -> str:
        return KINDS[self.kind]

    @property
    def bandwidth_hz(self) -> float:
        """The width the radar resolves range with: the sweep for FMOP and FMCW, else the occupied width."""
        return abs(self.sweep_rate) * self.pulse_s if self.kind in ("fmop", "fmcw") else self.width_hz

    @property
    def range_cell_m(self) -> float:
        return C / (2 * self.bandwidth_hz)

    @property
    def unambiguous_range_m(self) -> float:
        return C / (2 * self.rate_hz)

    @property
    def max_speed_ms(self) -> float:
        """Radial speed that still shows without folding, either way: a quarter wavelength per period."""
        return C / self.centre_hz * self.rate_hz / 4 if self.centre_hz > 0 else math.nan

    @property
    def compression_db(self) -> float:
        return 10 * math.log10(max(self.bandwidth_hz * self.pulse_s, 1.0))

    def hop_ranges_km(self, heights_km=(250.0, 350.0)) -> list:
        """If the first two paths are one and two hops (or two and three) off one layer, the ground range that their
        delay difference implies, for the layer heights given: [(hops, (range at each height))]."""
        if len(self.paths) < 2:
            return []
        dd = self.paths[1].delay_s - self.paths[0].delay_s
        return [((n, n + 1), tuple(hop_range_km(dd, n, h) for h in heights_km)) for n in (1, 2)]

    def same_system(self, other: "Measurement", tol: float = 2e-4) -> bool:
        """Same rate, pulse and sweep: probably one radar on two frequencies."""
        return (abs(self.rate_hz - other.rate_hz) < tol * self.rate_hz and self.kind == other.kind
                and abs(self.pulse_s - other.pulse_s) < 0.05 * max(self.pulse_s, 1e-6)
                and abs(self.sweep_rate - other.sweep_rate) < 0.03 * max(abs(self.sweep_rate), 1.0))

    def lines(self) -> list:
        """A text summary like the analyser's left-hand panel."""
        lo, hi = sorted((self.sweep_from_hz, self.sweep_to_hz))
        out = [f"Waveform        {self.waveform}" + (f", {'up' if self.sweep_rate > 0 else 'down'}"
                                                     if self.kind in ('fmop', 'fmcw') else ""),
               f"Occupies        {(self.centre_hz - self.width_hz / 2) / 1e3:.1f} - {(self.centre_hz + self.width_hz / 2) / 1e3:.1f} kHz",
               f"Rate            {self.rate_hz:.5f} / s  +-{self.rate_sigma_hz:.6f}",
               f"Period          {self.period_s * 1e3:.5f} ms"]
        if np.isfinite(self.timing_rms_s):
            out.append(f"Timing scatter  {self.timing_rms_s * 1e6:.1f} us, the path's included")
        out.append(f"Pulse           {self.pulse_s * 1e3:.3f} ms, on {self.duty * 100:.0f} % of the time")
        if self.kind in ("fmop", "fmcw"):
            out.append(f"Sweep           {self.sweep_rate / 1e3:+.1f} kHz/s")
            out.append(f"Sweeps          from {self.sweep_from_hz / 1e3:.1f} to {self.sweep_to_hz / 1e3:.1f} kHz")
        if self.gate_hz:
            out.append(f"Switched        {self.gate_hz:.0f} times a second, on {self.gate_duty * 100:.0f} %")
        if self.phase_coherent is not None:
            out.append("Phase           " + ("goes on from period to period" if self.phase_coherent else
                                             "starts afresh each period"))
        w = ["noise" if not np.isfinite(v) else f"{v / 1e3:.1f}" for v in self.widths_hz]
        out.append(f"Width 3/20/40 dB {' / '.join(w)} kHz")
        out.append(f"SNR             {self.snr_db:.1f} dB in its bandwidth")
        out += ["", "What that means for the radar",
                f"Range cell      {self.range_cell_m / 1e3:.1f} km",
                f"Range up to     {self.unambiguous_range_m / 1e3:.0f} km without ambiguity"]
        if np.isfinite(self.max_speed_ms):
            out.append(f"Speed up to     +-{self.max_speed_ms:.0f} m/s ({self.max_speed_ms * 3.6:.0f} km/h)")
        out.append(f"Compression     {self.compression_db:.0f} dB")
        hops = [(ab, [r for r in rr if np.isfinite(r)]) for ab, rr in self.hop_ranges_km()]
        hops = [(ab, rr) for ab, rr in hops if rr]
        if hops:
            for i, ((a, b), rr) in enumerate(hops):
                lab = "Distance, rough " if i == 0 else "                "
                span_ = f"{min(rr):.0f} km" if len(rr) == 1 or max(rr) - min(rr) < 1 else f"{min(rr):.0f} to {max(rr):.0f} km"
                out.append(f"{lab}{a} and {b} hops: {span_}")
            out.append("                if the first two paths are hops off")
            out.append("                a layer 250 - 350 km up")
        elif len(self.paths) >= 2:
            out.append("Distance, rough the first two paths are too close for hops over one layer")
        if self.paths:
            out += ["", "Paths: delay after the first, strength, Doppler against the strongest"]
            for p in self.paths:
                out.append(f"   {p.delay_s * 1e3:6.2f} ms {p.delay_s * C / 1e3:6.0f} km {p.gain_db:5.0f} dB {p.doppler_hz:+6.1f} Hz")
        del lo, hi
        return out


# ---------------------------------------------------------------- pieces
def hop_range_km(delay_diff_s: float, n: int, h_km: float, r_km: float = 6371.0) -> float:
    """Ground range at which n+1 hops off a mirror ``h_km`` up arrive ``delay_diff_s`` after n hops (spherical Earth).
    nan if no range up to half way round the Earth gives that difference."""
    def path(d_km, hops):
        half = d_km / r_km / (2 * hops)
        return 2 * hops * math.sqrt(r_km ** 2 + (r_km + h_km) ** 2 - 2 * r_km * (r_km + h_km) * math.cos(half))
    target = delay_diff_s * C / 1e3
    f = lambda d: path(d, n + 1) - path(d, n) - target      # noqa: E731   falls as the range grows, at first
    grid = np.linspace(1.0, 0.9 * math.pi * r_km, 400)
    vals = np.array([f(d) for d in grid])
    cross = np.flatnonzero((vals[:-1] > 0) & (vals[1:] <= 0))
    if cross.size == 0:
        return math.nan
    lo, hi = grid[cross[0]], grid[cross[0] + 1]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def psd(y: np.ndarray, fs: float, nfft: int = 1024) -> tuple:
    """Welch spectrum, Hann window, half overlap: (frequencies from -fs/2, power)."""
    nfft = int(min(nfft, max(64, 2 ** int(math.log2(max(len(y) // 8, 64))))))
    hop = nfft // 2
    n = (len(y) - nfft) // hop + 1
    w = np.hanning(nfft).astype(np.float32)
    acc = np.zeros(nfft)
    for k in range(0, n, max(1, n // 4000)):
        seg = y[k * hop:k * hop + nfft] * w
        acc += np.abs(np.fft.fft(seg)) ** 2
    acc = np.fft.fftshift(acc) / (w ** 2).sum()
    return np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs)), acc / max(1, len(range(0, n, max(1, n // 4000))))


def widths(f: np.ndarray, p: np.ndarray, floor: float | None = None) -> dict:
    """Centre and widths from a spectrum: the floor, the occupied part (well above the floor, so a weak flat sweep
    still counts), and the widths 3/20/40 dB below the level across the occupied part."""
    ps = np.convolve(p, np.ones(5) / 5, mode="same")
    low = np.sort(ps)[: max(8, len(p) // 4)]
    spread = float(np.std(low)) / float(np.median(low))   # how much an averaged noise-only bin wanders
    if floor is None:
        floor = float(np.median(low))
    else:                                                 # a floor from the gaps between pulses: the quiet bins
        floor = min(float(floor), float(np.median(low)))  # may all hold signal, so their spread says nothing
        spread = 0.05
    thr = floor * (1 + max(6 * spread, 0.1))
    k = int(np.argmax(ps))
    occ = ps > thr
    lo, hi = k, k
    gap = max(2, len(p) // 200)
    while lo > 0 and occ[max(0, lo - gap):lo].any():
        lo -= 1
    while hi < len(p) - 1 and occ[hi + 1:hi + 1 + gap].any():
        hi += 1
    while lo < hi and not occ[lo]:
        lo += 1
    while hi > lo and not occ[hi]:
        hi -= 1
    df = f[1] - f[0]
    out = {"floor": floor, "occupied": (lo, hi), "width": (hi - lo + 1) * df, "centre": 0.5 * (f[lo] + f[hi])}
    level = float(np.median(ps[lo:hi + 1])) - floor if hi > lo else float(ps[k]) - floor
    w = []
    for db in (3, 20, 40):
        lev = level * 10 ** (-db / 10)
        if lev <= 0.25 * floor:
            w.append(math.nan)
            continue
        above = np.flatnonzero(ps - floor > lev)
        w.append((above.max() - above.min() + 1) * df if above.size else math.nan)
    out["widths"] = tuple(w)
    sig = float(p[lo:hi + 1].sum() - floor * (hi - lo + 1))
    out["snr_db"] = 10 * math.log10(max(sig, 1e-30) / (floor * (hi - lo + 1)))
    return out


def _time_floor(y: np.ndarray, fs: float, p: np.ndarray) -> float | None:
    """The noise floor from the quiet moments between pulses, for a signal that fills the whole channel (as a radar
    wider than a 12 kHz KiwiSDR passband does): each frequency's 10th percentile over time, which for noise alone is
    a tenth of its mean. None when the spectrum's own quietest bins already give a floor at least as low."""
    nper = 64
    S0 = spectrogram(y[: int(min(len(y), 4 * fs))], fs, nper, nper)
    if S0.shape[0] < 50:
        return None
    noise = float(np.median(np.percentile(S0, 10, axis=0))) / 0.1054
    scale = float(p.mean()) / float(S0.mean())
    quiet = float(np.median(np.sort(p)[: max(8, len(p) // 4)]))
    # the signal fills the channel when even the quietest quarter of the spectrum sits well over the gaps' noise
    return noise * scale if noise * scale < 0.9 * quiet else None


def spectrogram(y: np.ndarray, fs: float, nperseg: int, hop: int) -> np.ndarray:
    """|STFT|^2, rows time, columns frequency (fftshifted), Hann window."""
    n = (len(y) - nperseg) // hop + 1
    w = np.hanning(nperseg).astype(np.float32)
    idx = np.arange(nperseg)[None, :] + hop * np.arange(n)[:, None]
    out = np.empty((n, nperseg), np.float32)
    step = 20000
    for a in range(0, n, step):
        seg = y[idx[a:a + step]] * w
        out[a:a + step] = np.abs(np.fft.fftshift(np.fft.fft(seg, axis=1), axes=1)) ** 2
    return out


def coarse_period(S: np.ndarray, dt: float, tmin: float = 1e-3, tmax: float = 1.2) -> float:
    """The period from the spectrogram's autocorrelation along time (summed over frequency): the shortest lag whose
    peak comes within 15 % of the best one, refined with a parabola."""
    X = np.sqrt(S)
    X = X - X.mean(axis=0)
    n = X.shape[0]
    nf = 1 << int(math.ceil(math.log2(2 * n)))
    F = np.fft.rfft(X, nf, axis=0)
    R = np.fft.irfft((np.abs(F) ** 2).sum(axis=1), nf)[:n]
    R = R / (R[0] + 1e-30)
    R = R * n / (n - np.arange(n))                       # unbiased, so long lags are not penalised
    lo = max(2, int(tmin / dt))
    hi = min(n // 3, int(tmax / dt))
    if hi <= lo + 2:
        raise ValueError("recording too short to find the period")
    seg = R[lo:hi]
    peaks = np.flatnonzero((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:])) + 1
    if peaks.size == 0:
        raise ValueError("no repeating pattern found")
    best = seg[peaks].max()
    first = peaks[seg[peaks] >= 0.75 * best][0]
    k = first + lo

    def peak_near(q):
        q = int(np.clip(q, 1, n - 2))
        q = q - 2 + int(np.argmax(R[max(q - 2, 0):q + 3])) if q >= 2 else q
        q = int(np.clip(q, 1, n - 2))
        a, b, c = R[q - 1], R[q], R[q + 1]
        den = a - 2 * b + c
        return q + (0.5 * (a - c) / den if den != 0 else 0.0)
    lag = peak_near(k)
    # the same peak many periods out pins the period down that many times better
    for mult in (4, 16, 64):
        if mult * lag < n / 3:
            lag = peak_near(mult * lag) / mult
    return lag * dt


def _fold(S: np.ndarray, dt: float, period: float, starts: np.ndarray, nbins: int) -> np.ndarray:
    """Average spectrogram rows over periods: row j of the result is the mean of S at starts + j*period/nbins."""
    t_rows = np.arange(S.shape[0]) * dt
    out = np.zeros((nbins, S.shape[1]))
    cnt = np.zeros(nbins)
    for s in starts:
        tt = s + np.arange(nbins) * period / nbins
        idx = np.round(tt / dt).astype(int)
        ok = (idx >= 0) & (idx < S.shape[0])
        out[ok] += S[idx[ok]]
        cnt[ok] += 1
    del t_rows
    return out / np.maximum(cnt, 1)[:, None]


def align_periods(S: np.ndarray, dt: float, period: float, n_iter: int = 2) -> tuple:
    """Refine the period by aligning every period's spectrogram to the fold: returns (period, start, per-period
    offsets in seconds, folded spectrogram)."""
    n_per = int((S.shape[0] * dt) // period) - 1
    nb = max(16, int(round(period / dt)))
    start = 0.0
    for it in range(n_iter):
        starts = start + period * np.arange(n_per)
        F = _fold(S, dt, period, starts[: min(n_per, 10 if it == 0 else 40)], nb)
        Fc = np.sqrt(F) - np.sqrt(F).mean()
        offs = np.zeros(n_per)
        good = np.zeros(n_per, bool)
        for i, s in enumerate(starts):
            i0 = int(round(s / dt))
            if i0 < 0 or i0 + nb > S.shape[0]:
                continue
            seg = np.sqrt(S[i0:i0 + nb]) - np.sqrt(S[i0:i0 + nb]).mean()
            # circular cross-correlation in time, summed over frequency
            r = np.fft.irfft((np.fft.rfft(seg, axis=0) * np.conj(np.fft.rfft(Fc, axis=0))).sum(axis=1), nb)
            k = int(np.argmax(r))
            a, b, c = r[k - 1], r[k], r[(k + 1) % nb]
            den = a - 2 * b + c
            frac = 0.5 * (a - c) / den if den != 0 else 0.0
            lag = k + frac
            if lag > nb / 2:
                lag -= nb
            offs[i] = (i0 - s / dt + lag) * dt
            good[i] = True
        kk = np.arange(n_per)[good]
        tt = (starts + offs)[good]
        if kk.size >= 3:
            A = np.vstack([np.ones_like(kk, float), kk]).T
            coef, *_ = np.linalg.lstsq(A, tt, rcond=None)
            start, period = float(coef[0]), float(coef[1])
    starts = start + period * np.arange(n_per)
    F = _fold(S, dt, period, starts, nb)
    return period, start, offs, F


def _envelope_gate(y: np.ndarray, fs: float) -> tuple:
    """A sweep switched on and off fast shows as a strong line in the envelope's spectrum, with the strong third
    harmonic of a square wave: (rate Hz, duty) or (0, 0). Pulse trains also have lines, at every multiple of their
    rate; a strong line at a half or a third of the candidate says that is what it is."""
    n = min(len(y), int(fs * 2))
    e = np.abs(y[:n]).astype(np.float64) ** 2
    e -= e.mean()
    spec = np.abs(np.fft.rfft(e * np.hanning(n))) ** 2
    df = fs / n
    f = np.arange(len(spec)) * df
    band = (f > 100) & (f < fs / 4)
    if not band.any():
        return 0.0, 0.0
    k = np.flatnonzero(band)[np.argmax(spec[band])]
    if spec[k] < 50 * np.median(spec[band]):
        return 0.0, 0.0
    a, b, c = spec[k - 1], spec[k], spec[k + 1]
    den = a - 2 * b + c
    fg = f[k] + (0.5 * (a - c) / den if den != 0 else 0.0) * df

    def line(fr):
        q = int(round(fr / df))
        return float(spec[max(q - 2, 0):q + 3].max()) if q + 3 < len(spec) else 0.0
    if line(3 * fg) < 0.03 * spec[k] or max(line(fg / 2), line(fg / 3)) > 0.3 * spec[k]:
        return 0.0, 0.0
    env = np.abs(y[:n]).astype(np.float64) ** 2
    nb = max(16, int(fs / fg))
    fold = _fold_envelope(env, fs, 1 / fg, 0.0, nb, 0.0)
    _, duty, _ = _pulse_from_fold(fold, 1 / fg)
    return float(fg), float(duty)


def matched_reference(kind: str, pulse_s: float, period_s: float, f0_hz: float, sweep_rate: float, fs: float,
                      gate_hz: float = 0.0, gate_duty: float = 0.5) -> np.ndarray:
    """One period (FMCW) or one pulse of the waveform as measured, at the channel's rate, starting at ``f0_hz``."""
    n = int(round((period_s if kind == "fmcw" else pulse_s) * fs))
    t = np.arange(n) / fs
    w = Waveform(kind, 1 / period_s, pulse_s, sweep_rate * pulse_s, gate_hz=gate_hz, gate_duty=gate_duty)
    r = _one_period(w, t) if kind in ("fmop", "fmcw") else np.ones(n, complex)
    centre = f0_hz + 0.5 * sweep_rate * pulse_s if kind in ("fmop", "fmcw") else f0_hz
    return r * np.exp(2j * np.pi * centre * t)


def _correlate(y: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Matched-filter output, aligned so index i is the reference starting at sample i."""
    n = len(y) + len(r) - 1
    nf = 1 << int(math.ceil(math.log2(n)))
    out = np.fft.ifft(np.fft.fft(y, nf) * np.conj(np.fft.fft(r, nf)))
    return out[: len(y)]


def _fold_envelope(env: np.ndarray, fs: float, period: float, start: float, nbins: int, smooth_s: float) -> np.ndarray:
    """Mean of the power envelope over periods, ``nbins`` per period from ``start``, smoothed over ``smooth_s``."""
    n_per = int((len(env) / fs - start) // period) - 1
    tt = start + np.arange(nbins) * period / nbins
    fold = np.zeros(nbins)
    cnt = np.zeros(nbins)
    for kp in range(max(n_per, 1)):
        idx = np.round((tt + kp * period) * fs).astype(int)
        ok = (idx >= 0) & (idx < len(env))
        fold[ok] += env[idx[ok]]
        cnt[ok] += 1
    fold /= np.maximum(cnt, 1)
    w = max(1, int(round(smooth_s / period * nbins)))
    if w > 1:
        fold = np.convolve(np.r_[fold[-w:], fold, fold[:w]], np.ones(w) / w, mode="same")[w:-w]
    return fold


def _pulse_from_fold(fold: np.ndarray, period: float) -> tuple:
    """(continuous?, duty, offset of the pulse's start in seconds) from a folded envelope. Continuous here means
    only that no pulse stands out; :func:`_continuous` decides that from the spectrogram."""
    lo, hi = float(np.percentile(fold, 5)), float(np.percentile(fold, 99.5))
    on = fold > lo + 0.3 * (hi - lo)
    nb = len(fold)
    if on.all():
        return False, 1.0, 0.0
    # runs around the circle, starting just after an off sample; paths beating inside a pulse leave short gaps in it,
    # so gaps shorter than a quarter of the longest run are closed
    s0 = int(np.flatnonzero(~on)[0])
    o = np.roll(on, -s0)
    runs = []
    i = 0
    while i < nb:
        if o[i]:
            j = i
            while j < nb and o[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1
    if not runs:
        return False, 0.0, 0.0
    changed = True
    while changed and len(runs) > 1:
        changed = False
        longest = max(b - a for a, b in runs)
        for k in range(len(runs) - 1):
            if runs[k + 1][0] - runs[k][1] < 0.25 * longest:
                runs[k] = [runs[k][0], runs[k + 1][1]]
                del runs[k + 1]
                changed = True
                break
    a, b = max(runs, key=lambda r: r[1] - r[0])
    return False, (b - a) / nb, ((a + s0) % nb) * period / nb


def _ridge(F: np.ndarray, ff: np.ndarray, period: float, continuous: bool, pulse_rows: int = 0) -> tuple:
    """Straight sweep through each row's peak in a folded spectrogram (columns' noise taken off), robust to rows on
    other paths: (row shift that puts the sweep start first, slope Hz/s, start Hz, share of rows on the line).
    For pulses the fold must start at the pulse, and ``pulse_rows`` says how many rows it lasts."""
    Fn = F - np.median(F, axis=0)[None, :]
    pw = np.clip(Fn, 0, None).sum(axis=1)
    nb = len(pw)
    tb = np.arange(nb) * period / nb
    j = np.clip(np.argmax(Fn, axis=1), 1, len(ff) - 2)
    r = np.arange(nb)
    a_, b_, c_ = Fn[r, j - 1], Fn[r, j], Fn[r, j + 1]
    den = a_ - 2 * b_ + c_
    frac = np.where(den != 0, 0.5 * (a_ - c_) / np.where(den != 0, den, 1), 0.0)
    fc = ff[j] + np.clip(frac, -1, 1) * (ff[1] - ff[0])
    if continuous:
        sm = np.convolve(np.r_[fc[-2:], fc, fc[:2]], np.ones(5) / 5, mode="valid")
        roll = (int(np.argmax(np.abs(np.diff(np.r_[sm, sm[0]])))) + 1) % nb
        sel = np.arange(nb)
    else:
        roll = 0
        sel = np.arange(min(nb, max(pulse_rows, 1)))
    fc = np.roll(fc, -roll)
    if continuous:
        sel = np.arange(nb)
    else:
        sel = (sel - roll) % nb
        sel.sort()
    if sel.size > 6:
        trim = max(1, sel.size // 20)
        sel = sel[trim:-trim]
    if sel.size < 6:
        return roll, 0.0, float(np.median(fc)), 0.0
    inl = np.ones(sel.size, bool)
    coef = np.array([float(np.median(fc[sel])), 0.0])
    for _ in range(4):
        if inl.sum() < 4:
            break
        A = np.vstack([np.ones(inl.sum()), tb[sel][inl]]).T
        coef, *_ = np.linalg.lstsq(A, fc[sel][inl], rcond=None)
        res = fc[sel] - (coef[0] + coef[1] * tb[sel])
        s_ = 1.4826 * np.median(np.abs(res[inl])) + 0.25 * (ff[1] - ff[0])
        inl = np.abs(res) < 3 * s_
    return roll, float(coef[1]), float(coef[0]), float(inl.mean())


def _continuous(y: np.ndarray, fs: float, centre: float, width: float, period: float, start: float,
                nper_max: int) -> bool | None:
    """Does the signal fill the whole period? Folded spectrogram rows: in-band power over the noise that the columns
    outside the band show. True if even the weakest tenth of the rows carries a quarter of the typical signal power;
    None if the channel has no room outside the band to measure the noise. The spectrogram's window is kept to a
    sixteenth of the period, so short pulses aren't smeared over the gap between them."""
    nper = int(np.clip(2 ** math.floor(math.log2(max(16, period * fs / 16))), 16, nper_max))
    S_full = spectrogram(y, fs, nper, max(1, nper // 4))
    ff_full = np.fft.fftshift(np.fft.fftfreq(nper, 1 / fs))
    dt = max(1, nper // 4) / fs
    inb = np.abs(ff_full - centre) <= 0.5 * width
    outb = np.abs(ff_full - centre) >= 0.75 * width
    if outb.sum() < 3 or inb.sum() < 2:
        return None
    n_per = int((S_full.shape[0] * dt - start) // period) - 1
    nb = max(16, int(round(period / dt)))
    F = _fold(S_full, dt, period, start + period * np.arange(max(n_per, 1)), nb)
    sig = F[:, inb].sum(axis=1) - F[:, outb].mean(axis=1) * inb.sum()
    w = max(1, nb // 12)                       # smooth over a twelfth of the period: fades from paths beating fill in,
    sig = np.convolve(np.r_[sig[-w:], sig, sig[:w]], np.ones(w) / w, mode="same")[w:-w]   # the gap between pulses doesn't
    typical = float(np.percentile(sig, 90))
    return bool(typical > 0 and np.mean(sig > 0.1 * typical) > 0.9)


def _compression(y: np.ndarray, ref: np.ndarray, fs: float, period: float, n_periods: int = 50) -> float:
    """How well a reference compresses the signal: mean of each period's peak power, per unit reference energy."""
    n_periods = int(min(n_periods, max(3, 4.0 / period)))      # at most about 4 s: enough to tell sweeps apart
    span = min(len(y), int((n_periods + 1) * period * fs) + len(ref))
    c = np.abs(_correlate(y[:span], ref)) ** 2
    m = int(period * fs)
    k = len(c) // m
    if k < 2:
        return float(c.max()) / float(np.sum(np.abs(ref) ** 2))
    return float(np.mean(c[: k * m].reshape(k, m).max(axis=1))) / float(np.sum(np.abs(ref) ** 2))


def _timing(mag: np.ndarray, fs: float, period: float, start: float, n_per: int) -> tuple:
    """Each period's strongest arrival near ``start + k*period``: (period numbers, times, strengths dB)."""
    half = int(0.45 * period * fs)
    ks_, ts_, db_ = [], [], []
    for kp in range(n_per + 1):
        centre = int(round((start + kp * period) * fs))
        a, b = max(1, centre - half), min(len(mag) - 1, centre + half)
        if b - a < 8:
            continue
        i = a + int(np.argmax(mag[a:b]))
        if i <= 0 or i >= len(mag) - 1:
            continue
        u, v, w_ = mag[i - 1], mag[i], mag[i + 1]
        den = u - 2 * v + w_
        frac = 0.5 * (u - w_) / den if den != 0 else 0.0
        ks_.append(kp)
        ts_.append((i + frac) / fs)
        db_.append(20 * math.log10(v + 1e-30))
    return np.array(ks_, float), np.array(ts_), np.array(db_)


def _clock_fit(ks_: np.ndarray, ts_: np.ndarray, period: float, cell_s: float = 1e-4) -> tuple:
    """Straight line t = a + k*period through the arrivals, robust to the strongest arrival jumping between paths:
    the line is fitted to the most crowded band of arrivals (``cell_s`` wide), then refined with outliers dropped.
    Returns (a, period, residuals, inliers, sigma of the period, rms of the inliers)."""
    A = np.vstack([np.ones(ks_.size), ks_]).T
    coef, *_ = np.linalg.lstsq(A, ts_, rcond=None)
    keep = np.ones(ks_.size, bool)
    for it in range(5):
        res = ts_ - (coef[0] + coef[1] * ks_)
        if it < 2:                                              # the densest band of residuals
            r = np.sort(res)
            w = max(3 * cell_s, 20e-6)
            cnt = np.searchsorted(r, r + w) - np.arange(r.size)
            lo = r[int(np.argmax(cnt))]
            keep = (res >= lo - 0.5 * w) & (res <= lo + 1.5 * w)
        else:
            med = np.median(res[keep])
            sd = 1.4826 * np.median(np.abs(res[keep] - med)) + 1e-9
            keep = np.abs(res - med) < 4 * sd
        if keep.sum() < 3:
            keep[:] = True
        A = np.vstack([np.ones(keep.sum()), ks_[keep]]).T
        coef, *_ = np.linalg.lstsq(A, ts_[keep], rcond=None)
    res = ts_ - (coef[0] + coef[1] * ks_)
    dof = max(1, keep.sum() - 2)
    sig_res = math.sqrt(np.sum((res[keep] - res[keep].mean()) ** 2) / dof)
    sxx = np.sum((ks_[keep] - ks_[keep].mean()) ** 2)
    return float(coef[0]), float(coef[1]), res, keep, sig_res / math.sqrt(max(sxx, 1e-30)), sig_res


def measure(y: np.ndarray, fs: float, tuned_hz: float = 0.0, max_paths: int = 12) -> Measurement:
    """Measure one signal in channel ``y`` (complex, sampled at ``fs``, centred near 0 Hz, tuned to ``tuned_hz``)."""
    y = np.asarray(y, np.complex64)
    dur = len(y) / fs
    f, p = psd(y, fs)
    wd = widths(f, p, _time_floor(y, fs, p))
    width = max(wd["width"], 4 * (f[1] - f[0]))
    lo_f, hi_f = wd["centre"] - 0.6 * width, wd["centre"] + 0.6 * width

    def spec(nper):
        nper = int(np.clip(nper, 16, 8192))
        hop = max(1, nper // 4)
        S_ = spectrogram(y, fs, nper, hop)
        ff_ = np.fft.fftshift(np.fft.fftfreq(nper, 1 / fs))
        keep = (ff_ >= lo_f) & (ff_ <= hi_f)
        if keep.sum() < 3:
            keep = np.abs(ff_ - wd["centre"]) <= 1.5 * (ff_[1] - ff_[0])
        return S_[:, keep], ff_[keep], hop / fs

    # 1. the period: spectrogram autocorrelation, then each period aligned to the fold. A sweep switched on and off
    # fast (half the time) would pass for the period, so then the spectrogram averages over several switchings.
    gate_hz, gate_duty = _envelope_gate(y, fs)
    switched = gate_hz > 0 and 0.3 < gate_duty < 0.7
    nper0 = int(np.clip(2 ** round(math.log2(16 * fs / width)), 16, 8192))
    if switched:
        nper0 = max(nper0, int(2 ** math.ceil(math.log2(4 * fs / gate_hz))))
    S, ff, dt = spec(nper0)
    T0 = coarse_period(S, dt, tmin=max(1e-3, 3 * dt, 4 / gate_hz if switched else 0), tmax=min(1.2, dur / 4))
    T, start, _, F = align_periods(S, dt, T0)

    # 2. continuous or pulsed, and the pulse, from the envelope folded at the full rate
    env = np.abs(y).astype(np.float64) ** 2
    nbe = int(np.clip(round(T * fs), 64, 8192))
    fold = _fold_envelope(env, fs, T, start, nbe, T / 100)
    _, duty, off = _pulse_from_fold(fold, T)
    continuous = _continuous(y, fs, wd["centre"], width, T, start, nper0 if not switched else 1 << 30)
    if continuous is None:
        continuous = duty > 0.85
    if not continuous:
        start += off
        pulse = duty * T
        if pulse < 24 * dt:                                       # finer spectrogram for short pulses
            S, ff, dt = spec(4 * max(1, int(pulse / 16 * fs)))
        n_f = int((S.shape[0] * dt - start) // T) - 1
        F = _fold(S, dt, T, start + T * np.arange(max(n_f, 1)), max(16, int(round(T / dt))))
    else:
        pulse = T
    roll, k_sweep, f0, share = _ridge(F, ff, T, continuous, int(round(pulse / T * F.shape[0])))
    if continuous:
        F = np.roll(F, -roll, axis=0)
        start += roll * T / F.shape[0]
    if not (continuous and switched):
        gate_hz, gate_duty = 0.0, 0.0

    # 3. swept or not: does a chirp compress it much better than a plain pulse does?
    rect = matched_reference("pulse", pulse, T, wd["centre"], 0.0, fs)
    rect_score = _compression(y, rect, fs, T) if not continuous else 0.0
    swept = False
    if share > 0.5 and abs(k_sweep) * pulse > 2.0 / pulse:
        kind_try = "fmcw" if continuous else "fmop"
        def score_at(ks):
            fs0 = f0 - (ks - k_sweep) * pulse / 2
            r = matched_reference(kind_try, pulse, T, fs0, ks, fs, gate_hz, gate_duty)
            return _compression(y, r, fs, T), fs0

        best = None
        centre_k, span = k_sweep, 0.3
        for _ in range(4):                                         # 30 %, 6 %, 1.2 %, 0.24 % about the best so far
            grid = centre_k * (1 + span * np.linspace(-1, 1, 11))
            scores = [score_at(ks) for ks in grid]
            i = int(np.argmax([sc_[0] for sc_ in scores]))
            if best is None or scores[i][0] > best[0]:
                best = (scores[i][0], grid[i], scores[i][1])
            if 0 < i < len(grid) - 1:                              # parabola through the best three
                a, b, c = (scores[i - 1][0], scores[i][0], scores[i + 1][0])
                den = a - 2 * b + c
                off = 0.5 * (a - c) / den if den != 0 else 0.0
                kp = grid[i] + off * (grid[1] - grid[0])
                sp = score_at(kp)
                if sp[0] > best[0]:
                    best = (sp[0], kp, sp[1])
            centre_k, span = best[1], span / 5
        swept = continuous or best[0] > 2.0 * rect_score
        if swept:
            _, k_sweep, f0 = best
    if swept and not continuous:
        # the envelope's pulse includes the later paths' tails. The transmitted pulse and its start frequency are
        # the pair whose chirp compresses best per unit of its own energy (an error in one biases the other, so the
        # two are searched in turn)
        def pscore(L, fa):
            return _compression(y, matched_reference("fmop", L, T, fa, k_sweep, fs), fs, T)

        def best_on(grid, fn):
            sc_ = [fn(v) for v in grid]
            i = int(np.argmax(sc_))
            if 0 < i < len(grid) - 1:
                a, b, c = sc_[i - 1], sc_[i], sc_[i + 1]
                den = a - 2 * b + c
                return grid[i] + (0.5 * (a - c) / den if den != 0 else 0.0) * (grid[1] - grid[0])
            return grid[i]
        sw = abs(k_sweep) * pulse
        for span_f, span_l in ((0.15, 0.25), (0.05, 0.08), (0.015, 0.025)):
            f0 = float(best_on(f0 + sw * span_f * np.linspace(-1, 1, 9), lambda fa: pscore(pulse, fa)))
            pulse = float(best_on(pulse * (1 + span_l * np.linspace(-1, 1, 9)), lambda L: pscore(L, f0)))
    if swept:
        kind = "fmcw" if continuous else "fmop"
    else:
        w3 = wd["widths"][0] if np.isfinite(wd["widths"][0]) else width
        kind = "pulse" if w3 * pulse < 3 else "coded"
        k_sweep, f0 = 0.0, wd["centre"]

    m = Measurement(centre_hz=tuned_hz + wd["centre"], width_hz=width, widths_hz=wd["widths"], snr_db=wd["snr_db"],
                    rate_hz=1 / T, rate_sigma_hz=0.0, period_s=T, pulse_s=pulse, duty=pulse / T, kind=kind,
                    sweep_rate=k_sweep, sweep_from_hz=tuned_hz + f0, sweep_to_hz=tuned_hz + f0 + k_sweep * pulse,
                    ridge_r2=share, gate_hz=gate_hz, gate_duty=gate_duty, duration_s=dur)
    m.folded = 10 * np.log10(F + 1e-30)
    m.folded_t = np.arange(F.shape[0]) * T / F.shape[0]
    m.folded_f = tuned_hz + ff

    # 4. timing: matched filter (or the envelope, for an unknown code), then a straight line through the arrivals
    if kind == "coded":
        box = np.ones(max(1, int(round(pulse * fs))))
        cpx = None
        mag = np.convolve(env, box[::-1], mode="full")[box.size - 1:]
    else:
        ref = matched_reference(kind, pulse, T, f0, k_sweep, fs, gate_hz, gate_duty)
        cpx = _correlate(y, ref)
        mag = np.abs(cpx)
    n_per = int((dur - start) // T) - 1
    ks_, ts_, db_ = _timing(mag, fs, T, start, n_per)
    a0, T, res, keep, sig_T, sig_res = _clock_fit(ks_, ts_, T, 1.0 / max(width, 1.0))
    m.period_s, m.rate_hz = T, 1 / T
    m.rate_sigma_hz = sig_T / T ** 2
    m.timing_rms_s = sig_res
    m.timing_t, m.timing_res_s, m.timing_db = ts_, res, db_ - np.max(db_)
    if not continuous:                                            # the pulse again, on the exact clock
        fold = _fold_envelope(env, fs, T, a0 + float(np.median(res[keep])) - 0.1 * T, nbe, min(T / 100, pulse / 8))
        _, duty2, _ = _pulse_from_fold(fold, T)
        if 0 < duty2 < 1 and kind != "fmop":
            m.pulse_s, m.duty = duty2 * T, duty2
            if kind != "fmcw":
                m.sweep_to_hz = m.sweep_from_hz + k_sweep * m.pulse_s

    # 5. paths: compressed periods lined up on the clock; a spectrum across periods at each delay gives Doppler
    if cpx is None:
        return m
    # a tapered reference for the paths, so the matched filter's sidelobes (13 dB down) don't pass for paths
    taper = np.hanning(len(ref)) if kind != "fmcw" else np.hanning(len(ref))
    cpx = _correlate(y, ref * taper)
    t_strong = float(np.median(res[keep]))
    d0 = -min(6e-3, 0.35 * T)
    d1 = min(12e-3, 0.9 * T + d0)
    di = np.arange(int(d0 * fs), int(d1 * fs))
    rows = []
    for kp in range(int(ks_.min()), int(ks_.max()) + 1):            # every period, evenly spaced in time
        i0 = int(round((a0 + kp * T + t_strong) * fs))
        idx = i0 + di
        if idx[0] < 0 or idx[-1] >= len(cpx):
            continue
        rows.append(cpx[idx])
    if len(rows) < 8:
        return m
    M = np.array(rows)
    prof = (np.abs(M) ** 2).mean(axis=0)
    nd = 1 << int(math.ceil(math.log2(4 * len(rows))))
    D = np.fft.fftshift(np.fft.fft(M * np.hanning(len(rows))[:, None], nd, axis=0), axes=0)
    Dp = np.abs(D) ** 2
    fd = np.fft.fftshift(np.fft.fftfreq(nd, T))
    m.dd_map = 10 * np.log10(Dp / Dp.max() + 1e-12)
    m.dd_delay_s = di / fs
    m.dd_doppler_hz = fd
    j0 = int(np.argmax(prof))
    col = Dp[:, j0]
    m.phase_coherent = bool(col.max() > 0.05 * col.sum())
    # paths: peaks of the delay profile at least 1.5 range cells apart, within 18 dB of the strongest
    cell = max(2, int(round(1.5 * fs / max(m.bandwidth_hz, 1.0))))
    floor = float(np.median(prof))
    picked = []
    for j in np.argsort(prof)[::-1]:
        if prof[j] < prof[j0] * 10 ** (-1.8) or prof[j] < 4 * floor:
            break
        if j == 0 or j == len(prof) - 1 or prof[j] < prof[j - 1] or prof[j] < prof[j + 1]:
            continue
        if all(abs(j - q) >= cell for q in picked):
            picked.append(int(j))
        if len(picked) >= max_paths:
            break
    picked.sort()
    if gate_hz and k_sweep:                    # switching makes copies of each path g/k apart in delay: drop them
        step = gate_hz / abs(k_sweep) * fs
        strong = sorted(picked, key=lambda q: -prof[q])
        kept = []
        for q in strong:
            if not any(abs((q - r) / step - round((q - r) / step)) < 0.05 and round((q - r) / step) != 0
                       and prof[r] > prof[q] for r in kept):
                kept.append(q)
        picked = sorted(kept)
    for j in picked:
        col = Dp[:, j]
        q = int(np.argmax(col))
        fq = fd[q]
        if 0 < q < nd - 1:
            u, v, w_ = col[q - 1], col[q], col[q + 1]
            den = u - 2 * v + w_
            fq += (0.5 * (u - w_) / den if den != 0 else 0.0) * (fd[1] - fd[0])
        m.paths.append(PathEstimate(delay_s=(j - picked[0]) / fs, gain_db=10 * math.log10(prof[j] / prof[j0]),
                                    doppler_hz=float(fq)))
    if m.paths:                                # Doppler against the strongest path: the carrier's exact frequency is
        ref_fd = max(m.paths, key=lambda q: q.gain_db).doppler_hz          # unknown, so only differences mean much
        for q in m.paths:
            q.doppler_hz -= ref_fd
        m.dd_doppler_hz = m.dd_doppler_hz - ref_fd
    return m
