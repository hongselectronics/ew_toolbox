"""The search receiver end to end: detect, lock out, lease channels, channelize, demodulate."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .channel import (
    CTCSSResult,
    ctcss_scan,
    fm_discriminator,
    kaiser_lowpass,
    os_channelize,
    reverse_burst_time,
)
from .events import Event, Lockout, Tracker, apply_lockouts, frame_runs, schedule_leases
from .spectrum import (
    blackmanharris,
    calibrate_bias,
    db_inplace,
    ema_frames,
    enbw_bins,
    floor_estimate,
    stft_psd,
)


@dataclass
class SearchConfig:
    nfft: int | None = None          # None: the power of two that puts bins about 244 Hz apart (4096 at 1 MS/s)
    alpha: float = 0.2               # exponential-average gain across frames
    threshold_db: float = 6.0        # above the estimated floor
    block: int = 64                  # floor estimate: bins per block
    pct: float = 25.0                # floor estimate: percentile within a block
    med_blocks: int = 15             # floor estimate: running median across blocks
    gap_bins: int = 3
    min_bins: int = 3
    min_up_s: float = 0.03
    min_down_s: float = 0.25         # hang time
    init_timeout_s: float = 0.10
    f_tol_hz: float = 2e3
    n_channels: int = 2
    decim: int | None = None         # None: choose so that fs / decim is about 31 kS/s
    chan_pass_hz: float = 6.25e3
    chan_trans_hz: float = 3.0e3
    chan_atten_db: float = 70.0


def auto_nfft(fs: float) -> int:
    """FFT size that keeps the bin spacing near 244 Hz whatever the sample rate."""
    return int(2 ** np.clip(round(np.log2(fs / 244.14)), 8, 20))


@dataclass
class Detection:
    times: np.ndarray
    freqs: np.ndarray
    p_db: np.ndarray                 # averaged PSD, dB
    floor_db: np.ndarray             # estimated noise floor, dB
    events: list[Event]
    rbw_hz: float
    bias_db: float


def detect(x, fs: float, config: SearchConfig | None = None) -> Detection:
    """Steps 1-3: averaged PSD, robust floor, threshold, grouping and tracking."""
    cfg = config or SearchConfig()
    n = cfg.nfft or auto_nfft(fs)
    hop = n // 2
    if len(x) < 40 * n:
        raise ValueError(f"need at least {40 * n} samples ({40 * n / fs:.2f} s at this rate), got {len(x)}")
    win = blackmanharris(n)
    tf, f, p = stft_psd(x, fs, n, hop, win)
    p_db = db_inplace(ema_frames(p, cfg.alpha, inplace=True))
    kw = {"block": cfg.block, "pct": cfg.pct, "med_blocks": cfg.med_blocks}
    bias = calibrate_bias(fs, n, hop, win, cfg.alpha, **kw)
    floor = floor_estimate(p_db, **kw) + bias
    trk = Tracker(tf, cfg.min_up_s, cfg.min_down_s, cfg.init_timeout_s, cfg.f_tol_hz)
    for k in range(int(np.ceil(5 / cfg.alpha)), len(tf)):          # skip the average's start-up frames
        trk.step(k, frame_runs(p_db[k] > floor[k] + cfg.threshold_db, f, cfg.gap_bins, cfg.min_bins))
    return Detection(tf, f, p_db, floor, trk.finish(), enbw_bins(win) * fs / n, bias)


@dataclass
class SearchResult:
    detection: Detection
    events: list[Event]                      # after lockouts, with priority / channel / lease set
    log: list[str]
    channels: dict = field(default_factory=dict)   # event index -> (start time s, complex samples, fs_ch)
    ctcss: dict = field(default_factory=dict)      # event index -> CTCSSResult
    audio: dict = field(default_factory=dict)      # event index -> (start time s, sub-audio samples, fs)


def run_search(x, fs: float, config: SearchConfig | None = None, lockouts: list[Lockout] | None = None,
               pad_s: float = 0.05) -> SearchResult:
    """Detect events, apply lockouts, lease channels, and channelize + FM-demodulate each leased event."""
    cfg = config or SearchConfig()
    det = detect(x, fs, cfg)
    events, log = apply_lockouts(det.events, lockouts or [])
    log += schedule_leases(events, cfg.n_channels)
    decim = cfg.decim or max(1, 2 ** int(round(np.log2(fs / 31.25e3))))
    h = kaiser_lowpass(fs, cfg.chan_pass_hz, cfg.chan_trans_hz, cfg.chan_atten_db)
    nfft = max(8192, 2 ** int(np.ceil(np.log2(4 * len(h)))))        # the filter must fit well inside one block
    nfft = decim * int(np.ceil(nfft / decim))
    fs_ch = fs / decim
    dec_a = max(1, int(round(fs_ch / 1250.0)))
    lp = kaiser_lowpass(fs_ch, 260.0, 150.0, 60.0)
    res = SearchResult(det, events, log)
    for i, e in enumerate(events):
        if e.lease is None:
            continue
        a, b = max(0, int((e.lease[0] - pad_s) * fs)), min(len(x), int((e.lease[1] + pad_s) * fs))
        if b - a < 2 * nfft:
            continue
        y = os_channelize(x[a:b], fs, [e.fc], h, decim, nfft, n0=a)[0]
        res.channels[i] = (a / fs, y, fs_ch)
        audio = np.convolve(fm_discriminator(y, fs_ch), lp, "same")[::dec_a]
        fs_a = fs_ch / dec_a
        res.audio[i] = (a / fs, audio, fs_a)
        c: CTCSSResult = ctcss_scan(audio, fs_a)
        if c.tone_hz is not None:
            rb = reverse_burst_time(audio, fs_a, c.tone_hz)
            c.reverse_burst_s = None if rb is None else a / fs + rb
        c.times = c.times + a / fs
        res.ctcss[i] = c
    return res


def match_truth(events: list[Event], truth, min_overlap: float = 0.5) -> list[tuple[object, Event | None]]:
    """Pair each true signal with the detected event that covers it (same frequency, most time overlap)."""
    out = []
    for s in truth:
        best, best_ov = None, 0.0
        for e in events:
            if not (e.f1 - 5e3 <= s.fc_hz <= e.f2 + 5e3):
                continue
            ov = (min(e.t2, s.t2) - max(e.t1, s.t1)) / (s.t2 - s.t1)
            if ov > best_ov:
                best, best_ov = e, ov
        out.append((s, best if best_ov >= min_overlap else None))
    return out


def report_lines(res: SearchResult, truth=None) -> list[str]:
    d = res.detection
    head = (f"RBW {d.rbw_hz:.0f} Hz, floor-estimate bias +{d.bias_db:.2f} dB, {len(d.events)} events detected, "
            f"{len(res.events)} kept after lockouts")
    lines = [head, f"{'#':>2} {'t1 s':>6} {'t2 s':>6} {'fc kHz':>8} {'BW kHz':>7} {'prio':>4} {'chan':>4}  demodulation"]
    for i, e in enumerate(res.events):
        ch = "-" if e.channel is None else f"ch{e.channel}"
        note = "not leased" if e.lease is None else "too short for CTCSS"
        c = res.ctcss.get(i)
        if c is not None and c.times.size:
            note = "no CTCSS tone" if c.tone_hz is None else f"CTCSS {c.tone_hz:.1f} Hz ({c.lock_fraction * 100:.0f}% of windows)"
            if c.reverse_burst_s is not None:
                note += f", reverse burst at {c.reverse_burst_s:.2f} s"
        lines.append(f"{i:2d} {e.t1:6.2f} {e.t2:6.2f} {e.fc / 1e3:8.1f} {e.bw / 1e3:7.1f} {e.priority:4d} {ch:>4}  {note}")
    lines += ["  " + s for s in res.log]
    if truth:
        lines.append("truth:")
        for s, e in match_truth(d.events, truth):
            got = "MISSED" if e is None else f"detected {e.t1:.2f}-{e.t2:.2f} s at {e.fc / 1e3:.1f} kHz"
            lines.append(f"  {s.name} {s.kind:<5} {s.fc_hz / 1e3:7.1f} kHz {s.t1:.2f}-{s.t2:.2f} s  -> {got}")
    return lines


def noise_only_check(seconds: float = 6.0, fs: float = 1e6, config: SearchConfig | None = None, seed: int = 0,
                     thresholds_db=None) -> dict:
    """Run the detector on noise alone: per-bin exceedance rate and the number of false events.

    With ``thresholds_db`` the result also holds the exceedance rate at each of those thresholds.
    """
    cfg = config or SearchConfig()
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)).astype(np.complex64)
    det = detect(x, fs, cfg)
    skip = int(np.ceil(5 / cfg.alpha))
    excess = det.p_db[skip:] - det.floor_db[skip:]
    out = {"bin_exceedance": float((excess > cfg.threshold_db).mean()), "bins_tested": int(excess.size),
           "false_events": len(det.events)}
    if thresholds_db is not None:
        out["exceedance"] = [float((excess > t).mean()) for t in thresholds_db]
    return out


def detection_curve(snr_db, trials: int = 20, key_s: float = 1.0, fs: float = 1e6, config: SearchConfig | None = None,
                    seed: int = 0) -> list[float]:
    """Fraction of unmodulated key-ups found, versus carrier-to-noise ratio in one resolution bandwidth."""
    cfg = config or SearchConfig()
    rng = np.random.default_rng(seed)
    n = int((key_s + 1.0) * fs)
    t = np.arange(n) / fs
    nfft = cfg.nfft or auto_nfft(fs)
    rbw = enbw_bins(blackmanharris(nfft)) * fs / nfft
    on = (t >= 0.5) & (t < 0.5 + key_s)
    out = []
    for s in np.atleast_1d(snr_db):
        amp = np.sqrt(10 ** (s / 10) * rbw / fs)                  # noise power is 1 over fs
        hits = 0
        for _ in range(trials):
            fc = rng.uniform(-0.4, 0.4) * fs
            x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
            x = (x + amp * on * np.exp(2j * np.pi * (fc * t + rng.uniform()))).astype(np.complex64)
            ev = [e for e in detect(x, fs, cfg).events if abs(e.fc - fc) < 3e3]
            cover = sum(max(0.0, min(e.t2, 0.5 + key_s) - max(e.t1, 0.5)) for e in ev)
            hits += cover > 0.5 * key_s
        out.append(hits / trials)
    return out
