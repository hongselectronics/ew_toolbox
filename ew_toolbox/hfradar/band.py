"""Find the radar signals in a wideband recording, cut each into a channel of its own, measure and name them, and
gather what several stretches of listening heard into one list.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import library
from .measure import Measurement, measure


@dataclass
class Found:
    """A stretch of spectrum standing above the noise: centre and width from the tuning, in Hz."""

    offset_hz: float
    width_hz: float
    peak_db: float


@dataclass
class Signal:
    """One radar signal heard: its measurement, its match in the radar list, and when it was heard."""

    number: int
    m: Measurement
    match: library.Match
    first_s: float                  # seconds from the start of the listening (or UTC seconds, if the stretches say)
    last_s: float
    heard: int = 1                  # in how many stretches
    system: int = 0                 # signals with the same number are probably one radar on several frequencies
    history: list = field(default_factory=list)   # (time, centre Hz) of each stretch it was heard in


def find(x: np.ndarray, fs: float, min_width_hz: float = 1500.0, threshold_db: float = 3.0,
         resolution_hz: float = 200.0) -> list:
    """Stretches of the averaged spectrum above a running noise floor, at least ``min_width_hz`` wide."""
    nfft = 1 << int(math.ceil(math.log2(max(64, fs / resolution_hz))))
    hop = nfft // 2
    n = (len(x) - nfft) // hop + 1
    if n < 1:
        return []
    w = np.hanning(nfft).astype(np.float32)
    acc = np.zeros(nfft)
    step = max(1, n // 3000)
    cnt = 0
    for k in range(0, n, step):
        acc += np.abs(np.fft.fft(x[k * hop:k * hop + nfft] * w)) ** 2
        cnt += 1
    p = np.fft.fftshift(acc / cnt)
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
    df = f[1] - f[0]
    # running floor: the 20th percentile over about 60 kHz (or a quarter of the band), so wide signals don't lift it
    win = int(max(31, min(len(p) // 4, 60e3 / df))) | 1
    pad = np.r_[p[win // 2:0:-1], p, p[-2:-win // 2 - 2:-1]]
    stride = max(1, win // 8)
    centres = np.arange(0, len(p), stride)
    fl = np.array([np.percentile(pad[c:c + win], 20) for c in centres])
    floor = np.interp(np.arange(len(p)), centres, fl)
    smooth = np.convolve(p, np.ones(5) / 5, mode="same")
    over = smooth > floor * 10 ** (threshold_db / 10)
    edge = int(0.02 * len(p))                       # the receiver's own filter roll-off at the band edges
    over[:edge] = over[-edge:] = False
    out, i = [], 0
    gap = max(1, int(round(500 / df)))
    while i < len(over):
        if not over[i]:
            i += 1
            continue
        j = i
        while j < len(over) and (over[j] or over[j:j + gap].any()):
            j += 1
        lo, hi = i, j - 1
        while hi > lo and not over[hi]:
            hi -= 1
        width = (hi - lo + 1) * df
        if width >= min_width_hz:
            out.append(Found(0.5 * (f[lo] + f[hi]), width,
                             float(10 * np.log10(smooth[lo:hi + 1].max() / floor[lo:hi + 1].mean()))))
        i = j
    return out


def channel(x: np.ndarray, fs: float, offset_hz: float, width_hz: float, oversample: float = 4.0,
            min_fs: float = 8000.0) -> tuple:
    """One signal cut out and brought to 0 Hz, ``oversample`` times its width (an exact cut in the frequency domain):
    (samples, their rate)."""
    n = len(x)
    want = max(min_fs, oversample * width_hz)
    if want >= fs:
        t = np.arange(n) / fs
        return (x * np.exp(-2j * np.pi * offset_hz * t)).astype(np.complex64), fs
    m = int(min(n, 2 * math.ceil(want / fs * n / 2)))
    X = np.fft.fft(x)
    k0 = int(round(offset_hz / fs * n))
    idx = (k0 + np.arange(-m // 2, m // 2)) % n
    Y = X[idx]
    y = np.fft.ifft(np.fft.ifftshift(Y)) * (m / n)
    # the cut is centred on the bin nearest the offset: take the rest out
    rest = offset_hz - k0 * fs / n
    fs_c = fs * m / n
    y *= np.exp(-2j * np.pi * rest * np.arange(m) / fs_c)
    return y.astype(np.complex64), fs_c


def analyse(x: np.ndarray, fs: float, tuned_hz: float = 0.0, radars: list | None = None, min_width_hz: float = 1500.0,
            min_snr_db: float = 3.0, t0: float = 0.0) -> list:
    """Every radar signal in one recording, measured and named: a list of :class:`Signal`, lowest frequency first."""
    radars = library.load() if radars is None else radars
    out = []
    for fd in find(x, fs, min_width_hz=min_width_hz, threshold_db=min_snr_db):
        y, fs_c = channel(x, fs, fd.offset_hz, fd.width_hz)
        try:
            m = measure(y, fs_c, tuned_hz=tuned_hz + fd.offset_hz)
        except (ValueError, np.linalg.LinAlgError):
            continue                                   # no repeating pattern: not a radar this tool can measure
        if m.rate_hz <= 0 or not np.isfinite(m.rate_hz):
            continue
        out.append(Signal(len(out) + 1, m, library.match(m, radars), t0, t0 + m.duration_s,
                          history=[(t0, m.centre_hz)]))
    _systems(out)
    return out


def _systems(signals: list) -> None:
    """Number the systems: signals with the same rate, pulse and sweep share a number."""
    nxt = 1
    for s in signals:
        s.system = 0
    for s in signals:
        if s.system:
            continue
        s.system = nxt
        for o in signals:
            if not o.system and s.m.same_system(o.m):
                o.system = nxt
        nxt += 1


def merge(stretches: list) -> list:
    """Gather the signals of several stretches (each a list from :func:`analyse`) into one list: a signal heard again
    on about the same frequency, with the same rate and waveform, counts as the same one."""
    out: list = []
    for sigs in stretches:
        for s in sigs:
            same = [o for o in out if abs(o.m.centre_hz - s.m.centre_hz) < max(1e3, 0.3 * o.m.width_hz)
                    and o.m.kind == s.m.kind and abs(o.m.rate_hz - s.m.rate_hz) < 1e-3 * o.m.rate_hz]
            if same:
                o = same[0]
                o.heard += 1
                o.last_s = max(o.last_s, s.last_s)
                o.first_s = min(o.first_s, s.first_s)
                o.history += s.history
                if s.m.snr_db > o.m.snr_db:            # keep the clearest measurement
                    o.m, o.match = s.m, s.match
            else:
                out.append(s)
    out.sort(key=lambda s: s.m.centre_hz)
    for i, s in enumerate(out):
        s.number = i + 1
    _systems(out)
    return out


def headline(signals: list) -> str:
    """"8 radar signals: 4 x not in the list, 3 x 29B6 Contayner, ..." most common first."""
    if not signals:
        return "No radar signals"
    counts: dict = {}
    for s in signals:
        counts[s.match.label] = counts.get(s.match.label, 0) + 1
    parts = ", ".join(f"{n} x {lab}" for lab, n in sorted(counts.items(), key=lambda t: (-t[1], t[0])))
    return f"{len(signals)} radar signal{'s' if len(signals) != 1 else ''}: {parts}"
