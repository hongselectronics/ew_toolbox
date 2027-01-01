"""Name the modulation of a signal in a box, say why, and say Unknown rather than guess.

A box is complex baseband samples at a known sample rate, with the signal somewhere near the middle and some noise
either side, as cut from a waterfall. :func:`identify` names it as one of fifteen classes:

BPSK, QPSK, OQPSK, 8PSK, QAM (16 or more), MSK (and GMSK), 2FSK, 4FSK, MFSK (8 tones or more), Multicarrier (OFDM),
CW (Morse), SSB (voice, with the sideband), AM, FM and Chirp (a repeating linear sweep),

or Noise when nothing stands out, or Unknown when the best class scores under 50 %. Every answer comes with the
measurements behind it (symbol rate, tones and spacing, bandwidth, keying speed, sweep rate...) and a sentence of
evidence.

**What it measures.** All classical, nothing learned:

1. *Band.* The power spectrum's noise floor (its lower quantiles), the band holding 99 % of the power above the
   floor, its centre, and the SNR in it. The signal is moved to zero and filtered to its band.
2. *Envelope.* The fourth moment of the amplitude over the square of the power, with the noise's share taken out
   (1 for a constant envelope, 2 for Gaussian noise or OFDM, more for speech), and whether the envelope is keyed
   on and off.
3. *Spectral lines of powers of the signal* (Hamkins and Simon, ch. 9; Xiong, ch. 4 and 5). Raising a signal to the
   power ``k`` wipes out a ``k``-fold symmetric modulation and leaves a line: a carrier at ``k = 1`` (AM, CW), BPSK
   at 2, QPSK and square QAM at 4, 8PSK at 8. MSK squared shows two lines half a symbol rate either side; OQPSK to
   the fourth shows lines a symbol rate apart. Each line's strength is its height over the spectrum's median.
4. *Instantaneous frequency.* Its histogram over the stronger samples: FSK puts it on a few discrete levels (the
   count is the number of tones, their spacing over the symbol rate tells MSK from 2FSK); FM and voice spread it.
5. *Ridge.* The strongest frequency in each short frame: a chirp's climbs in a straight line and starts again.
6. *Cyclic prefix.* The correlation of the signal with itself one OFDM symbol later (a guard copy makes it stand out).
7. *Symbol rate,* from the line the envelope (PSK, QAM) or the frequency changes (FSK) leave at the symbol rate,
   and, for PSK and QAM, the fourth-order cumulants of the recovered symbols (:mod:`.blind`) to tell QPSK from QAM.

**How it decides.** Each class has a score: the product of soft memberships (smooth steps) of the measurements its
description needs. The scores are normalised together with a small "none of these" score, and the best one's share
is the confidence. Below 50 % the answer is Unknown, with the best guess beside it: a confident wrong class counts
as a failure, Unknown does not (the SignalAssassin convention).

The dial frequency is never used: a signal is named from its structure.

References
----------
* J. Hamkins and M. K. Simon (eds.), *Autonomous Software-Defined Radio Receivers for Deep Space Applications*,
  JPL DESCANSO series vol. 9, 2006, ch. 9 (modulation classification).
* O. A. Dobre, A. Abdi, Y. Bar-Ness and W. Su, "Survey of automatic modulation classification techniques: classical
  approaches and new trends," *IET Commun.*, 1(2), 137-156, 2007.
* F. Xiong, *Digital Modulation Techniques*, Artech House, 2000.
* SignalAssassin, I. Gerg, https://gergltd.com/signalassassin/: the classes, the Unknown rule and the measured
  recognition curves this follows. No code is taken from it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import blind
from . import core as M

CLASSES = ("BPSK", "QPSK", "OQPSK", "8PSK", "QAM", "MSK", "2FSK", "4FSK", "MFSK", "Multicarrier", "CW", "SSB", "AM",
           "FM", "Chirp")


# ------------------------------------------------------------------ helpers

def _welch(x, nfft):
    n = min(nfft, len(x))
    w = np.hanning(n)
    step = max(1, n // 2)
    segs = np.array([x[i:i + n] * w for i in range(0, len(x) - n + 1, step)])
    p = np.mean(np.abs(np.fft.fft(segs, axis=1)) ** 2, axis=0) / np.sum(w ** 2)
    return np.fft.fftshift(np.fft.fftfreq(n)), np.fft.fftshift(p)


def _step(v, at, width):
    """A smooth step from 0 to 1 around ``at`` (logistic, 10 % to 90 % over about ``2.2 width``)."""
    u = max(-60.0, min(60.0, (v - at) / width))
    return 1.0 / (1.0 + math.exp(-u))


def _line(xk, half_width: float = 0.5, search: float | None = None, nfft=None):
    """Height of the strongest line in |FFT(xk)| within ``search`` of zero (cycles a sample) over the spectrum's
    median within ``half_width``, in dB, and its frequency. Returns the spectrum within ``half_width`` too. Lines
    from a residual carrier offset sit near zero; lines at the symbol rate either side (cyclostationary ones) are
    left out by a narrow ``search``."""
    n = len(xk)
    nfft = nfft or (1 << int(math.ceil(math.log2(n))))
    s = np.abs(np.fft.fft(xk * np.hanning(n), nfft)) ** 2
    f = np.fft.fftfreq(nfft)
    m = np.abs(f) <= max(half_width, 16 / nfft)
    s, f = s[m], f[m]
    near = np.abs(f) <= max(search if search is not None else half_width, 8 / n)
    i = int(np.argmax(np.where(near, s, 0)))
    return 10 * math.log10(s[i] / (np.median(s) + 1e-30)), float(f[i]), s, f


def _two_lines(s, f, sep_lo, sep_hi):
    """The strongest pair of lines symmetric about some centre, ``sep_lo`` to ``sep_hi`` apart (cycles a sample):
    (weaker one's height over the median in dB, their separation, their centre)."""
    med = np.median(s) + 1e-30
    order = np.argsort(s)[::-1][:12]
    best = (-99.0, 0.0, 0.0)
    for a in range(len(order)):
        for b in range(a + 1, len(order)):
            fa, fb = f[order[a]], f[order[b]]
            sep = abs(fa - fb)
            if sep_lo <= sep <= sep_hi:
                h = 10 * math.log10(min(s[order[a]], s[order[b]]) / med)
                if h > best[0]:
                    best = (h, sep, 0.5 * (fa + fb))
    return best


@dataclass
class Features:
    fs: float
    snr_db: float                       # in the 99 % occupied bandwidth
    bandwidth_hz: float                 # 99 % occupied
    centre_hz: float                    # from the box's centre
    kurt: float                         # E|s|^4 / (E|s|^2)^2 with the noise taken out
    onoff: float                        # 0..1: how keyed on and off the envelope is
    duty: float                         # share of time keyed on
    line1: float                        # carrier line (near the centre) over the median, dB
    line1w: float                       # strongest line anywhere in the band (FSK tones with whole indices), dB
    line2: float
    line4: float
    line8: float
    msk_lines: float                    # the pair in the square, dB (0 if none)
    msk_sep_hz: float
    oqpsk_lines: float                  # the pair in the fourth power, dB
    oqpsk_sep_hz: float
    levels: int                         # discrete instantaneous-frequency levels found
    level_spacing_hz: float
    level_sharpness: float              # 0..1: how much of the histogram sits on the levels
    fsk_baud: float                     # rate of frequency changes, Hz
    fsk_line: float                     # how clocked those changes are: their line over the median, dB
    ridge_linear: float                 # 0..1: how much of the ridge is a straight climb or fall
    sweep_rate_hz_s: float
    sweeps_per_s: float
    cp: float                           # cyclic-prefix correlation (0..1)
    cp_symbol_s: float
    flatness: float                     # spectral flatness inside the band (1 flat)
    asym: float                         # power centroid's offset in the band, -0.5..0.5 (negative: low side)
    psk_baud: float
    carrier: float = 0.0                # share of the power in a steady carrier
    env_mod: float = 0.0                # std over mean of the amplitude, noise taken out
    fi_spread: float = 0.0              # std of the instantaneous frequency over the bandwidth (strong samples)
    iq_offset: float = 0.0              # -1..1: -1 when I and Q change half a symbol apart (OQPSK)
    iq_baud: float = 0.0                # the symbol rate from I squared
    c42: float = math.nan
    c40: float = math.nan
    dit_s: float = math.nan
    extra: dict = field(default_factory=dict)


@dataclass
class Identification:
    label: str                          # a class, "Noise" or "Unknown"
    guess: str                          # the best class even when the label is Unknown
    confidence: float
    scores: dict
    features: Features
    evidence: str
    params: dict
    cyclic: object = None               # the cyclic features (:mod:`.cyclo`), when the cyclic check ran

    def summary(self) -> str:
        p = ", ".join(f"{k} {v}" for k, v in self.params.items())
        head = self.label if self.label != "Unknown" else f"Unknown (best guess {self.guess})"
        return f"{head} {self.confidence:.0%}" + (f": {p}" if p else "") + f". {self.evidence}"


# ------------------------------------------------------------------ measurements

def band(x, fs: float, nfft: int | None = None) -> tuple:
    """(noise floor per bin, low edge Hz, high edge Hz, SNR dB in the band, frequencies Hz, PSD).

    The floor is from the spectrum's lower quantiles. The band is found where the smoothed spectrum stands clear of
    the floor (four standard deviations of the smoothed noise), joined across small gaps, and trimmed to the part
    holding 99 % of the power above the floor."""
    n = len(x)
    nfft = nfft or int(min(8192, max(256, 1 << int(math.log2(max(n // 8, 256))))))
    f, p = _welch(x, nfft)
    nseg = max(1, 2 * n // nfft - 1)
    live = p[p > 1e-3 * np.median(p)]                   # a box cut by a brick filter has empty bins at its edges
    live = live if live.size > 16 else p
    floor = float(np.quantile(live, 0.2)) / 0.75 if nseg < 8 else float(np.quantile(live, 0.25)) / 0.85
    k = max(3, nfft // 256)
    sm = np.convolve(p, np.ones(k) / k, "same")
    thr = floor * (1 + 4 / math.sqrt(nseg * k))
    hit = np.flatnonzero((sm > thr) & (p > 1e-3 * np.median(p)))
    if hit.size == 0:
        return floor, 0.0, 0.0, -99.0, f * fs, p
    # the cluster of hits holding the most power above the floor, joining gaps under 3 % of the box
    gap = max(2, int(0.03 * nfft))
    groups, cur = [], [hit[0]]
    for i in hit[1:]:
        if i - cur[-1] <= gap:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    excess = np.clip(sm - floor, 0, None)
    g = max(groups, key=lambda q: excess[q[0]:q[-1] + 1].sum())
    a, b = max(0, g[0] - k), min(nfft, g[-1] + k + 1)
    sig = np.clip(p[a:b] - floor, 0, None)
    if sig.sum() <= 0:
        return floor, 0.0, 0.0, -99.0, f * fs, p
    # a carrier can hold 99 % of the power by itself (AM): clip lines so the sidebands set the edges
    pos = sig[sig > 0]
    sig = np.minimum(sig, 30 * float(np.median(pos))) if pos.size > 8 else sig
    c = np.cumsum(sig) / sig.sum()
    lo = f[a + np.searchsorted(c, 0.005)]
    hi = f[a + min(len(c) - 1, np.searchsorted(c, 0.995))]
    inband = (f >= lo) & (f <= hi)
    ps = float(np.clip(p[inband] - floor, 0, None).sum())
    pn = floor * max(1, inband.sum())
    return floor, lo * fs, hi * fs, 10 * math.log10(ps / pn + 1e-12), f * fs, p


def _filter(x, fs, centre_hz, bw_hz, margin=1.25):
    n = len(x)
    y = x * np.exp(-2j * np.pi * centre_hz / fs * np.arange(n))
    f = np.fft.fftfreq(n, 1 / fs)
    half = 0.5 * bw_hz * margin + 2 * fs / n
    return np.fft.ifft(np.fft.fft(y) * (np.abs(f) <= half))


def _peaks(h, prominence):
    """Local maxima of ``h`` standing ``prominence`` (as a share of the highest) above the lower of the troughs to
    their neighbours."""
    top = h.max()
    cand = [i for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] > h[i + 1]]
    out = []
    for i in cand:
        left = h[: i + 1][::-1]
        right = h[i:]
        lm = left[: int(np.argmax(left > h[i])) if np.any(left > h[i]) else len(left)].min()
        rm = right[: int(np.argmax(right > h[i])) if np.any(right > h[i]) else len(right)].min()
        if h[i] - max(lm, rm) > prominence * top:
            out.append(i)
    return out


def _levels(fi, w, bw_hz):
    """Discrete levels in the instantaneous frequency: (count, spacing Hz, share of the weight on them times how
    deep the troughs between them are, 0..1)."""
    lim = 0.6 * bw_hz
    keep = (np.abs(fi) < lim) & (w > 0)
    if keep.sum() < 64:
        return 0, 0.0, 0.0
    nb = 240
    h, e = np.histogram(fi[keep], bins=nb, range=(-lim, lim))
    g = np.exp(-0.5 * (np.arange(-8, 9) / 2.5) ** 2)
    h = np.convolve(h.astype(float), g / g.sum(), "same")
    c = 0.5 * (e[1:] + e[:-1])
    pk = _peaks(h, 0.12)
    if not pk:
        return 0, 0.0, 0.0
    if len(pk) == 1:
        width = 0.08 * bw_hz
        return 1, 0.0, float(h[np.abs(c - c[pk[0]]) < width].sum() / h.sum())
    if len(pk) >= 3 and len(pk) % 2 == 1:
        # every other level much weaker: those are the frequency passing between tones, not tones
        ev, od = h[pk[0::2]], h[pk[1::2]]
        if od.mean() < 0.6 * ev.mean():
            pk = pk[0::2]
    sp = np.diff(c[pk]) if len(pk) > 1 else np.zeros(0)
    if len(pk) == 1:
        width = 0.08 * bw_hz
        return 1, 0.0, float(h[np.abs(c - c[pk[0]]) < width].sum() / h.sum())
    spacing = float(np.median(sp))
    if not np.all(np.abs(sp - spacing) < 0.3 * spacing):
        return len(pk), spacing, 0.0
    width = 0.2 * spacing
    on = sum(h[np.abs(c - c[i]) < width].sum() for i in pk) / h.sum()
    troughs = [h[a:b + 1].min() / min(h[a], h[b]) for a, b in zip(pk[:-1], pk[1:])]
    return len(pk), spacing, float(on * (1 - np.mean(troughs)))


def _tones(y, fs, bw_hz):
    """FSK tones from where the spectrum peaks in each short frame: frames of 2 to 16 inverse bandwidths are tried
    and the one whose peak frequencies gather best on a regular comb is kept. Returns (count, spacing Hz,
    sharpness 0..1)."""
    n = len(y)
    cands = []
    lim = 0.6 * bw_hz
    for mult in (2, 4, 8, 16):
        L = int(mult * fs / bw_hz)
        if L < 8 or n // L < 40:
            continue
        nfft = 1 << int(math.ceil(math.log2(4 * L)))
        fr = np.fft.fftfreq(nfft, 1 / fs)
        m = n // L
        S = np.abs(np.fft.fft(y[: m * L].reshape(m, L) * np.hanning(L), nfft, axis=1)) ** 2
        S[:, np.abs(fr) > lim] = 0
        j = np.argmax(S, axis=1)
        r = np.arange(m)
        a, b, c = S[r, (j - 1) % nfft], S[r, j], S[r, (j + 1) % nfft]
        den = a - 2 * b + c
        d = np.where(den != 0, 0.5 * (a - c) / np.where(den != 0, den, 1), 0.0)
        ridge = fr[j] + d * fs / nfft                       # between bins, so the bins don't make a comb of their own
        cnt, sp, sh = _levels(ridge, np.ones(m), bw_hz)
        if cnt >= 2 and sp < 0.9 * fs / L:                # finer than the frame resolves
            continue
        if cnt >= 2:
            cands.append((cnt, sp, sh, ridge))
    if not cands:
        return 1, 0.0, 0.0, None
    # frames straddling a change peak between two tones, which can add a comb at half the spacing that looks as
    # sharp: of the nearly sharpest, the coarsest comb wins
    top = max(c[2] for c in cands)
    return max((c for c in cands if c[2] >= 0.85 * top), key=lambda c: c[1])


def _symbol_levels(fi, fs, baud, bw_hz):
    """FSK levels from the instantaneous frequency averaged over most of a symbol and read once a symbol, at the
    symbol phase that gathers best: the way through for Gaussian- or raised-cosine-shaped FSK (GMSK, the 4FSK of
    DMR and P25), whose frequency passes through every level between two tones."""
    T = fs / baud if baud > 0 else 0.0
    if T < 3 or len(fi) / T < 40:
        return 0, 0.0, 0.0, None
    k = max(1, int(0.5 * T))
    sm = np.convolve(fi, np.ones(k) / k, "same")
    best = (0, 0.0, 0.0, None)
    for ph in np.linspace(0, T, 8, endpoint=False):
        idx = (ph + np.arange(int((len(sm) - ph - 1) / T)) * T).astype(int)
        lv = _levels(sm[idx], np.ones(len(idx)), bw_hz)
        if lv[0] >= 2 and lv[2] > best[2]:
            best = (*lv, sm[idx])
    return best


def _rate_line(v, fs, lo_hz, hi_hz):
    """The strongest line between ``lo_hz`` and ``hi_hz`` in the spectrum of ``v`` (real): its frequency and
    height over the median (dB)."""
    v = v - v.mean()
    n = len(v)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    s = np.abs(np.fft.rfft(v * np.hanning(n), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fs)
    m = (f >= lo_hz) & (f <= hi_hz)
    if m.sum() < 3:
        return 0.0, 0.0
    i = int(np.argmax(np.where(m, s, 0)))
    a, b, c = s[i - 1], s[i], s[min(i + 1, len(s) - 1)]
    d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    return float((i + d) * fs / nfft), 10 * math.log10(b / (np.median(s[m]) + 1e-30))


def _ridge(y, fs, bw_hz):
    """The strongest frequency in short frames: (share of steps that follow one steady slope, 0..1; that slope in
    Hz/s; jumps back a second). Frames of a 150th, a 600th and a 2400th of the box are tried, since the best
    length depends on how fast the sweep is, and the steadiest kept."""
    best = (0.0, 0.0, 0.0)
    for div in (150, 600, 2400):
        r = _ridge_once(y, fs, bw_hz, max(32, len(y) // div))
        if r[0] > best[0]:
            best = r
    return best


def _ridge_once(y, fs, bw_hz, frame):
    n = len(y)
    hop = frame // 2
    nfft = 1 << int(math.ceil(math.log2(4 * frame)))
    starts = np.arange(0, n - frame, hop)
    if len(starts) < 20:
        return 0.0, 0.0, 0.0
    w = np.hanning(frame)
    S = np.abs(np.fft.fft(np.array([y[s:s + frame] * w for s in starts]), nfft, axis=1)) ** 2
    fr = np.fft.fftfreq(nfft, 1 / fs)
    ridge = fr[np.argmax(S, axis=1)]
    dt = hop / fs
    d = np.diff(ridge)
    jump = np.abs(d) > 0.4 * bw_hz
    steady = d[~jump]
    if steady.size < 10:
        return 0.0, 0.0, 0.0
    slope = float(np.median(steady))
    res = fs / nfft
    if abs(slope) < 1.5 * res:                          # no steady climb at all
        return 0.0, 0.0, 0.0
    near = np.abs(steady - slope) < 0.3 * abs(slope) + res
    lin = float(near.mean()) * float(steady.size / d.size)
    # a sawtooth over the band repeats at its slope over its width (counting jumps back is upset by noise)
    return lin, slope / dt, float(abs(slope / dt) / max(bw_hz, 1.0))


def _cyclic_prefix(y, fs, lo_s=2e-3, hi_s=40e-3):
    """The largest normalised correlation of the signal with itself ``L`` samples on, over ``lo_s`` to ``hi_s``."""
    n = len(y)
    p = np.mean(np.abs(y) ** 2) + 1e-30
    best = (0.0, 0.0)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    Y = np.fft.fft(y, nfft)
    r = np.fft.ifft(Y * np.conj(Y))[: n]
    lags = np.arange(n)
    m = (lags >= lo_s * fs) & (lags <= min(hi_s * fs, n // 4))
    if not m.any():
        return best
    v = np.abs(r[m]) / (p * (n - lags[m]))
    i = int(np.argmax(v))
    # against the typical level at nearby lags
    base = float(np.median(v))
    return float(max(0.0, v[i] - base)), float(lags[m][i] / fs)


def _onoff(a):
    """How keyed on and off an envelope is (0..1), its duty cycle, and the shortest on-time's typical length in
    samples."""
    a = a / (np.quantile(a, 0.98) + 1e-30)
    hi = a > 0.5
    duty = float(hi.mean())
    if duty < 0.05 or duty > 0.95:
        return 0.0, duty, math.nan
    on, off = a[hi], a[~hi]
    sep = (np.median(on) - np.median(off)) / (np.std(on) + np.std(off) + 1e-9)
    edges = np.flatnonzero(np.diff(hi.astype(int)))
    runs = np.diff(edges)
    ons = runs[::2] if hi[edges[0] + 1] else runs[1::2] if len(runs) > 1 else runs
    dit = math.nan
    ons = ons[ons >= 0.3 * np.median(ons)] if len(ons) > 3 else ons     # noise glitches are not dits
    if len(ons) > 3:
        base = np.quantile(ons, 0.1)
        dit = float(np.median(ons[ons <= 1.8 * base]))
    return float(np.clip((sep - 1.0) / 3.0, 0, 1)), duty, dit


AGC_S = 0.3


def _moving_mean(a, k: int) -> np.ndarray:
    """``np.convolve(a, np.ones(k) / k, "same")`` by a running sum: O(n) where the convolution is O(n k), which for a
    0.3 s window on a fast-sampled box is billions of steps."""
    n = len(a)
    c = np.concatenate(([0.0], np.cumsum(a, dtype=np.float64)))
    i = np.arange(n)
    hi = np.minimum(i + (k - 1) // 2, n - 1)
    lo = np.maximum(i + (k - 1) // 2 - k + 1, 0)
    return (c[hi + 1] - c[lo]) / k


def _agc(y, fs: float, window_s: float | None = None, min_swing: float = 0.2):
    """Slow automatic gain control for fading: ``y`` divided by its RMS over ``window_s`` (0.3 s), with the mean power
    kept, so that fading slower than that leaves the envelope alone. It acts only when the power over such windows
    swings by more than ``min_swing`` (its standard deviation over its mean): a steady signal in noise is left as it
    is. Keyed signals are left alone too (the caller checks), since their gaps would be lifted to the noise's level.
    The RMS is floored at its 5th percentile."""
    w = AGC_S if window_s is None else window_s
    k = int(w * fs)
    if w <= 0 or k < 2 or len(y) < 4 * k:
        return y
    a2 = np.abs(y) ** 2
    sm = _moving_mean(a2, k)
    core = sm[k:-k]
    if float(np.std(core) / (np.mean(core) + 1e-30)) < min_swing:
        return y
    return y / np.sqrt(np.maximum(sm, np.quantile(sm, 0.05))) * math.sqrt(float(a2.mean()))


def features(x, fs: float) -> Features:
    """Every measurement the classes are scored on (see the module notes)."""
    x = np.asarray(x, complex)
    floor, lo, hi, snr, fr, psd = band(x, fs)
    bw = max(hi - lo, 4 * fs / len(x))
    centre = 0.5 * (lo + hi)
    y_raw = _filter(x, fs, centre, bw)
    k = max(1, int(fs / bw))
    # keying is read before the AGC: a long gap between words would otherwise be lifted to the noise's level
    env = np.sqrt(np.maximum(_moving_mean(np.abs(y_raw) ** 2, k), 0.0))
    onoff, duty, dit = _onoff(env)
    y = _agc(y_raw, fs) if onoff < 0.1 else y_raw
    n = len(y)
    # noise power per sample after the filter: the floor per bin (Welch-normalised) times the share of bins kept
    pn = float(floor * min(1.0, (bw * 1.25 + 4 * fs / n) / fs))
    a2 = np.abs(y) ** 2
    m2 = float(a2.mean())
    ps = max(m2 - pn, 1e-3 * m2)
    m4 = float(np.mean(a2 ** 2))
    kurt = (m4 - 4 * ps * pn - 2 * pn * pn) / ps ** 2
    z = y / math.sqrt(m2)
    r = bw / fs
    l1, f1, *_ = _line(z, 0.75 * r, 0.1 * r)
    l1w, f1w, *_ = _line(z, 0.75 * r)
    l2, f2, s2, ff2 = _line(z ** 2, 1.5 * r, 0.2 * r)
    l4, f4, s4, ff4 = _line(z ** 4, 3.0 * r, 0.4 * r)
    l8, _, _, _ = _line(z ** 8, 6.0 * r, 0.8 * r)
    msk = _two_lines(s2, ff2, 0.25 * r, 1.1 * r)
    oq = _two_lines(s4, ff4, 0.4 * r, 1.6 * r)
    dphi = np.angle(z[1:] * np.conj(z[:-1])) * fs / (2 * np.pi)
    kk = max(1, int(0.15 * fs / bw))
    fi = np.convolve(dphi, np.ones(kk) / kk, "same")
    strong = (a2[1:] > 0.5 * m2).astype(float)
    levels, spacing, sharp = _levels(fi, strong, bw)
    k2 = max(1, int(0.5 * fs / bw))
    fi2 = np.convolve(dphi, np.ones(k2) / k2, "same")      # smoother: noise clicks would hide the symbol clock
    fsk_baud, fsk_line = _rate_line(np.abs(np.diff(fi2)), fs, 0.02 * bw, 1.2 * bw)
    # whole frames, or reading once a symbol, beat single samples: the frequency passes between tones at each
    # change, which can look like a level of its own
    cands = [c for c in (_tones(y, fs, bw), _symbol_levels(fi, fs, fsk_baud, bw)) if c[0] >= 2]
    level_values = fi[strong[: len(fi)] > 0]
    if cands:
        top = max(c[2] for c in cands)
        levels, spacing, sharp, level_values = max((c for c in cands if c[2] >= top - 0.1), key=lambda c: c[1])
    if levels < 2:
        fsk_line = 0.0
    lin, rate, sweeps = _ridge(y, fs, bw)
    cp, cps = _cyclic_prefix(y, fs) if n / fs > 0.2 else (0.0, 0.0)
    inb = np.abs(fr - centre) < 0.4 * bw
    pin = np.clip(psd[inb] - floor, 1e-30, None)
    flat = float(np.exp(np.mean(np.log(pin))) / np.mean(pin)) if inb.sum() > 4 else 0.0
    sel = (fr >= lo) & (fr <= hi)
    q = np.clip(psd[sel] - floor, 0, None)
    asym = 0.0
    if sel.sum() > 4 and q.sum() > 0:
        c = np.cumsum(q) / q.sum()
        med = fr[sel][np.searchsorted(c, 0.5)]
        asym = float((med - centre) / max(bw, 1e-9))
    pb, _ = _rate_line(a2, fs, 0.1 * bw, 1.0 * bw)
    # amplitude modulation depth: var|y| = var|s| + (noise share); approximate with the second moments
    amp = np.sqrt(a2)
    var_a = max(float(amp.var()) - 0.5 * pn, 0.0)            # noise's radial part adds about pn/2 at fair SNR
    env_mod = math.sqrt(var_a) / (float(amp.mean()) + 1e-30)
    # the share of the power in the strongest line anywhere in the band (an AM carrier need not sit at the band's
    # middle when one sideband is lost in the noise)
    cf = float(abs(np.mean(z * np.exp(-2j * np.pi * f1w * np.arange(n)))) ** 2 * m2 / ps)
    sel_fi = strong > 0
    fi_spread = float(np.std(fi[sel_fi])) / bw if sel_fi.sum() > 16 else 0.0
    fi_peak = float(np.quantile(np.abs(fi[sel_fi] - np.median(fi[sel_fi])), 0.99)) if sel_fi.sum() > 16 else 0.0
    # I and Q: derotate by the fourth-power line, then compare the symbol-rate lines of I^2 and Q^2
    t = np.arange(n)
    w4 = z * np.exp(-2j * np.pi * f4 / 4 * t)
    spec4 = np.sum(w4 ** 4)
    w4 = w4 * np.exp(-1j * (np.angle(spec4) - np.pi) / 4)
    ib, _ = _rate_line(w4.real ** 2, fs, 0.2 * bw, 1.0 * bw)
    iq = 0.0
    if ib > 0:
        e = np.exp(-2j * np.pi * ib / fs * t)
        ci, cq = np.sum((w4.real ** 2) * e), np.sum((w4.imag ** 2) * e)
        iq = float(np.real(ci * np.conj(cq)) / (abs(ci) * abs(cq) + 1e-30))
    return Features(fs, snr, bw, centre, float(kurt), onoff, duty, l1, l1w, l2, l4, l8, msk[0], msk[1] * fs, oq[0],
                    oq[1] * fs, levels, spacing, sharp, fsk_baud, fsk_line, lin, rate, sweeps, cp, cps, flat, asym, pb,
                    carrier=min(cf, 1.0), env_mod=env_mod, fi_spread=fi_spread, iq_offset=iq, iq_baud=ib,
                    dit_s=dit / fs if np.isfinite(dit) else math.nan, extra={"y": y, "f1": f1 * fs, "fi_peak": fi_peak,
                                                                   "level_values": level_values})


# ------------------------------------------------------------------ deciding

def _cumulant_c42(f: Features) -> float:
    """C42 of the symbols recovered at the measured symbol rate (QPSK -1, 16QAM -0.68), scaled back up for the
    noise's share of the symbols' power by the measured SNR (noise shrinks it by (S/(S+N))^2)."""
    y = f.extra["y"]
    rate = f.iq_baud or f.psk_baud
    if rate <= 0:
        return math.nan
    try:
        a = blind.analyse(y, symbol_rate=rate / f.fs)
    except Exception:                                    # noqa: BLE001 (any failure just leaves it unknown)
        return math.nan
    c42 = float(M.cumulants(a.symbols, 0.0)["c42"])
    snr_sym = 10 ** (f.snr_db / 10) * f.bandwidth_hz / rate
    return c42 * (1 + 1 / max(snr_sym, 1e-3)) ** 2


def scores(f: Features) -> dict:
    """Each class's score in 0..1, and Noise's (see the module notes)."""
    st = _step
    sc = {}
    snr_ok = st(f.snr_db, 2.5, 0.8)
    keyed = st(f.onoff, 0.3, 0.08)
    ce = st(1.12 - f.kurt, 0, 0.025)                       # constant envelope
    nce = st(f.kurt - 1.08, 0, 0.025) * st(1.7 - f.kurt, 0, 0.05)
    lin = st(f.ridge_linear, 0.6, 0.06)
    fsk = st(f.level_sharpness, 0.5, 0.06) * st(f.levels, 1.5, 0.1) * st(f.fsk_line, 9, 2)
    if f.levels >= 2 and f.level_spacing_hz > 0:
        # FSK's bandwidth is about its tones' span plus two symbol rates: frequency that dwells at the ends of a
        # continuous swing (FM speech) shows two "levels" far too close for its bandwidth
        pred = (f.levels - 1) * f.level_spacing_hz + 2 * f.fsk_baud
        ratio = f.bandwidth_hz / max(pred, 1.0)
        fsk *= st(ratio, 0.5, 0.06) * st(1.7 - ratio, 0, 0.08)
    steady = st(0.2 - f.fi_spread, 0, 0.03)               # one frequency while on
    sc["CW"] = keyed * steady * st(f.line1, 20, 2)
    sc["AM"] = ((1 - keyed) * st(f.carrier, 0.45, 0.06) * st(f.env_mod, 0.04, 0.012)
                * st(0.45 - f.env_mod, 0, 0.05)              # keyed carriers swing far more than speech on AM
                * st(f.bandwidth_hz, 250, 50))               # and voice needs a few hundred hertz of sidebands
    sc["Chirp"] = lin
    flat_lines = st(26 - max(f.line2, f.line4), 0, 2)
    sc["Multicarrier"] = (st(f.kurt, 1.75, 0.07) * st(2.6 - f.kurt, 0, 0.1) * st(f.flatness, 0.85, 0.03) * flat_lines
                          * (0.55 + 0.45 * st(f.cp, 0.035, 0.008)))
    sc["SSB"] = (st(f.kurt, 3.5, 0.5) * st(4200 - f.bandwidth_hz, 0, 300) * st(f.bandwidth_hz, 700, 120)
                 * (0.45 + 0.55 * st(abs(f.asym), 0.12, 0.03)) * (1 - st(f.carrier, 0.4, 0.06)))
    h = f.level_spacing_hz / f.fsk_baud if f.levels == 2 and f.fsk_baud > 0 else 1.0
    msk = ce * max(st(f.msk_lines, 30, 3) * st(26 - f.line1w, 0, 2), st(0.7 - h, 0, 0.05) * st(f.level_sharpness, 0.4, 0.06))
    sc["MSK"] = msk * (1 - lin)
    nf = (1 - keyed) * (1 - lin) * (1 - msk)
    sc["2FSK"] = ce * fsk * nf * (1.0 if f.levels == 2 else 0.0) * st(h, 0.7, 0.05)
    sc["4FSK"] = ce * fsk * nf * (1.0 if 3 <= f.levels <= 5 else 0.0)
    sc["MFSK"] = ce * fsk * nf * (1.0 if f.levels >= 6 else 0.0)
    sc["FM"] = (ce * (1 - fsk) * nf * st(f.fi_spread, 0.05, 0.015) * (1 - st(f.carrier, 0.45, 0.06))
                * st(f.msk_lines * -1, -30, 3))
    nb = nce * (1 - sc["CW"]) * (1 - lin) * st(0.3 - f.carrier, 0, 0.05)   # PSK and QAM have no carrier
    sc["BPSK"] = nb * st(f.line2, 35, 3)
    q4 = nb * st(f.line4, 33, 3) * (1 - st(f.line2, 35, 3))
    if q4 > 0.05 and not np.isfinite(f.c42):
        f.c42 = _cumulant_c42(f)
    c42 = f.c42 if np.isfinite(f.c42) else -0.84
    qpsk_like = st(-0.84 - c42, 0, 0.04)
    sc["OQPSK"] = q4 * st(-f.iq_offset, 0.4, 0.1)
    sc["QPSK"] = q4 * st(f.iq_offset, -0.2, 0.15) * qpsk_like
    sc["QAM"] = q4 * st(f.iq_offset, -0.2, 0.15) * (1 - qpsk_like)
    sc["8PSK"] = nb * st(f.line8, 22, 1.5) * st(33 - f.line4, 0, 2) * (1 - st(f.line2, 35, 3))
    out = {k: v * snr_ok for k, v in sc.items()}
    out["Noise"] = 1 - snr_ok
    return out


def _params(label: str, f: Features) -> dict:
    p = {"bandwidth": f"{f.bandwidth_hz:.0f} Hz"}
    if label in ("BPSK", "QPSK", "OQPSK", "8PSK", "QAM"):
        p["symbol rate"] = f"{(f.iq_baud or f.psk_baud):.0f} Bd"
    elif label == "MSK":
        p["symbol rate"] = f"{f.msk_sep_hz:.0f} Bd"
    elif label in ("2FSK", "4FSK", "MFSK"):
        p["tones"] = f.levels
        p["spacing"] = f"{f.level_spacing_hz:.0f} Hz"
        p["symbol rate"] = f"{f.fsk_baud:.0f} Bd"
    elif label == "CW":
        if np.isfinite(f.dit_s) and f.dit_s > 0:
            p["speed"] = f"{1.2 / f.dit_s:.0f} wpm"
            p["dit"] = f"{f.dit_s * 1e3:.0f} ms"
    elif label == "SSB":
        p["sideband"] = "USB" if f.asym < 0 else "LSB"
    elif label == "AM":
        p["carrier"] = f"{f.carrier:.0%} of the power"
        p["envelope"] = f"varies {100 * f.env_mod:.0f} % (RMS)"
    elif label == "FM":
        p["peak deviation"] = f"about {f.extra.get('fi_peak', 0):.0f} Hz"
    elif label == "Chirp":
        p["sweeps"] = f"{f.sweeps_per_s:.1f} a second"
        p["sweep rate"] = f"{f.sweep_rate_hz_s / 1e3:+.0f} kHz/s"
    elif label == "Multicarrier" and f.cp_symbol_s > 0 and f.cp > 0.03:
        p["carrier spacing"] = f"{1 / f.cp_symbol_s:.1f} Hz"
        p["carriers"] = f"about {f.bandwidth_hz * f.cp_symbol_s:.0f}"
    return p


def _evidence(label: str, f: Features) -> str:
    e = {
        "BPSK": f"the square of the signal has a line {f.line2:.0f} dB over its spectrum: two-phase keying",
        "QPSK": f"the fourth power has a line {f.line4:.0f} dB up and the square none; I and Q change together; "
                f"the symbols' C42 is {f.c42:.2f} (QPSK -1)",
        "OQPSK": f"the fourth power has a line {f.line4:.0f} dB up, and I and Q change half a symbol apart",
        "QAM": f"the fourth power has a line {f.line4:.0f} dB up; the symbols' C42 is {f.c42:.2f} (16QAM -0.68, "
               "QPSK -1)",
        "8PSK": f"only the eighth power has a line ({f.line8:.0f} dB, the fourth {f.line4:.0f} dB): eight phases",
        "MSK": f"constant envelope; the square has two lines {f.msk_sep_hz:.0f} Hz apart and no carrier line",
        "2FSK": f"constant envelope; the frequency sits on {f.levels} levels {f.level_spacing_hz:.0f} Hz apart, "
                f"changing at {f.fsk_baud:.0f} Bd",
        "4FSK": f"constant envelope; the frequency sits on {f.levels} levels {f.level_spacing_hz:.0f} Hz apart, "
                f"changing at {f.fsk_baud:.0f} Bd",
        "MFSK": f"constant envelope; one tone at a time on {f.levels} levels {f.level_spacing_hz:.0f} Hz apart",
        "Multicarrier": f"Gaussian-like envelope (kurtosis {f.kurt:.2f}), a flat spectrum with steep edges, no "
                        "lines" + (f"; the signal repeats itself {f.cp_symbol_s * 1e3:.2f} ms on (a cyclic prefix)"
                                   if f.cp > 0.03 else ""),
        "CW": f"a {f.bandwidth_hz:.0f} Hz carrier keyed on and off" + (
            f" in Morse timing: dits of {f.dit_s * 1e3:.0f} ms" if np.isfinite(f.dit_s) else ""),
        "SSB": f"a peaky envelope (kurtosis {f.kurt:.1f}) like speech, no carrier, {f.bandwidth_hz:.0f} Hz wide with "
               f"the power toward its {'low' if f.asym < 0 else 'high'} edge",
        "AM": f"a carrier holding {f.carrier:.0%} of the power with its envelope varying ({f.env_mod:.2f})",
        "FM": f"constant envelope; the frequency wanders continuously ({f.fi_spread:.2f} of the bandwidth), no "
              "discrete levels",
        "Chirp": f"the frequency climbs in a straight line ({f.ridge_linear:.0%} of steps) and starts again "
                 f"{f.sweeps_per_s:.1f} times a second",
        "Noise": f"nothing stands clear of the noise (SNR in the band {f.snr_db:.1f} dB)",
    }
    return e.get(label, "")


CIRCULAR = ("QPSK", "8PSK", "QAM")      # constellations with no conjugate cyclic feature
CYCLIC_MIN = 3.5                        # a conjugate feature this many times the floor is there (cyclo.FEATURE_MIN)
OQPSK_MIN = 2.4                         # OQPSK's own conjugate features reach 2 to 2.5 times at 0 dB, 3.6 at 5 dB


def _cyclic_check(label: str, cf) -> str:
    """Why the cyclic spectrum rules ``label`` out, or "" if it does not."""
    if label in CIRCULAR and cf.conj_snr > CYCLIC_MIN:
        return (f"not {label}: its constellation is circular, but the conjugate cyclic spectrum has a feature at "
                f"{cf.conj_hz:.0f} Hz ({cf.conj_snr:.1f} times the floor)")
    if label == "OQPSK" and cf.conj_snr < OQPSK_MIN:
        return (f"not OQPSK: the conjugate cyclic spectrum is flat ({cf.conj_snr:.1f} times the floor), where "
                f"OQPSK's offset leaves features half a symbol rate either side of twice the carrier")
    if label == "OQPSK" and cf.conj_sides > CYCLIC_MIN:
        return (f"not OQPSK: the conjugate cyclic spectrum has features a symbol rate either side of twice the "
                f"carrier ({cf.conj_sides:.1f} times the floor), as MSK and FSK have and OQPSK does not")
    return ""


def identify(x, fs: float, threshold: float = 0.5, cyclic: bool = True) -> Identification:
    """Name the signal in a box (see the module notes).

    With ``cyclic``, an answer of QPSK, 8PSK, QAM or OQPSK is checked against the cyclic spectrum
    (:mod:`.cyclo`), which fading spares: a circular constellation has no conjugate feature, and OQPSK none a symbol
    rate either side of twice the carrier. A class ruled out that way drops out and the next is taken.
    """
    f = features(x, fs)
    sc = scores(f)
    notes, cf = [], None
    for _ in range(3):
        best = max(sc, key=sc.get)
        if not cyclic or best not in CIRCULAR + ("OQPSK",) or sc[best] <= 0:
            break
        if cf is None:
            from . import cyclo
            try:
                cf = cyclo.features(x, fs)
            except ValueError:
                break
        why = _cyclic_check(best, cf)
        if not why:
            break
        notes.append(why)
        sc = dict(sc)
        sc[best] = 0.0
    total = sum(sc.values()) + 0.05
    best = max(sc, key=sc.get)
    conf = sc[best] / total
    label = best if conf >= threshold else "Unknown"
    ev = _evidence(best, f)
    if label == "Unknown":
        ev = f"no class is clear; closest is {best} ({conf:.0%}): {ev}"
    if notes:
        ev = (ev + "; " if ev else "") + "; ".join(notes)
    params = _params(best, f) if best != "Noise" else {}
    return Identification(label, best, float(conf), sc, f, ev[0].upper() + ev[1:] if ev else ev, params, cf)


# ------------------------------------------------------------------ boxes, curves, figures and the command

def cut(x, fs: float, centre_hz: float, width_hz: float, guard: float = 1.6) -> tuple:
    """A box from a wider recording: the band ``width_hz`` wide around ``centre_hz`` (from the recording's centre),
    moved to zero, filtered and decimated to about ``guard`` times its width. Returns (samples, sample rate)."""
    x = np.asarray(x, complex)
    n = len(x)
    y = x * np.exp(-2j * np.pi * centre_hz / fs * np.arange(n))
    q = max(1, int(fs / (guard * width_hz)))
    spec = np.fft.fft(y)
    f = np.fft.fftfreq(n, 1 / fs)
    # keep the band, and nothing that came round from beyond the recording's own edges
    keep = (np.abs(f) <= 0.5 * guard * width_hz) & (np.abs(f + centre_hz) < 0.5 * fs)
    y = np.fft.ifft(spec * keep)
    return y[::q], fs / q


def curves(snrs=(0, 3, 5, 7, 10, 15, 20, 30, 40), trials: int = 20, classes=CLASSES, seed: int = 1,
           channel=None, cyclic: bool = True) -> dict:
    """Recognition curves in white noise, after an HF fading ``channel`` if given (:mod:`ew_toolbox.hf.fading`):
    for each class and SNR (in the 99 % occupied bandwidth), how many of
    ``trials`` test signals (:mod:`.signals`) were named right, how many got a confident wrong class, and how many
    were Unknown or Noise. Returns {class: {snr: (right, wrong, unknown)}}."""
    from . import signals as S
    out = {}
    for ci, c in enumerate(classes):
        out[c] = {}
        for si, snr in enumerate(snrs):
            right = wrong = unk = 0
            for t in range(trials):
                rng = np.random.default_rng([seed, ci, si, t])
                x, fs, truth = S.make(c, snr, rng, channel=channel)
                r = identify(x, fs, cyclic=cyclic)
                if r.label == truth["class"]:
                    right += 1
                elif r.label in ("Unknown", "Noise"):
                    unk += 1
                else:
                    wrong += 1
            out[c][snr] = (right, wrong, unk)
    return out


def snr_95(curve: dict, trials: int) -> float:
    """The lowest SNR from which every point is at least 95 % right (nan if none)."""
    snrs = sorted(curve)
    for i, s in enumerate(snrs):
        if all(curve[t][0] >= 0.95 * trials for t in snrs[i:]):
            return float(s)
    return math.nan


def figure_curves(cv: dict, trials: int, title: str = ""):
    """Small multiples: share right and share confidently wrong against SNR, one panel a class."""
    import matplotlib.pyplot as plt
    cls = list(cv)
    ncol = 5
    nrow = int(math.ceil(len(cls) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.3 * nrow), sharex=True, sharey=True)
    for ax, c in zip(np.ravel(axes), cls):
        snrs = sorted(cv[c])
        r = [100 * cv[c][s][0] / trials for s in snrs]
        w = [100 * cv[c][s][1] / trials for s in snrs]
        ax.axhline(95, color="0.75", lw=0.8, ls=":")
        ax.plot(snrs, r, "-o", color="#1c7ed6", ms=3, lw=1.4, label="right class")
        ax.plot(snrs, w, "-s", color="#e03131", ms=3, lw=1.1, label="confident wrong class")
        s95 = snr_95(cv[c], trials)
        ax.set_title(f"{c}: 95 % from {s95:.0f} dB" if np.isfinite(s95) else f"{c}: under 95 %", fontsize=8.5,
                     loc="left")
        ax.set_ylim(-4, 104)
        ax.grid(alpha=0.25)
    for ax in np.ravel(axes)[len(cls):]:
        ax.axis("off")
    for ax in np.ravel(axes)[-ncol:]:
        ax.set_xlabel("SNR in occupied band, dB", fontsize=8)
    for ax in np.ravel(axes)[::ncol]:
        ax.set_ylabel("trials, %", fontsize=8)
    np.ravel(axes)[0].legend(fontsize=7, loc="lower right")
    fig.suptitle(title or f"Recognition in white noise, {trials} trials a point", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def figure_evidence(x, fs: float, ident: Identification, truth: str = ""):
    """What the answer rests on: the spectrum and its band, the spectra of the signal raised to 1, 2, 4 and 8,
    the instantaneous frequency's histogram and the spectrogram's ridge."""
    import matplotlib.pyplot as plt
    f = ident.features
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    floor, lo, hi, snr, fr, psd = band(np.asarray(x, complex), fs)
    ax = axes[0]
    ax.plot(fr / 1e3, 10 * np.log10(psd + 1e-30), lw=0.7, color="0.3")
    ax.axvspan(lo / 1e3, hi / 1e3, color="#1c7ed6", alpha=0.12)
    ax.axhline(10 * np.log10(floor), color="0.6", lw=0.6, ls=":")
    ax.set_xlabel("kHz from the box's centre")
    ax.set_title(f"Box: {f.bandwidth_hz:.0f} Hz wide, {f.snr_db:.1f} dB", fontsize=9, loc="left")
    y = f.extra["y"]
    z = y / np.sqrt(np.mean(np.abs(y) ** 2))
    ax = axes[1]
    r = f.bandwidth_hz / fs
    for i, (k, col) in enumerate(((1, "#868e96"), (2, "#1c7ed6"), (4, "#2f9e44"), (8, "#e8590c"))):
        h, _, sp, ff = _line(z ** k, 0.75 * k * r if k < 8 else 6 * r)
        o = np.argsort(ff)
        v = np.clip(10 * np.log10(sp[o] / np.median(sp) + 1e-12), 0, 60)
        ax.plot(ff[o] / (k * r), v + 70 * (3 - i), lw=0.6, color=col)
        ax.text(-0.74, 70 * (3 - i) + 30, f"x^{k}: {h:.0f} dB", fontsize=7.5, color=col)
    ax.set_yticks([])
    ax.set_xlim(-0.75, 0.75)
    ax.set_xlabel("frequency / (power x bandwidth)")
    ax.set_title("Lines in powers of the signal (dB over median)", fontsize=9, loc="left")
    ax = axes[2]
    vals = f.extra.get("level_values")
    lim = 0.6 * f.bandwidth_hz
    if vals is not None and len(vals):
        ax.hist(np.asarray(vals)[np.abs(vals) < lim] / 1e3, bins=120, color="#7048e8", alpha=0.8)
    ax.set_xlabel("frequency, kHz (per frame or per symbol)")
    ax.set_title(f"Frequency: {f.levels} level(s)" + (f", {f.level_spacing_hz:.0f} Hz apart" if f.levels > 1 else ""),
                 fontsize=9, loc="left")
    ax = axes[3]
    n = len(y)
    frame = int(min(max(32, 4 * fs / f.bandwidth_hz), max(32, n // 100)))
    nfft = 1 << int(math.ceil(math.log2(2 * frame)))
    starts = np.arange(0, n - frame, frame // 2)[:240]           # the first 240 frames, so symbols can be seen
    S = np.abs(np.fft.fftshift(np.fft.fft(np.array([y[s:s + frame] * np.hanning(frame) for s in starts]), nfft,
                                          axis=1), axes=1)) ** 2
    t1 = (starts[-1] + frame) / fs
    ax.imshow(10 * np.log10(S.T / S.max() + 1e-6), aspect="auto", origin="lower", cmap="magma", vmin=-40,
              extent=[0, t1 * 1e3, -fs / 2e3, fs / 2e3])
    ax.set_ylim(-0.7 * f.bandwidth_hz / 1e3, 0.7 * f.bandwidth_hz / 1e3)
    ax.set_xlabel("ms")
    ax.set_ylabel("kHz")
    ax.set_title("Spectrogram, start of the box", fontsize=9, loc="left")
    head = ident.label if ident.label != "Unknown" else f"Unknown (closest {ident.guess})"
    fig.suptitle(f"{head}, {ident.confidence:.0%}" + (f"   (true: {truth})" if truth else "") + "   "
                 + ", ".join(f"{k} {v}" for k, v in ident.params.items()), fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def command(args) -> int:
    import matplotlib.pyplot as plt

    if args.input:
        from .. import recordings
        rec = recordings.read(args.input, fmt=args.fmt, samples=args.samples, offset=args.start)
        fs = rec.sample_rate or args.fs
        if not fs:
            raise SystemExit("the file doesn't say its sample rate: give --fs")
        x = rec.x[args.channel]
        if args.width_hz:
            x, fs = cut(x, fs, args.centre_hz, args.width_hz)
        r = identify(x, fs)
        print(rec.describe())
        print(r.summary())
        fig = figure_evidence(x, fs, r)
        fig.savefig(args.out, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {args.out}")
        return 0
    from . import signals as S
    rng = np.random.default_rng(args.seed)
    print(f"One test signal of each class at {args.snr:g} dB in its occupied bandwidth:\n")
    print(f"  {'true':12s} {'answer':22s} {'conf':>5s}  measured")
    last = None
    right = 0
    for c in CLASSES:
        x, fs, tr = S.make(c, args.snr, rng)
        r = identify(x, fs)
        right += r.label == tr["class"]
        ans = r.label if r.label != "Unknown" else f"Unknown ({r.guess})"
        extra = f" [{tr['sideband']}]" if "sideband" in tr else ""
        print(f"  {c + extra:12s} {ans:22s} {r.confidence:5.0%}  " + ", ".join(f"{k} {v}" for k, v in r.params.items()))
        if c == args.show:
            last = (x, fs, r, c)
    print(f"\n{right} of {len(CLASSES)} named right")
    if last:
        x, fs, r, c = last
        print(f"\n{c}: {r.evidence}")
        fig = figure_evidence(x, fs, r, c)
        fig.savefig(args.out, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {args.out}")
    if args.curves:
        snrs = tuple(float(v) for v in args.snrs.split(","))
        cv = curves(snrs, args.trials, seed=args.seed, channel=args.fading)
        print(f"\nRecognition curves, {args.trials} trials a point (right / confident wrong)"
              + (f", through the {args.fading} channel:" if args.fading else ":"))
        for c, row in cv.items():
            s95 = snr_95(row, args.trials)
            print(f"  {c:12s} " + " ".join(f"{int(s):>3d}:{row[s][0]:>2d}/{row[s][1]:<2d}" for s in snrs)
                  + (f"   95 % from {s95:g} dB" if np.isfinite(s95) else "   under 95 %"))
        fig = figure_curves(cv, args.trials)
        fig.savefig(args.curves, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {args.curves}")
    return 0
