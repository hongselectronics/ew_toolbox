"""Test signals for the identifier: every class it names, as complex baseband in a box, with noise set by the SNR in
the signal's 99 % occupied bandwidth.

Each generator returns ``(x, fs, truth)`` where ``truth`` holds the class and the parameters that made it (symbol
rate, tones, deviation, sweep rate...). Signals sit at a random offset of up to 5 % of the sample rate from the
box's centre, with a random phase, and fill about half the box, the way a box drawn round a signal on a waterfall
leaves some noise either side.

The speech used by the voice classes is synthetic: a pitch pulse train (90 to 220 Hz, with jitter) through three
formant resonators that move every syllable, under a syllable-rate envelope with pauses, band-limited to 300 to
2700 Hz. It has speech's peaky envelope and its spectrum falling with frequency, which is what the identifier looks
at; it is not intelligible.
"""

from __future__ import annotations

import math

import numpy as np

from .blind import rrc_taps
from .core import constellation

CLASSES = ("BPSK", "QPSK", "OQPSK", "8PSK", "QAM", "MSK", "2FSK", "4FSK", "MFSK", "Multicarrier", "CW", "SSB", "AM",
           "FM", "Chirp")


def _rng(rng):
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def occupied_bandwidth(x, fs: float, share: float = 0.99) -> float:
    """The bandwidth holding ``share`` of the power (noise-free signal), Hz."""
    p = np.abs(np.fft.fft(x)) ** 2
    f = np.fft.fftfreq(len(x), 1 / fs)
    o = np.argsort(f)
    c = np.cumsum(p[o]) / p.sum()
    lo = f[o][np.searchsorted(c, (1 - share) / 2)]
    hi = f[o][min(len(c) - 1, np.searchsorted(c, 1 - (1 - share) / 2))]
    return float(hi - lo)


def add_noise(x, fs: float, snr_db: float, rng=None, bw_hz: float | None = None) -> np.ndarray:
    """White noise such that the SNR in the signal's 99 % occupied bandwidth is ``snr_db``."""
    rng = _rng(rng)
    if not np.isfinite(snr_db):
        return x
    b = bw_hz or occupied_bandwidth(x, fs)
    ps = float(np.mean(np.abs(x) ** 2))
    n0 = ps / (10 ** (snr_db / 10) * b)
    s = math.sqrt(n0 * fs / 2)
    return x + s * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))


def _place(x, fs, rng, spread: float = 0.05):
    n = np.arange(len(x))
    return x * np.exp(1j * (rng.uniform(0, 2 * np.pi) + 2 * np.pi * rng.uniform(-spread, spread) * n))


def _shape(sym, sps, rolloff):
    up = np.zeros(len(sym) * sps, complex)
    up[::sps] = sym
    return np.convolve(up, rrc_taps(sps, rolloff), "same")


def psk(kind: str = "QPSK", baud: float = 1200.0, seconds: float = 5.0, sps: int = 8, rolloff: float = 0.35,
        rng=None) -> tuple:
    """BPSK, QPSK, 8PSK, 16QAM (``kind="QAM"``) or OQPSK, root-raised-cosine."""
    rng = _rng(rng)
    n = int(seconds * baud)
    fs = baud * sps
    if kind == "OQPSK":
        p = constellation("QPSK")
        s = p[rng.integers(0, 4, n)]
        i = _shape(s.real.astype(complex), sps, rolloff).real
        q = _shape(s.imag.astype(complex), sps, rolloff).real
        q = np.roll(q, sps // 2)
        x = i + 1j * q
    else:
        p = constellation("16QAM" if kind == "QAM" else kind)
        x = _shape(p[rng.integers(0, len(p), n)], sps, rolloff)
    return _place(x, fs, rng), fs, {"class": kind, "baud": baud, "rolloff": rolloff}


def _gauss_taps(bt, sps, span=4):
    t = np.arange(-span * sps / 2, span * sps / 2 + 1) / sps
    a = math.sqrt(math.log(2) / 2) / bt
    h = math.sqrt(math.pi) / a * np.exp(-(math.pi * t / a) ** 2)
    return h / h.sum()


def cpfsk(tones: int = 2, baud: float = 1200.0, spacing: float = 1.0, seconds: float = 5.0, bt: float | None = None,
          sps: int | None = None, rng=None) -> tuple:
    """Continuous-phase FSK with ``tones`` tones ``spacing`` symbol rates apart (MSK: 2 tones, spacing 0.5),
    optionally Gaussian-shaped with bandwidth-time ``bt`` (GMSK). The class is named the identifier's way: MSK for
    two tones half a symbol rate apart, else 2FSK, 4FSK or MFSK."""
    rng = _rng(rng)
    bw = (tones - 1) * spacing * baud + 2 * baud
    if sps is None:
        sps = max(8, int(math.ceil(2.2 * bw / baud)))
    fs = baud * sps
    n = int(seconds * baud)
    lev = rng.integers(0, tones, n) - (tones - 1) / 2
    f = np.repeat(lev * spacing * baud, sps)
    if bt:
        f = np.convolve(f, _gauss_taps(bt, sps), "same")
    x = np.exp(2j * np.pi * np.cumsum(f) / fs)
    if tones == 2 and abs(spacing - 0.5) < 1e-9:
        cls = "MSK"
    else:
        cls = {2: "2FSK", 4: "4FSK"}.get(tones, "MFSK")
    return _place(x, fs, rng), fs, {"class": cls, "baud": baud, "tones": tones, "spacing": spacing, "bt": bt}


def ofdm(carriers: int = 228, spacing_hz: float = 41.667, guard: float = 1 / 9, seconds: float = 5.0,
         rng=None) -> tuple:
    """Cyclic-prefix OFDM, 16QAM on every carrier (DRM mode A: 41.7 Hz spacing, 24 ms symbols, a ninth guard)."""
    rng = _rng(rng)
    bw = carriers * spacing_hz
    nfft = 1 << int(math.ceil(math.log2(2 * carriers)))
    fs = nfft * spacing_hz
    ng = int(round(guard * nfft))
    p = constellation("16QAM")
    k = np.arange(carriers) - carriers // 2
    out = []
    for _ in range(int(seconds * spacing_hz / (1 + guard)) + 1):
        spec = np.zeros(nfft, complex)
        spec[k % nfft] = p[rng.integers(0, 16, carriers)]
        s = np.fft.ifft(spec) * math.sqrt(nfft)
        out.append(np.concatenate([s[-ng:], s]))
    x = np.concatenate(out)
    return _place(x, fs, rng), fs, {"class": "Multicarrier", "carriers": carriers, "spacing_hz": spacing_hz,
                                    "bandwidth_hz": bw}


MORSE = {"A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.", "G": "--.", "H": "....", "I": "..",
         "J": ".---", "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
         "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-", "Y": "-.--", "Z": "--..",
         "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-", "5": ".....", "6": "-....",
         "7": "--...", "8": "---..", "9": "----."}


def cw(wpm: float = 20.0, seconds: float = 4.0, fs: float = 2000.0, text: str | None = None, rng=None) -> tuple:
    """On-off keyed Morse at ``wpm`` (a dit lasts 1.2/wpm s), edges shaped over 5 ms."""
    rng = _rng(rng)
    dit = 1.2 / wpm
    if text is None:
        text = " ".join("".join(rng.choice(list(MORSE)) for _ in range(rng.integers(2, 6))) for _ in range(20))
    key = []
    for ch in text:
        if ch == " ":
            key += [0] * 4
            continue
        for s in MORSE[ch]:
            key += [1] * (1 if s == "." else 3) + [0]
        key += [0] * 2
    m = int(round(dit * fs))
    env = np.repeat(np.array(key, float), m)
    n = int(seconds * fs)
    start = int(rng.uniform(0, 0.3) * fs)
    env = np.concatenate([np.zeros(start), env])[:n]
    env = np.pad(env, (0, max(0, n - len(env))))
    w = max(1, int(0.005 * fs))
    env = np.convolve(env, np.hanning(2 * w + 1) / np.hanning(2 * w + 1).sum(), "same")
    return _place(env.astype(complex), fs, rng, 0.1), fs, {"class": "CW", "wpm": wpm}


def speech(seconds: float, fs: float, rng=None) -> np.ndarray:
    """Synthetic speech-like audio (see the module notes), unit RMS. Made at 8 kHz and resampled to ``fs``."""
    rng = _rng(rng)
    if fs != 8000.0:
        a = speech(seconds, 8000.0, rng)
        m = int(seconds * fs)
        spec = np.fft.rfft(a)
        out = np.zeros(m // 2 + 1, complex)
        k = min(len(spec), len(out))
        out[:k] = spec[:k]
        b = np.fft.irfft(out, m)
        return b / (np.sqrt(np.mean(b ** 2)) + 1e-12)
    n = int(seconds * fs)
    pitch = rng.uniform(90, 220)
    t = 0.0
    pulses = np.zeros(n)
    while t < seconds:
        pulses[int(t * fs)] = 1.0
        t += 1 / (pitch * (1 + 0.03 * rng.standard_normal()))
    x = pulses + 0.05 * rng.standard_normal(n)
    out = np.zeros(n)
    syl = int(0.2 * fs)
    for a in range(0, n, syl):
        seg = x[a:a + syl + 400]
        y = seg
        for fmt, bw in ((rng.uniform(300, 900), 80), (rng.uniform(900, 2300), 120), (rng.uniform(2300, 3000), 160)):
            r = math.exp(-math.pi * bw / fs)
            th = 2 * math.pi * fmt / fs
            b0 = 1 - r
            yy = np.zeros(len(y))
            y1 = y2 = 0.0
            for i, v in enumerate(y):
                y0 = b0 * v + 2 * r * math.cos(th) * y1 - r * r * y2
                yy[i] = y0
                y2, y1 = y1, y0
            y = yy + 0.3 * seg
        out[a:a + syl] += y[:len(out[a:a + syl])]
    env = np.clip(np.sin(np.pi * np.arange(n) / syl) ** 2, 0, 1)
    gaps = rng.random(n // syl + 1) < 0.25
    env *= np.repeat(~gaps, syl)[:n] * 0.9 + 0.1
    f = np.fft.rfftfreq(n, 1 / fs)
    tilt = np.minimum(1.0, (500.0 / np.maximum(f, 1.0)) ** 1.0)      # speech falls about 6 dB an octave above 500 Hz
    a = np.fft.irfft(np.fft.rfft(out * env) * ((f > 300) & (f < 2700)) * tilt, n)
    return a / (np.sqrt(np.mean(a ** 2)) + 1e-12)


def ssb(sideband: str = "USB", seconds: float = 5.0, fs: float = 8000.0, mistune_hz: float = 0.0, rng=None) -> tuple:
    """Single-sideband speech: the analytic speech signal (USB) or its conjugate (LSB), the suppressed carrier
    ``mistune_hz`` off the place a dial would put it."""
    rng = _rng(rng)
    a = speech(seconds, fs, rng)
    spec = np.fft.fft(a)
    f = np.fft.fftfreq(len(a), 1 / fs)
    z = np.fft.ifft(spec * 2 * (f > 0))
    if sideband == "LSB":
        z = np.conj(z)
    z = z * np.exp(2j * np.pi * (mistune_hz - (1500 if sideband == "USB" else -1500)) * np.arange(len(z)) / fs)
    return _place(z, fs, rng, 0.02), fs, {"class": "SSB", "sideband": sideband}


def am(depth: float = 0.8, seconds: float = 3.0, fs: float = 12000.0, rng=None) -> tuple:
    """Double-sideband AM with a carrier, speech at ``depth`` (peaks)."""
    rng = _rng(rng)
    a = speech(seconds, fs, rng)
    a = np.clip(a / np.quantile(np.abs(a), 0.995), -1, 1)          # broadcast audio is compressed and limited
    # the carrier holds most of the power and no information: the bandwidth is the sidebands'
    bw = occupied_bandwidth((depth * a).astype(complex), fs)
    return (_place((1 + depth * a).astype(complex), fs, rng), fs,
            {"class": "AM", "depth": depth, "bandwidth99_hz": bw})


def fm(deviation_hz: float = 2500.0, audio_hz: float = 3000.0, seconds: float = 3.0, fs: float | None = None,
       rng=None) -> tuple:
    """Analog FM with speech, peak deviation ``deviation_hz`` (narrow voice 2.5 kHz; broadcast 75 kHz)."""
    rng = _rng(rng)
    fs = fs or 4 * (deviation_hz + audio_hz)
    a = speech(seconds, fs, rng)
    a = np.clip(a / np.quantile(np.abs(a), 0.995), -1, 1)
    x = np.exp(2j * np.pi * deviation_hz * np.cumsum(a) / fs)
    return _place(x, fs, rng, 0.03), fs, {"class": "FM", "deviation_hz": deviation_hz}


def chirp(sweeps_per_s: float = 10.0, width_hz: float = 20000.0, seconds: float = 3.0, fs: float | None = None,
          rng=None) -> tuple:
    """A linear sweep repeated ``sweeps_per_s`` times a second over ``width_hz``, as an FMCW sounder or ocean radar
    sends."""
    rng = _rng(rng)
    fs = fs or 2.5 * width_hz
    n = int(seconds * fs)
    t = np.arange(n) / fs
    T = 1 / sweeps_per_s
    tt = (t + rng.uniform(0, T)) % T
    f = -width_hz / 2 + width_hz * tt / T
    x = np.exp(2j * np.pi * np.cumsum(f) / fs)
    return _place(x, fs, rng, 0.03), fs, {"class": "Chirp", "sweeps_per_s": sweeps_per_s, "width_hz": width_hz}


def make(cls: str, snr_db: float = np.inf, rng=None, channel=None, **kw) -> tuple:
    """One test signal of class ``cls`` (one of :data:`CLASSES`) at ``snr_db`` in its occupied bandwidth, through an
    HF fading ``channel`` first if given (a :mod:`ew_toolbox.hf.fading` preset or ``(delay_s, spread_hz)``)."""
    rng = _rng(rng)
    gen = {"BPSK": lambda: psk("BPSK", rng=rng, **kw), "QPSK": lambda: psk("QPSK", rng=rng, **kw),
           "OQPSK": lambda: psk("OQPSK", rng=rng, **kw), "8PSK": lambda: psk("8PSK", rng=rng, **kw),
           "QAM": lambda: psk("QAM", rng=rng, **kw), "MSK": lambda: cpfsk(2, spacing=0.5, rng=rng, **kw),
           "2FSK": lambda: cpfsk(2, spacing=1.0, rng=rng, **kw), "4FSK": lambda: cpfsk(4, spacing=1.0, rng=rng, **kw),
           "MFSK": lambda: cpfsk(8, spacing=1.0, rng=rng, **kw), "Multicarrier": lambda: ofdm(rng=rng, **kw),
           "CW": lambda: cw(rng=rng, **kw), "SSB": lambda: ssb(rng.choice(["USB", "LSB"]), rng=rng, **kw),
           "AM": lambda: am(rng=rng, **kw), "FM": lambda: fm(rng=rng, **kw), "Chirp": lambda: chirp(rng=rng, **kw)}
    x, fs, truth = gen[cls]()
    clean_bw = truth.get("bandwidth99_hz") or occupied_bandwidth(x, fs)
    truth["bandwidth99_hz"] = clean_bw
    if channel is not None:
        from ..hf.fading import watterson
        x = watterson(x, fs, channel, rng)
        truth["channel"] = channel
    return add_noise(x, fs, snr_db, rng, clean_bw), fs, truth
