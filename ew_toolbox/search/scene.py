"""A synthetic wideband RF scene with known ground truth, and loaders for raw IQ recordings.

The default scene is 6 s of complex baseband at 1 MS/s with unit-power noise:

== ======================== ========= ========= ==========================================
A  NFM voice + CTCSS 100.0  +150 kHz  0.8-4.6 s ends with a 180-degree reverse burst
B  CW carrier               -220 kHz  always    a "known emitter" to lock out
C  QPSK bursts, 50 kBd      -50 kHz   3 bursts  wideband and short
D  NFM voice + CTCSS 131.8  +330 kHz  2.0-5.5 s weak, with Rayleigh fading
== ======================== ========= ========= ==========================================

Everything is generic; the "voice" is band-limited noise with a speech-like envelope.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TruthSignal:
    name: str
    fc_hz: float
    t1: float
    t2: float
    kind: str
    ctcss_hz: float | None = None


def gate(t, t_on: float, t_off: float, ramp: float = 2e-3):
    """Smooth 0/1 keying envelope."""
    return np.clip((t - t_on) / ramp, 0, 1) * np.clip((t_off - t) / ramp, 0, 1)


def _fft_filter(x, fs: float, lo: float, hi: float, edge: float):
    """Band-pass (lo > 0) or low-pass (lo = 0) by shaping the spectrum with raised edges."""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    w = np.clip((hi - f) / edge + 0.5, 0, 1)
    if lo > 0:
        w *= np.clip((f - lo) / edge + 0.5, 0, 1)
    return np.fft.irfft(spec * w, len(x))


def fake_voice(n: int, fa: float, rng) -> np.ndarray:
    """Speech-like audio at rate ``fa``: 300-3000 Hz noise with a slow syllable envelope, peak-limited to +/-1."""
    v = _fft_filter(rng.standard_normal(n), fa, 300.0, 3000.0, 100.0)
    env = _fft_filter(np.abs(rng.standard_normal(n)), fa, 0.0, 4.0, 2.0)
    v *= env / env.std()
    return np.clip(v / (3 * v.std()), -1, 1)


def nfm_signal(fs: float, n: int, f_off: float, ctcss_hz: float, t_on: float, t_off: float, rng,
               dev_voice: float = 2500.0, dev_tone: float = 500.0, reverse_burst: float = 0.18, amp: float = 1.0,
               fa: float = 8000.0) -> np.ndarray:
    """Narrowband FM voice with a CTCSS tone whose phase flips 180 degrees ``reverse_burst`` s before key-up ends."""
    dur = n / fs
    ta = np.arange(int(fa * dur)) / fa
    tone_phase = np.where(ta >= t_off - reverse_burst, np.pi, 0.0)
    m = dev_voice * fake_voice(ta.size, fa, rng) + dev_tone * np.sin(2 * np.pi * ctcss_hz * ta + tone_phase)
    t = np.arange(n) / fs
    phase = 2 * np.pi * np.cumsum(f_off + np.interp(t, ta, m)) / fs
    return (amp * gate(t, t_on, t_off) * np.exp(1j * phase)).astype(np.complex64)


def rrc_taps(sps: int, beta: float = 0.35, span: int = 8) -> np.ndarray:
    """Root-raised-cosine pulse, unit energy."""
    tt = np.arange(-span * sps, span * sps + 1) / sps
    with np.errstate(divide="ignore", invalid="ignore"):
        h = (np.sin(np.pi * tt * (1 - beta)) + 4 * beta * tt * np.cos(np.pi * tt * (1 + beta))) / \
            (np.pi * tt * (1 - (4 * beta * tt) ** 2))
    h[tt == 0] = 1 - beta + 4 * beta / np.pi
    sing = np.isclose(np.abs(tt), 1 / (4 * beta))
    h[sing] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
    return h / np.sqrt(np.sum(h ** 2))


def qpsk_bursts(fs: float, n: int, f_off: float, baud: float, bursts, rng, amp: float = 1.0) -> np.ndarray:
    """QPSK with root-raised-cosine shaping, keyed on during each (t_on, t_off) burst; unit average power when on."""
    sps = int(fs // baud)
    h = rrc_taps(sps)
    out = np.zeros(n, np.complex64)
    for a, b in bursts:
        i0, i1 = max(int(a * fs) - 4 * sps, 0), min(int(b * fs) + 4 * sps, n)
        if i1 <= i0:                                             # burst lies outside the record
            continue
        nsym = (i1 - i0) // sps + 1
        up = np.zeros(nsym * sps, complex)
        up[::sps] = (rng.choice([-1, 1], nsym) + 1j * rng.choice([-1, 1], nsym)) / np.sqrt(2)
        bb = np.sqrt(sps) * np.convolve(up, h, "same")[: i1 - i0]
        t = np.arange(i0, i1) / fs
        out[i0:i1] += (amp * gate(t, a, b) * bb * np.exp(2j * np.pi * f_off * t)).astype(np.complex64)
    return out


def rayleigh_fading(fs: float, n: int, doppler_hz: float, rng, fl: float = 200.0) -> np.ndarray:
    """Unit-power complex fading with the given Doppler spread."""
    m = int(fl * n / fs) + 2
    g = _fft_filter(rng.standard_normal(m), fl, 0.0, doppler_hz, doppler_hz / 2) \
        + 1j * _fft_filter(rng.standard_normal(m), fl, 0.0, doppler_hz, doppler_hz / 2)
    g /= np.sqrt(np.mean(np.abs(g) ** 2))
    t, tl = np.arange(n) / fs, np.arange(m) / fl
    return np.interp(t, tl, g.real) + 1j * np.interp(t, tl, g.imag)


def demo_scene(seed: int = 7, fs: float = 1.0e6, duration_s: float = 6.0):
    """The four-signal scene above. Returns (x complex64, fs, truth list)."""
    rng = np.random.default_rng(seed)
    n = int(fs * duration_s)
    t = np.arange(n) / fs
    x = ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)).astype(np.complex64)
    x += nfm_signal(fs, n, 150e3, 100.0, 0.8, 4.6, rng, amp=0.5)
    x += (0.10 * np.exp(2j * np.pi * -220e3 * t)).astype(np.complex64)
    bursts = [(1.5, 2.2), (3.0, 3.4), (5.0, 5.6)]
    x += qpsk_bursts(fs, n, -50e3, 50e3, bursts, rng, amp=0.7)
    x += (nfm_signal(fs, n, 330e3, 131.8, 2.0, 5.5, rng, amp=0.22) * rayleigh_fading(fs, n, 2.0, rng)).astype(np.complex64)
    truth = [TruthSignal("A", 150e3, 0.8, 4.6, "NFM", 100.0), TruthSignal("B", -220e3, 0.0, duration_s, "CW")]
    truth += [TruthSignal("C", -50e3, a, b, "QPSK") for a, b in bursts]
    truth.append(TruthSignal("D", 330e3, 2.0, 5.5, "NFM", 131.8))
    truth = [TruthSignal(s.name, s.fc_hz, s.t1, min(s.t2, duration_s), s.kind, s.ctcss_hz)
             for s in truth if s.t1 < duration_s]                # a shorter record cuts the later signals
    return x, fs, truth


def load_iq(path, fmt: str = "cf32", fs: float = 1.0e6, seconds: float | None = None, start_s: float = 0.0) -> np.ndarray:
    """Raw interleaved IQ: ``cf32`` (GNU Radio, SDR++), ``sc16`` (USRP) or ``cu8`` (RTL-SDR).

    ``seconds`` limits how much is read and ``start_s`` skips into the file; both need ``fs``.
    """
    count = -1 if seconds is None else int(fs * seconds)
    skip = int(fs * start_s)
    if fmt == "cf32":
        return np.fromfile(path, np.complex64, count=count, offset=8 * skip)
    if fmt == "sc16":
        r = np.fromfile(path, np.int16, count=-1 if count < 0 else 2 * count, offset=4 * skip).astype(np.float32)
        r /= 32768
    elif fmt == "cu8":
        r = np.fromfile(path, np.uint8, count=-1 if count < 0 else 2 * count, offset=2 * skip).astype(np.float32)
        r = (r - 127.5) / 127.5
    else:
        raise ValueError("fmt must be cf32, sc16 or cu8")
    out = np.empty(r.size // 2, np.complex64)
    out.real, out.imag = r[0::2], r[1::2]
    return out
