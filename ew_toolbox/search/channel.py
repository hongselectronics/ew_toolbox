"""Narrowband channels from a wideband stream, and what to do with them.

* **Channelizer.** Mixer + FIR + decimator costs over a thousand multiply-adds per input
  sample per channel at 1 MS/s. The overlap-save (fast-convolution) channelizer takes one
  big FFT shared by every channel, then per channel selects the bins around its centre
  (a frequency shift), multiplies by the filter's response (filtering) and takes a small
  inverse FFT (decimation).
* **FM discriminator.** f[n] = fs / (2 pi) * arg(y[n] conj(y[n-1])).
* **CTCSS.** A sub-audible tone (67.0-254.1 Hz, 50 standard tones) under the voice. Its
  power at every standard tone is measured with the Goertzel recursion over 1 s windows.
* **Reverse burst.** At the end of a transmission the tone's phase flips 180 degrees so
  the receiver can mute before the carrier drops; it shows as a phase step after mixing
  the tone to DC.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .spectrum import db

CTCSS_TONES = np.array([67.0, 69.3, 71.9, 74.4, 77.0, 79.7, 82.5, 85.4, 88.5, 91.5, 94.8, 97.4, 100.0, 103.5,
                        107.2, 110.9, 114.8, 118.8, 123.0, 127.3, 131.8, 136.5, 141.3, 146.2, 151.4, 156.7,
                        159.8, 162.2, 165.5, 167.9, 171.3, 173.8, 177.3, 179.9, 183.5, 186.2, 189.9, 192.8,
                        196.6, 199.5, 203.5, 206.5, 210.7, 218.1, 225.7, 229.1, 233.6, 241.8, 250.3, 254.1])


def kaiser_lowpass(fs: float, f_pass: float, f_trans: float, atten_db: float = 70.0) -> np.ndarray:
    """Linear-phase low-pass by the Kaiser window method: pass to f_pass, stop from f_pass + f_trans."""
    dw = 2 * np.pi * f_trans / fs
    m = int(np.ceil((atten_db - 7.95) / (2.285 * dw))) + 1
    m += (m + 1) % 2                                     # odd length: integer group delay
    if atten_db > 50:
        beta = 0.1102 * (atten_db - 8.7)
    elif atten_db > 21:
        beta = 0.5842 * (atten_db - 21) ** 0.4 + 0.07886 * (atten_db - 21)
    else:
        beta = 0.0
    fc = (f_pass + f_trans / 2) / fs
    k = np.arange(m) - (m - 1) / 2
    h = 2 * fc * np.sinc(2 * fc * k) * np.kaiser(m, beta)
    return h / h.sum()


def os_channelize(x, fs: float, centers_hz, h, decim: int, nfft: int = 8192, n0: int = 0) -> np.ndarray:
    """Overlap-save channelizer: array [len(centers) x ~len(x)/decim] at fs/decim.

    ``n0`` is the absolute sample index of x[0]; it keeps each channel's phase continuous
    when a stream is processed in pieces.
    """
    m = len(h)
    v = int(np.ceil((m - 1) / decim)) * decim           # overlap, a multiple of decim
    s = nfft - v                                        # hop, a multiple of decim
    nd = nfft // decim
    if nfft % decim or s <= 0:
        raise ValueError("nfft must be a multiple of decim and longer than the filter")
    hf = np.fft.fft(h, nfft)
    kk = np.arange(-nd // 2, nd // 2)
    k0s = [int(round(fc / fs * nfft)) for fc in centers_hz]
    hsel = hf[kk % nfft]
    xp = np.concatenate([np.zeros(v, x.dtype), x])
    nblk = (len(xp) - nfft) // s + 1
    out = np.zeros((len(k0s), max(nblk, 0) * (s // decim)), np.complex64)
    for b in range(nblk):
        spec = np.fft.fft(xp[b * s: b * s + nfft])      # one big FFT shared by all channels
        g0 = n0 + b * s - v
        for c, k0 in enumerate(k0s):
            yd = np.fft.ifft(np.fft.ifftshift(spec[(k0 + kk) % nfft] * hsel)) / decim
            yd *= np.exp(-2j * np.pi * k0 * g0 / nfft)  # block-to-block phase continuity
            out[c, b * (s // decim):(b + 1) * (s // decim)] = yd[v // decim:]
    nout = np.arange(out.shape[1]) * decim + n0
    for c, (fc, k0) in enumerate(zip(centers_hz, k0s)):  # residual offset (< half a bin) with a slow NCO
        out[c] *= np.exp(-2j * np.pi * (fc - k0 * fs / nfft) * nout / fs).astype(np.complex64)
    return out


def fm_discriminator(y, fs: float) -> np.ndarray:
    """Instantaneous frequency (Hz) of a complex baseband signal."""
    return np.angle(y[1:] * np.conj(y[:-1])) * fs / (2 * np.pi)


def goertzel_power(x, freqs_hz, fs: float) -> np.ndarray:
    """Power of ``x`` at each frequency by the Goertzel recursion (one 2-pole resonator per frequency)."""
    w = 2 * np.pi * np.atleast_1d(np.asarray(freqs_hz, dtype=float)) / fs
    coef = 2 * np.cos(w)
    s1 = np.zeros_like(w)
    s2 = np.zeros_like(w)
    for v in np.asarray(x, dtype=float):
        s1, s2 = v + coef * s1 - s2, s1
    return np.abs(s1 - np.exp(-1j * w) * s2) ** 2


@dataclass
class CTCSSResult:
    tone_hz: float | None          # None when no tone locks
    lock_fraction: float           # share of windows that lock on the reported tone
    times: np.ndarray              # window centres (s, relative to the audio start)
    power_db: np.ndarray           # [windows x tones]
    reverse_burst_s: float | None = None


def ctcss_scan(audio, fs_a: float, win_s: float = 1.0, hop_s: float = 0.25, margin_db: float = 13.0,
               min_fraction: float = 0.5) -> CTCSSResult:
    """Which CTCSS tone, if any, is under this FM audio.

    A window locks when its strongest tone stands ``margin_db`` above the average power of
    the other tones (the top three left out). On noise alone a tone power is exponentially
    distributed, so the strongest of 50 exceeds 13 dB (20 times the average) with
    probability about 50 exp(-20), or 1e-7. A tone is reported when at least
    ``min_fraction`` of the windows lock and they agree on which tone.
    """
    nw, nh = int(win_s * fs_a), int(hop_s * fs_a)
    if len(audio) < nw + nh:
        return CTCSSResult(None, 0.0, np.zeros(0), np.zeros((0, CTCSS_TONES.size)))
    w = np.hanning(nw)
    starts = range(0, len(audio) - nw, nh)
    lin = np.array([goertzel_power(audio[s0:s0 + nw] * w, CTCSS_TONES, fs_a) for s0 in starts])
    times = np.array([(s0 + nw / 2) / fs_a for s0 in starts])
    best = lin.argmax(1)
    rest = np.sort(lin, axis=1)[:, :-3].mean(1)                  # floor: every tone but the top three
    ok = db(lin.max(1)) - db(rest) > margin_db
    tone, frac = None, 0.0
    if ok.any():
        j = int(np.bincount(best[ok], minlength=CTCSS_TONES.size).argmax())
        frac = float((ok & (best == j)).mean())
        tone = float(CTCSS_TONES[j]) if frac >= min_fraction else None
    return CTCSSResult(tone, frac, times, db(lin))


def reverse_burst_time(audio, fs_a: float, tone_hz: float, min_step_deg: float = 120.0) -> float | None:
    """Time (s from the audio start) of the tone's phase reversal, or None when there is none."""
    t = np.arange(len(audio)) / fs_a
    z = audio * np.exp(-2j * np.pi * tone_hz * t)                # tone -> DC
    k = max(3, int(fs_a / 15))
    box = np.ones(k) / k
    z = np.convolve(np.convolve(z, box, "same"), box, "same")    # ~15 Hz low-pass, zero phase
    amp = np.abs(z)
    good = np.flatnonzero(amp > 0.5 * np.median(amp))
    good = good[(good > 2 * k) & (good < len(z) - 2 * k)]        # drop the filter's start-up and tail
    if good.size < 4 * k:
        return None
    lag = k
    ph = np.unwrap(np.angle(z[good]))
    step = np.abs(np.degrees(ph[lag:] - ph[:-lag]))
    j = int(np.argmax(step))
    return float(t[good[j + lag // 2]]) if step[j] > min_step_deg else None
