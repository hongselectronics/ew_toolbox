"""From a recording to symbols: carrier, symbol rate, matched filter, timing, then the cumulant classifier.

:func:`waveform` makes a pulse-shaped test signal (root-raised-cosine, as most digital links use);
:func:`analyse` takes complex baseband samples at a known sample rate and knows nothing else about the signal:

1. **Carrier.** The centre of the occupied band, from the power spectrum (the frequencies holding the strongest
   half of the power), taken out by mixing.
2. **Symbol rate.** A pulse-shaped signal's envelope ``|x|^2`` repeats at the symbol rate, so its spectrum has a
   line there (strongest with some excess bandwidth). The line is found and refined to a fraction of a bin.
3. **Matched filter and timing.** Resampled to 8 samples a symbol (by FFT), filtered with a root-raised-cosine
   (roll-off assumed 0.35 unless given), and sampled at the phase that maximises the mean symbol power.
4. **Noise.** The power spectrum's floor outside the occupied band, if the recording has any, gives the noise
   power that the cumulants are corrected for.
5. **Classification.** A residual carrier offset is taken out from the 2nd- or 4th-power line
   (:func:`..core.derotate`), and the symbols go to :func:`..core.classify`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import core as M


def rrc_taps(sps: int, rolloff: float = 0.35, span: int = 10) -> np.ndarray:
    """Root-raised-cosine taps, ``span`` symbols long at ``sps`` samples a symbol, unit energy."""
    t = np.arange(-span * sps / 2, span * sps / 2 + 1) / sps
    b = rolloff
    h = np.empty_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-9:
            h[i] = 1 - b + 4 * b / np.pi
        elif b > 0 and abs(abs(ti) - 1 / (4 * b)) < 1e-9:
            h[i] = b / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * b)) + (1 - 2 / np.pi) * np.cos(np.pi / (4 * b)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - b)) + 4 * b * ti * np.cos(np.pi * ti * (1 + b))) / (np.pi * ti * (1 - (4 * b * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


def waveform(name: str, n_symbols: int, sps: int = 8, rolloff: float = 0.35, esn0_db: float = np.inf,
             freq_offset: float = 0.0, rng=None) -> np.ndarray:
    """A pulse-shaped burst: ``n_symbols`` of the constellation, ``sps`` samples a symbol, root-raised-cosine,
    a carrier offset in cycles a sample, and white noise at ``esn0_db`` (symbol energy over noise density)."""
    rng = np.random.default_rng(rng)
    s = M.symbols(name, n_symbols, rng=rng)
    up = np.zeros(n_symbols * sps, complex)
    up[::sps] = s
    x = np.convolve(up, rrc_taps(sps, rolloff), mode="same")         # symbol energy 1 (unit-energy taps)
    x = x * np.exp(2j * np.pi * freq_offset * np.arange(len(x)))
    if np.isfinite(esn0_db):
        n0 = 10 ** (-esn0_db / 10)
        x = x + np.sqrt(n0 / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    return x


def _psd(x, nfft: int = 1024):
    """Welch power spectrum (Hann, half overlap), fftshifted: (frequencies in cycles a sample, power per bin)."""
    n = min(nfft, len(x))
    w = np.hanning(n)
    segs = [x[i:i + n] * w for i in range(0, len(x) - n + 1, n // 2)]
    p = np.mean([np.abs(np.fft.fft(s)) ** 2 for s in segs], axis=0) / np.sum(w ** 2)
    return np.fft.fftshift(np.fft.fftfreq(n)), np.fft.fftshift(p)


def _resample(x, ratio: float) -> np.ndarray:
    """Resample by ``ratio`` (output rate over input rate) with an FFT (band-limited, circular)."""
    n = len(x)
    m = int(round(n * ratio))
    spec = np.fft.fft(x)
    out = np.zeros(m, complex)
    h = min(n, m) // 2
    out[:h] = spec[:h]
    out[-h:] = spec[-h:]
    return np.fft.ifft(out) * (m / n)


@dataclass
class Analysis:
    carrier_offset: float          # cycles a sample of the input
    symbol_rate: float             # symbols a sample of the input (multiply by the sample rate for Hz)
    noise_power: float             # per symbol sample, in the symbols' scale
    esn0_db: float
    residual_offset: float         # cycles a symbol, removed before classifying
    symbols: np.ndarray
    label: str
    cumulants: dict


def analyse(x, rolloff: float = 0.35, sps: int = 8, symbol_rate: float | None = None, names=M.NAMES) -> Analysis:
    """Blind analysis of complex baseband ``x`` (see module notes). ``symbol_rate`` in symbols a sample skips step 2."""
    x = np.asarray(x, complex)
    f, p = _psd(x)
    order = np.argsort(p)[::-1]
    top = order[: max(4, np.searchsorted(np.cumsum(p[order]) / p.sum(), 0.5))]
    fc = float(np.sum(f[top] * p[top]) / np.sum(p[top]))
    y = x * np.exp(-2j * np.pi * fc * np.arange(len(x)))
    if symbol_rate is None:
        env = np.abs(y) ** 2
        env = env - env.mean()
        nfft = 1 << int(np.ceil(np.log2(4 * len(env))))
        spec = np.abs(np.fft.rfft(env * np.hanning(len(env)), nfft))
        freqs = np.fft.rfftfreq(nfft)
        band = (freqs > 1 / 64) & (freqs < 0.5)
        i = int(np.argmax(np.where(band, spec, 0)))
        a, b, c = spec[i - 1], spec[i], spec[i + 1]
        delta = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        symbol_rate = float((i + delta) / nfft)
    z = _resample(y, sps * symbol_rate)
    mf = np.convolve(z, rrc_taps(sps, rolloff), mode="same")
    phase = int(np.argmax([np.mean(np.abs(mf[k::sps]) ** 2) for k in range(sps)]))
    sym = mf[phase::sps][10:-10]
    # noise: the PSD floor outside the occupied band, scaled to the symbol samples
    occupied = np.abs(f - fc) < 0.5 * symbol_rate * (1 + rolloff) * 1.15
    noise_per_bin = float(np.median(p[~occupied])) if np.sum(~occupied) > 16 else 0.0
    # the PSD is per input sample; resampling to sps * rate samples a symbol and a unit-energy matched filter leave
    # white noise of variance sigma^2 at sps * rate times that (checked in the tests)
    noise_sym = noise_per_bin * sps * symbol_rate
    sig = max(np.mean(np.abs(sym) ** 2) - noise_sym, 1e-12)
    derot, resid = M.derotate(sym)
    label = M.classify(derot, noise_sym, names)
    return Analysis(fc, symbol_rate, noise_sym, 10 * np.log10(sig / max(noise_sym, 1e-30)), resid, derot, label,
                    M.cumulants(derot, noise_sym))
