"""Baseband IQ synthesis of generic pulse scenarios.

For IQ work an emitter's ``freq_hz`` is an *offset from the radio's centre
frequency* (an IF), which must lie inside +/- fs/2. Pulses are CW tones with
short raised-cosine edges (to limit spectral splatter in a real DAC) and a
random starting phase. The waveform is built to be played **cyclically**: its
length is the scenario duration, and pulses that would cross the end are
dropped, so the loop point is clean.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..deinterleave.pdw import PDWs
from ..deinterleave.scenario import Emitter, Receiver, Scenario, _near_harmonic


@dataclass
class Waveform:
    iq: np.ndarray  # complex64, one period
    fs: float
    truth: PDWs  # one PDW per transmitted pulse; freq = IF offset (Hz); amp = dBFS
    scenario: Scenario

    @property
    def period_s(self) -> float:
        return self.iq.size / self.fs


def synthesize(scenario: Scenario, fs: float, peak: float = 0.7, edge_s: float = 50e-9) -> Waveform:
    """Render ``scenario`` (IF frequencies) to complex baseband at sample rate ``fs``."""
    rng = np.random.default_rng(scenario.seed)
    n = int(round(scenario.duration_s * fs))
    iq = np.zeros(n, dtype=np.complex128)
    toas, freqs, pws, amps, labels = [], [], [], [], []
    n_edge = max(1, int(round(edge_s * fs)))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n_edge + 2)[1:-1])
    for idx, em in enumerate(scenario.emitters):
        if abs(em.freq_hz) + 0.5 * em.freq_agile_hz >= 0.5 * fs:
            raise ValueError(f"{em.name}: IF {em.freq_hz / 1e6:.2f} MHz is outside +/- fs/2")
        toa, freq, pw, amp = em.generate(scenario.duration_s, rng)
        keep = toa + pw < scenario.duration_s - 1.0 / fs
        for t, f, w, a in zip(toa[keep], freq[keep], pw[keep], amp[keep]):
            i0 = int(np.ceil(t * fs))
            m = max(int(round(w * fs)), 2 * n_edge + 1)
            if i0 + m >= n:
                continue
            k = np.arange(m)
            env = np.ones(m)
            env[:n_edge] = ramp
            env[m - n_edge:] = ramp[::-1]
            tt = (i0 + k) / fs
            iq[i0:i0 + m] += 10 ** (a / 20) * env * np.exp(1j * (2 * np.pi * f * tt + rng.uniform(0, 2 * np.pi)))
            toas.append(i0 / fs)
            freqs.append(f)
            pws.append(m / fs)
            amps.append(a)
            labels.append(idx)
    pk = np.abs(iq).max() if n else 0.0
    scale = peak / pk if pk > 0 else 1.0
    iq *= scale
    amp_dbfs = np.asarray(amps) + 20 * np.log10(scale) if amps else np.zeros(0)
    truth = PDWs(np.asarray(toas), np.asarray(freqs), np.asarray(pws), amp_dbfs, np.asarray(labels, dtype=int)).sorted()
    return Waveform(iq.astype(np.complex64), fs, truth, scenario)


def random_iq_scenario(
    n_emitters: int,
    fs: float = 20e6,
    duration_s: float = 0.05,
    seed: int = 0,
    modes: tuple[str, ...] = ("constant", "jitter", "stagger"),
    if_span_frac: float = 0.8,
    min_if_hz: float = 1e6,
    min_if_spacing_hz: float = 1.2e6,
    pw_range_s: tuple[float, float] = (0.5e-6, 10e-6),
    pri_range_s: tuple[float, float] = (100e-6, 1.5e-3),
    amp_range_db: tuple[float, float] = (-10.0, 0.0),
    jitter_frac: float = 0.05,
) -> Scenario:
    """Random generic scenario with IF offsets that fit the radio's bandwidth.

    IFs avoid +/- ``min_if_hz`` around DC (where AD936x radios show LO leakage
    and DC offset) and are spaced by at least ``min_if_spacing_hz`` so the
    frequency presort can separate them.
    """
    rng = np.random.default_rng(seed)
    half = 0.5 * if_span_frac * fs
    # Slot grid: guaranteed spacing, random choice and a small dither
    slots = np.arange(-half + min_if_spacing_hz / 2, half, min_if_spacing_hz)
    slots = slots[np.abs(slots) >= min_if_hz + 0.2 * min_if_spacing_hz]
    if slots.size < n_emitters:
        raise ValueError(f"only {slots.size} IF slots fit in +/-{half / 1e6:.1f} MHz at "
                         f"{min_if_spacing_hz / 1e6:.2f} MHz spacing; reduce n_emitters or raise fs")
    pick = np.sort(rng.choice(slots, n_emitters, replace=False))
    ifs = list(pick + rng.uniform(-0.15, 0.15, n_emitters) * min_if_spacing_hz)
    rng.shuffle(ifs)
    lo, hi = pri_range_s
    emitters: list[Emitter] = []
    used: list[float] = []
    while len(emitters) < n_emitters:
        mode = modes[int(rng.integers(len(modes)))]
        base = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        if mode == "stagger":
            base = min(base, 0.8 * hi)
            pri = list(base * rng.uniform(0.7, 1.3, int(rng.integers(2, 5))))
            char = sum(pri)
        else:
            pri = [base]
            char = base
        if any(_near_harmonic(char, u) for u in used):
            continue
        used.append(char)
        emitters.append(Emitter(
            name=f"E{len(emitters) + 1}", pri_mode=mode, pri_s=pri, freq_hz=ifs[len(emitters)],
            pw_s=float(np.exp(rng.uniform(np.log(pw_range_s[0]), np.log(pw_range_s[1])))),
            amp_db=float(rng.uniform(*amp_range_db)),
            jitter_frac=jitter_frac if mode == "jitter" else 0.0,
        ))
    # Receiver block is unused for IQ (impairments come from the channel/radio);
    # band_hz records the IF span for spurious-pulse generation if ever needed.
    return Scenario(emitters, Receiver(band_hz=(-half, half)), duration_s, seed)


def simulate_channel(
    iq: np.ndarray,
    fs: float,
    n_samples: int,
    snr_db: float = 45.0,
    delay_s: float = 0.0,
    cfo_hz: float = 0.0,
    gain_db: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Cyclic playback through an idealized radio link.

    The capture begins ``delay_s`` into the cyclic waveform (mimicking unknown
    TX-to-RX latency), and adds a carrier offset, a gain and complex white
    noise. ``snr_db`` is relative to a full-scale (|x| = 1) tone, so a pulse at
    -10 dBFS sees ``snr_db - 10`` dB per-sample SNR.
    """
    rng = np.random.default_rng(seed)
    start = int(round(delay_s * fs)) % iq.size
    idx = (start + np.arange(n_samples)) % iq.size
    x = iq[idx].astype(np.complex128) * 10 ** (gain_db / 20)
    if cfo_hz:
        x *= np.exp(2j * np.pi * cfo_hz * np.arange(n_samples) / fs)
    sigma = 10 ** (-snr_db / 20) / np.sqrt(2)
    x += sigma * (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples))
    return x.astype(np.complex64)


def save_cf32(path, iq: np.ndarray) -> None:
    """Interleaved float32 I/Q (GNU Radio / SigMF ``cf32_le`` layout)."""
    np.asarray(iq, dtype=np.complex64).tofile(path)


def load_cf32(path) -> np.ndarray:
    return np.fromfile(path, dtype=np.complex64)
