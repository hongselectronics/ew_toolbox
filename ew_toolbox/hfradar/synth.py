"""HF radar signals as a receiver hears them, for testing the analyser: swept pulses (FMOP), continuous sweeps (FMCW),
interrupted sweeps, plain and coded pulses, passed through several ionospheric paths with their own delay, strength,
Doppler and slow wander, plus noise and a receiver clock that is slightly off.

Everything is complex baseband at the receiver's tuning. The numbers in the presets are the published ones of the
radar list (``radars.json``); the paths and the noise are made up.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

C = 299_792_458.0


@dataclass
class Waveform:
    """One radar's transmission. ``kind``: "fmop" (a chirp in each pulse), "fmcw" (a sawtooth sweep that fills the
    period), "pulse" (plain pulses), "coded" (phase-coded pulses). ``sweep_hz`` is the swept width (FMOP and FMCW),
    negative for a downward sweep; ``gate_hz`` and ``gate_duty`` switch an FMCW sweep on and off quickly, as the ocean
    radars that share one antenna do."""

    kind: str
    rate_hz: float
    pulse_s: float
    sweep_hz: float = 0.0
    chip_s: float = 0.0
    gate_hz: float = 0.0
    gate_duty: float = 0.5
    burst_s: float = 0.0               # on for this long, then off for burst_gap_s (0: always on)
    burst_gap_s: float = 0.0

    @property
    def period_s(self) -> float:
        return 1.0 / self.rate_hz

    @property
    def sweep_rate(self) -> float:
        """Hz per second while sweeping."""
        return self.sweep_hz / self.pulse_s if self.kind in ("fmop", "fmcw") else 0.0


def preset(name: str) -> Waveform:
    """Waveforms with the published rate, width and modulation of a few radar types (see ``radars.json``)."""
    p = {
        "fmop40": Waveform("fmop", 40.0, 3.8e-3, 13.4e3),             # swept pulses, 40 a second, about 14 kHz
        "fmcw50": Waveform("fmcw", 50.0, 20e-3, 20e3),                 # continuous sweep, 50 a second, 20 kHz
        "fmcw25": Waveform("fmcw", 25.0, 40e-3, 20e3),
        "ocean2": Waveform("fmcw", 2.0, 0.5, -90e3, gate_hz=1028.0, gate_duty=0.49),   # slow sweep, gated
        "pulse122": Waveform("pulse", 122.1, 0.31e-3),
        "coded122": Waveform("coded", 122.16, 2.7e-3, chip_s=0.25e-3),
        "fmcw7burst": Waveform("fmcw", 7.0, 1 / 7.0, 10e3, burst_s=9.0, burst_gap_s=3.0),
    }
    return p[name]


@dataclass
class Path:
    """One way the signal arrives: extra delay after the first path, strength relative to the strongest, Doppler, and
    a slow random wander of its delay (seconds rms over the recording)."""

    delay_s: float = 0.0
    gain_db: float = 0.0
    doppler_hz: float = 0.0
    wander_s: float = 0.0


@dataclass
class Scene:
    waveform: Waveform
    paths: list = field(default_factory=lambda: [Path()])
    offset_hz: float = 0.0             # centre of the signal from the tuning
    snr_db: float = 10.0               # in the swept (or occupied) bandwidth
    clock_ppm: float = 0.0             # receiver clock error: every time the receiver sees is stretched by this
    start_s: float = 0.0               # where in the radar's period the recording starts


def _one_period(w: Waveform, t: np.ndarray) -> np.ndarray:
    """The transmitted complex envelope at times ``t`` within the period (0 <= t < period), centred on 0 Hz."""
    on = t < w.pulse_s
    out = np.zeros(t.shape, complex)
    if w.kind in ("fmop", "fmcw"):
        k = w.sweep_hz / w.pulse_s
        ph = 2 * np.pi * (-w.sweep_hz / 2 * t + 0.5 * k * t * t)
        out[on] = np.exp(1j * ph[on])
        if w.gate_hz:
            out *= ((t * w.gate_hz) % 1.0) < w.gate_duty
    elif w.kind == "pulse":
        out[on] = 1.0
    elif w.kind == "coded":
        n = max(1, int(round(w.pulse_s / w.chip_s)))
        code = np.where(np.random.default_rng(7).random(n) < 0.5, -1.0, 1.0)
        idx = np.minimum((t / w.chip_s).astype(int), n - 1)
        out[on] = code[idx[on]]
    else:
        raise ValueError(f"unknown waveform kind {w.kind!r}")
    return out


def transmitted(w: Waveform, t: np.ndarray) -> np.ndarray:
    """The transmitted envelope at absolute times ``t`` (seconds), periods continuing in phase."""
    x = _one_period(w, np.mod(t, w.period_s))
    if w.burst_s:
        x = x * (np.mod(t, w.burst_s + w.burst_gap_s) < w.burst_s)
    return x


def received(scene: Scene, fs: float, seconds: float, seed: int = 0) -> np.ndarray:
    """What the receiver records: the sum of the paths, shifted to ``offset_hz``, with complex noise at ``snr_db``."""
    rng = np.random.default_rng(seed)
    n = int(round(fs * seconds))
    t_rx = np.arange(n) / fs * (1 + scene.clock_ppm * 1e-6) + scene.start_s
    w = scene.waveform
    y = np.zeros(n, complex)
    for p in scene.paths:
        wander = 0.0
        if p.wander_s:                                           # a smooth random walk of the path's delay
            knots = rng.standard_normal(int(seconds) + 3).cumsum()
            knots = (knots - knots.mean()) / (knots.std() + 1e-12) * p.wander_s
            wander = np.interp(t_rx - scene.start_s, np.arange(knots.size) - 1.0, knots)
        tau = p.delay_s + wander
        s = transmitted(w, t_rx - tau)
        phase = 2 * np.pi * p.doppler_hz * t_rx + rng.uniform(0, 2 * np.pi)
        y += 10 ** (p.gain_db / 20) * s * np.exp(1j * phase)
    y *= np.exp(2j * np.pi * scene.offset_hz * np.arange(n) / fs)
    occupied = abs(w.sweep_hz) if w.kind in ("fmop", "fmcw") else (2 / w.chip_s if w.kind == "coded" else 2 / w.pulse_s)
    duty = min(1.0, w.pulse_s * w.rate_hz) * (w.gate_duty if w.gate_hz else 1.0)
    noise_psd = duty / (occupied * 10 ** (scene.snr_db / 10))   # signal power 1 while on, spread over its width
    sigma = np.sqrt(noise_psd * fs / 2)
    return (y + sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)


def band(scenes: list, fs: float, seconds: float, seed: int = 0) -> np.ndarray:
    """Several radars in one recording: each scene's ``offset_hz`` places it in the band; noise is added once, at the
    level the first scene's ``snr_db`` asks for (the others are scaled to their own SNR against that noise)."""
    rng = np.random.default_rng(seed)
    first = scenes[0]
    total = received(first, fs, seconds, seed=int(rng.integers(1 << 30)))
    w0 = first.waveform
    occ0 = abs(w0.sweep_hz) if w0.kind in ("fmop", "fmcw") else 2 / max(w0.pulse_s, 1e-6)
    noise_psd = min(1.0, w0.pulse_s * w0.rate_hz) / (occ0 * 10 ** (first.snr_db / 10))
    for sc in scenes[1:]:
        quiet = Scene(sc.waveform, sc.paths, sc.offset_hz, 200.0, sc.clock_ppm, sc.start_s)
        s = received(quiet, fs, seconds, seed=int(rng.integers(1 << 30)))
        w = sc.waveform
        occ = abs(w.sweep_hz) if w.kind in ("fmop", "fmcw") else (2 / w.chip_s if w.kind == "coded" else 2 / w.pulse_s)
        duty = min(1.0, w.pulse_s * w.rate_hz) * (w.gate_duty if w.gate_hz else 1.0)
        want = 10 ** (sc.snr_db / 10) * noise_psd * occ / duty             # power while on, for that SNR
        total += np.sqrt(want) * s
    return total.astype(np.complex64)
