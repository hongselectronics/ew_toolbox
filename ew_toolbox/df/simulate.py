"""Multichannel samples for a direction-finding array: sources, reflections, noise and channel errors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .arrays import Array


@dataclass
class Source:
    """A transmitter at azimuth ``az_deg`` (and elevation ``el_deg``) with ``snr_db`` per element per sample.

    ``echo_of`` makes this arrival a copy of another source's signal (a reflection: same waveform, so
    coherent with it), with relative amplitude and phase set by ``snr_db`` and ``phase_deg``.
    """

    az_deg: float
    snr_db: float = 20.0
    el_deg: float = 0.0
    echo_of: int | None = None
    phase_deg: float = 0.0


def snapshots(array: Array, freq_hz: float, sources, samples: int = 1024, gains=None, seed: int = 0,
              signal: str = "gaussian") -> np.ndarray:
    """Complex samples (channels, samples) with unit-power noise in every channel.

    ``signal`` is ``"gaussian"`` (noise-like, as most communications look over a short block) or
    ``"tone"``. ``gains`` (one complex value per channel) are receiver gain and phase errors applied
    after the antennas, as an uncalibrated multichannel receiver has.
    """
    rng = np.random.default_rng(seed)
    m = array.size
    noise = (rng.standard_normal((m, samples)) + 1j * rng.standard_normal((m, samples))) / np.sqrt(2)
    x = noise
    waves = []
    for s in sources:
        amp = 10 ** (s.snr_db / 20)
        if s.echo_of is None:
            if signal == "tone":
                w = np.exp(1j * (0.05 * np.arange(samples) + rng.uniform(0, 2 * np.pi)))
            else:
                w = (rng.standard_normal(samples) + 1j * rng.standard_normal(samples)) / np.sqrt(2)
        else:
            base = waves[s.echo_of] / np.sqrt(np.mean(np.abs(waves[s.echo_of]) ** 2))
            w = base * np.exp(1j * np.radians(s.phase_deg))
        waves.append(amp * w)
        a = array.steering(np.radians(s.az_deg), freq_hz, np.radians(s.el_deg))
        x = x + np.outer(a, amp * w)
    if gains is not None:
        x = np.asarray(gains, complex)[:, None] * x
    return x


def random_gains(channels: int, gain_db: float = 1.0, phase_deg: float = 30.0, seed: int = 1) -> np.ndarray:
    """Uncalibrated channels: gains spread ``gain_db`` (standard deviation) and phases uniform in +-``phase_deg``."""
    rng = np.random.default_rng(seed)
    g = 10 ** (gain_db * rng.standard_normal(channels) / 20) * np.exp(1j * np.radians(rng.uniform(-phase_deg, phase_deg, channels)))
    return g / g[0]
