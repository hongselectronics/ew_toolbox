"""Replay spectra for the browser, referenced to a unit tone or a pulse on boresight."""

from __future__ import annotations

import base64

import numpy as np

BINS = 256
FLOOR = -70


def _db(x, reference):
    amplitude = np.abs(np.fft.fftshift(np.fft.fft(x, BINS, axis=-1), axes=-1)) / reference
    return 20 * np.log10(np.maximum(amplitude, 1e-6))


def tone_spectrum(model, truth, duration, seed):
    """Each receiver hears a synthetic carrier at its own Doppler. One Hann FFT per scene second."""
    offsets = np.array([model.doppler_hz(truth, t) for t in range(int(duration) + 1)]).T
    span = max(200, 200 * int(np.ceil(np.max(np.abs(offsets)) * 1.25 / 100)))
    window = np.hanning(BINS)
    tone = np.exp(2j * np.pi * offsets[..., None] * np.arange(BINS) / span)
    rng = np.random.default_rng(seed)
    noise = (rng.normal(size=tone.shape) + 1j * rng.normal(size=tone.shape)) * (0.03 / np.sqrt(2))
    level = _db((tone + noise) * window, window.sum())
    # One byte per bin, shifted so that zero means the bottom of the display.
    pixels = (np.rint(np.clip(level, FLOOR, 0)) - FLOOR).astype(np.uint8)
    return dict(span_hz=span, bins=BINS, floor_db=FLOOR, step_s=1,
                receivers=[base64.b64encode(rows.tobytes()).decode("ascii") for rows in pixels])


def pulse_spectrum(emitter, phase, start, velocity, sites, duration):
    """Single rectangular pulse FFT, scaled by the strongest antenna gain in each preceding 100 ms."""
    span = 20_000_000
    width = round(emitter.pw_s * span)
    shape = _db(np.ones(width), width)
    # Sample the antenna pattern at 1 ms so a narrow sweep between display ticks is retained.
    t = np.arange(int(duration * 10 + 1e-9) * 100 + 1) / 1000
    e, n = (pos + t * v / 1000 for pos, v in zip(start, velocity))
    gains = []
    for east, north in sites:
        bearing = np.degrees(np.arctan2(east - e, north - n))
        gain = emitter.scan_gain_db(t, bearing, phase)
        peak = np.r_[gain[0], gain[1:].reshape(-1, 100).max(axis=1)]
        gains.append(np.round(peak, 1).tolist())
    return dict(span_hz=span, bins=BINS, floor_db=FLOOR, step_s=0.1, pulse_us=round(emitter.pw_s * 1e6, 4),
                pulse_db=np.round(shape, 2).tolist(), gain_db=gains)
