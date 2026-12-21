"""Recorded multichannel IQ for the estimators: NumPy arrays, or one raw RTL-SDR file per channel.

These read what a coherent receiver saved; they do not talk to the receiver. A KrakenSDR's five
channels, a USRP B210's two, or any other phase-coherent set can be recorded with its own software and
read here. Calibration (the channels' gain and phase differences) is the recording's business: record
a source at a known bearing too and pass it to :func:`ew_toolbox.df.estimate.calibrate`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_npy(path, channels: int | None = None) -> np.ndarray:
    """A complex array saved with ``numpy.save``, shaped (channels, samples) or (samples, channels)."""
    x = np.load(path, allow_pickle=False)
    if not np.iscomplexobj(x):
        raise ValueError(f"{path}: expected complex samples, found {x.dtype}")
    if x.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D array (channels, samples), found shape {x.shape}")
    if channels is not None and x.shape[0] != channels and x.shape[1] == channels:
        x = x.T
    elif channels is None and x.shape[0] > x.shape[1]:
        x = x.T
    return x.astype(np.complex64)


def load_rtl_u8(paths, samples: int | None = None, offset: int = 0) -> np.ndarray:
    """Raw RTL-SDR files, one per channel: interleaved unsigned 8-bit I and Q, centred on 127.5.

    All files must start at the same instant (a coherent receiver writes them so). ``offset`` and
    ``samples`` count complex samples.
    """
    out = []
    for p in paths:
        raw = np.fromfile(Path(p), dtype=np.uint8, count=-1 if samples is None else 2 * samples, offset=2 * offset)
        raw = raw[: len(raw) // 2 * 2].astype(np.float32)
        out.append(((raw[0::2] - 127.5) + 1j * (raw[1::2] - 127.5)) / 127.5)
    n = min(len(c) for c in out)
    return np.stack([c[:n] for c in out]).astype(np.complex64)


def save_rtl_u8(x, prefix) -> list:
    """Write (channels, samples) as raw RTL-SDR files ``<prefix>_ch<k>.bin``, clipped to 8 bits (for tests)."""
    paths = []
    for k, c in enumerate(np.asarray(x)):
        q = np.empty(2 * len(c), np.float64)
        q[0::2], q[1::2] = c.real, c.imag
        u8 = np.clip(np.round(q * 127.5 + 127.5), 0, 255).astype(np.uint8)
        path = Path(f"{prefix}_ch{k}.bin")
        u8.tofile(path)
        paths.append(path)
    return paths
