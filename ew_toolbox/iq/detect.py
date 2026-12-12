"""Wideband pulse detector: complex baseband IQ in, PDWs out.

Processing chain (a simple, explainable ESM front end):

1. Optional DC block (subtract a slow moving average) to remove the LO
   leakage / DC offset that AD936x radios show at 0 Hz.
2. Instantaneous power, smoothed over ``smooth_s``.
3. Noise floor from a low percentile of the smoothed power, scaled to the
   mean noise power (calibrated once per smoothing length by Monte Carlo), so
   it stays valid even when pulses occupy most of the record. Detection when power exceeds the floor by ``threshold_db``, with
   ``hysteresis_db`` for the falling edge; gaps shorter than ``merge_gap_s``
   are bridged.
4. Per pulse: TOA and PW at the -6 dB (half-voltage) points with linear
   interpolation; carrier from the mean phase increment over the pulse's flat
   top; amplitude as mean flat-top power in dBFS.

Pulses that overlap in time at different frequencies come out as one merged
pulse, the same "pulse-on-pulse" loss a single wideband ESM channel has.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..deinterleave.pdw import PDWs


@dataclass
class DetectorConfig:
    threshold_db: float = 10.0
    hysteresis_db: float = 3.0
    smooth_s: float = 0.2e-6
    merge_gap_s: float = 0.2e-6
    min_pw_s: float = 0.2e-6
    dc_block_s: float | None = 20e-6  # None disables
    floor_percentile: float = 10.0
    flat_top_frac: float = 0.6  # centre fraction of the pulse used for freq/amp


@dataclass
class DetectionInfo:
    noise_floor_dbfs: float
    peak_dbfs: float
    n_pulses: int


def _moving_average(x: np.ndarray, m: int) -> np.ndarray:
    if m <= 1:
        return x
    c = np.cumsum(np.concatenate([[0.0], x]))
    out = (c[m:] - c[:-m]) / m
    pad_l = (m - 1) // 2
    return np.concatenate([np.full(pad_l, out[0]), out, np.full(x.size - out.size - pad_l, out[-1])])


def detect_pulses(iq: np.ndarray, fs: float, cfg: DetectorConfig | None = None) -> tuple[PDWs, DetectionInfo]:
    cfg = cfg or DetectorConfig()
    x = np.asarray(iq, dtype=np.complex128)
    if x.size == 0:
        return PDWs.empty(), DetectionInfo(-np.inf, -np.inf, 0)
    if cfg.dc_block_s:
        m = max(3, int(round(cfg.dc_block_s * fs)))
        x = x - (_moving_average(x.real, m) + 1j * _moving_average(x.imag, m))
    p_raw = x.real ** 2 + x.imag ** 2
    p = _moving_average(p_raw, max(1, int(round(cfg.smooth_s * fs))))
    m_s = max(1, int(round(cfg.smooth_s * fs)))
    floor = float(np.percentile(p, cfg.floor_percentile)) / _noise_quantile(m_s, cfg.floor_percentile)
    floor = floor or 1e-20
    on = p > floor * 10 ** (cfg.threshold_db / 10)
    hold = p > floor * 10 ** ((cfg.threshold_db - cfg.hysteresis_db) / 10)
    starts = np.nonzero(on & ~np.concatenate([[False], on[:-1]]))[0]
    # Extend each detection while above the hysteresis level
    segments = []
    i_prev_end = -1
    not_hold = np.nonzero(~hold)[0]
    for s in starts:
        if s <= i_prev_end:
            continue
        a = s
        while a > 0 and hold[a - 1]:
            a -= 1
        j = np.searchsorted(not_hold, s)
        b = int(not_hold[j]) if j < not_hold.size else x.size
        segments.append([a, b])
        i_prev_end = b
    gap = int(round(cfg.merge_gap_s * fs))
    merged: list[list[int]] = []
    for a, b in segments:
        if merged and a - merged[-1][1] <= gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    toa, freq, pw, amp = [], [], [], []
    for a, b in merged:
        seg = p[a:b]
        half = seg.max() / 4.0  # -6 dB power = half voltage
        above = np.nonzero(seg >= half)[0]
        i0, i1 = a + above[0], a + above[-1]
        t0 = _cross(p, i0, half, rising=True)
        t1 = _cross(p, i1, half, rising=False)
        width = (t1 - t0) / fs
        if width < cfg.min_pw_s:
            continue
        n = i1 - i0 + 1
        c0 = i0 + int(n * (1 - cfg.flat_top_frac) / 2)
        c1 = max(c0 + 2, i1 - int(n * (1 - cfg.flat_top_frac) / 2))
        z = x[c0 + 1:c1] * np.conj(x[c0:c1 - 1])
        toa.append(t0 / fs)
        pw.append(width)
        freq.append(float(np.angle(z.sum())) * fs / (2 * np.pi) if z.size else 0.0)
        amp.append(10 * np.log10(max(float(p_raw[c0:c1].mean()), 1e-20)))
    pdws = PDWs(np.asarray(toa), np.asarray(freq), np.asarray(pw), np.asarray(amp))
    info = DetectionInfo(10 * np.log10(floor), 10 * np.log10(max(float(p_raw.max()), 1e-20)), len(pdws))
    return pdws, info


def _cross(p: np.ndarray, i: int, level: float, rising: bool) -> float:
    """Sub-sample index where ``p`` crosses ``level`` next to sample ``i``."""
    j = i - 1 if rising else i + 1
    if j < 0 or j >= p.size:
        return float(i)
    lo, hi = (p[j], p[i]) if rising else (p[i], p[j])
    if hi == lo:
        return float(i)
    frac = (level - lo) / (hi - lo)
    return (j + frac) if rising else (i + frac)


_QUANTILE_CACHE: dict[tuple[int, float], float] = {}


def _noise_quantile(m: int, pct: float) -> float:
    """Percentile of m-sample-averaged unit-power complex noise power."""
    key = (m, pct)
    if key not in _QUANTILE_CACHE:
        rng = np.random.default_rng(12345)
        n = 400_000
        z = rng.standard_normal(n) ** 2 + rng.standard_normal(n) ** 2
        z = _moving_average(z / 2.0, m)[m:-m]
        _QUANTILE_CACHE[key] = float(np.percentile(z, pct))
    return _QUANTILE_CACHE[key]
