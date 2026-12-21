"""Simulated one-way receive spectra for the browser replay."""

from __future__ import annotations

import base64

import numpy as np

from ..geoloc.rss import path_loss_db
from ..satcom.rain import specific_attenuation
from ..sea import rays as sea_rays
from ..terrain import clearance

BINS = 256
FLOOR = -80
REFERENCE_DB = 120.0  # loss at which an on-axis, bin-centered signal reads 0 dB
STEPS_PER_DB = 3
MAST_M = 25.0
SEA_WIND_MS = 5.0     # sea state for the reflection off the water (wave height 0.13 m)


def _sea_db(d_km, z_m, h1_m, h2_m, frequency_hz):
    """Loss (dB; negative is a gain) from the reflection off the sea, when the reflection point is on water.

    Two rays over a curved, rough sea (:mod:`ew_toolbox.sea.rays`): the direct and reflected waves add
    or cancel as the path difference changes, so a receiver flying out from an emitter on the water
    sees the signal fade in and out. Zero when the reflection point falls on land or there is none.
    """
    distance_m = float(d_km[-1]) * 1000
    if distance_m <= 0:
        return 0.0
    path = sea_rays.SeaPath(frequency_hz, h1_m, h2_m, wind_ms=SEA_WIND_MS)
    geo = sea_rays.geometry(distance_m, h1_m, h2_m)
    if not bool(geo.visible):
        return 0.0
    if np.interp(float(geo.d1) / 1000, d_km, z_m) > 0.5:          # the reflection point is on land
        return 0.0
    k = 2 * np.pi * frequency_hz / sea_rays.C
    field = 1 + complex(np.ravel(path.reflection(geo))[0]) * np.exp(-1j * k * float(geo.delta))
    return float(-20 * np.log10(max(abs(field), 1e-3)))


def _profile(chart, heights, tx, rx):
    """Bilinear samples of the same north-up pixel centers used by the viewer, with water at sea level."""
    distance = np.linalg.norm(rx - tx)
    d = np.linspace(0, distance, max(3, int(np.ceil(2 * distance / chart.step)) + 1))
    e, n = np.linspace(tx, rx, len(d)).T
    x = (e - chart.e0) / chart.step - 0.5
    y = (chart.n1 - n) / chart.step - 0.5
    h, w = heights.shape
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    i, j = x.astype(int), y.astype(int)
    fx, fy = x - i, y - j

    def row(k):
        return heights[k, i] * (1 - fx) + heights[k, np.minimum(i + 1, w - 1)] * fx

    return d, np.maximum(0, row(j) * (1 - fy) + row(np.minimum(j + 1, h - 1)) * fy)


def _path(chart, heights, tx, rx, altitude_m, frequency_hz):
    """Tracks are east/north km. Receiver altitude is absolute, transmitter mast is above local ground."""
    tx, rx = np.broadcast_arrays(np.asarray(tx, float), np.asarray(rx, float))
    ground = np.zeros(len(tx))
    altitude = np.full(len(tx), altitude_m, dtype=float)
    terrain = np.zeros(len(tx))
    sea = np.zeros(len(tx))
    if heights is not None:
        for k, (a, b) in enumerate(zip(tx, rx)):
            d, z = _profile(chart, heights, a, b)
            ground[k] = z[0]
            altitude[k] = max(altitude_m, z[-1])
            if d[-1] > 0:
                terrain[k] = clearance(d, z, MAST_M, altitude[k] - z[-1], frequency_hz / 1e6).loss_db
                if terrain[k] < 3.0:                                # the sea's reflection only on a clear path
                    sea[k] = _sea_db(d, z, ground[k] + MAST_M, altitude[k], frequency_hz)
    start = chart.frame.ground(*tx.T, ground + MAST_M)
    end = chart.frame.ground(*rx.T, altitude)
    distance = np.maximum(1, np.linalg.norm(end - start, axis=-1))
    fspl = path_loss_db(distance, frequency_hz)
    path = dict(km=np.round(distance / 1000, 3).tolist(), fspl_db=np.round(fspl, 3).tolist(),
                terrain_db=np.round(terrain, 3).tolist(), sea_db=np.round(sea, 3).tolist())
    # A selectable 10 km rain cell. Do not extrapolate P.838 below 1 GHz.
    if 1e9 <= frequency_hz <= 1e12:
        rain = specific_attenuation(25, frequency_hz / 1e9) * np.minimum(distance / 1000, 10)
        path["rain_db"] = np.round(rain, 4).tolist()
    return path


def _db(x, reference):
    amplitude = np.abs(np.fft.fftshift(np.fft.fft(x, BINS, axis=-1), axes=-1)) / reference
    return 20 * np.log10(np.maximum(amplitude, 1e-6))


def tone_spectrum(model, truth, duration, seed, chart, heights, site):
    """One Hann FFT per second. Apply propagation to voltage before adding local receiver noise."""
    times = np.arange(int(duration) + 1)
    offsets = np.array([model.doppler_hz(truth, t) for t in times]).T
    span = max(200, 200 * int(np.ceil(np.max(np.abs(offsets)) * 1.25 / 100)))
    window = np.hanning(BINS)
    tone = np.exp(2j * np.pi * offsets[..., None] * np.arange(BINS) / span)
    rng = np.random.default_rng(seed)
    noise = (rng.normal(size=tone.shape) + 1j * rng.normal(size=tone.shape)) * (0.012 / np.sqrt(2))
    paths = []
    for platform in model.platforms:
        track = (platform.start_en_m + np.outer(times, platform.velocity_en_ms)) / 1000
        paths.append(_path(chart, heights, site, track, platform.h_m, model.f0))

    def encode(wet):
        loss = (np.array([p["fspl_db"] for p in paths]) + np.array([p["terrain_db"] for p in paths])
                + np.array([p["sea_db"] for p in paths]))
        if wet:
            loss += np.array([p["rain_db"] for p in paths])
        voltage = 10 ** ((REFERENCE_DB - loss) / 20)
        level = _db((tone * voltage[..., None] + noise) * window, window.sum())
        pixels = np.rint((np.clip(level, FLOOR, 0) - FLOOR) * STEPS_PER_DB).astype(np.uint8)
        return [base64.b64encode(rows.tobytes()).decode("ascii") for rows in pixels]

    spec = dict(span_hz=span, bins=BINS, floor_db=FLOOR, step_s=1, steps_per_db=STEPS_PER_DB,
                receivers=encode(False), paths=paths, reference_db=REFERENCE_DB, terrain=heights is not None)
    if "rain_db" in paths[0]:
        spec["wet_receivers"] = encode(True)
    return spec


def pulse_spectrum(emitter, phase, start, velocity, sites, duration, chart, heights, receiver_height_m):
    """Single-pulse envelope and antenna gain. The viewer combines them with each one-way path."""
    span = 20_000_000
    width = round(emitter.pw_s * span)
    shape = _db(np.ones(width), width)
    # Sample the antenna pattern at 1 ms so a narrow sweep between display ticks is retained.
    t = np.arange(int(duration * 10 + 1e-9) * 100 + 1) / 1000
    e, n = (pos + t * v / 1000 for pos, v in zip(start, velocity))
    track = np.column_stack((e[::100], n[::100]))
    gains, paths = [], []
    for east, north in sites:
        bearing = np.degrees(np.arctan2(east - e, north - n))
        gain = emitter.scan_gain_db(t, bearing, phase)
        peak = np.r_[gain[0], gain[1:].reshape(-1, 100).max(axis=1)]
        gains.append(np.round(peak, 1).tolist())
        paths.append(_path(chart, heights, track, (east, north), receiver_height_m, emitter.freq_hz))
    return dict(span_hz=span, bins=BINS, floor_db=FLOOR, step_s=0.1, pulse_us=round(emitter.pw_s * 1e6, 4),
                pulse_db=np.round(shape, 2).tolist(), gain_db=gains, paths=paths, reference_db=REFERENCE_DB,
                terrain=heights is not None)
