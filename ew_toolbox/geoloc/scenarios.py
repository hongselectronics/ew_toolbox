"""Ready-made geolocation scenes with known truth (a generic high-desert test area)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geodesy import LocalFrame
from .observables import AOA, TDOA, TDOAFDOA, LinearTrack, Stacked
from .rss import DRSS, RSS, watts_to_dbm

DEFAULT_FRAME = (35.0, -106.5, 1600.0)


@dataclass
class Scene:
    frame: LocalFrame
    problem: object
    x_true: np.ndarray
    h_m: float
    sensors_en_km: np.ndarray       # (k, 2) sensor positions for plotting
    note: str = ""


def tdoa_scene(emitter_km=(9.0, 9.0), sigma_ns: float = 30.0, correlated: bool = True,
               receivers_km=((0, 0), (18, 4), (6, 20), (-12, 10)), mast_m: float = 10.0) -> Scene:
    """Four GPS-disciplined ground receivers ~20 km apart, TOA error sigma_ns each."""
    fr = LocalFrame(*DEFAULT_FRAME)
    rk = np.asarray(receivers_km, float)
    S = fr.ground(rk[:, 0], rk[:, 1], fr.h + mast_m)
    return Scene(fr, TDOA(S, sigma_ns * 1e-9, correlated), fr.ground(*emitter_km), fr.h, rk,
                 f"{len(rk)} receivers, {sigma_ns:g} ns TOA error")


def fdoa_scene(emitter_km=(5.0, 20.0), times_s=(0.0,), f0_hz: float = 1.0e9, sigma_tdoa_ns: float = 100.0,
               sigma_fdoa_hz: float = 0.1, altitude_m: float = 8000.0) -> Scene:
    """Two aircraft at 8 km: AC0 heading north at 220 m/s, AC1 heading east at 200 m/s."""
    fr = LocalFrame(*DEFAULT_FRAME)
    h_ac = fr.h + altitude_m
    ac = [LinearTrack(fr, (-40e3, -50e3), (0.0, 220.0), h_ac), LinearTrack(fr, (35e3, -55e3), (200.0, 0.0), h_ac)]
    prob = TDOAFDOA(ac, f0_hz, times_s, sigma_tdoa_ns * 1e-9, sigma_fdoa_hz)
    starts = np.array([[a.start_en_m[0] / 1e3, a.start_en_m[1] / 1e3] for a in ac])
    return Scene(fr, prob, fr.ground(*emitter_km), fr.h, starts,
                 f"2 aircraft, {len(prob.times)} snapshot(s), {sigma_tdoa_ns:g} ns / {sigma_fdoa_hz:g} Hz")


def aoa_scene(emitter_km=(15.0, 12.0), sigma_deg: float = 2.0,
              sites_km=((0, 0), (25, 4), (8, 28)), mast_m: float = 5.0) -> Scene:
    """Three direction-finding sites with sigma_deg bearing error."""
    fr = LocalFrame(*DEFAULT_FRAME)
    sk = np.asarray(sites_km, float)
    S = fr.ground(sk[:, 0], sk[:, 1], fr.h + mast_m)
    return Scene(fr, AOA(S, np.radians(sigma_deg)), fr.ground(*emitter_km), fr.h, sk,
                 f"{len(sk)} DF sites, {sigma_deg:g} deg bearing error")


def power_scene(emitter_km=(15.0, 12.0), sigma_db: float = 6.0, exponent: float = 3.0, sigma_deg: float | None = 2.0,
                f_hz: float = 150e6, eirp_w: float | None = None, sites_km=((0, 0), (25, 4), (8, 28)),
                mast_m: float = 5.0) -> Scene:
    """Sites that measure received power, and bearings too unless ``sigma_deg`` is None.

    With ``eirp_w`` the transmitter's power is known and each site's power is a measurement
    (:class:`~ew_toolbox.geoloc.rss.RSS`); without it only the differences between sites are used
    (:class:`~ew_toolbox.geoloc.rss.DRSS`, which needs at least two sites).
    """
    fr = LocalFrame(*DEFAULT_FRAME)
    sk = np.atleast_2d(np.asarray(sites_km, float))
    S = fr.ground(sk[:, 0], sk[:, 1], fr.h + mast_m)
    power = (RSS(S, f_hz, float(watts_to_dbm(eirp_w)), sigma_db, exponent) if eirp_w is not None
             else DRSS(S, f_hz, sigma_db, exponent))
    what = f"{sigma_db:g} dB shadowing, exponent {exponent:g}" + ("" if eirp_w is None else f", {eirp_w:g} W known")
    if sigma_deg is None:
        return Scene(fr, power, fr.ground(*emitter_km), fr.h, sk, f"{len(sk)} site(s), power only, {what}")
    return Scene(fr, Stacked([AOA(S, np.radians(sigma_deg)), power]), fr.ground(*emitter_km), fr.h, sk,
                 f"{len(sk)} site(s), {sigma_deg:g} deg bearings and power, {what}")


def simulate_caf_recordings(scene: Scene, fs_hz: float = 200e3, duration_s: float = 0.5,
                            bandwidth_hz: float = 40e3, snr_db: float = 0.0, t_s: float = 0.0, rng=None):
    """Two noisy recordings of one emitter at the scene's two platforms, with the true geometric
    delay and Doppler of snapshot ``t_s``. Returns (r0, r1, tau_true_s, nu_true_hz)."""
    from .dsp import awgn, bandlimited_noise, frac_delay

    rng = np.random.default_rng(3) if rng is None else rng
    prob = scene.problem
    n = int(fs_hz * duration_s)
    k = np.arange(n)
    (s0, _), (s1, _) = (p.state(t_s) for p in prob.platforms[:2])
    from .geodesy import C
    tau = (np.linalg.norm(s1 - scene.x_true) - np.linalg.norm(s0 - scene.x_true)) / C
    fd0, fd1 = prob.doppler_hz(scene.x_true, t_s)[:2]
    src = bandlimited_noise(n, fs_hz, bandwidth_hz, rng)
    snr = 10 ** (snr_db / 10)
    r0 = src * np.exp(2j * np.pi * fd0 * k / fs_hz) + awgn(n, snr, rng)
    r1 = frac_delay(src, tau * fs_hz) * np.exp(2j * np.pi * fd1 * k / fs_hz) + awgn(n, snr, rng)
    return r0, r1, float(tau), float(fd1 - fd0)
