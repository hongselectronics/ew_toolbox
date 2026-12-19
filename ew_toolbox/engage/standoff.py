"""Standing off: noise that hides range but not bearing, a repeater that walks a range tracker away, and decoys that pass for aircraft.

The pieces a jamming aircraft uses when it stays outside a radar's weapons instead of flying past them,
and what the radar's side can do about each. All of it is the open textbook treatment, with notional numbers.
"""

from __future__ import annotations

import numpy as np

from .model import Jammer, Radar, albersheim_snr_db

G0 = 9.80665
LIGHT = 299_792_458.0


def reach_km(radar: Radar, rcs_m2: float, pd: float = 0.5) -> float:
    """Range at which one scan detects a target of ``rcs_m2`` with probability ``pd``."""
    return float(radar.detect_km * 10 ** ((radar.snr_ref_db + 10 * np.log10(rcs_m2) - float(albersheim_snr_db(pd, radar.pfa))) / 40))


def noise_over_noise_db(radar: Radar, jammer: Jammer, jammer_km: float, bandwidth_hz: float, sidelobe_db: float = 0.0) -> float:
    """A noise jammer's power over the radar's own noise, from ``jammer_km`` away: through the main beam, or through sidelobes ``sidelobe_db`` down."""
    return float(jammer.js_db(radar, jammer_km, 1.0, bandwidth_hz) + radar.snr_db(jammer_km, 1.0) - sidelobe_db)


def reach_under_noise_km(radar: Radar, rcs_m2: float, jn_db: float, pd: float = 0.5) -> float:
    """The reach when noise ``jn_db`` over the receiver's own is added: it falls as the fourth root."""
    return reach_km(radar, rcs_m2, pd) * (1.0 + 10 ** (jn_db / 10.0)) ** -0.25


def burn_through_km(radar: Radar, jammer: Jammer, rcs_m2: float, bandwidth_hz: float, pd: float = 0.5) -> float:
    """Inside this range the radar sees the aircraft that carries the jammer through its own noise.

    The jamming falls as the square of the range and the echo as the fourth power, so the two cross:
    ``R^4 (1 + c / R^2) = reach^4`` with ``c`` the jamming over noise from 1 km.
    """
    c = 10 ** (noise_over_noise_db(radar, jammer, 1.0, bandwidth_hz) / 10.0)
    return float(np.sqrt((-c + np.sqrt(c * c + 4 * reach_km(radar, rcs_m2, pd) ** 4)) / 2))


def bearing_fix(sites_km, bearings_deg, sigma_deg: float):
    """Where compass bearings from several sites cross, by weighted least squares.

    Returns the point (east, north), the 95 % ellipse's semi-axes in km, and the compass bearing of its long axis.
    A jammed radar still knows which way its noise comes from; two or more of them get the range back this way.
    """
    s, th = np.atleast_2d(np.asarray(sites_km, float)), np.radians(np.asarray(bearings_deg, float))
    a = np.c_[np.cos(th), -np.sin(th)]                                    # each bearing is a line through its site
    b = np.sum(a * s, axis=1)
    p = np.linalg.lstsq(a, b, rcond=None)[0]
    for _ in range(3):                                                    # a bearing error of sigma is r sigma across the line
        w = 1.0 / (np.maximum(np.linalg.norm(p - s, axis=1), 1e-6) * np.radians(sigma_deg))
        p = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)[0]
    val, vec = np.linalg.eigh(np.linalg.inv((a * w[:, None]).T @ (a * w[:, None])))
    k = np.sqrt(5.991)
    return p, float(k * np.sqrt(val[1])), float(k * np.sqrt(val[0])), float(np.degrees(np.arctan2(vec[0, 1], vec[1, 1])) % 180.0)


def range_gate_pull_off(js_db: float = 10.0, accel_g: float = 2.0, dwell_s: float = 2.0, walk_s: float = 20.0, gate_m: float = 300.0,
                        after_s: float = 6.0, leading_edge: bool = False, noise_m: float = 6.0, coast_s: float = 2.0, dt: float = 0.05, seed: int = 0) -> dict:
    """A range tracker with a repeater on its target.

    The repeater first answers on top of the echo, ``js_db`` stronger, for ``dwell_s``. Then it answers later
    and later, so that its copy moves out at ``accel_g``, for ``walk_s``; then it stops. The tracker is an
    alpha-beta filter on what it finds in a gate ``gate_m`` wide: the power-weighted middle of the returns,
    or, with ``leading_edge``, the nearest one. A repeater can only answer late, so its copy is never nearer
    than the echo. Ranges are relative to the target. Returns the time, the copy's offset (NaN when it is
    silent), the gate's place (NaN once the track is lost), how far the gate was pulled and when it was lost.
    """
    rng = np.random.default_rng(seed)
    n = int(round((dwell_s + walk_s + after_s) / dt))
    t = np.arange(n) * dt
    on = t < dwell_s + walk_s
    offset = np.where(t < dwell_s, 0.0, 0.5 * accel_g * G0 * (t - dwell_s) ** 2)
    j, alpha, beta = 10 ** (js_db / 10.0), 0.35, 0.06
    gate, g, v, coast, lost = np.full(n, np.nan), 0.0, 0.0, 0.0, None
    for k in range(n):
        pred = g + v * dt
        inside = [(x, p) for x, p in ((0.0, 1.0), (offset[k], j if on[k] else 0.0)) if p > 0 and abs(x - pred) <= gate_m / 2]
        if not inside:                                                    # nothing in the gate: coast on, and give up after a while
            coast, g = coast + dt, pred
            if coast > coast_s:
                lost = float(t[k])
                break
        else:
            z = (min(x for x, _ in inside) if leading_edge else sum(x * p for x, p in inside) / sum(p for _, p in inside)) + noise_m * rng.standard_normal()
            coast, g, v = 0.0, pred + alpha * (z - pred), v + beta * (z - pred) / dt
        gate[k] = g
    last = int(np.searchsorted(t, dwell_s + walk_s)) - 1
    return {"t": t, "offset_m": np.where(on, offset, np.nan), "gate_m": gate, "pulled_m": float(gate[last]) if np.isfinite(gate[last]) else float(np.nanmax(gate)),
            "lost_s": lost, "worst_m": float(np.nanmax(np.abs(gate)))}


def repeater_gain_db(rcs_m2: float, freq_hz: float) -> float:
    """Gain, antenna to antenna, that makes a repeater look like a target of ``rcs_m2``: ``4 pi sigma / lambda^2``."""
    return float(10 * np.log10(4 * np.pi * rcs_m2 / (LIGHT / freq_hz) ** 2))


def repeater_power_w(rcs_m2: float, range_km: float, radar_erp_dbw: float) -> float:
    """Power that repeater puts out when the radar is ``range_km`` away: what a target of ``rcs_m2`` would scatter back."""
    return float(10 ** (radar_erp_dbw / 10.0) * rcs_m2 / (4 * np.pi * (range_km * 1e3) ** 2))
