"""Core electronic warfare calculators.

These formulas are simplified educational approximations designed for rapid
trade-space exploration, not mission planning.
"""

from __future__ import annotations

import math

C = 299_792_458.0  # m/s
EARTH_RADIUS_M = 6_371_000.0


def free_space_path_loss_db(frequency_hz: float, range_m: float) -> float:
    """Return free-space path loss (dB)."""
    if frequency_hz <= 0 or range_m <= 0:
        raise ValueError("frequency_hz and range_m must be positive")
    wavelength = C / frequency_hz
    return 20.0 * math.log10((4.0 * math.pi * range_m) / wavelength)


def effective_isotropic_radiated_power(tx_power_w: float, tx_gain_db: float) -> float:
    """Return EIRP in dBW from transmitter power (W) and antenna gain (dBi)."""
    if tx_power_w <= 0:
        raise ValueError("tx_power_w must be positive")
    return 10.0 * math.log10(tx_power_w) + tx_gain_db


def jammer_to_signal_ratio_db(
    jammer_eirp_dbw: float,
    radar_eirp_dbw: float,
    target_rcs_m2: float,
    frequency_hz: float,
    range_m: float,
    jammer_to_radar_range_m: float,
) -> float:
    """Approximate received J/S at victim radar input in dB.

    Signal path is monostatic two-way radar equation. Jammer path is one-way.
    """
    if target_rcs_m2 <= 0:
        raise ValueError("target_rcs_m2 must be positive")
    if range_m <= 0 or jammer_to_radar_range_m <= 0:
        raise ValueError("ranges must be positive")

    wavelength = C / frequency_hz
    signal_term_db = (
        radar_eirp_dbw
        + 10.0 * math.log10(target_rcs_m2)
        + 20.0 * math.log10(wavelength)
        - 30.0 * math.log10(4.0 * math.pi)
        - 40.0 * math.log10(range_m)
    )
    jammer_term_db = jammer_eirp_dbw - free_space_path_loss_db(
        frequency_hz, jammer_to_radar_range_m
    )
    return jammer_term_db - signal_term_db


def burn_through_range(
    jammer_eirp_dbw: float,
    radar_eirp_dbw: float,
    target_rcs_m2: float,
    frequency_hz: float,
    jammer_to_radar_range_m: float,
    required_js_db: float = 0.0,
) -> float:
    """Solve approximate burn-through range where J/S == required_js_db."""
    if target_rcs_m2 <= 0:
        raise ValueError("target_rcs_m2 must be positive")
    if jammer_to_radar_range_m <= 0:
        raise ValueError("jammer_to_radar_range_m must be positive")

    wavelength = C / frequency_hz
    lhs_db = (
        jammer_eirp_dbw
        - free_space_path_loss_db(frequency_hz, jammer_to_radar_range_m)
        - required_js_db
    )
    k_db = (
        radar_eirp_dbw
        + 10.0 * math.log10(target_rcs_m2)
        + 20.0 * math.log10(wavelength)
        - 30.0 * math.log10(4.0 * math.pi)
    )
    return 10 ** ((k_db - lhs_db) / 40.0)


def coherent_false_target_spacing(delay_s: float) -> float:
    """Range spacing (m) corresponding to coherent false-target delay."""
    if delay_s < 0:
        raise ValueError("delay_s must be non-negative")
    return 0.5 * C * delay_s


def pulse_repetition_interval(prf_hz: float) -> float:
    """Pulse repetition interval in seconds."""
    if prf_hz <= 0:
        raise ValueError("prf_hz must be positive")
    return 1.0 / prf_hz


def duty_cycle(pulse_width_s: float, prf_hz: float) -> float:
    """Duty cycle (0..1)."""
    if pulse_width_s <= 0 or prf_hz <= 0:
        raise ValueError("pulse_width_s and prf_hz must be positive")
    dc = pulse_width_s * prf_hz
    if dc > 1:
        raise ValueError("duty cycle exceeds 1.0; parameters are inconsistent")
    return dc


def unambiguous_range_m(prf_hz: float) -> float:
    """Unambiguous range (m) from PRF."""
    if prf_hz <= 0:
        raise ValueError("prf_hz must be positive")
    return C / (2.0 * prf_hz)


def radar_horizon_m(radar_height_m: float, target_height_m: float = 0.0) -> float:
    """Geometric line-of-sight horizon distance (m), standard Earth approximation."""
    if radar_height_m < 0 or target_height_m < 0:
        raise ValueError("heights must be non-negative")
    return math.sqrt(2.0 * EARTH_RADIUS_M * radar_height_m) + math.sqrt(
        2.0 * EARTH_RADIUS_M * target_height_m
    )


def hop_overlap_fraction(jammer_bw_hz: float, hop_set_bw_hz: float) -> float:
    """Fractional overlap probability against uniform random frequency hopping."""
    if jammer_bw_hz <= 0 or hop_set_bw_hz <= 0:
        raise ValueError("bandwidths must be positive")
    return min(1.0, jammer_bw_hz / hop_set_bw_hz)
