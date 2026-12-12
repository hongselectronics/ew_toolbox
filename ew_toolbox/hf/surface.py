"""HF surface-wave propagation and HF surface-wave radar (HFSWR) sea echo.

Ground wave
-----------
Flat-earth Sommerfeld-Norton attenuation for a vertically polarized wave,
using Norton's numerical distance and the Wait/Bremmer rational fit of the
attenuation function (e.g. Collin, *Antennas and Radiowave Propagation*;
Jordan & Balmain, ch. 16):

    x  = sigma / (omega * eps0) = 1.8e4 * sigma / f_MHz
    b  = atan((eps_r + 1) / x)
    p  = (pi * d / (lambda * x)) * cos(b)
    A(p) ~ (2 + 0.3 p) / (2 + p + 0.6 p^2)

The field is A(p) * E0 / d, with E0 the unattenuated field at 1 km. This
**flat-earth** form is good to roughly 50-100 km at HF; beyond that, Earth
curvature adds diffraction loss (ITU-R P.368 curves / GRWAVE). It does show
the key physics: sea water's conductivity (~5 S/m) keeps p small, so HF
surface waves travel far over the ocean but die quickly over dry land.

Sea echo (Bragg scatter)
------------------------
First-order HF sea echo comes from ocean waves of half the radar wavelength,
which travel at the deep-water phase speed. They produce two Doppler lines
(Crombie, 1955; Barrick, 1972):

    f_B = sqrt(g * f / (pi * c))        (approaching and receding waves)

A radial surface current v shifts both lines by 2 v / lambda. That shift is
how coastal ocean radars map currents. The spectrum generator here is
illustrative: two Bragg lines with a set approaching/receding ratio, a smooth
second-order continuum and receiver noise.
"""

from __future__ import annotations

import numpy as np

C = 299_792_458.0
G = 9.80665

SEA = {"eps_r": 80.0, "sigma": 5.0}
WET_GROUND = {"eps_r": 30.0, "sigma": 0.02}
DRY_GROUND = {"eps_r": 15.0, "sigma": 0.001}


def numerical_distance(d_km, f_mhz: float, eps_r: float, sigma: float):
    lam = C / (f_mhz * 1e6)
    x = 1.8e4 * sigma / f_mhz
    b = np.arctan((eps_r + 1.0) / x)
    return np.pi * (np.asarray(d_km, dtype=float) * 1e3) / (lam * x) * np.cos(b)


def norton_attenuation(p):
    p = np.asarray(p, dtype=float)
    return (2.0 + 0.3 * p) / (2.0 + p + 0.6 * p ** 2)


def ground_wave_field_dbuv(d_km, f_mhz: float, eps_r: float, sigma: float, e0_dbuv_at_1km: float = 109.5):
    """Field strength (dBuV/m) vs distance. 109.5 dBuV/m at 1 km = 1 kW short monopole (cymomotive 300 V)."""
    d = np.maximum(np.asarray(d_km, dtype=float), 1e-3)
    a = norton_attenuation(numerical_distance(d, f_mhz, eps_r, sigma))
    return e0_dbuv_at_1km + 20 * np.log10(a) - 20 * np.log10(d)


def bragg_frequency_hz(f_mhz: float) -> float:
    return float(np.sqrt(G * f_mhz * 1e6 / (np.pi * C)))


def bragg_wavelength_m(f_mhz: float) -> float:
    """Resonant ocean wavelength = half the radar wavelength."""
    return C / (f_mhz * 1e6) / 2.0


def current_from_shift(delta_f_hz: float, f_mhz: float) -> float:
    """Radial surface current (m/s, positive toward the radar) from a Bragg-line shift."""
    return delta_f_hz * C / (f_mhz * 1e6) / 2.0


def sea_echo_spectrum(f_mhz: float, radial_current_ms: float = 0.0, adv_rec_db: float = 6.0,
                      snr_db: float = 40.0, continuum_db: float = -25.0, coherent_s: float = 256.0,
                      seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Illustrative Doppler power spectrum (dB) of HF sea echo for one range cell.

    Returns (doppler_hz, power_db). ``adv_rec_db`` is the ratio between the
    approaching (positive Doppler) and receding Bragg lines, which depends
    on wind direction relative to the beam.
    """
    rng = np.random.default_rng(seed)
    fb = bragg_frequency_hz(f_mhz)
    shift = 2.0 * radial_current_ms * f_mhz * 1e6 / C
    df = 1.0 / coherent_s
    fd = np.arange(-3 * fb, 3 * fb, df)
    width = 1.5 * df
    line = lambda f0: np.exp(-0.5 * ((fd - f0) / width) ** 2)  # noqa: E731
    adv = 10 ** (adv_rec_db / 20)
    p = adv * line(fb + shift) + (1 / adv) * line(-fb + shift)
    # second-order continuum: broad shoulders around the Bragg lines, strongest near sqrt(2) f_B
    for sgn in (+1, -1):
        for f0 in (np.sqrt(2) * fb, 0.6 * fb):
            p += 10 ** (continuum_db / 10) * np.exp(-0.5 * ((fd - sgn * f0 - shift) / (0.25 * fb)) ** 2)
    noise = 10 ** (-snr_db / 10) * rng.exponential(1.0, fd.size)
    speckle = rng.exponential(1.0, fd.size)  # Rayleigh-fading sea clutter
    return fd, 10 * np.log10(p * speckle + noise)
