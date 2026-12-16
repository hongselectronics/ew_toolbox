"""Azimuth patterns of a scanning antenna.

Three one-way power patterns, each 0 dB on boresight and 3 dB down at half the
beamwidth either side:

==========  ====================================================================
gaussian    ``-12 (angle / beamwidth)^2`` dB, cut off at a flat sidelobe level.
            The simple model: a main beam and nothing else.
sinc        A uniformly illuminated aperture. First sidelobes 13.3 dB down,
            falling away from the main beam, with nulls between them.
cosine      A cosine-tapered aperture. First sidelobes 23 dB down, bought with a
            longer antenna for the same beamwidth.
==========  ====================================================================

For the two aperture patterns the floor is added in power, so it fills the
nulls and sets the level behind the antenna (more than 90 degrees off
boresight), where the aperture formula does not apply.

Aperture distributions and their sidelobe levels are standard antenna theory;
see M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001,
chapter 9.
"""

from __future__ import annotations

import numpy as np

PATTERNS = ("gaussian", "sinc", "cosine")


def _field(u, kind: str):
    """Field pattern of a line aperture, 1 at u = 0; ``u`` is (length / wavelength) x sin(angle)."""
    u = np.asarray(u, dtype=float)
    if kind == "sinc":
        return np.sinc(u)
    den = 1.0 - 4.0 * u * u                                   # cos(pi u) / (1 - 4 u^2), which is pi/4 at u = 1/2
    ok = np.abs(den) > 1e-9
    return np.where(ok, np.cos(np.pi * u) / np.where(ok, den, 1.0), np.pi / 4)


def _half_power_u(kind: str) -> float:
    lo, hi = 0.0, 1.0                                         # the field falls through 1/sqrt(2) once in (0, 1)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _field(mid, kind) > np.sqrt(0.5) else (lo, mid)
    return 0.5 * (lo + hi)


_U_HALF = {kind: _half_power_u(kind) for kind in ("sinc", "cosine")}


def pattern_db(off_deg, beamwidth_deg: float, kind: str = "gaussian", floor_db: float = -25.0):
    """Gain (dB, 0 on boresight) at ``off_deg`` from boresight for a -3 dB beamwidth of ``beamwidth_deg``."""
    if kind not in PATTERNS:
        raise ValueError(f"pattern must be one of {PATTERNS}")
    off = np.abs(np.asarray(off_deg, dtype=float))
    if kind == "gaussian":
        return np.maximum(-12.0 * (off / beamwidth_deg) ** 2, floor_db)
    length = _U_HALF[kind] / np.sin(np.radians(beamwidth_deg / 2))          # aperture length in wavelengths
    field = _field(length * np.sin(np.radians(np.minimum(off, 90.0))), kind)
    return 10.0 * np.log10(np.where(off < 90.0, field ** 2, 0.0) + 10 ** (floor_db / 10))
