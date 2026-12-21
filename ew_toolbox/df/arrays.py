"""Antenna arrays for direction finding, and the response of each to a plane wave.

Positions are metres in a local frame: x east, y north, z up. Azimuth is measured from north,
clockwise, as a compass bearing (the convention of :class:`ew_toolbox.geoloc.observables.AOA`);
elevation is up from the horizon. A wave from azimuth ``az`` reaches an element at ``p`` ahead of
the array's origin by ``p . u / c``, with ``u`` the unit vector toward the source, so its phase there
is ``exp(+j 2 pi p . u / lambda)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

C = 299_792_458.0


@dataclass
class Array:
    """Element positions (n, 3) in metres, with a name for plots."""

    positions: np.ndarray
    name: str = "array"
    labels: list = field(default_factory=list)

    def __post_init__(self):
        p = np.atleast_2d(np.asarray(self.positions, float))
        if p.shape[1] == 2:
            p = np.c_[p, np.zeros(len(p))]
        self.positions = p

    @property
    def size(self) -> int:
        return len(self.positions)

    def aperture_m(self) -> float:
        """Largest distance between two elements."""
        d = self.positions[:, None, :] - self.positions[None, :, :]
        return float(np.linalg.norm(d, axis=2).max())

    def steering(self, az_rad, freq_hz: float, el_rad=0.0) -> np.ndarray:
        """Response to unit plane waves from ``az_rad`` (any shape): (elements, *shape), complex, unit modulus."""
        az = np.asarray(az_rad, float)
        el = np.broadcast_to(np.asarray(el_rad, float), az.shape)
        u = np.stack([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)], axis=-1)
        k = 2 * np.pi * freq_hz / C
        return np.exp(1j * k * np.moveaxis(u @ self.positions.T, -1, 0))

    def steering_derivative(self, az_rad: float, freq_hz: float, el_rad: float = 0.0) -> np.ndarray:
        """d(steering)/d(azimuth) for one azimuth, (elements,)."""
        k = 2 * np.pi * freq_hz / C
        du = np.array([np.cos(az_rad) * np.cos(el_rad), -np.sin(az_rad) * np.cos(el_rad), 0.0])
        return 1j * k * (self.positions @ du) * self.steering(az_rad, freq_hz, el_rad)

    def beam(self, look_az_rad: float, freq_hz: float, az_rad) -> np.ndarray:
        """Normalised Bartlett beam power steered to ``look_az_rad``, over ``az_rad``: 1 at the look."""
        a0 = self.steering(look_az_rad, freq_hz)
        a = self.steering(az_rad, freq_hz)
        return np.abs(np.tensordot(a0.conj(), a, axes=(0, 0))) ** 2 / self.size ** 2

    def worst_ambiguity(self, freq_hz: float, n: int = 721) -> float:
        """Highest beam power outside the main lobe, over every look direction: 1 means two bearings look alike.

        The main lobe is taken as the region inside the first null on each side of the look.
        """
        az = np.linspace(0, 2 * np.pi, n, endpoint=False)
        worst = 0.0
        for i0 in range(0, n, max(1, n // 72)):
            b = np.roll(self.beam(az[i0], freq_hz, az), -i0)      # look at index 0
            inside = np.zeros(n, bool)
            inside[0] = True
            for step in (1, -1):                                  # walk out each side until the beam stops falling
                i = 0
                while True:
                    j = (i + step) % n
                    if inside[j] or b[j] > b[i] + 1e-12:
                        break
                    inside[j] = True
                    i = j
            worst = max(worst, float(b[~inside].max(initial=0.0)))
        return worst


def ula(n: int, spacing_m: float, axis_az_deg: float = 90.0) -> Array:
    """``n`` elements in a line through the origin along azimuth ``axis_az_deg`` (default east), centred."""
    t = (np.arange(n) - (n - 1) / 2) * spacing_m
    a = np.radians(axis_az_deg)
    return Array(np.c_[t * np.sin(a), t * np.cos(a)], name=f"{n}-element line, {spacing_m:g} m")


def uca(n: int, radius_m: float, first_az_deg: float = 0.0, clockwise: bool = True) -> Array:
    """``n`` elements on a circle of ``radius_m``, the first at azimuth ``first_az_deg``.

    A KrakenSDR's five channels on a circle of whips is the case this is written for. Which channel
    sits where is set by the mast: give the first element's azimuth and the winding to match it.
    """
    s = 1.0 if clockwise else -1.0
    a = np.radians(first_az_deg) + s * 2 * np.pi * np.arange(n) / n
    return Array(np.c_[radius_m * np.sin(a), radius_m * np.cos(a)], name=f"{n}-element circle, r {radius_m:g} m",
                 labels=[f"ch{i}" for i in range(n)])


def uca_radius_for(freq_hz: float, n: int = 5, spacing_wavelengths: float = 0.5) -> float:
    """Radius of an ``n``-element circle whose neighbouring elements are ``spacing_wavelengths`` apart."""
    return spacing_wavelengths * C / freq_hz / (2 * np.sin(np.pi / n))


def adcock(spacing_m: float) -> Array:
    """Four-element Adcock (N, E, S, W at ``spacing_m / 2`` from the centre) and a sense antenna at the centre.

    ``spacing_m`` is the length of each baseline, N to S and E to W.
    """
    r = spacing_m / 2
    return Array([[0, r], [r, 0], [0, -r], [-r, 0], [0, 0]], name=f"Adcock, {spacing_m:g} m baselines",
                 labels=["N", "E", "S", "W", "sense"])
