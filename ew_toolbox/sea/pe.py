"""Split-step parabolic equation: the field over the sea from the refractivity profile.

Rays cannot follow a duct, which bends energy round the Earth in a way no fixed number of rays
captures. The parabolic equation can. For a wave travelling mostly along ``x`` with ``exp(-i w t)``
time dependence, the reduced field ``u(x, z)`` obeys, in its narrow-angle form,

    du/dx = (i / 2k) d2u/dz2 + i k (m(z) - 1) u,        m = 1 + M(z) 1e-6,

where ``M`` is the modified refractivity of :mod:`.refractivity` (it carries the Earth's curvature,
so the sea is flat in these coordinates). Over a step ``dx`` the two terms are applied in turn:
diffraction in the vertical wavenumber domain, ``exp(-i p^2 dx / 2k)``, and refraction as a phase
screen, ``exp(i k (m - 1) dx)``. That is the split-step Fourier method of Hardin and Tappert, as set
out for radio by Levy (2000).

* **The sea** is a perfect reflector for horizontal polarization (``u = 0`` at ``z = 0``), enforced
  by extending the field oddly below the surface, so a sine transform. Over sea water at grazing
  angles the true coefficient is within a few per cent of -1 for horizontal polarization
  (:func:`ew_toolbox.sea.surface.reflection`); roughness is not modelled here.
* **The top** of the grid is an absorbing layer (a cosine taper over its top 60 %, the grid being
  three times as tall as the region returned) so that energy leaving upward does not come back.
* **The antenna** is a Gaussian beam of half-power width ``beam_deg`` pointed at ``elevation_deg``,
  with its image below the sea.
* **Output.** The propagation factor ``F = |u| sqrt(x) / (A s sqrt(k))`` in dB, normalized so that a
  beam in free space has ``F = 0 dB`` on its axis, where ``s`` is the beam's width parameter. The
  basic transmission loss between isotropic antennas is the free-space loss less ``F``.

The narrow-angle form is accurate within about 10 to 15 degrees of horizontal, which covers every
over-sea link and the low-angle coverage of a surface radar.

References: F. D. Tappert, "The parabolic approximation method", 1977; M. Levy, *Parabolic Equation
Methods for Electromagnetic Wave Propagation*, IET, 2000; A. E. Barrios, "A terrain parabolic
equation model for propagation in the troposphere", IEEE Trans. Antennas Propag. 42(1), 1994.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import refractivity

C = 299_792_458.0


@dataclass
class Coverage:
    """The result of :func:`solve`: propagation factor (dB) on a range-height grid."""

    range_m: np.ndarray      # (nx,)
    height_m: np.ndarray     # (nz,)
    factor_db: np.ndarray    # (nx, nz) field relative to free space
    freq_hz: float
    antenna_m: float

    def loss_db(self) -> np.ndarray:
        """Basic transmission loss between isotropic antennas (dB) on the same grid."""
        lam = C / self.freq_hz
        fspl = 20 * np.log10(4 * np.pi * np.maximum(self.range_m, 1.0) / lam)
        return fspl[:, None] - self.factor_db

    def at(self, range_m, height_m) -> np.ndarray:
        """Propagation factor (dB) at the given ranges and heights (nearest grid point in range,
        linear interpolation in height)."""
        r = np.atleast_1d(np.asarray(range_m, dtype=float))
        h = np.atleast_1d(np.asarray(height_m, dtype=float))
        r, h = np.broadcast_arrays(r, h)
        i = np.clip(np.searchsorted(self.range_m, r), 0, len(self.range_m) - 1)
        j = i - 1
        i = np.where((j >= 0) & (np.abs(self.range_m[np.maximum(j, 0)] - r) < np.abs(self.range_m[i] - r)), j, i)
        out = np.array([np.interp(hh, self.height_m, self.factor_db[ii]) for ii, hh in zip(i.ravel(), h.ravel())])
        return out.reshape(r.shape)


def solve(freq_hz: float, antenna_m: float, max_range_m: float, max_height_m: float,
          profile=None, beam_deg: float = 3.0, elevation_deg: float = 0.0,
          dx_m: float | None = None, max_angle_deg: float = 10.0, n_out_range: int = 400,
          n_out_height: int = 300, grid_top: float = 3.0, absorber: float = 0.6, absorber_power: float = 2.0) -> Coverage:
    """Propagate a Gaussian beam over a flat-in-these-coordinates sea through refractivity ``profile``.

    ``profile(z)`` returns ``M`` in M-units (default the standard atmosphere). ``max_height_m`` is the
    top of the region returned; the grid extends 50 % higher for the absorbing layer.
    ``grid_top`` is the height of the grid as a multiple of ``max_height_m``, or of the height of the
    shadow boundary at ``max_range_m`` (``R^2 / 2 k a``, doubled for margin) if that is greater, and ``absorber`` the fraction
    of the grid at its top given to the absorbing taper (``cos^absorber_power``). The defaults (a 3 degree
    beam, a 10 degree grid, a grid three times the height asked for with its top 60 % absorbing) follow
    smooth-earth diffraction (Recommendation ITU-R P.526) to about -85 dB in the shadow; a beam much
    wider than a third of ``max_angle_deg`` aliases and raises that floor.
    ``max_angle_deg`` sets the vertical grid (``dz = lambda / (2 sin theta_max)``), and ``dx_m`` the range
    step (default about 100 wavelengths' worth of the beam's Rayleigh range, capped at 200 m).
    """
    profile = refractivity.standard if profile is None else profile
    lam = C / freq_hz
    k = 2 * np.pi / lam
    dz = lam / (2 * np.sin(np.radians(max_angle_deg)))
    # the grid must reach above the shadow boundary at the far end, about R^2 / (2 k a), or the edge of
    # the absorber diffracts energy down into the shadow
    shadow_top = max_range_m**2 / (2 * 1e6 / refractivity.STANDARD_GRADIENT)
    z_top = max(grid_top * max_height_m, grid_top * (2 * shadow_top + antenna_m))
    n = int(2 ** np.ceil(np.log2(z_top / dz)))           # power of two for the FFT
    dz = z_top / n
    z = np.arange(n) * dz                                  # z[0] = 0 is the sea
    if dx_m is None:
        dx_m = float(min(200.0, max(10.0, 0.5 * k * dz**2 * 50)))
    nx = int(np.ceil(max_range_m / dx_m))

    # antenna: Gaussian beam and its image (u = 0 on the sea)
    th = np.radians(beam_deg)
    s = np.sqrt(4 * np.log(2)) / (th * k)                  # width parameter: exp(-(z - za)^2 / (2 s^2))
    el = np.radians(elevation_deg)

    def beam(zz, za, e):
        return np.exp(-((zz - za) ** 2) / (2 * s**2)) * np.exp(1j * k * np.sin(e) * (zz - za))

    u = beam(z, antenna_m, el) - beam(-z, antenna_m, -el)
    u[0] = 0.0

    # propagators
    p = 2 * np.pi * np.fft.fftfreq(2 * n, dz)
    diffract = np.exp(-1j * p**2 * dx_m / (2 * k))
    m = profile(z) * 1e-6
    m = m - m[0]                                           # a constant only adds a common phase
    refract = np.exp(1j * k * m * dx_m)
    taper = np.ones(n)
    a0 = int(n * (1 - absorber))
    taper[a0:] = np.cos(0.5 * np.pi * np.arange(n - a0) / (n - a0)) ** absorber_power

    keep_x = np.unique(np.linspace(1, nx, min(n_out_range, nx)).astype(int))
    zout = np.linspace(0.0, max_height_m, n_out_height)
    norm = 1.0 / (s * np.sqrt(k))                           # free-space beam on its axis gives F = 1
    out = np.empty((keep_x.size, zout.size))
    row = 0
    for step in range(1, nx + 1):
        ext = np.concatenate([u, [0.0], -u[:0:-1]])        # odd extension, length 2n
        ext = np.fft.ifft(np.fft.fft(ext) * diffract)
        u = ext[:n] * refract * taper
        u[0] = 0.0
        if row < keep_x.size and step == keep_x[row]:
            x = step * dx_m
            f = np.abs(np.interp(zout, z, np.abs(u))) * np.sqrt(x) * norm
            out[row] = 20 * np.log10(f + 1e-12)
            row += 1
    return Coverage(keep_x * dx_m, zout, out, freq_hz, antenna_m)
