"""Ocean waves in SAR images: velocity bunching, the azimuth cutoff, and the look cross-spectrum.

A SAR places each scatterer in azimuth by its Doppler. A scatterer moving toward the radar at ``u_r`` is shifted
in azimuth by ``beta u_r``, with ``beta = R / V`` the slant range over the platform speed. On the sea the orbital
motion of the waves moves every facet, so the image is the sea's backscatter redistributed in azimuth
("velocity bunching", Alpers and Rufenach). Two consequences are modelled here:

* **Azimuth cutoff.** The orbital velocities of a random sea scatter the shifts with a spread ``xi = beta sigma_u``;
  in quasi-linear theory the image spectrum's wave part falls along azimuth as ``exp(-(k_x xi)^2)``
  (:func:`cutoff_xi`). Bunching first adds modulation, so azimuth-travelling waves show more strongly as ``beta``
  grows, then fades them once ``k xi`` passes about 1; :func:`wave_visibility` measures it.
* **A single azimuth wave** with shift amplitude ``D`` and wavenumber ``k`` is mapped through
  ``x' = x + D sin(kx)``. Below ``kD = 1`` the image is a distorted copy; at ``kD = 1`` it focuses to a caustic;
  beyond, the mapping folds into two caustics that drift apart (:func:`caustic_separation`). Yoshida (2016) found a
  clear single peak a wavelength when the largest shift is about a quarter wavelength (``kD = pi / 2``), where the
  two caustics are a tenth of a wavelength apart and merge at any coarser resolution; :func:`single_wave_image`
  computes the mapping exactly.
* **Propagation direction.** An image spectrum is symmetric and cannot tell a wave from one going the other way.
  Two looks formed from different parts of the synthetic aperture see the sea a short time ``dt`` apart; in their
  cross spectrum a wave adds the phase ``omega dt``, so the imaginary part is odd in the wavenumber and points the
  way the waves travel (Bao and Alpers, 1998). :func:`look_cross_spectrum` and :func:`direction_from_cross`.

The sea is a linear, deep-water Gaussian surface from a Pierson-Moskowitz spectrum with ``cos^2s`` spreading.
Backscatter carries a tilt modulation from the range slope and, optionally, speckle.

References
----------
* W. Alpers and C. L. Rufenach, "The effect of orbital motions on synthetic aperture radar imagery of ocean
  waves," *IEEE Trans. Antennas Propag.*, 27(5), 685-690, 1979.
* K. Hasselmann and S. Hasselmann, "On the nonlinear mapping of an ocean wave spectrum into a synthetic aperture
  radar image spectrum and its inversion," *J. Geophys. Res.*, 96(C6), 10713-10729, 1991.
* M. Bao and W. Alpers, "On the cross spectrum between individual-look synthetic aperture radar images of ocean
  waves," *IEEE Trans. Geosci. Remote Sens.*, 36(3), 922-932, 1998.
* T. Yoshida, "Numerical research on clear imaging of azimuth-traveling ocean waves in SAR images," *Radio
  Science*, 51, 989-998, 2016.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.81


@dataclass
class Sea:
    """A linear Gaussian sea on an ``n`` by ``n`` grid of ``dx`` metres: x is azimuth, y is ground range.

    ``wind_ms`` sets a Pierson-Moskowitz spectrum; ``direction_deg`` is where the waves travel to, measured from the
    azimuth axis toward range; ``spread`` is the exponent ``2s`` of the ``cos^2s`` spreading. ``hs_m`` rescales to a
    significant wave height if given.
    """

    n: int = 256
    dx: float = 8.0
    wind_ms: float = 10.0
    direction_deg: float = 45.0
    spread: float = 8.0
    hs_m: float | None = None
    seed: int = 0

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        k1 = 2 * np.pi * np.fft.fftfreq(self.n, self.dx)
        self.kx, self.ky = np.meshgrid(k1, k1, indexing="ij")
        k = np.hypot(self.kx, self.ky)
        self.omega = np.sqrt(G * k)
        ks = np.where(k > 0, k, np.inf)
        # Pierson-Moskowitz in wavenumber: F(k) = alpha / (2 k^3) exp(-beta (g / (k U^2))^2), times spreading
        f = 0.0081 / (2 * ks ** 3) * np.exp(-0.74 * (G / (ks * self.wind_ms ** 2)) ** 2)
        phi = np.arctan2(self.ky, self.kx) - np.radians(self.direction_deg)
        spread = np.clip(np.cos(phi), 0, None) ** self.spread
        spread = spread / (2 * np.pi * np.sum(spread[k > 0]) / np.sum(k > 0))   # integrates to 1 over direction
        f = f * spread / ks                                            # per unit area of the wavenumber plane
        dk = k1[1] - k1[0]
        var = f * dk * dk
        var[k == 0] = 0.0
        if self.hs_m is not None:
            var *= (self.hs_m / 4) ** 2 / var.sum()
        self.variance = var                                            # per wavenumber cell, one-sided by direction
        z = (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape)) / np.sqrt(2)
        self.amp = np.sqrt(2 * var) * z                                # Re(A e^{i(k.x - w t)}) has variance var
        x1 = np.arange(self.n) * self.dx
        self.x, self.y = np.meshgrid(x1, x1, indexing="ij")

    @property
    def hs(self) -> float:
        return float(4 * np.sqrt(self.variance.sum()))

    def peak_wavelength(self) -> float:
        k = np.hypot(self.kx, self.ky)
        i = np.unravel_index(np.argmax(self.variance), k.shape)
        return float(2 * np.pi / k[i])

    def _field(self, factor, t: float) -> np.ndarray:
        """Real field ``Re sum factor A e^{i(k.x - w t)}`` on the grid (inverse FFT; n^2 normalisation undone)."""
        spec = factor * self.amp * np.exp(-1j * self.omega * t)
        return np.real(np.fft.ifft2(spec)) * self.n ** 2

    def elevation(self, t: float = 0.0) -> np.ndarray:
        return self._field(1.0, t)

    def range_slope(self, t: float = 0.0) -> np.ndarray:
        return self._field(1j * self.ky, t)

    def radial_velocity(self, t: float = 0.0, incidence_deg: float = 30.0) -> np.ndarray:
        """Orbital velocity toward a radar looking along +y at ``incidence_deg``: ``cos(i) w - sin(i) v_y``."""
        th = np.radians(incidence_deg)
        k = np.hypot(self.kx, self.ky)
        kyhat = np.where(k > 0, self.ky / np.where(k > 0, k, 1), 0)
        w = -1j * self.omega                                   # vertical velocity, d(eta)/dt
        vy = self.omega * kyhat                                # deep-water horizontal velocity along y
        return self._field(np.cos(th) * w - np.sin(th) * vy, t)


def sar_image(sea: Sea, beta_s: float, t: float = 0.0, incidence_deg: float = 30.0, tilt: float = 4.0,
              resolution_m: float = 10.0, looks: int | None = None, rng=None) -> np.ndarray:
    """SAR intensity of the sea: facets with backscatter ``1 + tilt * range slope`` moved ``beta u_r`` in azimuth
    (with wrap-around), deposited linearly between grid cells, then smoothed to ``resolution_m``. ``looks`` adds
    speckle with that many independent looks (exponential speckle averaged), or none if ``None``."""
    rng = np.random.default_rng(rng)
    sigma = np.clip(1 + tilt * sea.range_slope(t), 0, None)
    if looks:
        sigma = sigma * rng.gamma(looks, 1.0 / looks, sigma.shape)
    shift = beta_s * sea.radial_velocity(t, incidence_deg) / sea.dx         # in cells
    n = sea.n
    xi = np.arange(n)[:, None] + shift
    i0 = np.floor(xi).astype(int)
    frac = xi - i0
    img = np.zeros((n, n))
    cols = np.broadcast_to(np.arange(n)[None, :], (n, n))
    np.add.at(img, (i0 % n, cols), sigma * (1 - frac))
    np.add.at(img, ((i0 + 1) % n, cols), sigma * frac)
    if resolution_m > 0:
        k = 2 * np.pi * np.fft.fftfreq(n, sea.dx)
        h = np.exp(-0.5 * (k * resolution_m / 2.355) ** 2)
        img = np.real(np.fft.ifft2(np.fft.fft2(img) * h[:, None] * h[None, :]))
    return img


def image_spectrum(img: np.ndarray) -> np.ndarray:
    """Power spectrum of the image's fluctuation about its mean, normalised by the mean squared."""
    z = img / img.mean() - 1
    return np.abs(np.fft.fft2(z)) ** 2 / z.size


def radial_velocity_spread(sea: Sea, incidence_deg: float = 30.0) -> float:
    """Standard deviation of the radial orbital velocity (m/s), from the spectrum."""
    th = np.radians(incidence_deg)
    k = np.hypot(sea.kx, sea.ky)
    kyhat = np.where(k > 0, sea.ky / np.where(k > 0, k, 1), 0)
    tr = np.abs(np.cos(th) * (-1j * sea.omega) - np.sin(th) * sea.omega * kyhat) ** 2
    return float(np.sqrt(np.sum(tr * sea.variance)))


def cutoff_xi(sea: Sea, beta_s: float, incidence_deg: float = 30.0) -> float:
    """The quasi-linear azimuth cutoff scale ``xi = beta sigma_u`` (m): the image spectrum's linear part falls as
    ``exp(-(k_x xi)^2)`` (Hasselmann and Hasselmann, 1991)."""
    return beta_s * radial_velocity_spread(sea, incidence_deg)


def wave_visibility(sea: Sea, img: np.ndarray, width_deg: float = 30.0) -> float:
    """Share of the image's spectral energy at the waves: wavenumbers 0.7 to 1.4 times the peak, within
    ``width_deg`` of the waves' direction or its opposite (an image spectrum cannot tell them apart)."""
    sp = image_spectrum(img)
    k = np.hypot(sea.kx, sea.ky)
    kp = 2 * np.pi / sea.peak_wavelength()
    ang = np.degrees(np.arctan2(sea.ky, sea.kx))
    off = np.abs((ang - sea.direction_deg + 90) % 180 - 90)
    m = (k > 0.7 * kp) & (k < 1.4 * kp) & (off < width_deg)
    return float(sp[m].sum() / sp.sum())


def caustic_separation(kd: float) -> float:
    """Distance (in wavelengths) between the two caustics of ``x' = x + D sin(kx)`` for ``kD > 1``.

    The mapping folds where ``1 + kD cos(kx) = 0``; the two folds land at ``+-(acos(-1/kD) + sqrt(k^2D^2 - 1))``, so
    they sit ``(2 (acos(-1/kD) + sqrt(k^2D^2 - 1)) - 2 pi) / 2 pi`` of a wavelength apart, starting together at
    ``kD = 1``.
    """
    if kd <= 1:
        return 0.0
    return float((2 * (np.arccos(-1 / kd) + np.sqrt(kd ** 2 - 1)) - 2 * np.pi) / (2 * np.pi))


def single_wave_image(kd: float, samples: int = 20000, resolution_frac: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Image over one wavelength of a single azimuth-travelling wave by velocity bunching alone: uniform scatterers
    at ``x`` mapped to ``x + D sin(kx)`` with ``kD = kd`` (phase in units of the wavelength). Returns (positions,
    intensity) on a grid of 400 cells, smoothed by ``resolution_frac`` of a wavelength."""
    x = (np.arange(samples) + 0.5) / samples
    xp = (x + kd / (2 * np.pi) * np.sin(2 * np.pi * x)) % 1.0
    hist, edges = np.histogram(xp, bins=400, range=(0, 1))
    img = hist / hist.mean()
    if resolution_frac > 0:
        k = np.fft.fftfreq(400, 1 / 400)
        img = np.real(np.fft.ifft(np.fft.fft(img) * np.exp(-0.5 * (2 * np.pi * k * resolution_frac / 2.355) ** 2)))
    return 0.5 * (edges[1:] + edges[:-1]), img


def peaks_per_wavelength(img: np.ndarray, prominence: float = 0.15) -> int:
    """Local maxima (circular) that rise ``prominence`` times the mean above both neighbouring minima."""
    n = len(img)
    peaks = 0
    for i in range(n):
        if img[i] >= img[i - 1] and img[i] > img[(i + 1) % n]:
            left = right = img[i]
            j = i
            while True:
                j = (j - 1) % n
                left = min(left, img[j])
                if img[j] > img[i] or j == (i + 1) % n:
                    break
            j = i
            while True:
                j = (j + 1) % n
                right = min(right, img[j])
                if img[j] > img[i] or j == (i - 1) % n:
                    break
            if img[i] - max(left, right) > prominence * img.mean():
                peaks += 1
    return peaks


def look_cross_spectrum(sea: Sea, beta_s: float, dt: float, looks: int = 1, seed: int = 0, **kw) -> np.ndarray:
    """Cross spectrum ``F1 conj(F2)`` of two looks formed ``dt`` seconds apart (look 1 at ``-dt/2``, look 2 at
    ``+dt/2``), each with its own speckle."""
    a = sar_image(sea, beta_s, -dt / 2, looks=looks, rng=seed, **kw)
    b = sar_image(sea, beta_s, dt / 2, looks=looks, rng=seed + 1, **kw)
    fa = np.fft.fft2(a / a.mean() - 1)
    fb = np.fft.fft2(b / b.mean() - 1)
    return fa * np.conj(fb) / a.size


def direction_from_cross(sea: Sea, cross: np.ndarray, kmin_frac: float = 0.25) -> float:
    """Wave travel direction (deg, from azimuth toward range) from the cross spectrum.

    A wave travelling along ``k`` has ``F(t) ~ e^{-i w t}``, so look 1 at ``-dt/2`` times the conjugate of look 2
    at ``+dt/2`` carries ``e^{+i w dt}``: its imaginary part is positive at ``k`` and negative at ``-k``. The
    direction is the energy-weighted mean of the wavenumbers where the imaginary part is positive, taken where the
    real part is strongest (the spectral peak region).
    """
    k = np.hypot(sea.kx, sea.ky)
    re = np.real(cross)
    im = np.imag(cross)
    kp = 2 * np.pi / sea.peak_wavelength()
    near = (k > kmin_frac * kp) & (k < 3 * kp) & (re > 0.1 * re[(k > kmin_frac * kp)].max())
    w = np.where(near & (im > 0), im, 0.0)
    if w.sum() == 0:
        return float("nan")
    vx, vy = np.sum(w * sea.kx), np.sum(w * sea.ky)
    return float(np.degrees(np.arctan2(vy, vx)))
