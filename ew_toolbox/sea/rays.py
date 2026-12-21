"""Rays over the sea: two-ray and three-ray fields on a curved Earth, and diffraction past the horizon.

Over water a link sees the direct wave and one strong reflection from the sea. Their sum swings
between nearly double the free-space field and a deep null as the path difference between them goes
through half wavelengths, which is why received power over the sea rises and falls with range and
with antenna height (the "lobing" of a radar's coverage). This module computes that sum and what
replaces it further out.

* **Geometry**, :func:`geometry`. Over an Earth of effective radius ``k a`` (``k = 4/3`` for a
  standard atmosphere) the reflection point comes from the classic cubic of Kerr and Blake; the path
  lengths and grazing angle are then worked out exactly in the plane of the path. The divergence
  factor ``D = (1 + 2 d1 d2 / (k a d tan psi))^(-1/2)`` is the spreading of the reflected ray bundle by
  the curved sea.
* **Two rays**, :func:`propagation_factor`. ``F = |1 + Gamma D rho S exp(-j k Delta)|`` relative to free
  space, with Gamma the Fresnel coefficient, rho the roughness factor and S the optional shadowing of
  :mod:`.surface`. An optional Gaussian jitter of the path difference (``jitter_m``) reproduces the
  small-scale fading Dahman et al. (2019) measured over the St. Lawrence estuary: about 0.35 to 0.4 cm
  of jitter fits their 1.39 and 4.5 GHz records.
* **A third ray from an evaporation duct.** Following Wang et al. (2025) as modified by Feng et al.
  (2026), the duct acts like a reflecting layer (coefficient -1) at an effective height
  ``h_e = h_d + 0.157 (h_d + h1 + h2)``; beyond the distance ``d06`` where 0.6 of the first Fresnel
  zone is lost, energy that leaks out of the duct costs ``10 a_ED log10(d / d06)`` dB with
  ``a_ED = 2.1 f_GHz^-1.021``, more at low frequencies whose beams spread out of a thin duct. This is
  a fitted engineering model; :mod:`.pe` solves the same problem from the refractivity profile.
* **Past the horizon**, :func:`smooth_earth_db`: the first-term residue formula of Recommendation
  ITU-R P.526 for diffraction over a smooth sphere. Between ``d06``, where the two rays still hold,
  and the radio horizon the propagation factor is interpolated linearly in dB, the usual bridge
  across the intermediate region.

References
----------
* D. E. Kerr (ed.), *Propagation of Short Radio Waves*, MIT Radiation Laboratory Series 13, 1951,
  and L. V. Blake, *Radar Range-Performance Analysis*, 1980: reflection point and divergence factor.
* G. Dahman et al., "Improved 2-ray model for overwater propagation channels", IEEE Wireless Commun.
  Lett., vol. 8, no. 3, 2019, doi:10.1109/LWC.2019.2897664.
* J. Feng et al., "A modified three-ray model for maritime wireless communication with evaporation
  ducts", IEEE Wireless Commun. Lett., vol. 15, 2026, doi:10.1109/LWC.2026.3651568.
* J. Wang et al., "Wireless channel models for maritime communications", IEEE Access, vol. 6, 2018,
  doi:10.1109/ACCESS.2018.2879902.
* Recommendation ITU-R P.526 (smooth-earth diffraction) and P.1546 (the 0.6 Fresnel-zone distance).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import surface

C = 299_792_458.0
EARTH_RADIUS_M = 6371.0e3


def horizon_m(h1_m, h2_m=0.0, k_factor: float = 4.0 / 3.0):
    """Radio horizon distance (m) between antennas at ``h1_m`` and ``h2_m`` over an Earth of radius ``k a``."""
    ae = k_factor * EARTH_RADIUS_M
    h1, h2 = np.asarray(h1_m, dtype=float), np.asarray(h2_m, dtype=float)
    return np.sqrt(2 * ae * h1 + h1**2) + np.sqrt(2 * ae * h2 + h2**2)


def break_distance_m(h1_m, h2_m, freq_hz):
    """Distance of the last two-ray maximum on a flat sea, ``4 h1 h2 / lambda``: beyond it the two rays
    only cancel more and more, and the field falls as the fourth power of range."""
    return 4 * np.asarray(h1_m, dtype=float) * np.asarray(h2_m, dtype=float) * np.asarray(freq_hz, dtype=float) / C


def first_null_m(h1_m, h2_m, freq_hz):
    """Distance of the outermost two-ray null on a flat sea with reflection -1: ``2 h1 h2 / lambda``."""
    return break_distance_m(h1_m, h2_m, freq_hz) / 2


def d06_m(h1_m, h2_m, freq_hz, k_factor: float = 4.0 / 3.0, samples: int = 400):
    """Distance at which the curved sea first reaches 0.6 of the first Fresnel zone of the direct ray.

    Found by bisection on the exact clearance over an Earth of radius ``k a``; it is the end of the
    region where two rays describe the field (Recommendation ITU-R P.1546 gives a closed form for
    ``k = 4/3``: :func:`d06_p1546_m`).
    """
    lam = C / float(freq_hz)
    ae = k_factor * EARTH_RADIUS_M
    t = np.linspace(0.0, 1.0, samples)[1:-1]

    def ratio(d):
        x = t * d
        bulge = x * (d - x) / (2 * ae)
        ray = h1_m + (h2_m - h1_m) * t
        f1 = np.sqrt(lam * x * (d - x) / d)
        return np.min((ray - bulge) / f1)

    lo, hi = 1.0, float(horizon_m(h1_m, h2_m, k_factor))
    if ratio(hi) >= 0.6:
        return hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ratio(mid) >= 0.6 else (lo, mid)
    return 0.5 * (lo + hi)


def d06_p1546_m(h1_m, h2_m, freq_hz):
    """Recommendation ITU-R P.1546's closed form for the 0.6 Fresnel-clearance distance (k = 4/3), in m:
    ``df dLoS / (df + dLoS)`` with ``df = 0.0000389 f_MHz h1 h2`` km and ``dLoS = 4.1 (sqrt h1 + sqrt h2)`` km.
    Sun et al. (2026) use it, with the frequency in GHz and the constants scaled by 1000."""
    df = 0.0000389 * (float(freq_hz) / 1e6) * h1_m * h2_m
    dl = 4.1 * (np.sqrt(h1_m) + np.sqrt(h2_m))
    return 1e3 * df * dl / (df + dl)


@dataclass
class Geometry:
    """The two rays between antennas at ``h1`` and ``h2`` (m) a ground range ``d`` (m) apart."""

    d: np.ndarray        # ground range (m)
    d1: np.ndarray       # ground range from antenna 1 to the reflection point (m)
    d2: np.ndarray       # ... and from the reflection point to antenna 2 (m)
    direct: np.ndarray   # length of the direct ray (m)
    reflected: np.ndarray  # length of the reflected ray (m)
    grazing: np.ndarray  # grazing angle at the reflection point (rad)
    divergence: np.ndarray  # divergence factor D
    visible: np.ndarray  # True where both rays clear the Earth

    @property
    def delta(self) -> np.ndarray:
        """Path difference reflected - direct (m)."""
        return self.reflected - self.direct


def geometry(d_m, h1_m, h2_m, k_factor: float = 4.0 / 3.0) -> Geometry:
    """Direct and sea-reflected rays over an Earth of effective radius ``k a`` (all lengths in m).

    ``d_m``, ``h1_m`` and ``h2_m`` broadcast together, so the same call gives the rays along a range
    or up a mast. Where the reflection point does not exist (beyond the horizon) ``visible`` is False
    and the ray quantities are NaN.
    """
    ae = k_factor * EARTH_RADIUS_M
    d, h1, h2 = np.broadcast_arrays(np.asarray(d_m, dtype=float), np.asarray(h1_m, dtype=float),
                                    np.asarray(h2_m, dtype=float))
    swap = h2 > h1                                          # the cubic puts the point nearer the lower antenna
    ha, hb = np.where(swap, h2, h1), np.where(swap, h1, h2)
    p = (2 / np.sqrt(3)) * np.sqrt(ae * (ha + hb) + d**2 / 4)
    arg = np.clip(2 * ae * (ha - hb) * d / p**3, -1.0, 1.0)
    phi = np.arccos(arg)
    da = d / 2 + p * np.cos((phi + np.pi) / 3)              # from the higher antenna
    da = np.clip(da, 0.0, d)
    d1 = np.where(swap, d - da, da)
    d2 = d - d1
    th, th1 = d / ae, d1 / ae
    tx = np.stack([np.zeros_like(d), ae + h1])
    rx = np.stack([(ae + h2) * np.sin(th), (ae + h2) * np.cos(th)])
    pt = np.stack([ae * np.sin(th1), ae * np.cos(th1)])
    r1 = np.hypot(*(tx - pt))
    r2 = np.hypot(*(rx - pt))
    rd = np.hypot(*(tx - rx))
    normal = pt / ae
    with np.errstate(invalid="ignore", divide="ignore"):
        sin1 = np.sum((tx - pt) * normal, axis=0) / r1
        sin2 = np.sum((rx - pt) * normal, axis=0) / r2
    visible = (d < horizon_m(h1, h2, k_factor)) & (sin1 > 0) & (sin2 > 0)
    psi = np.arcsin(np.clip(0.5 * (sin1 + sin2), 1e-12, 1.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        div = 1.0 / np.sqrt(1 + 2 * d1 * d2 / (ae * np.maximum(d, 1e-9) * np.tan(psi)))
    nan = np.nan
    return Geometry(d, d1, d2, rd, np.where(visible, r1 + r2, nan), np.where(visible, psi, nan),
                    np.where(visible, div, nan), visible)


def smooth_earth_db(d_m, h1_m, h2_m, freq_hz, k_factor: float = 4.0 / 3.0):
    """Field relative to free space (dB, negative) for diffraction over a smooth sphere.

    The first-term residue formula of Recommendation ITU-R P.526 for horizontal polarization
    (``beta = 1``, which also holds for vertical polarization over the sea above a few hundred MHz):
    ``F(X) + G(Y1) + G(Y2)`` with ``X = 2.188 f^(1/3) a_e^(-2/3) d`` and ``Y = 9.575e-3 f^(2/3) a_e^(-1/3) h``
    (f in MHz, a_e and d in km, h in m). Valid beyond the horizon; nearer in it is only a bridge.
    """
    f = float(freq_hz) / 1e6
    ae = k_factor * EARTH_RADIUS_M / 1e3
    x = 2.188 * f ** (1 / 3) * ae ** (-2 / 3) * (np.asarray(d_m, dtype=float) / 1e3)

    def big_f(x):
        x = np.maximum(x, 1e-9)
        return np.where(x >= 1.6, 11 + 10 * np.log10(x) - 17.6 * x, -20 * np.log10(x) - 5.6488 * x**1.425)

    def big_g(h):
        b = 9.575e-3 * f ** (2 / 3) * ae ** (-1 / 3) * np.asarray(h, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            hi = 17.6 * np.sqrt(np.maximum(b - 1.1, 1e-12)) - 5 * np.log10(np.maximum(b - 1.1, 1e-12)) - 8
        lo = 20 * np.log10(b + 0.1 * b**3 + 1e-30)
        return np.where(b > 2, hi, lo)

    return big_f(x) + big_g(h1_m) + big_g(h2_m)


def duct_effective_height_m(duct_m, h1_m, h2_m):
    """Effective height of the evaporation duct's reflecting layer (Wang et al. 2025):
    ``h_d + 0.157 (h_d + h1 + h2)``."""
    return duct_m + 0.157 * (duct_m + np.asarray(h1_m, dtype=float) + np.asarray(h2_m, dtype=float))


def duct_leakage_exponent(freq_hz):
    """Feng et al.'s (2026) evaporation-duct attenuation factor ``a_ED = 2.1 f_GHz^-1.021``."""
    return 2.1 * (np.asarray(freq_hz, dtype=float) / 1e9) ** -1.021


@dataclass
class SeaPath:
    """Everything about one over-sea path, in the units the arguments say.

    ``pol`` is ``"H"`` or ``"V"``; ``wind_ms`` sets the sea's roughness (0 for a flat sea);
    ``shadowing`` switches on Smith's function, which at the very low grazing angles of long paths
    removes far more of the reflection than measurements show (see :mod:`.surface`), so it is off by
    default; ``duct_m`` adds a third ray from an evaporation duct of that height (0 for none).
    """

    freq_hz: float
    h1_m: float
    h2_m: float
    pol: str = "H"
    wind_ms: float = 5.0
    k_factor: float = 4.0 / 3.0
    shadowing: bool = False
    duct_m: float = 0.0
    roughness_model: str = "miller-brown"

    @property
    def wavelength_m(self) -> float:
        return C / self.freq_hz

    @property
    def horizon(self) -> float:
        return float(horizon_m(self.h1_m, self.h2_m, self.k_factor))

    @property
    def d06(self) -> float:
        return d06_m(self.h1_m, self.h2_m, self.freq_hz, self.k_factor)

    def reflection(self, geo: Geometry) -> np.ndarray:
        """Effective reflection coefficient ``Gamma D rho (S)`` of the sea along ``geo``."""
        psi = np.nan_to_num(geo.grazing, nan=1e-6)
        gamma = surface.reflection(psi, self.freq_hz, self.pol)
        rho = surface.roughness(psi, self.freq_hz, surface.wave_height_m(self.wind_ms), self.roughness_model)
        eff = gamma * np.nan_to_num(geo.divergence, nan=0.0) * rho
        if self.shadowing and self.wind_ms > 0:
            eff = eff * surface.shadowing(psi, surface.slope_rms(self.wind_ms))
        return np.where(geo.visible, eff, 0.0)


def _ray_sum(path: SeaPath, d, h2, jitter_m=0.0, rng=None):
    """Complex field relative to free space from the direct, sea and (optional) duct rays."""
    geo = geometry(d, path.h1_m, h2, path.k_factor)
    k = 2 * np.pi / path.wavelength_m
    delta = np.nan_to_num(geo.delta, nan=0.0)
    if jitter_m:
        rng = np.random.default_rng() if rng is None else rng
        delta = delta + rng.normal(0.0, jitter_m, np.shape(delta))
    field = 1 + path.reflection(geo) * np.exp(-1j * k * delta)
    if path.duct_m > 0:
        he = duct_effective_height_m(path.duct_m, path.h1_m, h2)
        dd = np.asarray(geo.d, dtype=float)
        dprime = np.hypot(dd, 2 * he - path.h1_m - h2) - np.hypot(dd, path.h1_m - h2)
        field = field - np.exp(-1j * k * dprime)
    return field, geo


def propagation_factor_db(path: SeaPath, d_m, h2_m=None, jitter_m: float = 0.0, rng=None):
    """Field relative to free space (dB) along range ``d_m`` (m) or up a mast ``h2_m`` (m).

    Inside ``d06`` it is the ray sum. Past the horizon it is smooth-earth diffraction, and between the
    two a straight line in dB. With an evaporation duct the duct ray is added to the rays inside the
    horizon and added in power to the diffracted field beyond it, both less the leakage loss beyond
    ``d06``. ``jitter_m`` adds Dahman's Gaussian jitter to the path difference.
    """
    h2 = path.h2_m if h2_m is None else h2_m
    d, h2 = np.broadcast_arrays(np.asarray(d_m, dtype=float), np.asarray(h2, dtype=float))
    field, geo = _ray_sum(path, d, h2, jitter_m, rng)
    rays_db = 20 * np.log10(np.abs(field) + 1e-12)
    hor = horizon_m(path.h1_m, h2, path.k_factor)
    d06 = np.vectorize(lambda hh: d06_m(path.h1_m, hh, path.freq_hz, path.k_factor))(h2) if np.ndim(h2) else \
        d06_m(path.h1_m, float(h2), path.freq_hz, path.k_factor)
    d06 = np.broadcast_to(d06, d.shape)
    diff_db = smooth_earth_db(np.maximum(d, hor), path.h1_m, h2, path.freq_hz, path.k_factor)
    # the bridge: two rays at d06 (without the duct ray, which is handled apart) to diffraction at the horizon
    two = SeaPath(**{**path.__dict__, "duct_m": 0.0})
    f06, _ = _ray_sum(two, d06, h2)
    a_db = 20 * np.log10(np.abs(f06) + 1e-12)
    b_db = smooth_earth_db(hor, path.h1_m, h2, path.freq_hz, path.k_factor)
    frac = np.clip((d - d06) / np.maximum(hor - d06, 1e-9), 0.0, 1.0)
    bridge_db = a_db + frac * (b_db - a_db)
    beyond = d >= hor
    middle = (d > d06) & ~beyond
    if path.duct_m > 0:
        leak = np.where(d > d06, 10 * duct_leakage_exponent(path.freq_hz) * np.log10(np.maximum(d, 1) / d06), 0.0)
        # outside the two-ray region the duct ray adds in power to whatever the surface rays give
        surf_db = np.where(beyond, diff_db, bridge_db)
        dprime_field = 1.0
        mixed = 10 * np.log10(10 ** (surf_db / 10) + dprime_field) - leak
        # hand over from the phasor sum to the power sum across d06 .. 1.3 d06 so the curve does not jump
        w = np.clip((d - d06) / (0.3 * d06), 0.0, 1.0)
        out = np.where(d > d06, (1 - w) * (rays_db - leak) + w * mixed, rays_db - leak)
    else:
        out = np.where(beyond, diff_db, np.where(middle, bridge_db, rays_db))
    return out


def path_loss_db(path: SeaPath, d_m, h2_m=None, **kw):
    """Basic transmission loss (dB) between isotropic antennas: free-space loss less the propagation factor."""
    d = np.asarray(d_m, dtype=float)
    fspl = 20 * np.log10(4 * np.pi * np.maximum(d, 1.0) / (C / path.freq_hz))
    return fspl - propagation_factor_db(path, d, h2_m, **kw)


def two_ray_flat_db(d_m, h1_m, h2_m, freq_hz):
    """Textbook two-ray loss over a flat perfect reflector, ``-10 log10((lambda / 4 pi d)^2 (2 sin(2 pi h1 h2 / lambda d))^2)``."""
    d = np.asarray(d_m, dtype=float)
    lam = C / freq_hz
    return -10 * np.log10((lam / (4 * np.pi * d)) ** 2 * (2 * np.sin(2 * np.pi * h1_m * h2_m / (lam * d))) ** 2 + 1e-30)


def fading_series(path: SeaPath, d_m: float, delta_walk_m, jitter_m: float, snr_db: float | None = None, rng=None):
    """Received power (dB re free space) as the path difference wanders: Dahman et al.'s model.

    ``delta_walk_m`` is the slowly varying change of the path difference (m) at each sample, added to
    the geometric one at range ``d_m``; ``jitter_m`` is the Gaussian jitter that makes the fast fading.
    ``snr_db`` adds receiver noise at that mean signal-to-noise ratio.
    """
    rng = np.random.default_rng() if rng is None else rng
    walk = np.asarray(delta_walk_m, dtype=float)
    geo = geometry(d_m, path.h1_m, path.h2_m, path.k_factor)
    k = 2 * np.pi / path.wavelength_m
    delta = float(np.nan_to_num(geo.delta, nan=0.0)) + walk + rng.normal(0.0, jitter_m, walk.shape)
    gamma = complex(np.ravel(path.reflection(geo))[0])
    field = 1 + gamma * np.exp(-1j * k * delta)
    if snr_db is not None:
        sigma = np.sqrt(10 ** (-snr_db / 10) / 2)
        field = field + sigma * (rng.normal(size=walk.shape) + 1j * rng.normal(size=walk.shape))
    return 20 * np.log10(np.abs(field) + 1e-12)


def drift_walk(n: int, rng=None, span_m: float = 0.05, floor_max_m: float = 0.10, step_m: float = 2e-6,
               memory: float = 0.995) -> np.ndarray:
    """A slowly wandering path difference (m), as Dahman et al. describe their ducting periods.

    It stays within ``span_m`` (5 cm) of a floor drawn between 0 and ``floor_max_m`` (10 cm), and moves
    smoothly: each sample's speed keeps ``memory`` of the last and gains a Gaussian kick of ``step_m``.
    At 10 samples a second the defaults move it a centimetre or so a minute.
    """
    rng = np.random.default_rng() if rng is None else rng
    lo = rng.uniform(0.0, floor_max_m)
    x = np.empty(n)
    x[0] = lo + span_m / 2
    v = 0.0
    kicks = rng.normal(0.0, step_m, n)
    for i in range(1, n):
        v = memory * v + kicks[i]
        x[i] = x[i - 1] + v
        if x[i] < lo or x[i] > lo + span_m:
            v = -v
            x[i] = min(max(x[i], lo), lo + span_m)
    return x


def small_scale_fading_db(power_db, samples_per_minute: int) -> np.ndarray:
    """Power about its one-minute local mean (dB), the way Dahman et al. extract small-scale fading:
    a moving average of linear power over a minute, edges dropped."""
    lin = 10 ** (np.asarray(power_db, dtype=float) / 10)
    k = int(samples_per_minute)
    mean = np.convolve(lin, np.ones(k) / k, mode="same")
    return (np.asarray(power_db) - 10 * np.log10(mean))[k:-k]
