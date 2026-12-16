"""HF antennas over real ground: elevation patterns, gain and directivity.

Where an HF antenna puts its power in elevation decides what a skywave radar
can reach: a one-hop path to 3000 km leaves the ground at 3 to 8 degrees, and
most antennas radiate little there. The pattern is set less by the antenna
than by the ground under and in front of it. A wave reflected from the ground
adds to the direct wave with the ground's Fresnel reflection coefficient:

* **Horizontal polarization** reflects with a coefficient near -1 from any
  ground, so the pattern is ``2 sin(k h sin(elev))``: zero on the horizon, first
  lobe at ``sin(elev) = wavelength / (4 h)``. Low angles need height.
* **Vertical polarization** reflects with +1 from a perfect conductor (full
  gain on the horizon) but real ground has a pseudo-Brewster angle, below which
  the reflection turns negative and cancels the direct wave. Over sea water
  that angle is under a degree; over dry ground it is 14.5 degrees. Low angles
  need the sea, or a very large metal ground screen.

Antennas here, all on one interface (:meth:`gain`, power gain per polarization):

==================  ==========================================================
:class:`Monopole`    vertical wire on the ground, any height
:class:`HorizontalDipole`  horizontal wire at a height
:class:`Directional` a broadband directional element given by its free-space
                     beamwidths (a log-periodic, for instance)
:class:`LinearArray` a line of any of these, one or two rows, steered, tapered
:class:`Curtain`     stacked horizontal dipoles in front of a reflecting screen
==================  ==========================================================

Method. Currents are assumed (sinusoidal on wires, equal on array elements);
the far field is the sum of the direct wave and the ground-reflected wave.
Gain is referred to the power the same currents radiate over a perfectly
conducting ground, found by integrating the pattern, so power absorbed by real
ground shows up as lost gain. This is the reflection-coefficient method of
ITU-R Rec. BS.705 and of NEC-2's far field; it leaves out the change of feed
impedance with ground type and coupling between array elements.
``tests/test_hf_antennas.py`` checks it against stored NEC-2 results and the
examples in BS.705, and against NEC-2 itself where PyNEC is installed.

Metal ground screens are not modelled. Skywave radars lay mesh screens 100 to
200 m out in front of their transmit elements to raise low-angle gain
(Fabrizio, sec. 3.2.1). A reflection-point model would make such a screen look
as good as a perfect ground, but low-angle radiation from an antenna on the
ground forms over a Fresnel zone that reaches about ``wavelength / sin(elev)^2``
in front of it (2.6 km at 5 degrees and 15 MHz), and what the screen recovers
of that is a diffraction problem. The "perfect" ground gives the limit an
endless screen would reach.

References: ITU-R Rec. BS.705, "HF transmitting and receiving antennas
characteristics and diagrams"; ITU-R Rec. P.527, "Electrical characteristics of
the surface of the Earth"; G. J. Burke and A. J. Poggio, "Numerical
Electromagnetics Code (NEC) - Method of Moments," Lawrence Livermore Laboratory,
1981; A. A. Kolosov et al., *Over-the-Horizon Radar*, Artech House, 1987,
sec. 9.2.1 (antenna requirements); G. A. Fabrizio, *High Frequency
Over-the-Horizon Radar*, McGraw-Hill, 2013, sec. 3.2 (antenna elements, arrays).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

C_M_PER_US = 299.792458          # metres per microsecond: wavelength [m] = C_M_PER_US / f [MHz]


@dataclass(frozen=True)
class Ground:
    """Electrical constants of the ground: relative permittivity and conductivity (S/m)."""

    eps_r: float
    sigma: float
    name: str = ""

    @property
    def perfect(self) -> bool:
        return not np.isfinite(self.sigma)

    def n2(self, f_mhz: float) -> complex:
        """Complex relative permittivity, ``eps_r - j sigma / (omega eps0)``."""
        return complex(self.eps_r, -17975.1 * self.sigma / f_mhz)

    def reflection(self, elev_rad, f_mhz: float):
        """Fresnel reflection coefficients (vertical, horizontal polarization) at elevation ``elev_rad``."""
        s = np.sin(np.asarray(elev_rad, dtype=float))
        if self.perfect:
            return np.ones_like(s, dtype=complex), -np.ones_like(s, dtype=complex)
        n2 = self.n2(f_mhz)
        root = np.sqrt(n2 - (1.0 - s * s))
        return (n2 * s - root) / (n2 * s + root), (s - root) / (s + root)

    def brewster_deg(self, f_mhz: float) -> float:
        """Pseudo-Brewster angle: the elevation where the vertical reflection coefficient is smallest."""
        if self.perfect:
            return 0.0
        e = np.radians(np.linspace(0.01, 89.9, 9000))
        return float(np.degrees(e[np.argmin(np.abs(self.reflection(e, f_mhz)[0]))]))


GROUNDS = {
    "perfect": Ground(1.0, np.inf, "perfect conductor"),
    "sea": Ground(80.0, 5.0, "sea water"),
    "wet": Ground(30.0, 0.02, "wet ground"),
    "dry": Ground(15.0, 0.001, "dry ground"),
    "very dry": Ground(3.0, 1e-4, "very dry ground"),
}


def as_ground(g) -> Ground:
    return g if isinstance(g, Ground) else GROUNDS[g]


@lru_cache(maxsize=None)
def _nodes(n: int):
    return np.polynomial.legendre.leggauss(n)


def _gauss(n: int, a: float, b: float):
    x, w = _nodes(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


class Antenna:
    """Base class. Subclasses give :meth:`_power`, the radiated intensity per polarization in arbitrary units."""

    efficiency_db: float = 0.0       # ohmic and matching loss (<= 0)

    def _power(self, elev, az, f_mhz: float, ground: Ground):
        raise NotImplementedError

    def _az_points(self, f_mhz: float) -> int:
        return 361

    def band_mhz(self, f_mhz: float | None = None) -> tuple[float, float]:
        """Frequencies the antenna is usable at. Unlimited unless a subclass says otherwise."""
        return 0.0, np.inf

    def _integral(self, f_mhz: float, ground: Ground) -> float:
        """Intensity integrated over the sky, by Gauss-Legendre in sin(elevation) and the trapezoid rule in azimuth."""
        key = (round(f_mhz, 6), ground)
        cache = self.__dict__.setdefault("_cache", {})
        if key not in cache:
            s, ws = _gauss(96, 0.0, 1.0)
            n_az = self._az_points(f_mhz)
            az = np.linspace(-np.pi, np.pi, n_az, endpoint=False)
            pv, ph = self._power(np.arcsin(s)[:, None], az[None, :], f_mhz, ground)
            cache[key] = float(np.sum(ws[:, None] * (pv + ph)) * 2 * np.pi / n_az)
        return cache[key]

    def gain(self, elev_deg, az_deg, f_mhz: float, ground="perfect"):
        """Power gain over isotropic (linear) in the vertical and horizontal polarizations: ``(g_v, g_h)``.

        ``az_deg`` is measured from the antenna's boresight. Input power is what the same currents radiate
        over a perfect ground, times the antenna's efficiency.
        """
        g = as_ground(ground)
        pv, ph = self._power(np.radians(np.asarray(elev_deg, dtype=float)), np.radians(np.asarray(az_deg, dtype=float)),
                             f_mhz, g)
        k = 4 * np.pi * 10 ** (self.efficiency_db / 10) / self._integral(f_mhz, GROUNDS["perfect"])
        return k * pv, k * ph

    def gain_dbi(self, elev_deg, az_deg, f_mhz: float, ground="perfect"):
        """Total gain in dBi (both polarizations)."""
        gv, gh = self.gain(elev_deg, az_deg, f_mhz, ground)
        return 10 * np.log10(np.maximum(gv + gh, 1e-30))

    def directivity(self, elev_deg, az_deg, f_mhz: float, ground="perfect"):
        """Directivity (linear): intensity over its mean across the whole sphere, ground loss and efficiency
        divided out. It is what sets a receiving antenna's signal-to-noise ratio when external noise dominates."""
        g = as_ground(ground)
        pv, ph = self._power(np.radians(np.asarray(elev_deg, dtype=float)), np.radians(np.asarray(az_deg, dtype=float)),
                             f_mhz, g)
        return 4 * np.pi * (pv + ph) / self._integral(f_mhz, g)

    def ground_loss_db(self, f_mhz: float, ground) -> float:
        """Power radiated over this ground relative to a perfect ground, dB (<= 0): what the ground absorbs."""
        return float(10 * np.log10(self._integral(f_mhz, as_ground(ground)) / self._integral(f_mhz, GROUNDS["perfect"])))


@dataclass
class Monopole(Antenna):
    """Vertical wire of ``height_m`` standing on the ground, fed at its base, with a sinusoidal current."""

    height_m: float
    efficiency_db: float = 0.0

    def _power(self, elev, az, f_mhz, ground):
        k = 2 * np.pi * f_mhz / C_M_PER_US
        z, w = _gauss(40, 0.0, self.height_m)
        elev = np.asarray(elev, dtype=float)
        e = elev[..., None]
        rho = ground.reflection(e, f_mhz)[0]
        cur = np.sin(k * (self.height_m - z))
        ph = k * z * np.sin(e)
        f = np.sum(w * cur * (np.exp(1j * ph) + rho * np.exp(-1j * ph)), axis=-1)
        pv = np.abs(np.cos(elev) * f) ** 2
        pv = pv + 0.0 * np.asarray(az, dtype=float)                   # same in every azimuth
        return pv, np.zeros_like(pv)


@dataclass
class HorizontalDipole(Antenna):
    """Horizontal centre-fed wire, ``length_m`` long, ``height_m`` above ground. Boresight is broadside to the wire."""

    length_m: float
    height_m: float
    efficiency_db: float = 0.0

    def _wire(self, elev, az, f_mhz):
        k = 2 * np.pi * f_mhz / C_M_PER_US
        half = self.length_m / 2
        c = np.cos(elev) * np.sin(az)                                 # cosine of the angle from the wire
        s2 = np.maximum(1.0 - c * c, 1e-12)
        return (np.cos(k * half * c) - np.cos(k * half)) / s2         # over sin^2: the projections follow in _power

    def _power(self, elev, az, f_mhz, ground):
        elev, az = np.broadcast_arrays(np.asarray(elev, dtype=float), np.asarray(az, dtype=float))
        k = 2 * np.pi * f_mhz / C_M_PER_US
        rv, rh = ground.reflection(elev, f_mhz)
        img = np.exp(-2j * k * self.height_m * np.sin(elev))
        p = self._wire(elev, az, f_mhz)
        eh = p * np.cos(az) * (1.0 + rh * img)
        ev = p * np.sin(elev) * np.sin(az) * (1.0 - rv * img)
        return np.abs(ev) ** 2, np.abs(eh) ** 2


@dataclass
class Directional(Antenna):
    """A directional element described by its free-space main lobe, such as a log-periodic antenna.

    The two half-power beamwidths give the lobe (``cos^n`` shapes) and ``back_db`` the level behind it;
    :meth:`free_space_dbi` is the gain that shape implies. ``height_wl`` is the height of the phase centre in
    wavelengths, which a log-periodic keeps roughly constant with frequency. ``pol`` is "v" or "h".
    """

    pol: str = "v"
    az_beam_deg: float = 110.0
    el_beam_deg: float = 65.0
    back_db: float = -15.0
    height_wl: float = 0.2
    efficiency_db: float = 0.0

    def _free(self, elev, az):
        na = np.log(0.5) / np.log(np.cos(np.radians(self.az_beam_deg / 2)))
        ne = np.log(0.5) / np.log(np.cos(np.radians(self.el_beam_deg / 2)))
        lobe = np.where(np.cos(az) > 0, np.abs(np.cos(az)) ** na, 0.0)
        return np.maximum(lobe, 10 ** (self.back_db / 10)) * np.cos(elev) ** ne

    def free_space_dbi(self) -> float:
        """Gain of the lobe alone, with no ground."""
        s, ws = _gauss(96, -1.0, 1.0)
        az = np.linspace(-np.pi, np.pi, 720, endpoint=False)
        total = np.sum(ws[:, None] * self._free(np.arcsin(s)[:, None], az[None, :])) * 2 * np.pi / az.size
        return float(10 * np.log10(4 * np.pi / total))

    def _power(self, elev, az, f_mhz, ground):
        elev, az = np.broadcast_arrays(np.asarray(elev, dtype=float), np.asarray(az, dtype=float))
        rv, rh = ground.reflection(elev, f_mhz)
        img = np.exp(-4j * np.pi * self.height_wl * np.sin(elev))
        free = self._free(elev, az)
        if self.pol == "v":
            pv = free * np.abs(1.0 + rv * img) ** 2
            return pv, np.zeros_like(pv)
        ph = free * np.abs(1.0 + rh * img) ** 2
        return np.zeros_like(ph), ph


@dataclass
class LinearArray(Antenna):
    """``n`` equal elements in a line across the boresight, ``spacing_m`` apart, phased to steer in azimuth.

    ``rows = 2`` adds a second line ``row_spacing_m`` behind the first, phased to cancel radiation to the rear
    (an endfire pair). ``taper`` is "uniform" or "hamming" (lower sidelobes, a wider beam). Element currents
    are taken as equal: coupling between elements is ignored, which is reasonable near half-wave spacing.
    """

    element: Antenna
    n: int
    spacing_m: float
    steer_deg: float = 0.0
    rows: int = 1
    row_spacing_m: float = 0.0
    taper: str = "uniform"
    efficiency_db: float = 0.0
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def length_m(self) -> float:
        return (self.n - 1) * self.spacing_m

    def weights(self) -> np.ndarray:
        if self.taper == "uniform":
            return np.ones(self.n)
        if self.taper == "hamming":
            return np.hamming(self.n) if self.n > 1 else np.ones(1)
        raise ValueError("taper must be 'uniform' or 'hamming'")

    def _az_points(self, f_mhz):
        return int(max(361, 16 * self.length_m * f_mhz / C_M_PER_US + 64))

    def array_factor(self, elev, az, f_mhz):
        """|array factor|^2, 1 on the steered beam (for the elevation the element pattern peaks near, 10 deg)."""
        k = 2 * np.pi * f_mhz / C_M_PER_US
        u = np.cos(elev) * np.sin(az) - np.cos(np.radians(10.0)) * np.sin(np.radians(self.steer_deg))
        w = self.weights()
        x = k * self.spacing_m * u
        if self.taper == "uniform":
            num, den = np.sin(self.n * x / 2), np.sin(x / 2)
            af = np.where(np.abs(den) > 1e-9, num / np.where(np.abs(den) > 1e-9, den, 1.0), float(self.n)) / self.n
            return af ** 2
        key = ("array factor", self.n, self.taper)
        if key not in self._cache:                                    # |AF|^2 is periodic in x: tabulate one period
            grid = np.linspace(0.0, 2 * np.pi, 16 * self.n + 1)
            self._cache[key] = grid, np.abs(np.exp(1j * np.outer(grid, np.arange(self.n))) @ w) ** 2 / w.sum() ** 2
        grid, table = self._cache[key]
        return np.interp(np.mod(x, 2 * np.pi), grid, table)

    def _power(self, elev, az, f_mhz, ground):
        elev, az = np.asarray(elev, dtype=float), np.asarray(az, dtype=float)
        pv, ph = self.element._power(elev, az, f_mhz, ground)      # before broadcasting: elements are cheap per elevation
        elev, az = np.broadcast_arrays(elev, az)
        f = self.array_factor(elev, az, f_mhz)
        if self.rows == 2:
            k = 2 * np.pi * f_mhz / C_M_PER_US
            psi = k * self.row_spacing_m
            f = f * np.abs(1.0 - np.exp(-1j * psi * (1.0 + np.cos(elev) * np.cos(az)))) ** 2 / 4.0
        return pv * f, ph * f

    def beamwidth_deg(self, f_mhz: float) -> float:
        """Half-power azimuth beamwidth at broadside (0.886 wavelength / length for uniform weights)."""
        az = np.radians(np.linspace(0.0, 90.0, 180001))
        f = self.array_factor(np.radians(10.0), az + np.radians(self.steer_deg), f_mhz)
        below = np.nonzero(f < 0.5)[0]
        return float(2 * np.degrees(az[below[0]])) if below.size else 180.0


@dataclass
class Curtain(Antenna):
    """Dipole curtain: ``m`` half-wave horizontal dipoles side by side and ``n`` rows stacked half a wavelength
    apart, the lowest ``h_wl`` wavelengths up, a quarter wavelength in front of a reflecting screen
    ("HR m/n/h" in the broadcasting notation of ITU-R BS.705). All lengths scale from ``design_mhz``.
    """

    m: int = 4
    n: int = 4
    h_wl: float = 0.5
    design_mhz: float = 15.0
    efficiency_db: float = 0.0

    def band_mhz(self, f_mhz=None):
        """0.7 to 1.4 times the design frequency, the range ITU-R BS.705 gives patterns for."""
        return 0.7 * self.design_mhz, 1.4 * self.design_mhz

    def _power(self, elev, az, f_mhz, ground):
        elev, az = np.broadcast_arrays(np.asarray(elev, dtype=float), np.asarray(az, dtype=float))
        lam0 = C_M_PER_US / self.design_mhz
        k = 2 * np.pi * f_mhz / C_M_PER_US
        dip = HorizontalDipole(lam0 / 2, 0.0)
        p = dip._wire(elev, az, f_mhz)
        rv, rh = ground.reflection(elev, f_mhz)
        heights = ((self.h_wl + 0.5 * np.arange(self.n)) * lam0).reshape((self.n,) + (1,) * elev.ndim)
        up = np.exp(1j * k * heights * np.sin(elev)[None])
        col_h = np.sum(up + rh[None] / up, axis=0)                    # rows and their ground images
        col_v = np.sum(up - rv[None] / up, axis=0)
        x = k * (lam0 / 2) * np.cos(elev) * np.sin(az)                 # dipoles side by side, half a design wavelength apart
        den = np.sin(x / 2)
        side = np.where(np.abs(den) > 1e-9, np.sin(self.m * x / 2) / np.where(np.abs(den) > 1e-9, den, 1.0), float(self.m))
        screen = 2 * np.sin(k * (lam0 / 4) * np.cos(elev) * np.cos(az)) * (np.cos(az) > 0)
        common = p * side * screen
        return np.abs(common * np.sin(elev) * np.sin(az) * col_v) ** 2, np.abs(common * np.cos(az) * col_h) ** 2


@dataclass
class Banded(Antenna):
    """Several antennas that share a site, each used over its own band (a low-band and a high-band curtain,
    say). The one whose band holds the frequency is used; where bands overlap, the first listed."""

    antennas: list

    def _pick(self, f_mhz: float) -> Antenna:
        for a in self.antennas:
            lo, hi = a.band_mhz()
            if lo <= f_mhz <= hi:
                return a
        return min(self.antennas, key=lambda a: min(abs(f_mhz - b) for b in a.band_mhz()))

    def band_mhz(self, f_mhz=None):
        bands = [a.band_mhz() for a in self.antennas]
        return min(b[0] for b in bands), max(b[1] for b in bands)

    def _az_points(self, f_mhz):
        return self._pick(f_mhz)._az_points(f_mhz)

    def _power(self, elev, az, f_mhz, ground):
        return self._pick(f_mhz)._power(elev, az, f_mhz, ground)

    def _integral(self, f_mhz, ground):
        return self._pick(f_mhz)._integral(f_mhz, ground)


@dataclass
class PatternSummary:
    peak_dbi: float
    takeoff_deg: float          # elevation of the peak
    low_deg: float              # lowest elevation within 3 dB of the peak
    high_deg: float             # highest
    gain_at_5_deg: float        # gain at 5 degrees elevation, dBi
    ground_loss_db: float


def summarize(ant: Antenna, f_mhz: float, ground="perfect", az_deg: float = 0.0) -> PatternSummary:
    """Peak gain and where in elevation it lies, on the given azimuth."""
    e = np.linspace(0.25, 89.75, 359)
    g = ant.gain_dbi(e, az_deg, f_mhz, ground)
    i = int(np.argmax(g))
    near = np.nonzero(g >= g[i] - 3.0)[0]
    lo = near[near <= i]
    hi = near[near >= i]
    run_lo = lo[np.concatenate([[True], np.diff(lo) == 1])[::-1].cumprod()[::-1].astype(bool)] if lo.size else lo
    run_hi = hi[np.concatenate([[True], np.diff(hi) == 1]).cumprod().astype(bool)] if hi.size else hi
    return PatternSummary(float(g[i]), float(e[i]), float(e[run_lo[0]] if run_lo.size else e[i]),
                          float(e[run_hi[-1]] if run_hi.size else e[i]), float(ant.gain_dbi(5.0, az_deg, f_mhz, ground)),
                          ant.ground_loss_db(f_mhz, ground))


def azimuth_beamwidth_deg(ant: Antenna, f_mhz: float, ground="perfect", elev_deg: float = 10.0) -> float:
    """Half-power width in azimuth of the lobe that holds the peak, at one elevation (360 if there is none)."""
    key = ("az width", round(f_mhz, 6), as_ground(ground), float(elev_deg))
    cache = ant.__dict__.setdefault("_cache", {})
    if key not in cache:
        cache[key] = _azimuth_beamwidth_deg(ant, f_mhz, ground, elev_deg)
    return cache[key]


def _azimuth_beamwidth_deg(ant: Antenna, f_mhz: float, ground, elev_deg: float) -> float:
    az = np.linspace(-180.0, 180.0, 72001)
    gv, gh = ant.gain(elev_deg, az, f_mhz, ground)
    g = gv + gh
    i = int(np.argmax(g))
    low = g < 0.5 * g[i]
    if not low.any():
        return 360.0
    right = np.nonzero(np.roll(low, -i))[0]             # steps to the first half-power point on each side
    left = np.nonzero(np.roll(low[::-1], -(g.size - 1 - i)))[0]
    return float(min((right[0] + left[0]) * (az[1] - az[0]), 360.0))


KITS = {
    "monopole": "one quarter-wave vertical monopole",
    "dipole": "one half-wave horizontal dipole, half a wavelength up",
    "monopole-array": "16 quarter-wave monopoles in a line, half a wavelength apart",
    "lpda-array": "16 vertical log-periodic elements in a line, half a wavelength apart",
    "curtain": "dipole curtain HR 4/3/0.5: 4 half-wave dipoles across, 3 rows, lowest half a wavelength up, reflector",
    "curtain-pair": "two such curtains, cut for 0.6 and 1.2 times the design frequency, to cover two octaves",
    "rx-short": "receive line of 32 monopole pairs, 310 m long",
    "rx-long": "receive line of 200 monopole pairs, 2 km long",
}


def kit(name: str, design_mhz: float = 15.0) -> Antenna:
    """A ready-made generic antenna (see :data:`KITS`), with lengths scaled from ``design_mhz``."""
    lam = C_M_PER_US / design_mhz
    if name == "monopole":
        return Monopole(lam / 4)
    if name == "dipole":
        return HorizontalDipole(lam / 2, lam / 2)
    if name == "monopole-array":
        return LinearArray(Monopole(lam / 4), 16, lam / 2)
    if name == "lpda-array":
        return LinearArray(Directional("v"), 16, lam / 2)
    if name == "curtain":
        return Curtain(4, 3, 0.5, design_mhz)
    if name == "curtain-pair":
        return Banded([Curtain(4, 3, 0.5, 0.6 * design_mhz), Curtain(4, 3, 0.5, 1.2 * design_mhz)])
    if name in ("rx-short", "rx-long"):
        return LinearArray(Monopole(0.275 * lam), 32 if name == "rx-short" else 200, lam / 2, rows=2,
                           row_spacing_m=lam / 4, taper="hamming")
    raise ValueError(f"unknown antenna kit {name!r}; choose from {', '.join(KITS)}")
