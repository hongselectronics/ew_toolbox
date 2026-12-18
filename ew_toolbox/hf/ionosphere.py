"""Spherically stratified ionosphere built from quasi-parabolic (QP) layers.

A QP layer (Croft & Hoogasian, 1968) has electron density

    N(r) = Nm * [1 - ((r - rm) / ym)^2 * (rb / r)^2],   rb = rm - ym,

for rb < r < rm * rb / (rb - ym), and zero outside. It is the standard
analytic layer for HF ray-tracing studies because it closely matches a
parabolic layer while keeping ray paths in closed form. The plasma frequency
is fp^2 ~ N (fp [Hz] = 8.98 * sqrt(N [m^-3])), so each layer is set by its
critical frequency foX, peak height hmX and semi-thickness ymX.

Layers are combined by taking the largest plasma frequency at each height.
That gives a monotonic-enough, valley-free profile, which is a common
simplification for teaching and coverage studies. Real ionospheres vary with
time, location, season and solar activity: set foF2 / hmF2 from a model such
as IRI or from a nearby ionosonde for a specific case.

No magnetic field and no collisions: the refractive index is
n^2 = 1 - fp^2 / f^2 (the "no-field" approximation, which ignores O/X splitting).

``diurnal`` builds such an ionosphere for any local time of a day from
textbook relations, to show how coverage moves between day and night. It is
a teaching model, not a forecast.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

EARTH_RADIUS_KM = 6371.0


def solar_zenith_deg(lat_deg: float, day_of_year: int, hour: float) -> float:
    """Sun's zenith angle at local solar time ``hour``."""
    dec = np.radians(23.44) * np.sin(2 * np.pi * (284 + day_of_year) / 365.0)
    lat = np.radians(lat_deg)
    c = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(2 * np.pi * (hour - 12.0) / 24.0)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


@dataclass
class QPLayer:
    name: str
    fo_mhz: float  # critical frequency
    hm_km: float  # peak height
    ym_km: float  # semi-thickness

    def fp2(self, h_km: np.ndarray, re_km: float = EARTH_RADIUS_KM) -> np.ndarray:
        """Plasma frequency squared (MHz^2) at heights ``h_km``."""
        if self.fo_mhz <= 0:
            return np.zeros_like(np.asarray(h_km, dtype=float))
        r = re_km + np.asarray(h_km, dtype=float)
        rm = re_km + self.hm_km
        rb = rm - self.ym_km
        val = 1.0 - ((r - rm) / self.ym_km) ** 2 * (rb / r) ** 2
        return np.where((r > rb) & (val > 0), self.fo_mhz ** 2 * val, 0.0)

    def dfp2_dh(self, h_km: np.ndarray, re_km: float = EARTH_RADIUS_KM) -> np.ndarray:
        """d(fp^2)/dh in MHz^2/km (analytic)."""
        if self.fo_mhz <= 0:
            return np.zeros_like(np.asarray(h_km, dtype=float))
        r = re_km + np.asarray(h_km, dtype=float)
        rm = re_km + self.hm_km
        rb = rm - self.ym_km
        u = (r - rm) / self.ym_km
        val = 1.0 - u ** 2 * (rb / r) ** 2
        # d/dr [u^2 rb^2 / r^2] = 2u rb^2/(ym r^2) - 2 u^2 rb^2 / r^3
        d = -(2 * u * rb ** 2 / (self.ym_km * r ** 2) - 2 * u ** 2 * rb ** 2 / r ** 3)
        return np.where((r > rb) & (val > 0), self.fo_mhz ** 2 * d, 0.0)


@dataclass
class Ionosphere:
    """Sum of QP layers, combined by maximum plasma frequency."""

    layers: list[QPLayer] = field(default_factory=lambda: [
        QPLayer("E", 3.0, 110.0, 20.0),
        QPLayer("F2", 8.0, 300.0, 100.0),
    ])
    re_km: float = EARTH_RADIUS_KM

    @classmethod
    def simple(cls, foF2: float = 8.0, hmF2: float = 300.0, ymF2: float = 100.0,
               foE: float = 3.0, hmE: float = 110.0, ymE: float = 20.0,
               foF1: float = 0.0, hmF1: float = 200.0, ymF1: float = 60.0,
               re_km: float = EARTH_RADIUS_KM) -> "Ionosphere":
        layers = [QPLayer("E", foE, hmE, ymE), QPLayer("F2", foF2, hmF2, ymF2)]
        if foF1 > 0:
            layers.insert(1, QPLayer("F1", foF1, hmF1, ymF1))
        return cls(layers, re_km)

    @property
    def fmax_mhz(self) -> float:
        return max((l.fo_mhz for l in self.layers), default=0.0)

    @property
    def top_km(self) -> float:
        """Height above which there is no ionization in this model."""
        tops = []
        for l in self.layers:
            if l.fo_mhz > 0:
                rm = self.re_km + l.hm_km
                rb = rm - l.ym_km
                tops.append(rm * rb / (rb - l.ym_km) - self.re_km)
        return max(tops, default=0.0)

    def fp2(self, h_km) -> np.ndarray:
        h = np.asarray(h_km, dtype=float)
        if not self.layers:
            return np.zeros_like(h)
        return np.max(np.stack([l.fp2(h, self.re_km) for l in self.layers]), axis=0)

    def fp2_and_grad(self, h_km) -> tuple[np.ndarray, np.ndarray]:
        h = np.asarray(h_km, dtype=float)
        vals = np.stack([l.fp2(h, self.re_km) for l in self.layers])
        grads = np.stack([l.dfp2_dh(h, self.re_km) for l in self.layers])
        k = np.argmax(vals, axis=0)
        return np.take_along_axis(vals, k[None], 0)[0], np.take_along_axis(grads, k[None], 0)[0]

    @property
    def base_km(self) -> float:
        """Lowest height with any ionization."""
        bases = [l.hm_km - l.ym_km for l in self.layers if l.fo_mhz > 0]
        return max(min(bases, default=0.0), 0.0)

    def table(self, dh_km: float = 0.05) -> "ProfileTable":
        h = np.arange(0.0, self.top_km + 2 * dh_km, dh_km)
        fp2, g = self.fp2_and_grad(h)
        return ProfileTable(h, fp2, g, self.re_km, self.base_km, self.top_km)

    def plasma_freq_mhz(self, h_km) -> np.ndarray:
        return np.sqrt(self.fp2(h_km))

    def electron_density(self, h_km) -> np.ndarray:
        """Electron density in m^-3 (fp[Hz] = 8.98 sqrt(N))."""
        return self.fp2(h_km) * 1e12 / 8.98 ** 2

    def to_dict(self) -> dict:
        return {"re_km": self.re_km, "layers": [vars(l).copy() for l in self.layers]}

    @classmethod
    def from_dict(cls, d: dict) -> "Ionosphere":
        return cls([QPLayer(**l) for l in d["layers"]], d.get("re_km", EARTH_RADIUS_KM))


@dataclass
class ProfileTable:
    """Tabulated fp^2(h) and its gradient for fast ray tracing.

    Can also be built directly from a measured or model profile (e.g. IRI
    output or an ionosonde true-height inversion) with :meth:`from_profile`.
    """

    h_km: np.ndarray
    fp2: np.ndarray  # MHz^2
    dfp2: np.ndarray  # MHz^2 / km
    re_km: float = EARTH_RADIUS_KM
    base_km: float = 0.0
    top_km: float = 0.0

    @classmethod
    def from_profile(cls, h_km, plasma_freq_mhz, re_km: float = EARTH_RADIUS_KM, dh_km: float = 0.05) -> "ProfileTable":
        """Resample paired height (km) and plasma-frequency (MHz) samples.

        Provide nonempty, one-dimensional arrays of equal length with finite
        values, strictly increasing heights, and nonnegative frequencies.
        The finite, positive step ``dh_km`` must yield at least two grid points.
        Invalid samples or spacing raise ``ValueError``.
        """
        h_in = np.asarray(h_km, dtype=float)
        fp_in = np.asarray(plasma_freq_mhz, dtype=float)
        if h_in.ndim != 1 or fp_in.ndim != 1:
            raise ValueError("h_km and plasma_freq_mhz must be one-dimensional")
        if not h_in.size or not fp_in.size:
            raise ValueError("h_km and plasma_freq_mhz must be nonempty")
        if h_in.size != fp_in.size:
            raise ValueError("h_km and plasma_freq_mhz must have the same length")
        if not np.isfinite(h_in).all():
            raise ValueError("h_km must contain only finite values")
        if not np.isfinite(fp_in).all():
            raise ValueError("plasma_freq_mhz must contain only finite values")
        if np.any(h_in[1:] <= h_in[:-1]):
            raise ValueError("h_km must be strictly increasing")
        if np.any(fp_in < 0):
            raise ValueError("plasma_freq_mhz must be nonnegative")
        if np.ndim(dh_km) != 0 or np.iscomplexobj(dh_km):
            raise ValueError("dh_km must be a finite positive scalar")
        try:
            dh_km = float(dh_km)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("dh_km must be a finite positive scalar") from exc
        if not np.isfinite(dh_km) or dh_km <= 0:
            raise ValueError("dh_km must be a finite positive scalar")

        with np.errstate(over="ignore"):
            fp2_in = fp_in ** 2
        if not np.isfinite(fp2_in).all():
            raise ValueError("plasma_freq_mhz must remain finite when squared")
        try:
            h = np.arange(0.0, float(h_in[-1]) + dh_km, dh_km)
        except (ValueError, OverflowError) as exc:
            raise ValueError("dh_km cannot produce a grid for the supplied heights") from exc
        if h.size < 2:
            raise ValueError("h_km and dh_km must produce at least two grid points")
        fp2 = np.interp(h, h_in, fp2_in, left=0.0, right=0.0)
        grad = np.gradient(fp2, dh_km)
        nz = np.nonzero(fp2 > 0)[0]
        base = float(h[nz[0]]) if nz.size else 0.0
        top = float(h[nz[-1]]) if nz.size else 0.0
        return cls(h, fp2, grad, re_km, base, top)

    @property
    def fmax_mhz(self) -> float:
        return float(np.sqrt(self.fp2.max())) if self.fp2.size else 0.0

    def fp2_and_grad(self, h_km):
        return (np.interp(h_km, self.h_km, self.fp2, left=0.0, right=0.0),
                np.interp(h_km, self.h_km, self.dfp2, left=0.0, right=0.0))

    def fp2_at(self, h_km):
        return np.interp(h_km, self.h_km, self.fp2, left=0.0, right=0.0)


# ---------------------------------------------------------------------------
# A generic day
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _f2_day_shape(lat_deg: float, day_of_year: int, loss_hours: float) -> tuple[np.ndarray, np.ndarray]:
    """Electron density of a layer made in proportion to cos(chi) and lost at a fixed rate, through one day:
    the repeating solution of dN/dt = q(t) - N / tau, scaled to run from 0 (its lowest) to 1 (its highest)."""
    t = np.arange(0.0, 24.0, 1.0 / 12.0)
    q = np.array([max(np.cos(np.radians(solar_zenith_deg(lat_deg, day_of_year, h))), 0.0) for h in t])
    lag = (t[:, None] - t[None, :]) % 24.0                      # hours since each moment of production
    n = (q[None, :] * np.exp(-lag / loss_hours)).sum(axis=1)
    return t, (n - n.min()) / max(n.max() - n.min(), 1e-12)


def e_layer_critical_mhz(chi_deg: float, ssn: float = 100.0, night_mhz: float = 0.5) -> float:
    """foE of a Chapman layer: 0.9 [(180 + 1.44 R) cos(chi)]^0.25 MHz, with a floor for the night."""
    return float(max(0.9 * ((180.0 + 1.44 * ssn) * max(np.cos(np.radians(chi_deg)), 0.0)) ** 0.25, night_mhz))


def diurnal(hour: float, lat_deg: float = 40.0, day_of_year: int = 172, ssn: float = 100.0,
            foF2_day: float = 9.0, foF2_night: float = 5.0, hmF2_day: float = 300.0, hmF2_night: float = 350.0,
            ymF2_day: float = 100.0, ymF2_night: float = 110.0, loss_hours: float = 4.0) -> Ionosphere:
    """A generic ionosphere for one local time of a day: a teaching model, not a forecast.

    * **E layer.** It follows the sun as a Chapman layer does: foE = 0.9 [(180 + 1.44 R) cos(chi)]^0.25 MHz for
      sunspot number R and solar zenith angle chi, and 0.5 MHz at night.
    * **F2 layer.** The electron density is that of a layer produced in proportion to cos(chi) and lost at a
      fixed rate, dN/dt = q - N / tau with tau = ``loss_hours``. It peaks a couple of hours after noon, decays
      through the night and is lowest just before sunrise. foF2^2, which is proportional to N, runs between
      ``foF2_night`` (the lowest of the day) and ``foF2_day`` (the highest). The real F2 layer has seasonal and
      latitude anomalies that this leaves out.
    * **Height.** The F2 peak height and semi-thickness take their day values while the sun is up and their
      night values otherwise, changing smoothly as chi passes 80 to 100 degrees.
    """
    chi = solar_zenith_deg(lat_deg, day_of_year, hour % 24.0)
    t, shape = _f2_day_shape(float(lat_deg), int(day_of_year), float(loss_hours))
    n = float(np.interp(hour % 24.0, t, shape, period=24.0))
    fo_f2 = float(np.sqrt(foF2_night ** 2 + (foF2_day ** 2 - foF2_night ** 2) * n))
    up = float(np.clip((100.0 - chi) / 20.0, 0.0, 1.0))
    up = up * up * (3 - 2 * up)
    return Ionosphere.simple(foF2=fo_f2, hmF2=hmF2_night + (hmF2_day - hmF2_night) * up,
                             ymF2=ymF2_night + (ymF2_day - ymF2_night) * up, foE=e_layer_critical_mhz(chi, ssn))
