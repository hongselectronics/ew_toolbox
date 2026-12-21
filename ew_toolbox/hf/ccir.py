"""The F2 layer anywhere on Earth from the CCIR and URSI numerical maps, as the IRI model computes it.

The International Reference Ionosphere (IRI, Bilitza et al.) gets the peak of the F2 layer from two sets of
"numerical maps": the CCIR maps (ITU-R Recommendation P.1239, Jones & Gallet 1962-65; Jones & Obitts 1970)
and the URSI maps (Rush et al. 1989), which fill the oceans better. Each month has a map for low and for high
solar activity (12-month sunspot numbers 0 and 100, or the IG12 index); each map is a Fourier series in
universal time whose coefficients are series in the modified dip latitude, geographic latitude and longitude.
This module ports that part of IRI-2016 and the relations IRI builds on it:

* **foF2** from the URSI (default) or CCIR map, interpolated in solar activity with IG12 and between the
  month and its neighbour, exactly as IRI does (routines GAMMA1, FOUT, TCON);
* **M(3000)F2** from the CCIR map (XMOUT), so the MUF of a 3000 km hop is ``foF2 * M3000F2``;
* **foE** by the Edinburgh method (Kouris & Muggeleton 1973; FOEEDI), from the solar zenith angle (SOCO);
* **hmF2** from M(3000)F2 and foF2/foE (Bilitza, Sheikh & Eyfrig 1979; HMF2ED);
* the bottomside thickness **B0** and shape **B1** (Bilitza's B0 table, B0_98) and the NeQuick topside with
  IRI's scale height, so a whole electron-density profile, its plasma frequency and the vertical TEC follow.

The modified dip latitude comes from IGRF-14 at 300 km (``ew_toolbox.geomag``), where IRI-2016 uses IGRF-12;
the two differ by a fraction of a degree. Not included: the storm-time correction of foF2, the F1 layer, the
E-F valley (the E layer here is an alpha-Chapman layer joined to the F2 bottomside by the larger density) and
IRI's newer hmF2 and B0 options (AMTB, ABT-2009). The result is a monthly median: a climatology for a quiet
day, not a forecast.

The coefficients in ``data/f2_maps.npz`` are the CCIR and URSI files distributed with IRI-2016 (the
``iri2016`` Python package by M. Hirsch, MIT licence), repacked without change.

References: Bilitza, D. et al. (2017) "International Reference Ionosphere 2016: from ionospheric climate to
real-time weather predictions", Space Weather 15, 418-429. ITU-R P.1239-3 (2012) "ITU-R reference ionospheric
characteristics". Rush, C. et al. (1989) "Ionospheric mapping: an update of foF2 coefficients",
Telecommun. J. 56, 179-182. Bilitza, D., Sheikh, N. M. & Eyfrig, R. (1979) "A global model for the height of
the F2-peak using M3000 values from the CCIR numerical map", Telecommun. J. 46, 549-553. Nava, B., Coisson, P. &
Radicella, S. M. (2008) "A new version of the NeQuick ionosphere electron density model", J. Atmos. Sol.-Terr.
Phys. 70, 1856-1862.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import geomag
from .ionosphere import EARTH_RADIUS_KM, Ionosphere, ProfileTable

_DATA = Path(__file__).resolve().parent.parent / "data" / "f2_maps.npz"
_FOF2_NQ = (11, 11, 8, 4, 1, 0, 0, 0, 0)   # highest latitude degree for each longitude harmonic
_M3000_NQ = (6, 7, 5, 2, 1, 0, 0)
_ARGMAX = 88.0


@lru_cache(maxsize=1)
def _maps() -> dict:
    with np.load(_DATA) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# The numerical map
# ---------------------------------------------------------------------------

def _spatial_basis(modip, lat, lon, nq) -> np.ndarray:
    """The geographic functions G_k of a CCIR map, shape (k, points)."""
    s = np.sin(np.radians(modip))
    c = np.cos(np.radians(lat))
    xs = [np.ones_like(s)]
    for _ in range(max(nq) + 1):
        xs.append(xs[-1] * s)
    out = xs[:nq[0] + 1]
    for j in range(1, len(nq)):
        cj = c ** j
        cl, sl = np.cos(np.radians(lon) * j), np.sin(np.radians(lon) * j)
        for l in range(nq[j] + 1):
            out.append(xs[l] * cj * cl)
            out.append(xs[l] * cj * sl)
    return np.array(out)


def numerical_map(coef: np.ndarray, modip, lat, lon, ut_hour, nq) -> np.ndarray:
    """Evaluate a CCIR/URSI map: ``coef`` is (spatial terms, 2 * harmonics + 1), ``ut_hour`` in hours.

    The time series is a0 + sum_j (a_2j-1 sin(j T) + a_2j cos(j T)) with T = 15 UT - 180 degrees.
    """
    modip, lat, lon = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (modip, lat, lon)))
    ut = np.broadcast_to(np.asarray(ut_hour, dtype=float), modip.shape)
    nharm = (coef.shape[1] - 1) // 2
    t = np.radians(15.0 * ut - 180.0)
    time_terms = [np.ones_like(t)]
    for j in range(1, nharm + 1):
        time_terms += [np.sin(j * t), np.cos(j * t)]
    tt = np.array(time_terms)                                   # (2H+1, ...)
    a = np.tensordot(coef, tt, axes=(1, 0))                     # (K, ...)
    g = _spatial_basis(modip, lat, lon, nq)
    return (a * g).sum(axis=0)


# ---------------------------------------------------------------------------
# Small pieces IRI builds on
# ---------------------------------------------------------------------------

def _eptr(x, sc, hx):
    d = (np.asarray(x, dtype=float) - hx) / sc
    return np.where(np.abs(d) < _ARGMAX, np.log1p(np.exp(np.clip(d, -_ARGMAX, _ARGMAX))), np.maximum(d, 0.0))


def _epst(x, sc, hx):
    d = (np.asarray(x, dtype=float) - hx) / sc
    return 1.0 / (1.0 + np.exp(-np.clip(d, -_ARGMAX, _ARGMAX)))


def solar(day_of_year, local_hour, lat_deg, lon_deg, height_km=0.0):
    """Solar declination and zenith angle (degrees) and local sunrise and sunset (hours) at a height, by
    Newbern Smith's algorithm as IRI uses it (SOCO). Sunrise/sunset are 99 when the sun never sets and -99 when
    it never rises."""
    p1, p2, p3, p4, p6 = 0.017203534, 0.034407068, 0.051610602, 0.068814136, 0.103221204
    ld, t = np.asarray(day_of_year, dtype=float), np.asarray(local_hour, dtype=float)
    wlon = 360.0 - np.asarray(lon_deg, dtype=float)
    te = ld + (t + wlon / 15.0) / 24.0 + 0.9369
    dcl = (23.256 * np.sin(p1 * (te - 82.242)) + 0.381 * np.sin(p2 * (te - 44.855))
           + 0.167 * np.sin(p3 * (te - 23.355)) - 0.013 * np.sin(p4 * (te + 11.97))
           + 0.011 * np.sin(p6 * (te - 10.41)) + 0.339137)
    dc = np.radians(dcl)
    tf = te - 0.5
    eqt = (-7.38 * np.sin(p1 * (tf - 4.0)) - 9.87 * np.sin(p2 * (tf + 9.0))
           + 0.27 * np.sin(p3 * (tf - 53.0)) - 0.2 * np.cos(p4 * (tf - 17.0)))
    et = np.radians(eqt) / 4.0
    fa = np.radians(np.asarray(lat_deg, dtype=float))
    humr = np.pi / 12.0
    phi = humr * (t - 12.0) + et
    a = np.sin(fa) * np.sin(dc)
    b = np.cos(fa) * np.cos(dc)
    zenith = np.degrees(np.arccos(np.clip(a + b * np.cos(phi), -1, 1)))
    chih = 90.83 + 0.0347 * np.sqrt(np.asarray(height_km, dtype=float) * 1000.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cosphi = (np.cos(np.radians(chih)) - a) / b
        secphi = np.where(cosphi != 0, 1.0 / cosphi, 999999.0)
    hh = np.arccos(np.clip(cosphi, -1, 1)) / humr
    e = et / humr
    rise = np.mod(12.0 - hh - e, 24.0)
    sset = 12.0 + hh - e
    sset = np.where(sset >= 24.0, sset - 24.0, sset)
    never_sets = (secphi > -1.0) & (secphi <= 0.0)
    never_rises = (secphi > 0.0) & (secphi < 1.0)
    rise = np.where(never_sets, 99.0, np.where(never_rises, -99.0, rise))
    sset = np.where(never_sets, 99.0, np.where(never_rises, -99.0, sset))
    return dcl, zenith, rise, sset


def _hpol(hour, day_value, night_value, rise, sset):
    """Day/night value with Epstein steps one hour wide at sunrise and sunset (HPOL)."""
    v = night_value + (day_value - night_value) * _epst(hour, 1.0, rise) + (night_value - day_value) * _epst(hour, 1.0, sset)
    return np.where(np.abs(sset) > 25.0, np.where(sset > 0, day_value, night_value), v)


def ig12_from_ssn(ssn):
    """IRI's IG12 ionospheric index from the 12-month sunspot number."""
    r = np.asarray(ssn, dtype=float)
    return (-0.0031 * r + 1.5332) * r - 11.5634


def f107_from_ssn(ssn):
    """12-month F10.7 radio flux (sfu) from the 12-month sunspot number, as IRI relates them."""
    r = np.asarray(ssn, dtype=float)
    return 63.75 + r * (0.728 + r * 0.00089)


def foE_edinburgh(f107, chi_deg, chi_noon_deg, abs_lat_deg):
    """foE in MHz by the Edinburgh method (FOEEDI)."""
    a = 1.0 + 0.0094 * (np.asarray(f107, dtype=float) - 66.0)
    xl = np.asarray(abs_lat_deg, dtype=float)
    sl = np.cos(np.radians(xl))
    sm = np.where(xl < 32.0, -1.93 + 1.92 * sl, 0.11 - 0.49 * sl)
    c = np.where(xl < 32.0, 23.0 + 116.0 * sl, 92.0 + 35.0 * sl)
    xhim = np.minimum(np.asarray(chi_noon_deg, dtype=float), 89.999)
    b = np.cos(np.radians(xhim)) ** sm
    sp = np.where(xl > 12.0, 1.2, 1.31)
    xhi = np.asarray(chi_deg, dtype=float)
    xhic = xhi - 3.0 * np.log1p(np.exp(np.clip((xhi - 89.98) / 3.0, -_ARGMAX, _ARGMAX)))
    d = np.cos(np.radians(xhic)) ** sp
    smin = (0.121 + 0.0015 * (np.asarray(f107, dtype=float) - 60.0)) ** 2
    return np.maximum(a * b * c * d, smin) ** 0.25


def hmF2_from_m3000(dip_lat_deg, ssn, ratio, m3000):
    """Peak height in km from M(3000)F2 and foF2/foE (Bilitza, Sheikh & Eyfrig 1979; HMF2ED)."""
    r = np.asarray(ssn, dtype=float)
    f1 = 0.00232 * r + 0.222
    f2 = 1.2 - 0.0116 * np.exp(0.0239 * r)
    f3 = 0.096 * (r - 25.0) / 150.0
    f4 = 1.0 - r / 150.0 * np.exp(-np.asarray(dip_lat_deg, dtype=float) ** 2 / 1600.0)
    x = np.maximum(np.asarray(ratio, dtype=float), 1.7)
    return 1490.0 / (m3000 + f1 * f4 / (x - f2) + f3) - 176.0


_B0F = np.array([201, 68, 210, 61, 192, 68, 199, 67, 240, 80, 245, 83,
                 233, 71, 230, 65, 108, 65, 142, 81, 110, 68, 77, 75,
                 124, 98, 164, 100, 120, 94, 96, 112, 78, 81, 94, 84,
                 81, 81, 65, 70, 102, 87, 127, 91, 109, 88, 81, 78], dtype=float).reshape(3, 2, 4, 2)


def b0_bilitza(local_hour, rise, sset, season, ssn, lon_deg, modip_deg):
    """Bottomside thickness B0 in km from Bilitza's table (B0_98): day and night, four seasons, Rz12 10
    and 100, modip 0, 18 and 45 degrees, with Epstein transitions in modip. ``season`` is the northern
    season, 1 = spring."""
    season = np.asarray(season, dtype=int)
    south = (season + 1) % 4 + 1
    r = np.asarray(ssn, dtype=float)

    def bfr(isd, seas, isl):
        lo = _B0F[isl, 0, seas - 1, isd]
        hi = _B0F[isl, 1, seas - 1, isd]
        return lo + (hi - lo) / 90.0 * (r - 10.0)

    bfd = {}
    for isl in range(3):
        for iss, seas in enumerate((season, south)):
            bfd[iss, isl] = _hpol(local_hour, bfr(0, seas, isl), bfr(1, seas, isl), rise, sset)
    lon = np.mod(np.asarray(lon_deg, dtype=float), 360.0)
    zx = (bfd[1, 2], bfd[1, 1], np.where((lon > 200.0) & (lon < 320.0), bfd[1, 0], bfd[0, 0]),
          bfd[0, 1], bfd[0, 2])
    g = [0.0, (zx[1] - zx[0]) / 27.0, (zx[2] - zx[1]) / 18.0, (zx[3] - zx[2]) / 18.0, (zx[4] - zx[3]) / 27.0, 0.0]
    zz = np.asarray(modip_deg, dtype=float) + 90.0
    total = zx[0]
    for i, x0 in enumerate((45.0, 72.0, 90.0, 108.0, 135.0)):
        total = total + (g[i + 1] - g[i]) * (_eptr(zz, 3.0, x0) - _eptr(0.0, 3.0, x0)) * 3.0
    return total


def nequick_topside_scale(foF2, m3000, hmF2, ssn):
    """IRI's NeQuick topside thickness parameter H0 (B2TOP) in km."""
    dndh = np.exp(-3.467 + 1.714 * np.log(foF2) + 2.02 * np.log(m3000)) * 0.01
    b2bot = 0.04774 * foF2 ** 2 / dndh
    k = 3.22 - 0.0538 * foF2 - 0.00664 * hmF2 + 0.113 * hmF2 / b2bot + 0.00257 * ssn
    ee = np.exp(2.0 * (k - 1.0))
    return (k * ee + 1.0) / (ee + 1.0) * b2bot


# ---------------------------------------------------------------------------
# Month and solar-activity interpolation (TCON)
# ---------------------------------------------------------------------------

def _mid_month_doy(year: int, month: int) -> int:
    mid = 14 if month == 2 else 15
    return datetime(year, month, mid).timetuple().tm_yday


def _month_weights(when: datetime) -> tuple[int, float, bool]:
    """(neighbouring month, interpolation fraction, neighbour is the previous month) as in TCON."""
    y, m, d = when.year, when.month, when.day
    doy = when.timetuple().tm_yday
    mid = 14 if m == 2 else 15
    d1 = _mid_month_doy(y, m)
    if d >= mid:
        if m == 12:
            nb, d2 = 1, 381 if y % 4 == 0 else 380
        else:
            nb, d2 = m + 1, _mid_month_doy(y, m + 1)
        return nb, (doy - d1) / (d2 - d1), False
    if m == 1:
        nb, d2 = 12, -16
    else:
        nb, d2 = m - 1, _mid_month_doy(y, m - 1)
    return nb, (doy - d2) / (d1 - d2), True


def _pair(v) -> tuple[float, float]:
    if np.ndim(v) == 0:
        return float(v), float(v)
    a, b = v
    return float(a), float(b)


# ---------------------------------------------------------------------------
# The peak and the profile
# ---------------------------------------------------------------------------

@dataclass
class F2Peak:
    """F-region parameters at a point (or a grid of points) and one time. Arrays broadcast like lat/lon."""

    lat: np.ndarray
    lon: np.ndarray
    when: datetime
    local_hour: np.ndarray
    foF2: np.ndarray        # MHz
    m3000: np.ndarray       # M(3000)F2
    hmF2: np.ndarray        # km
    foE: np.ndarray         # MHz
    hmE: float
    B0: np.ndarray          # km, bottomside thickness
    B1: np.ndarray          # bottomside shape
    H0: np.ndarray          # km, NeQuick topside thickness
    modip: np.ndarray
    dip_lat: np.ndarray
    chi: np.ndarray         # solar zenith angle, degrees
    ssn: float              # 12-month sunspot number used for hmF2, B0 and foE
    ig12: float
    f107: float
    maps: str

    @property
    def NmF2(self):
        """Peak electron density, m^-3."""
        return 1.24e10 * self.foF2 ** 2

    @property
    def NmE(self):
        return 1.24e10 * self.foE ** 2

    @property
    def muf3000(self):
        """MUF of a 3000 km single hop, MHz."""
        return self.foF2 * self.m3000

    def electron_density(self, h_km) -> np.ndarray:
        """Ne(h) in m^-3 at one point: alpha-Chapman E layer and the IRI F2 bottomside and NeQuick topside,
        joined by the larger density."""
        if np.ndim(self.foF2):
            raise ValueError("a profile is for one point: build the peak with scalar lat and lon")
        h = np.asarray(h_km, dtype=float)
        x = np.clip((self.hmF2 - h) / self.B0, 0.0, None)
        bottom = self.NmF2 * np.exp(-x ** self.B1) / np.cosh(np.minimum(x, _ARGMAX))
        dh = h - self.hmF2
        g1 = 0.125 * dh
        z = dh / (self.H0 * (1.0 + 100.0 * g1 / (100.0 * self.H0 + g1)))
        ez = np.exp(np.clip(z, None, 40.0))
        top = np.where(z > 40.0, 0.0, self.NmF2 * 4.0 * ez / (1.0 + ez) ** 2)
        f2 = np.where(h <= self.hmF2, bottom, top)
        ze = (h - self.hmE) / 7.0
        e = self.NmE * np.exp(0.5 * (1.0 - ze - np.exp(-np.clip(ze, -30.0, None))))
        out = np.maximum(f2, e)
        return np.where(h < 60.0, 0.0, out)

    def plasma_freq_mhz(self, h_km) -> np.ndarray:
        return np.sqrt(self.electron_density(h_km)) * 8.98e-6

    def tec(self, top_km: float = 2000.0, step_km: float = 1.0) -> float:
        """Vertical total electron content from 60 km to ``top_km``, in TECU (1e16 m^-2)."""
        h = np.arange(60.0, top_km + step_km, step_km)
        n = self.electron_density(h)
        return float(np.sum((n[1:] + n[:-1]) * 0.5) * step_km * 1e3 / 1e16)

    def table(self, top_km: float | None = None, dh_km: float = 0.05,
              re_km: float = EARTH_RADIUS_KM) -> ProfileTable:
        """A :class:`ProfileTable` for the ray tracer and the skywave tools."""
        top = float(self.hmF2 + 8.0 * self.H0) if top_km is None else top_km
        h = np.arange(0.0, top + 1.0, 1.0)
        return ProfileTable.from_profile(h, self.plasma_freq_mhz(h), re_km=re_km, dh_km=dh_km)

    def qp(self, re_km: float = EARTH_RADIUS_KM) -> Ionosphere:
        """Quasi-parabolic E and F2 layers with the same peaks. The F2 semi-thickness puts the half-density
        point of the QP layer where the IRI bottomside has it (ym = sqrt(2) times that depth)."""
        x = np.linspace(0.0, 3.0, 3001)
        shape = np.exp(-x ** self.B1) / np.cosh(x)
        half = float(np.interp(0.5, shape[::-1], x[::-1])) * float(self.B0)
        return Ionosphere.simple(foF2=float(self.foF2), hmF2=float(self.hmF2), ymF2=np.sqrt(2.0) * half,
                                 foE=float(self.foE), hmE=self.hmE, ymE=20.0, re_km=re_km)


def peak(lat_deg, lon_deg, when, ssn, ig12=None, f107=None, maps: str = "ursi") -> F2Peak:
    """F2-layer peak and profile parameters at geographic ``lat_deg``/``lon_deg`` (east positive) at UTC
    ``when`` (a datetime; naive means UTC), for 12-month sunspot number ``ssn``.

    ``ig12`` defaults to IRI's relation with ``ssn``; ``f107`` (the 12-month F10.7, which sets foE) to its
    relation with ``ssn``. ``ssn`` and ``ig12`` may also be a pair (this month, the neighbouring month) to
    reproduce IRI with its index file. ``maps`` is "ursi" (IRI's default for foF2) or "ccir".
    """
    if maps not in ("ursi", "ccir"):
        raise ValueError("maps is 'ursi' or 'ccir'")
    if when.tzinfo is not None:
        when = when.astimezone(timezone.utc).replace(tzinfo=None)
    lat, lon = np.broadcast_arrays(np.asarray(lat_deg, dtype=float), np.asarray(lon_deg, dtype=float))
    lon = np.mod(lon, 360.0)
    rz = _pair(ssn)
    ig = _pair(ig12) if ig12 is not None else tuple(float(ig12_from_ssn(r)) for r in rz)
    nb, w, prev = _month_weights(when)
    ssn_now = rz[1] + (rz[0] - rz[1]) * w if prev else rz[0] + (rz[1] - rz[0]) * w
    ig_now = ig[1] + (ig[0] - ig[1]) * w if prev else ig[0] + (ig[1] - ig[0]) * w
    cov = float(f107_from_ssn(ssn_now)) if f107 is None else float(f107)

    ut = when.hour + when.minute / 60.0 + when.second / 3600.0
    doy = when.timetuple().tm_yday
    local = np.mod(ut + lon / 15.0, 24.0)
    d = geomag.dip(lat, lon, 300.0, when)
    m = _maps()
    f2key = "ursi_f2" if maps == "ursi" else "ccir_f2"

    def month_value(month, ig_m, rz_m):
        f2 = m[f2key][month - 1]
        m3 = m["ccir_m3000"][month - 1]
        ff0 = f2[0] * (1 - ig_m / 100.0) + f2[1] * ig_m / 100.0
        xm0 = m3[0] * (1 - rz_m / 100.0) + m3[1] * rz_m / 100.0
        return (numerical_map(ff0, d.modip, lat, lon, ut, _FOF2_NQ),
                numerical_map(xm0, d.modip, lat, lon, ut, _M3000_NQ))

    fo_c, m3_c = month_value(when.month, ig[0], rz[0])
    fo_n, m3_n = month_value(nb, ig[1], rz[1])
    if prev:
        fo, m3 = fo_n + w * (fo_c - fo_n), m3_n + w * (m3_c - m3_n)
    else:
        fo, m3 = fo_c + w * (fo_n - fo_c), m3_c + w * (m3_n - m3_c)

    _, chi, _, _ = solar(doy, local, lat, lon, 110.0)
    _, chi_noon, _, _ = solar(doy, 12.0, lat, lon, 110.0)
    foe = foE_edinburgh(cov, chi, chi_noon, np.abs(lat))
    hm = hmF2_from_m3000(d.dip_latitude, ssn_now, fo / foe, m3)
    _, _, rise, sset = solar(doy, local, lat, lon, 200.0)
    season = int((doy + 45.0) / 92.0) or 4
    b0 = b0_bilitza(local, rise, sset, season, ssn_now, lon, d.modip)
    b1 = np.clip(_hpol(local, 1.9, 2.6, rise, sset), 0.6, 6.0)
    h0 = nequick_topside_scale(fo, m3, hm, ssn_now)

    def out(v):
        v = np.asarray(v, dtype=float)
        return v.item() if v.ndim == 0 else v

    return F2Peak(lat=out(lat), lon=out(lon), when=when, local_hour=out(local), foF2=out(fo), m3000=out(m3),
                  hmF2=out(hm), foE=out(foe), hmE=110.0, B0=out(b0), B1=out(b1), H0=out(h0),
                  modip=out(d.modip), dip_lat=out(d.dip_latitude), chi=out(chi), ssn=ssn_now, ig12=ig_now,
                  f107=cov, maps=maps)


def midpoint(lat1, lon1, lat2, lon2) -> tuple[float, float]:
    """Great-circle midpoint of a path, the control point for a single-hop link."""
    p1, l1, p2, l2 = np.radians([lat1, lon1, lat2, lon2])
    bx = np.cos(p2) * np.cos(l2 - l1)
    by = np.cos(p2) * np.sin(l2 - l1)
    lat = np.arctan2(np.sin(p1) + np.sin(p2), np.hypot(np.cos(p1) + bx, by))
    lon = l1 + np.arctan2(by, np.cos(p1) + bx)
    return float(np.degrees(lat)), float((np.degrees(lon) + 540.0) % 360.0 - 180.0)


def day_series(lat_deg, lon_deg, day: datetime, ssn, step_hours: float = 0.5, **kw) -> dict:
    """foF2, hmF2, foE and MUF(3000) through one UTC day at one place."""
    hours = np.arange(0.0, 24.0 + 1e-9, step_hours)
    base = datetime(day.year, day.month, day.day)
    ps = [peak(lat_deg, lon_deg, base + timedelta(hours=float(h)), ssn, **kw) for h in hours]
    return {"ut": hours, "local": np.array([p.local_hour for p in ps]),
            "foF2": np.array([p.foF2 for p in ps]), "hmF2": np.array([p.hmF2 for p in ps]),
            "foE": np.array([p.foE for p in ps]), "muf3000": np.array([p.muf3000 for p in ps]),
            "tec": np.array([p.tec() for p in ps])}


# ---------------------------------------------------------------------------
# The IRI model itself, when it is installed
# ---------------------------------------------------------------------------

def iri2016_table(when: datetime, lat_deg: float, lon_deg: float, top_km: float = 1000.0,
                  step_km: float = 2.0) -> ProfileTable:
    """A :class:`ProfileTable` from the full IRI-2016 model through the optional ``iri2016`` package
    (``pip install iri2016``; it compiles IRI's Fortran on first use, so it needs a Fortran compiler)."""
    try:
        import iri2016
    except ImportError as exc:  # pragma: no cover - depends on the machine
        raise ImportError("iri2016 is not installed: pip install iri2016 (it needs a Fortran compiler, "
                          "e.g. gfortran)") from exc
    out = iri2016.IRI(when, (60.0, top_km, step_km), lat_deg, lon_deg)
    h = np.asarray(out["alt_km"], dtype=float)
    ne = np.nan_to_num(np.asarray(out["ne"], dtype=float).ravel(), nan=0.0).clip(min=0.0)
    return ProfileTable.from_profile(np.concatenate([[0.0], h]), np.concatenate([[0.0], np.sqrt(ne) * 8.98e-6]))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def world_grid(when: datetime, ssn, step_deg: float = 2.0, **kw):
    """Peaks on a latitude/longitude grid (lat -88..88, lon -180..180)."""
    lat = np.arange(-88.0, 88.0 + 1e-9, step_deg)
    lon = np.arange(-180.0, 180.0 + 1e-9, step_deg)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    return lat, lon, peak(la, lo, when, ssn, **kw)


def plot_world(when: datetime, ssn, mark=None, step_deg: float = 2.0, **kw):
    """foF2 and hmF2 over the world at one UT, with the dip equator and the day/night line."""
    import matplotlib.pyplot as plt

    lat, lon, p = world_grid(when, ssn, step_deg, **kw)
    lon_plot = (np.asarray(p.lon) + 180.0) % 360.0 - 180.0
    order = np.argsort(lon_plot[0])
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 8.2), sharex=True, constrained_layout=True)
    for ax, val, label, cmap in ((axes[0], p.foF2, "foF2, MHz", "Blues"), (axes[1], p.hmF2, "hmF2, km", "Purples")):
        v = np.asarray(val)[:, order]
        cs = ax.contourf(lon_plot[0][order], lat, v, levels=14, cmap=cmap)
        ax.contour(lon_plot[0][order], lat, v, levels=cs.levels[::2], colors="#33333355", linewidths=0.5)
        fig.colorbar(cs, ax=ax, label=label, shrink=0.9)
        ax.contour(lon_plot[0][order], lat, np.asarray(p.modip)[:, order], levels=[0.0], colors="#222222",
                   linewidths=1.4, linestyles="--")
        ax.contour(lon_plot[0][order], lat, np.asarray(p.chi)[:, order], levels=[90.0], colors="#c47a00",
                   linewidths=1.4, linestyles=":")
        from .area import world_outlines

        for ring in world_outlines():
            ax.plot(ring[:, 0], ring[:, 1], color="#4d4d4d", lw=0.4)
        if mark is not None:
            ax.plot(((mark[1] + 180) % 360) - 180, mark[0], marker="o", ms=6, mfc="white", mec="black")
        ax.set_xlim(-180, 180)
        ax.set_ylim(lat[0], lat[-1])
        ax.set_ylabel("Latitude, deg")
        ax.set_yticks(range(-60, 61, 30))
        ax.grid(alpha=0.25)
    axes[1].set_xlabel("Longitude, deg")
    axes[1].set_xticks(range(-180, 181, 60))
    axes[0].set_title(f"F2 peak from the {p.maps.upper()} and CCIR maps, {when:%Y-%m-%d %H:%M} UT, "
                      f"sunspot number {p.ssn:g}\n"
                      "dashed: dip equator (modip 0); dotted: sunrise/sunset line", fontsize=10)
    return fig


def plot_place(lat_deg: float, lon_deg: float, when: datetime, ssn, **kw):
    """A day of foF2, foE and MUF(3000) at a place, and the electron-density profile at ``when``."""
    import matplotlib.pyplot as plt

    day = day_series(lat_deg, lon_deg, when, ssn, step_hours=0.25, **kw)
    p = peak(lat_deg, lon_deg, when, ssn, **kw)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1.6, 1]},
                                   constrained_layout=True)
    ut = when.hour + when.minute / 60.0
    ax1.plot(day["ut"], day["muf3000"], color="#1f4e79", lw=2, label="MUF(3000)F2")
    ax1.plot(day["ut"], day["foF2"], color="#4f8fc0", lw=2, label="foF2")
    ax1.plot(day["ut"], day["foE"], color="#9bbcd9", lw=2, label="foE")
    ax1.axvline(ut, color="#555555", lw=0.8, ls=":")
    ax1.set_xlim(0, 24)
    ax1.set_xticks(range(0, 25, 3))
    ax1.set_xlabel("UT, hours")
    ax1.set_ylabel("MHz")
    ax1.set_ylim(0, None)
    ax1.grid(alpha=0.3)
    ax1.legend(frameon=False, loc="upper left")
    ax1.set_title(f"{lat_deg:.2f}, {lon_deg:.2f} on {when:%Y-%m-%d}, sunspot number {p.ssn:g}", fontsize=10)
    h = np.arange(60.0, 1000.0, 1.0)
    ax2.plot(p.plasma_freq_mhz(h), h, color="#1f4e79", lw=2, label="E + F2 (IRI shape)")
    q = p.qp()
    ax2.plot(np.sqrt(q.fp2(h)), h, color="#c47a00", lw=1.4, ls="--", label="quasi-parabolic equivalent")
    ax2.set_xlabel("Plasma frequency, MHz")
    ax2.set_ylabel("Height, km")
    ax2.grid(alpha=0.3)
    ax2.legend(frameon=False, loc="upper right", fontsize=8)
    ax2.set_title(f"{when:%H:%M} UT ({p.local_hour:.1f} h local): TEC {p.tec():.1f} TECU", fontsize=10)
    return fig


def summary_lines(p: F2Peak) -> list[str]:
    return [f"{p.lat:.2f}, {p.lon if p.lon <= 180 else p.lon - 360:.2f} at {p.when:%Y-%m-%d %H:%M} UT "
            f"({p.local_hour:.1f} h local), sunspot number {p.ssn:.3g} (IG12 {p.ig12:.1f}, F10.7 {p.f107:.0f})",
            f"  foF2 {p.foF2:.2f} MHz ({p.maps.upper()} map), M(3000)F2 {p.m3000:.2f}, "
            f"MUF(3000) {p.muf3000:.1f} MHz",
            f"  hmF2 {p.hmF2:.0f} km, B0 {p.B0:.0f} km, B1 {p.B1:.2f}, topside H0 {p.H0:.0f} km",
            f"  foE {p.foE:.2f} MHz at {p.hmE:.0f} km (solar zenith {p.chi:.0f} deg)",
            f"  modip {p.modip:.1f} deg, dip latitude {p.dip_lat:.1f} deg; vertical TEC {p.tec():.1f} TECU"]


# ---------------------------------------------------------------------------
# Fitting the maps to measurements: an effective sunspot number
# ---------------------------------------------------------------------------

def ssn_from_ig12(ig):
    """IRI's inverse of :func:`ig12_from_ssn` (used when only IG12 is given)."""
    x = np.minimum(np.asarray(ig, dtype=float), 178.0066)
    return 247.29 - 17.96 * np.sqrt(178.0066 - x)


@dataclass
class Fit:
    ig12: float               # effective IG12: the one that makes the map's foF2 best match the measurements
    ssn: float                # the sunspot number that goes with it (IRI's relation)
    rms_mhz: float            # foF2 misfit with the effective index
    rms_before_mhz: float     # with the index you started from
    n: int
    model: np.ndarray         # map foF2 at each measurement with the effective index
    measured: np.ndarray

    def lines(self, start_ssn: float) -> list[str]:
        return [f"{self.n} measurements of foF2",
                f"  with sunspot number {start_ssn:g}: rms misfit {self.rms_before_mhz:.2f} MHz",
                f"  effective IG12 {self.ig12:.1f} (sunspot number {self.ssn:.0f}): rms misfit {self.rms_mhz:.2f} MHz"]


def fit_index(lat_deg: float, lon_deg: float, times, foF2_mhz, start_ssn: float = 70.0, maps: str = "ursi") -> Fit:
    """The IG12 index that makes the map's foF2 best match measured foF2 at one place (an ionosonde), by least
    squares. The map is linear in IG12 at any one time, so the fit is exact in one step.

    This is the "effective sunspot number" way of fitting a climatological model to today: one number that
    carries the day's level, used for the maps around the station (a few hundred to a thousand kilometres).
    """
    times = list(times)
    fo = np.asarray(foF2_mhz, dtype=float)
    a = np.array([peak(lat_deg, lon_deg, t, 0.0, ig12=0.0, maps=maps).foF2 for t in times])
    b = np.array([peak(lat_deg, lon_deg, t, 0.0, ig12=100.0, maps=maps).foF2 for t in times]) - a
    ok = np.isfinite(fo)
    ig = 100.0 * float(np.sum(b[ok] * (fo[ok] - a[ok])) / np.sum(b[ok] ** 2))   # b is per 100 of IG12
    model = a + b * ig / 100.0
    before = np.array([peak(lat_deg, lon_deg, t, start_ssn, maps=maps).foF2 for t in times])
    rms = float(np.sqrt(np.mean((model[ok] - fo[ok]) ** 2)))
    rms0 = float(np.sqrt(np.mean((before[ok] - fo[ok]) ** 2)))
    return Fit(ig, float(ssn_from_ig12(ig)), rms, rms0, int(ok.sum()), model, fo)


def read_ionosonde_csv(path) -> tuple[list, np.ndarray]:
    """Times (UTC) and foF2 (MHz) from a CSV with a time column (``time``, ``datetime`` or ``utc``, ISO 8601)
    and a ``foF2`` column; empty or non-numeric foF2 entries become nan. Ionosonde portals export scaled
    characteristics in this shape (one row per sounding)."""
    import csv

    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError("no rows")
    keys = {k.lower().strip(): k for k in rows[0]}
    tk = next((keys[k] for k in ("time", "datetime", "utc", "time_utc") if k in keys), None)
    fk = keys.get("fof2")
    if tk is None or fk is None:
        raise ValueError("need a time column (time, datetime or utc) and a foF2 column")
    times, fo = [], []
    for r in rows:
        t = datetime.fromisoformat(r[tk].strip().replace("Z", "+00:00"))
        times.append(t.astimezone(timezone.utc).replace(tzinfo=None) if t.tzinfo else t)
        try:
            fo.append(float(r[fk]))
        except (TypeError, ValueError):
            fo.append(np.nan)
    return times, np.array(fo)


def synthetic_soundings(lat_deg: float, lon_deg: float, day: datetime, ig12: float, noise: float = 0.05,
                        step_min: float = 15.0, seed: int = 1, maps: str = "ursi"):
    """Made-up ionosonde foF2 for one day: the map at ``ig12`` with multiplicative noise (a stand-in for real
    scaled soundings, to try :func:`fit_index` on)."""
    rng = np.random.default_rng(seed)
    base = datetime(day.year, day.month, day.day)
    times = [base + timedelta(minutes=step_min * k) for k in range(int(24 * 60 / step_min))]
    fo = np.array([peak(lat_deg, lon_deg, t, 0.0, ig12=ig12, maps=maps).foF2 for t in times])
    return times, fo * (1.0 + noise * rng.standard_normal(len(times)))


def plot_fit(times, fit: Fit, start_ssn: float, lat_deg: float, lon_deg: float, maps: str = "ursi"):
    import matplotlib.pyplot as plt

    before = np.array([peak(lat_deg, lon_deg, t, start_ssn, maps=maps).foF2 for t in times])
    ut = np.array([(t - times[0]).total_seconds() / 3600.0 for t in times])
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    ax.plot(ut, fit.measured, "o", ms=3, color="#333333", label="measured")
    ax.plot(ut, before, color="#9bbcd9", lw=2, label=f"maps, sunspot number {start_ssn:g}")
    ax.plot(ut, fit.model, color="#1f4e79", lw=2, label=f"maps, effective sunspot number {fit.ssn:.0f}")
    ax.set_xlabel(f"hours from {times[0]:%Y-%m-%d %H:%M} UT")
    ax.set_ylabel("foF2, MHz")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    ax.set_title(f"{lat_deg:.2f}, {lon_deg:.2f}: rms misfit {fit.rms_before_mhz:.2f} MHz before, "
                 f"{fit.rms_mhz:.2f} MHz after", fontsize=10)
    return fig
