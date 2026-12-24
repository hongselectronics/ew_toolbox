"""ITU-R P.533's method for paths longer than 7000 km (section 5.3): the composite-mode field strength.

Beyond a few hops the hop-by-hop sum of :mod:`ew_toolbox.hf.link` stops describing what is received: rays
chord over the dark side, duct, and arrive by many paths at once. P.533 replaces it there by an empirical
formula due to Dambolt and Suessmann (the FTZ method). The field strength falls from a free-space value
between two reference frequencies:

* the **upper reference frequency** ``f_M``: the basic MUF of a 4000-km hop at the two control points ``d_M / 2``
  from each end (``f_BM = f_z + (f_4 - f_z) f_D``), times a correction ``K`` from that MUF's daily curve;
* the **lower reference frequency** ``f_L``: from the sun's zenith angle where the rays cross 90 km (two
  penetration points per hop of at most 3000 km), with a winter-anomaly factor and a slower fall from day to
  night;

``E = E_0 [1 - A (B + C)] - 30 + P_t + G_tl + G_ap - L_y`` dB(1 uV/m), with ``A = (f_M+f_H)^2 / ((f_M+f_H)^2 +
(f_L+f_H)^2)``, ``B = (f_L+f_H)^2/(f+f_H)^2`` and ``C = (f+f_H)^2/(f_M+f_H)^2``, ``E_0`` the free-space field of
3 MW e.i.r.p. over the virtual slant range, ``G_tl`` the transmit antenna's largest gain from 0 to 8 degrees,
``G_ap`` the focusing of the far side of the Earth, and ``L_y`` = -0.17 dB. Between 7000 and 9000 km P.533
blends this with the hop-by-hop field.

The formulas and their constants follow the Recommendation and the ITU-R Study Group 3 reference
implementation (ITURHFProp, P533/Src/P533/MedianSkywaveFieldStrengthLong.c, free of copyright assertions);
the ionosphere (foF2, M(3000)F2), the magnetic field and the sun come from this package's own models, so the
numbers differ slightly from the reference program's. ``tests/test_p533long.py`` checks the reference
frequencies and field strength against twelve hours of its saved output.

References: ITU-R P.533-14 (2019), section 5.3; T. Damboldt and P. Suessmann, "A simple method of estimating
field strength for long-distance HF circuits" (FTZ report), 1988.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from .. import geomag
from . import ccir

R0 = 6371.009             # km, as in the reference code
L_Y = -0.17               # "not otherwise included loss", dB (the reference code's value)
MIN_ELEV_DEG = 3.0

# Winter-anomaly factor at 60 degrees latitude, by month (Table 5): north, south
_AW = np.array([[0.30, 0.00], [0.15, 0.00], [0.03, 0.00], [0.00, 0.03], [0.00, 0.15], [0.00, 0.30],
                [0.00, 0.30], [0.00, 0.15], [0.00, 0.03], [0.03, 0.00], [0.15, 0.00], [0.30, 0.00]])


def elevation_rad(hop_km: float, h_km: float) -> float:
    """Elevation of a hop ``hop_km`` long reflected at ``h_km`` (P.533 eq. 13)."""
    a = hop_km / (2 * R0)
    return float(np.arctan(1 / np.tan(a) - (R0 / (R0 + h_km)) / np.sin(a)))


def incidence_rad(elev_rad: float, h_km: float) -> float:
    return float(np.arcsin(R0 * np.cos(elev_rad) / (R0 + h_km)))


def winter_anomaly(lat_deg: float, month: int) -> float:
    """Winter-anomaly factor ``A_w`` at the path's midpoint latitude, interpolated from 60 degrees (Table 5)."""
    a = _AW[month - 1, 1 if lat_deg < 0 else 0]
    g = abs(lat_deg)
    if g <= 30.0 or g >= 90.0:
        return 0.0
    return float(a * ((g - 30.0) / 30.0 if g < 60.0 else (90.0 - g) / 30.0))


def gyro_mhz(lat, lon, when, h_km: float = 300.0) -> float:
    """Electron gyrofrequency in MHz at ``h_km``: 28 Hz per nT of the IGRF field."""
    bn, be, bd = geomag.field(lat, lon, h_km, when)
    return float(2.8e-5 * np.sqrt(bn ** 2 + be ** 2 + bd ** 2))


def _bearing(lat1, lon1, lat2, lon2) -> float:
    p1, l1, p2, l2 = np.radians([lat1, lon1, lat2, lon2])
    y = np.sin(l2 - l1) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(l2 - l1)
    return float(np.arctan2(y, x) % (2 * np.pi))


@dataclass
class LongPath:
    """P.533's long-distance quantities through a day (index = UT hour 0 .. 23) for one path."""

    distance_km: float
    ut: np.ndarray
    f_m: np.ndarray            # upper reference frequency (operational MUF), MHz
    f_bm: np.ndarray           # basic MUF: the lower of the two control points', MHz
    f_l: np.ndarray            # lower reference frequency, MHz
    f_h: float                 # mean gyrofrequency at the two control points, MHz
    k: np.ndarray              # (hour, 2) the MUF correction factors
    e0: float                  # free-space field of 3 MW e.i.r.p., dB(1 uV/m)
    g_ap: float                # focusing gain, dB
    slant_km: float
    hops_m: int
    hops_l: int
    control: tuple = ()        # the two control points d_M / 2 from each end, (lat, lon)

    @property
    def elevation_deg(self) -> float:
        """Elevation of the hops the MUF is worked out for (reflection at 300 km)."""
        return float(np.degrees(elevation_rad(self.distance_km / self.hops_m, 300.0)))

    def share(self, f_mhz, hour: int):
        """``1 - A (B + C)``: the field's share of free space at ``f_mhz`` (negative outside the band)."""
        f = np.asarray(f_mhz, float)
        h = int(hour) % 24
        fm, fl, fh = self.f_m[h], self.f_l[h], self.f_h
        a = (fm + fh) ** 2 / ((fm + fh) ** 2 + (fl + fh) ** 2)
        return 1.0 - a * ((fl + fh) ** 2 / (f + fh) ** 2 + (f + fh) ** 2 / (fm + fh) ** 2)

    def field(self, f_mhz, pt_dbkw: float, g_tl_dbi, hour: int | None = None):
        """Median field strength, dB(1 uV/m), for frequencies ``f_mhz`` (array) at each hour (or at ``hour``),
        with ``pt_dbkw`` the transmit power in dB(1 kW) and ``g_tl_dbi`` the transmit antenna's best gain from
        0 to 8 degrees (a number or one per frequency)."""
        f = np.asarray(f_mhz, float)
        idx = slice(None) if hour is None else int(hour) % 24
        fm = np.atleast_1d(self.f_m[idx])[:, None]
        fl = np.atleast_1d(self.f_l[idx])[:, None]
        fh = self.f_h
        a = (fm + fh) ** 2 / ((fm + fh) ** 2 + (fl + fh) ** 2)
        b = (fl + fh) ** 2 / (f + fh) ** 2
        c = (f + fh) ** 2 / (fm + fh) ** 2
        e = self.e0 * (1.0 - a * (b + c)) - 30.0 + pt_dbkw + np.asarray(g_tl_dbi, float) + self.g_ap - L_Y
        return e[0] if hour is not None else e


@dataclass
class _Geometry:
    d: float
    n_l: int
    n_m: int
    i90: float
    ptick: float
    e0: float
    g_ap: float
    pen: list
    cps: list
    mid: tuple
    azm: float           # the path's direction at its midpoint, for K's east-west/north-south weighting
    f_d: float


def _geometry(tx, rx, long_way: bool) -> _Geometry:
    """Everything about one path that does not depend on the ionosphere or the sun."""
    from .link import RE_KM, bearing_deg, destination, great_circle_km, intermediate

    d_short = great_circle_km(*tx, *rx)
    d = 2 * np.pi * RE_KM - d_short if long_way else d_short
    az = (bearing_deg(*tx, *rx) + (180.0 if long_way else 0.0)) % 360.0

    def point(frac):
        return destination(*tx, az, frac * d) if long_way else intermediate(*tx, *rx, frac)

    hr = 300.0
    # hops for the penetration points (fL): equal, at most 3000 km
    n_l = 0
    while d / (n_l + 1.0) > 3000.0:
        n_l += 1
    d_l = d / (n_l + 1.0)
    delta_l = elevation_rad(d_l, hr)
    # hops for the control points (fM): equal, at most 4000 km, and one more if the elevation is under 3 degrees
    n_m = 0
    while d / (n_m + 1.0) > 4000.0:
        n_m += 1
    d_m = d / (n_m + 1.0)
    delta_m = elevation_rad(d_m, hr)
    if delta_m < np.radians(MIN_ELEV_DEG):
        n_m += 1
        d_m = d / (n_m + 1.0)
        delta_m = elevation_rad(d_m, hr)
    i90 = incidence_rad(delta_l, 90.0)
    dh90 = R0 * (np.pi / 2 - delta_l - i90)
    pen = []
    for i in range(n_l + 1):
        pen.append(point((i * d_l + dh90) / d))
        pen.append(point(((i + 1) * d_l - dh90) / d))
    cps = [point(1.0 / (2 * (n_m + 1))), point(1.0 - 1.0 / (2 * (n_m + 1)))]
    mid = point(0.5)
    psi = d_m / (2 * R0)
    ptick = abs(2 * R0 * np.sin(psi) / np.cos(delta_m + psi)) * (n_m + 1)
    e0 = 139.6 - 20 * np.log10(ptick)
    g_ap = min(10 * np.log10(d / (R0 * abs(np.sin(d / R0)))), 15.0)
    f_d = (((((((-2.40074637494790e-24 * d_m + 25.8520201885984e-21) * d_m - 92.4986988833091e-18) * d_m
                + 102.342990689362e-15) * d_m + 22.0776941764705e-12) * d_m + 87.4376851991085e-9) * d_m
            + 29.1996868566837e-6) * d_m)
    azm = _bearing(*mid, *rx) if not long_way else _bearing(*mid, *point(0.75))
    return _Geometry(d, n_l, n_m, i90, ptick, float(e0), float(g_ap), pen, cps, mid, azm, f_d)


def long_paths(tx, rxs, day: datetime, ssn: float, long_way: bool = False, maps: str = "ccir",
               ig12: float | None = "ssn") -> list[LongPath]:
    """:func:`long_path` for many receivers at once: the ionosphere at every control point and the sun at every
    penetration point are worked out in one batch per hour, which keeps a coverage map of thousands of paths fast."""
    geos = [_geometry(tx, tuple(rx), long_way) for rx in rxs]
    if not geos:
        return []
    base = datetime(day.year, day.month, 15)
    ig = ssn if isinstance(ig12, str) else ig12
    hours = np.arange(24)
    # the two control points of every path
    cl = np.array([c[0] for g in geos for c in g.cps])
    cn = np.array([c[1] for g in geos for c in g.cps])
    bn, be, bd = geomag.field(cl, cn, 300.0, base)
    fh_cp = 2.8e-5 * np.sqrt(np.asarray(bn) ** 2 + np.asarray(be) ** 2 + np.asarray(bd) ** 2)
    f_d = np.repeat([g.f_d for g in geos], 2)
    fbm_all = np.zeros((cl.size, 24))
    for t in hours:
        p = ccir.peak(cl, cn, base + timedelta(hours=float(t)), ssn, ig12=ig, maps=maps)
        fo = np.atleast_1d(np.asarray(p.foF2, float))
        f4 = 1.1 * fo * np.atleast_1d(np.asarray(p.m3000, float))
        fz = fo + 0.5 * fh_cp
        fbm_all[:, t] = fz + (f4 - fz) * f_d
    # the penetration points of every path
    pl = np.array([q[0] for g in geos for q in g.pen])
    pn = np.array([q[1] for g in geos for q in g.pen])
    owner = np.repeat(np.arange(len(geos)), [len(g.pen) for g in geos])
    doy = base.timetuple().tm_yday
    sum_cos = np.zeros((len(geos), 24))
    for t in hours:
        local = np.mod(t + pn / 15.0, 24.0)
        _, chi, _, _ = ccir.solar(doy, local, pl, pn, 90.0)
        chi = np.radians(np.atleast_1d(np.asarray(chi, float)))
        lit = (chi > 0) & (chi < np.pi / 2)
        sum_cos[:, t] = np.bincount(owner, weights=np.where(lit, np.sqrt(np.abs(np.cos(chi))), 0.0),
                                    minlength=len(geos))
    out = []
    for j, g in enumerate(geos):
        fbm = fbm_all[2 * j:2 * j + 2]
        fhc = fh_cp[2 * j:2 * j + 2]
        f_h = 0.5 * (fhc[0] + fhc[1])
        noon = [int(12.0 - c[1] / 15.0) % 24 for c in g.cps]
        fbm_min = fbm.min(axis=1)
        a = g.azm
        if a > np.pi:
            a -= np.pi
        a = a - np.pi / 2 if a >= np.pi / 2 else np.pi / 2 - a
        ew = a / (np.pi / 2)
        w = 0.1 * (1 - ew) + 0.2 * ew
        x = 1.2 * (1 - ew) + 0.2 * ew
        y = 0.6 * (1 - ew) + 0.4 * ew
        k = np.zeros((24, 2))
        for n in range(2):
            fn = fbm[n, noon[n]]
            k[:, n] = 1.2 + w * fbm[n] / fn + x * ((fn / fbm[n]) ** (1 / 3) - 1.0) + y * (fbm_min[n] / fn) ** 2
        f_m = np.minimum(k[:, 0] * fbm[0], k[:, 1] * fbm[1])
        f_bm = fbm.min(axis=0)
        aw = winter_anomaly(g.mid[0], day.month)
        f_ln = np.sqrt(g.d / 3000.0)
        f_l = np.maximum((5.3 * np.sqrt((1.0 + 0.009 * ssn) * sum_cos[j]
                                        / (np.cos(g.i90) * np.log(9.5e6 / g.ptick))) - f_h) * (aw + 1.0), f_ln)
        # day to night: after the LUF falls through 2 f_LN it decays by 0.7945 an hour for three hours
        tr = None
        for now in range(24):
            prev = (now - 1) % 24
            if f_l[prev] >= 2 * f_ln and f_l[now] <= 2 * f_ln:
                tr = now
                dt = (2 * f_ln - f_l[now]) / (f_l[prev] - f_l[now])
                ftr = 0.7945 * f_l[prev] * (dt * (1 - 0.7945) + 0.7945)
                f_l[now] = max(f_l[now], ftr)
                break
        if tr is not None:
            for i in range(1, 4):
                now = (tr + i) % 24
                f_l[now] = max(f_l[(now - 1) % 24] * 0.7945, f_l[now])
        out.append(LongPath(g.d, hours.astype(float), f_m, f_bm, f_l, float(f_h), k, g.e0, g.g_ap, float(g.ptick),
                            g.n_m + 1, g.n_l + 1, tuple(g.cps)))
    return out


def long_path(tx, rx, day: datetime, ssn: float, long_way: bool = False, maps: str = "ccir",
              ig12: float | None = "ssn") -> LongPath:
    """The reference frequencies and fixed terms of P.533's long-distance method for the path ``tx`` to ``rx``
    on ``day`` (its month's ionosphere at each UT hour), for 12-month sunspot number ``ssn``. ``long_way`` takes
    the long great-circle arc. P.533 interpolates the CCIR maps with the sunspot number itself, which the
    default ``ig12`` "ssn" does; None takes IRI's relation between the two, as the rest of this package does."""
    return long_paths(tx, [rx], day, ssn, long_way, maps, ig12)[0]


def best_low_gain(antenna, f_mhz: float, ground) -> float:
    """Largest gain of ``antenna`` from 0 to 8 degrees elevation in whole degrees, dBi (P.533's ``G_tl``, ``G_rw``)."""
    return float(np.max(antenna.gain_dbi(np.arange(0.0, 8.01, 1.0), 0.0, f_mhz, ground)))


def power_dbw(field_dbuv_m, f_mhz, g_rw_dbi):
    """Available received power from field strength: ``E + G_rw - 20 log f - 107.2`` dBW."""
    return np.asarray(field_dbuv_m) + np.asarray(g_rw_dbi) - 20 * np.log10(np.asarray(f_mhz, float)) - 107.2


def blend_field(e_short, e_long, distance_km: float):
    """P.533's blend of the hop-by-hop and long-distance fields between 7000 and 9000 km, as the reference
    code computes it (on ``10^(E/100)``)."""
    if distance_km <= 7000.0:
        return e_short
    if distance_km >= 9000.0:
        return e_long
    xs = 10 ** (np.asarray(e_short) / 100.0)
    xl = 10 ** (np.asarray(e_long) / 100.0)
    with np.errstate(divide="ignore"):                  # neither method has a signal: -inf
        return 100 * np.log10(xs + (distance_km - 7000.0) / 2000.0 * (xl - xs))
