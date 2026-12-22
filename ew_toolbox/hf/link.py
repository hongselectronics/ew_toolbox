"""Point-to-point HF circuit prediction through a day: MUF, FOT, LUF, SNR and reliability by frequency and hour.

The questions a VOACAP or ITU-R P.533 run answers for a fixed link (which frequencies work between two places,
and when), answered with the parts of this package:

* **Ionosphere at the control points.** An n-hop mode reflects at the middle of each hop; the profile there is
  the one IRI's maps give (:mod:`ew_toolbox.hf.ccir`) for that place and time. Each hop is ray-traced through
  its own profile (:func:`ew_toolbox.hf.skywave.hop_paths`), which gives the hop's skip distance, the elevation
  of the low ray that lands at the hop length, and its group path. A mode is open when every hop is.
* **MUF** of an n-hop mode is the lowest of its hops' MUFs, each found by bisection on the frequency (the highest
  at which some ray of the hop's fan lands at the hop length); the circuit's MUF is the highest over modes. The
  optimum working frequency is taken as 0.85 MUF (the usual stand-in for the frequency the MUF exceeds on
  90 % of the days of the month) and the highest probable frequency as 1.15 MUF.
* **Signal.** Transmit power, the two antennas' gains at the mode's elevation over their ground
  (:mod:`ew_toolbox.hf.antennas`), free-space spreading over the group path, D-region absorption for each hop
  with the sun's zenith angle at its control point (George & Bradley / Lucas-Haydon form, as in
  :func:`ew_toolbox.hf.skywave.absorption_db`), the loss at each ground bounce between hops, and VOACAP's excess
  system loss for what is not modelled (polarisation coupling, focusing, sporadic E, auroral losses), from its
  measured table by geomagnetic latitude and local time at the control points, with its deciles.
* **Noise** at the receiver: atmospheric, galactic and man-made noise from ITU-R P.372's maps for the
  receiver's place, month and local time, combined as VOACAP does (:mod:`ew_toolbox.hf.p372`), in the receiver
  bandwidth.
* **LUF**: the lowest frequency whose SNR reaches the required value.
* **Reliability**, as VOACAP: the SNR's lower and upper deciles over the month combine the signal's (from the
  excess-loss table) and the noise's (P.372); the share of days the SNR reaches the requirement is a normal
  distribution on each side of the median, times MUFday, the share of days the MUF is above the frequency (P.533:
  the MUF's deciles are 0.85 and 1.15 of it).

Checked against VOACAP's own output for its test circuit (tests/test_voacap.py): MUF within 0.5 MHz on average,
noise within 0.5 dB, F-layer signal levels within 3 dB nine times in ten, reliability within 0.07 on average.
The ray tracer screens low rays at the E layer where VOACAP charges an obscuration loss instead, so daytime
E-layer modes differ (about 6 dB weaker here); above the MUF VOACAP still gives a weak signal and this gives none.

References: ITU-R P.533-14 (2019) "Method for the prediction of the performance of HF circuits" (control points,
MUF, FOT and HPF). Lucas, D. L. & Haydon, G. W. (1966) "Predicting statistical performance indexes for high
frequency ionospheric telecommunications systems", ESSA Tech. Rep. IER 1-ITSA 1. Davies, K. (1990)
"Ionospheric Radio", chapters 6-7.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from . import ccir
from .antennas import Antenna, kit
from .skywave import KT0_DBW_HZ, absorption_db, bounce_loss_db, hop_paths

RE_KM = 6371.0
MAX_HOP_KM = 4000.0


def great_circle_km(lat1, lon1, lat2, lon2) -> float:
    p1, l1, p2, l2 = np.radians([lat1, lon1, lat2, lon2])
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2
    return float(2 * RE_KM * np.arcsin(np.sqrt(a)))


def bearing_deg(lat1, lon1, lat2, lon2) -> float:
    p1, l1, p2, l2 = np.radians([lat1, lon1, lat2, lon2])
    y = np.sin(l2 - l1) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(l2 - l1)
    return float(np.degrees(np.arctan2(y, x)) % 360.0)


def destination(lat, lon, bearing: float, dist_km: float) -> tuple[float, float]:
    """The point ``dist_km`` from (lat, lon) along the great circle that leaves on ``bearing`` (degrees)."""
    p1, l1, b = np.radians([lat, lon, bearing])
    dd = dist_km / RE_KM
    p2 = np.arcsin(np.sin(p1) * np.cos(dd) + np.cos(p1) * np.sin(dd) * np.cos(b))
    l2 = l1 + np.arctan2(np.sin(b) * np.sin(dd) * np.cos(p1), np.cos(dd) - np.sin(p1) * np.sin(p2))
    return float(np.degrees(p2)), float((np.degrees(l2) + 540.0) % 360.0 - 180.0)


def path_point(tx, rx, frac: float, long_path: bool = False) -> tuple[float, float]:
    """The point a fraction ``frac`` of the way from ``tx`` to ``rx``: along the short great-circle arc, or with
    ``long_path`` along the long one, leaving ``tx`` the opposite way."""
    if not long_path:
        return intermediate(*tx, *rx, frac)
    d_long = 2 * np.pi * RE_KM - great_circle_km(*tx, *rx)
    return destination(*tx, (bearing_deg(*tx, *rx) + 180.0) % 360.0, frac * d_long)


def intermediate(lat1, lon1, lat2, lon2, frac: float) -> tuple[float, float]:
    """The point a fraction ``frac`` of the way along the great circle."""
    p1, l1, p2, l2 = np.radians([lat1, lon1, lat2, lon2])
    d = great_circle_km(lat1, lon1, lat2, lon2) / RE_KM
    if d < 1e-9:
        return float(lat1), float(lon1)
    a = np.sin((1 - frac) * d) / np.sin(d)
    b = np.sin(frac * d) / np.sin(d)
    x = a * np.cos(p1) * np.cos(l1) + b * np.cos(p2) * np.cos(l2)
    y = a * np.cos(p1) * np.sin(l1) + b * np.cos(p2) * np.sin(l2)
    z = a * np.sin(p1) + b * np.sin(p2)
    return float(np.degrees(np.arctan2(z, np.hypot(x, y)))), float(np.degrees(np.arctan2(y, x)))


@dataclass
class _Hop:
    """One control point's ray fan at every frequency of the grid."""

    peak: ccir.F2Peak
    ground_km: np.ndarray    # (freq, elevation)
    group_km: np.ndarray
    apex_km: np.ndarray


def _fan(p: ccir.F2Peak, freqs, elev) -> _Hop:
    prof = p.table(top_km=float(p.hmF2) + 30.0)   # above the peak nothing turns a ray back
    g, gp, ap = [], [], []
    for f in freqs:
        h = hop_paths(prof, float(f), elev, dh_km=0.5)
        g.append(h.ground_km)
        gp.append(h.group_km)
        ap.append(h.apex_km)
    return _Hop(p, np.array(g), np.array(gp), np.array(ap))


def _crossings(g, apex, d_km):
    """Indices i where the fan's landing range crosses ``d_km`` between rays i and i+1 that turn in the same
    layer (a jump from E-layer to F-layer rays is not a landing)."""
    a, b = g[:-1] - d_km, g[1:] - d_km
    same = np.abs(np.diff(apex)) < 40.0 if apex is not None else np.ones(len(a), bool)
    return np.nonzero(np.isfinite(a) & np.isfinite(b) & (a * b <= 0) & same)[0]


def _low_ray(ground, other, elev, d_km, apex=None):
    """Elevation (and another ray quantity) of the lowest ray that lands at ``d_km``, per frequency; nan if none.
    ``apex`` (same shape as ``ground``) keeps the search from bridging the gap between E- and F-layer rays."""
    n_f = ground.shape[0]
    e_out = np.full(n_f, np.nan)
    o_out = np.full(n_f, np.nan)
    for i in range(n_f):
        g = ground[i]
        idx = _crossings(g, None if apex is None else apex[i], d_km)
        if not idx.size:
            continue
        k = int(idx[0])
        w = (d_km - g[k]) / (g[k + 1] - g[k]) if g[k + 1] != g[k] else 0.0
        e_out[i] = elev[k] + w * (elev[k + 1] - elev[k])
        o_out[i] = other[i, k] + w * (other[i, k + 1] - other[i, k])
    return e_out, o_out


def _hop_muf(ground, freqs, d_km) -> float:
    """Highest frequency whose skip distance is within ``d_km`` (and whose lowest ray still reaches it)."""
    skip = np.array([np.nanmin(g) if np.isfinite(g).any() else np.inf for g in ground])
    far = np.array([g[0] if np.isfinite(g[0]) else 0.0 for g in ground])
    ok = (skip <= d_km) & (far >= d_km)
    if not ok.any():
        return float("nan")
    i = int(np.max(np.nonzero(ok)[0]))
    if i + 1 < len(freqs) and np.isfinite(skip[i + 1]) and skip[i + 1] > skip[i]:
        return float(np.interp(d_km, [skip[i], skip[i + 1]], [freqs[i], freqs[i + 1]]))
    return float(freqs[i])


def _muf_exact(peak, d_km: float, elev, f_hi: float = 45.0, tol: float = 0.05) -> float:
    """MUF of one hop of ``d_km`` through ``peak``'s profile, by bisection on the frequency (independent of any
    frequency list): the highest frequency some ray of the fan lands at ``d_km``."""
    prof = peak.table(top_km=float(peak.hmF2) + 30.0)

    def ok(f):
        h = hop_paths(prof, f, elev, dh_km=0.5)
        return bool(_crossings(h.ground_km, h.apex_km, d_km).size)

    good = [f for f in np.arange(2.0, f_hi, 1.0) if ok(f)]     # coarse scan: below some frequency nothing reaches either
    if not good:
        return float("nan")
    lo, hi = float(good[-1]), float(good[-1]) + 1.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def _phi(x):
    from math import erf, sqrt

    return 0.5 * (1.0 + np.vectorize(erf)(np.asarray(x, dtype=float) / sqrt(2.0)))


@dataclass
class Prediction:
    tx: tuple[float, float]
    rx: tuple[float, float]
    distance_km: float
    day: datetime
    ut: np.ndarray            # hours
    freqs: np.ndarray         # MHz
    snr_db: np.ndarray        # (hour, freq), nan where no mode is open
    mode: np.ndarray          # (hour, freq) strongest mode label, "" if none
    elev_deg: np.ndarray      # (hour, freq) elevation of the strongest mode
    muf: np.ndarray           # (hour,)
    muf_by_hops: dict         # hops -> (hour,)
    required_snr_db: float
    ssn: float
    terms: dict               # name -> (hour, freq): the strongest mode's budget, dB
    snr_lower_db: np.ndarray | None = None   # (hour, freq) lower decile deviation of the SNR over the month, dB
    snr_upper_db: np.ndarray | None = None
    mufday: np.ndarray | None = None         # (hour, freq) share of the month's days the MUF is above the frequency
    rel: np.ndarray | None = None            # (hour, freq) share of days the SNR reaches the required value
    long_path: bool = False
    composite: object | None = None          # P.533's long-distance terms (p533long.LongPath) beyond 7000 km
    composite_terms: dict | None = None      # name -> (hour, freq): its field, gains and power

    def budget_lines(self, hour: float, f_mhz: float) -> list[str]:
        """The strongest mode's link budget at one hour and frequency."""
        i = int(np.argmin(np.abs(self.ut - hour)))
        j = int(np.argmin(np.abs(self.freqs - f_mhz)))
        if self.composite is not None and self.distance_km >= 9000.0:
            return self._composite_budget(i, j)
        if not self.mode[i, j]:
            return [f"{self.ut[i]:g} UT, {self.freqs[j]:g} MHz: no mode open"]
        t = {k: v[i, j] for k, v in self.terms.items()}
        return [f"{self.ut[i]:g} UT, {self.freqs[j]:g} MHz, strongest mode {self.mode[i, j]} at "
                f"{self.elev_deg[i, j]:.1f} deg elevation",
                f"  transmit power        {t['power_dbw']:7.1f} dBW",
                f"  transmit antenna      {t['g_tx']:+7.1f} dBi",
                f"  receive antenna       {t['g_rx']:+7.1f} dBi",
                f"  spreading ({t['group_km']:.0f} km)  {-t['spreading']:7.1f} dB",
                f"  D-region absorption   {-t['absorption']:7.1f} dB",
                f"  ground bounces        {-t['bounces']:7.1f} dB",
                f"  excess loss           {-t['excess']:7.1f} dB (VOACAP's table unless set)",
                f"  signal                {t['signal_dbw']:7.1f} dBW",
                f"  noise in bandwidth    {t['noise_dbw']:7.1f} dBW (F_a {t['fa_db']:.1f} dB)",
                f"  SNR (all modes)       {self.snr_db[i, j]:7.1f} dB, -{self.snr_lower_db[i, j]:.1f}/+{self.snr_upper_db[i, j]:.1f} dB "
                "deciles over the month",
                f"  MUF on {self.mufday[i, j] * 100:.0f} % of days; reliability {self.rel[i, j] * 100:.0f} % "
                f"(SNR {self.required_snr_db:g} dB or more)"]

    def _composite_budget(self, i: int, j: int) -> list[str]:
        lp, c = self.composite, {k: v[i, j] for k, v in self.composite_terms.items()}
        h = int(round(self.ut[i])) % 24
        return [f"{self.ut[i]:g} UT, {self.freqs[j]:g} MHz: P.533's long-distance method ({lp.hops_m} hops of "
                f"{lp.distance_km / lp.hops_m:.0f} km for the MUF)",
                f"  free-space field, 3 MW e.i.r.p. {lp.e0:7.1f} dB(uV/m) over {lp.slant_km:.0f} km",
                f"  upper reference f_M     {lp.f_m[h]:7.1f} MHz (K {lp.k[h, 0]:.2f}, {lp.k[h, 1]:.2f})",
                f"  lower reference f_L     {lp.f_l[h]:7.1f} MHz;  gyrofrequency {lp.f_h:.2f} MHz",
                f"  share of free space     {c['share']:7.2f}",
                f"  transmit power          {c['pt_dbkw']:7.1f} dB(1 kW)",
                f"  transmit antenna, 0-8 deg {c['g_tl']:+5.1f} dBi",
                f"  focusing                {lp.g_ap:+7.1f} dB",
                f"  field strength          {c['field']:7.1f} dB(uV/m)",
                f"  receive antenna, 0-8 deg {c['g_rw']:+6.1f} dBi",
                f"  signal                  {c['power_dbw']:7.1f} dBW",
                f"  noise in bandwidth      {self.terms['noise_dbw'][i, j]:7.1f} dBW "
                f"(F_a {self.terms['fa_db'][i, j]:.1f} dB)",
                *(([f"  SNR                     {self.snr_db[i, j]:7.1f} dB, -{self.snr_lower_db[i, j]:.1f}/"
                    f"+{self.snr_upper_db[i, j]:.1f} dB deciles over the month",
                    f"  MUF on {self.mufday[i, j] * 100:.0f} % of days; reliability {self.rel[i, j] * 100:.0f} % "
                    f"(SNR {self.required_snr_db:g} dB or more)"]) if c["share"] > 0 else
                  [f"  {self.freqs[j]:g} MHz is outside f_L to f_M: no signal by this method"])]

    @property
    def fot(self):
        return 0.85 * self.muf

    @property
    def hpf(self):
        return 1.15 * self.muf

    @property
    def luf(self):
        """Lowest frequency at or below the MUF whose SNR reaches the required value, per hour."""
        out = np.full(len(self.ut), np.nan)
        for i in range(len(self.ut)):
            good = np.nonzero((self.snr_db[i] >= self.required_snr_db) & (self.freqs <= self.muf[i]))[0]
            if good.size:
                out[i] = self.freqs[good[0]]
        return out

    def best(self, hour_index: int) -> tuple[float, float]:
        """Frequency and SNR of the best frequency at or below the FOT for one hour."""
        sel = self.freqs <= self.fot[hour_index]
        s = np.where(sel, self.snr_db[hour_index], np.nan)
        if not np.isfinite(s).any():
            return float("nan"), float("nan")
        j = int(np.nanargmax(s))
        return float(self.freqs[j]), float(s[j])

    def lines(self, every: int = 2) -> list[str]:
        out = [f"{self.distance_km:.0f} km {'long ' if self.long_path else ''}path, {self.day:%Y-%m-%d}, sunspot number {self.ssn:g}; "
               f"SNR needed {self.required_snr_db:g} dB",
               "   UT    MUF    FOT    LUF   best freq / SNR   mode   REL"]
        luf = self.luf
        for i in range(0, len(self.ut), every):
            f, s = self.best(i)
            j = int(np.argmin(np.abs(self.freqs - f))) if np.isfinite(f) else None
            mode = self.mode[i, j] if j is not None else ""
            fmt = (lambda v: f"{v:5.1f}" if np.isfinite(v) else "    -")
            best = f"{f:5.1f} MHz / {s:5.1f} dB" if np.isfinite(f) else "           -     "
            rel = f"{self.rel[i, j]:5.2f}" if j is not None and self.rel is not None else "    -"
            out.append(f"  {self.ut[i]:4.1f}  {fmt(self.muf[i])}  {fmt(self.fot[i])}  {fmt(luf[i])}   {best}   {mode:4s} {rel}")
        return out


def predict(tx, rx, day: datetime, ssn: float, freqs=None, hours=None, power_w: float = 100.0,
            tx_antenna: Antenna | str = "dipole", rx_antenna: Antenna | str = "dipole", design_mhz: float | None = None,
            tx_ground="wet", rx_ground="wet", bounce_ground="wet", bandwidth_hz: float = 3000.0,
            required_snr_db: float = 10.0, excess_db: float | None = None, noise_env: str = "rural",
            max_hops: int = 3, elevations_deg=None, maps: str = "ursi", ig12: float | None = None,
            long_path: bool = False) -> Prediction:
    """Predict a circuit from ``tx`` to ``rx`` (each (lat, lon)) through one UTC ``day``.

    Antennas are kit names (:func:`ew_toolbox.hf.antennas.kit`) or :class:`Antenna` objects, pointed along the
    path. A kit is cut for ``design_mhz``, or, when that is None, scaled to each frequency (a half-wave dipole
    half a wavelength up on every band). ``excess_db`` lumps the losses the model leaves out. ``ig12`` overrides
    the index the foF2 map is interpolated with (VOACAP uses the sunspot number itself: pass ``ig12=ssn``).
    ``excess_db`` None takes VOACAP's excess system loss and its deciles at each control point (by geomagnetic
    latitude and local time); a number uses that, with VOACAP's low-latitude deciles. ``long_path`` takes the
    long way round the great circle (antennas then point the opposite way); each of its hops is treated like a
    short-path hop, with no chordal hops or ducting, so it is the conservative hop-by-hop answer.
    """
    from .p372 import excess_loss, geomagnetic_latitude
    from .p372 import noise as p372_noise

    freqs = np.arange(2.0, 30.01, 0.5) if freqs is None else np.asarray(freqs, dtype=float)
    hours = np.arange(0.0, 24.0, 1.0) if hours is None else np.asarray(hours, dtype=float)
    elev = np.arange(1.0, 60.01, 0.5) if elevations_deg is None else np.asarray(elevations_deg, dtype=float)
    def ant(a, f):
        return kit(a, design_mhz or f) if isinstance(a, str) else a

    from . import p533long

    d = great_circle_km(*tx, *rx)
    if long_path:
        d = 2 * np.pi * RE_KM - d
    n_min = max(1, int(np.ceil(d / MAX_HOP_KM)))
    far = d >= 9000.0                   # P.533's long-distance method alone; 7000-9000 km blends it with the hops
    hop_counts = [] if far else list(range(n_min, n_min + max_hops))
    lp = (p533long.long_path(tx, rx, datetime(day.year, day.month, day.day), ssn, long_way=long_path, maps=maps,
                             ig12=ig12) if d > 7000.0 else None)
    if lp is not None:
        g_tl = np.array([p533long.best_low_gain(ant(tx_antenna, f), f, tx_ground) for f in freqs])
        g_rw = np.array([p533long.best_low_gain(ant(rx_antenna, f), f, rx_ground) for f in freqs])
        comp = {k: np.full((len(hours), len(freqs)), np.nan) for k in
                ("share", "pt_dbkw", "g_tl", "field", "g_rw", "power_dbw")}
    eg = np.arange(0.0, 90.01, 0.5)
    gt = np.array([ant(tx_antenna, f).gain_dbi(eg, 0.0, f, tx_ground) for f in freqs])   # (freq, elevation)
    gr = np.array([ant(rx_antenna, f).gain_dbi(eg, 0.0, f, rx_ground) for f in freqs])
    base = datetime(day.year, day.month, day.day)
    snr = np.full((len(hours), len(freqs)), np.nan)
    mode = np.full((len(hours), len(freqs)), "", dtype=object)
    elev_best = np.full((len(hours), len(freqs)), np.nan)
    muf_n = {n: np.full(len(hours), np.nan) for n in hop_counts}
    names = ("power_dbw", "g_tx", "g_rx", "spreading", "absorption", "bounces", "excess", "signal_dbw",
             "noise_dbw", "fa_db", "group_km")
    terms = {k: np.full((len(hours), len(freqs)), np.nan) for k in names}
    sig_lo = np.full((len(hours), len(freqs)), np.nan)
    sig_up = np.full((len(hours), len(freqs)), np.nan)
    n_lo = np.full((len(hours), len(freqs)), np.nan)
    n_up = np.full((len(hours), len(freqs)), np.nan)
    for ih, hr in enumerate(hours):
        when = base + timedelta(hours=float(hr))
        cache: dict[tuple[float, float], _Hop] = {}
        rx_local = (hr + rx[1] / 15.0) % 24.0
        fo_rx = ccir.peak(*rx, when, ssn, ig12=ig12, maps=maps).foF2
        nz = p372_noise(freqs, rx[0], rx[1], day.month, rx_local, noise_env, fo_rx)
        fa = nz.total
        n_lo[ih], n_up[ih] = nz.lower_decile_db, nz.upper_decile_db
        noise_dbw = KT0_DBW_HZ + 10 * np.log10(bandwidth_hz) + fa
        best_lin = np.zeros(len(freqs))
        best_one = np.full(len(freqs), -np.inf)
        for n in hop_counts:
            hop = d / n
            pts = [path_point(tx, rx, (2 * k + 1) / (2 * n), long_path) for k in range(n)]
            fans = []
            for pt in pts:
                key = (round(pt[0], 3), round(pt[1], 3))
                if key not in cache:
                    cache[key] = _fan(ccir.peak(*pt, when, ssn, ig12=ig12, maps=maps), freqs, elev)
                fans.append(cache[key])
            muf_n[n][ih] = min(_muf_exact(fh.peak, hop, elev) for fh in fans)
            gm = [geomagnetic_latitude(*pt, when) for pt in pts]
            loc = [(hr + pt[1] / 15.0) % 24.0 for pt in pts]
            ex = np.mean([excess_loss(g_, l_, day.month, d) for g_, l_ in zip(gm, loc)], axis=0)
            ex_med = float(ex[0]) if excess_db is None else float(excess_db)
            ex_dl, ex_du = float(ex[1]), float(ex[2])
            absorb = np.zeros(len(freqs))
            bounce = np.zeros(len(freqs))
            group = np.zeros(len(freqs))
            elevs = []
            apex = np.zeros(len(freqs))
            for fh in fans:
                e, gp = _low_ray(fh.ground_km, fh.group_km, elev, hop, fh.apex_km)
                _, ap = _low_ray(fh.ground_km, fh.apex_km, elev, hop, fh.apex_km)
                absorb = absorb + absorption_db(freqs, np.nan_to_num(e, nan=45.0), fh.peak.chi, ssn)
                group = group + gp
                apex = np.maximum(apex, ap)
                elevs.append(e)
            e_mean = np.mean(elevs, axis=0)
            for k in range(n - 1):
                ebk = np.nan_to_num(e_mean, nan=45.0)
                bounce = bounce + np.array([bounce_loss_db(x, f, bounce_ground) for x, f in zip(ebk, freqs)])
            open_ = np.all(np.isfinite(elevs), axis=0)
            lbf = 32.45 + 20 * np.log10(freqs) + 20 * np.log10(np.where(open_, group, 1.0))
            g_t = np.array([np.interp(x, eg, row) for x, row in zip(np.nan_to_num(e_mean), gt)])
            g_r = np.array([np.interp(x, eg, row) for x, row in zip(np.nan_to_num(e_mean), gr)])
            s = 10 * np.log10(power_w) + g_t + g_r - lbf - absorb - bounce - ex_med
            s = np.where(open_, s, -np.inf)
            layer = np.where(apex < 160.0, "E", "F")
            better = s > best_one
            for k, v in (("power_dbw", np.full(len(freqs), 10 * np.log10(power_w))), ("g_tx", g_t), ("g_rx", g_r),
                         ("spreading", lbf), ("absorption", absorb), ("bounces", bounce),
                         ("excess", np.full(len(freqs), ex_med)), ("signal_dbw", s), ("noise_dbw", noise_dbw),
                         ("fa_db", fa), ("group_km", group)):
                terms[k][ih] = np.where(better & open_, v, terms[k][ih])
            sig_up[ih] = np.where(better & open_, max(ex_dl, 0.5), sig_up[ih])     # less loss than the median: signal up
            sig_lo[ih] = np.where(better & open_, max(ex_du, 1.0), sig_lo[ih])
            best_one = np.where(better, s, best_one)
            mode[ih] = np.where(better & open_, [f"{n}{lay}" for lay in layer], mode[ih])
            elev_best[ih] = np.where(better & open_, e_mean, elev_best[ih])
            best_lin = best_lin + np.where(open_, 10 ** (s / 10), 0.0)
        with np.errstate(divide="ignore"):
            snr[ih] = np.where(best_lin > 0, 10 * np.log10(best_lin) - noise_dbw, np.nan)
        if lp is not None:
            hh = int(round(float(hr))) % 24
            pt = 10 * np.log10(power_w / 1000.0)
            share = lp.share(freqs, hh)
            e_l = lp.field(freqs, pt, g_tl, hour=hh)
            if far:
                e_p = e_l
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    e_s = np.where(best_lin > 0, 10 * np.log10(best_lin) - terms["g_rx"][ih] + 20 * np.log10(freqs)
                                   + 107.2, -np.inf)
                e_p = p533long.blend_field(e_s, np.where(share > 0, e_l, -np.inf), d)
            p_w = p533long.power_dbw(e_p, freqs, g_rw)
            ok = np.isfinite(p_w) & ((share > 0) | (best_lin > 0) if not far else (share > 0))
            snr[ih] = np.where(ok, p_w - noise_dbw, np.nan)
            for k, v in (("share", share), ("pt_dbkw", np.full(len(freqs), pt)), ("g_tl", g_tl), ("field", e_p),
                         ("g_rw", g_rw), ("power_dbw", p_w)):
                comp[k][ih] = v
            if far:
                gm = [geomagnetic_latitude(*pt_, when) for pt_ in lp.control]
                ex = np.mean([excess_loss(g_, (hr + pt_[1] / 15.0) % 24.0, day.month, d)
                              for g_, pt_ in zip(gm, lp.control)], axis=0)
                sig_up[ih] = np.where(ok, max(float(ex[1]), 0.5), np.nan)
                sig_lo[ih] = np.where(ok, max(float(ex[2]), 1.0), np.nan)
                mode[ih] = np.where(ok, "long", "")
                elev_best[ih] = np.where(ok, lp.elevation_deg, np.nan)
                terms["noise_dbw"][ih] = noise_dbw
                terms["fa_db"][ih] = fa
                terms["signal_dbw"][ih] = np.where(ok, p_w, np.nan)
    if far:
        muf = lp.f_m[np.rint(hours).astype(int) % 24].astype(float)
    else:
        muf = np.nanmax(np.array(list(muf_n.values())), axis=0)
    snr_lw = np.sqrt(sig_lo ** 2 + n_up ** 2)           # SNR low when the signal is low and the noise high
    snr_up = np.sqrt(sig_up ** 2 + n_lo ** 2)
    mufday = _phi((muf[:, None] - freqs[None, :]) / (0.15 / 1.28 * muf[:, None]))   # P.533: MUF deciles 0.85 and 1.15 of it
    z = np.where(snr >= required_snr_db, (snr - required_snr_db) / (snr_lw / 1.28), (snr - required_snr_db) / (snr_up / 1.28))
    rel = np.where(np.isfinite(snr), _phi(np.nan_to_num(z, nan=-10.0)) * mufday, 0.0)
    return Prediction(tx=tuple(tx), rx=tuple(rx), distance_km=d, day=base, ut=hours, freqs=freqs, snr_db=snr,
                      mode=mode, elev_deg=elev_best, muf=muf, muf_by_hops=muf_n, required_snr_db=required_snr_db,
                      ssn=float(ssn), terms=terms, snr_lower_db=snr_lw, snr_upper_db=snr_up, mufday=mufday, rel=rel,
                      long_path=bool(long_path), composite=lp, composite_terms=comp if lp is not None else None)


def plot(pred: Prediction, label: str = "", view: str = "snr"):
    """SNR (``view`` "snr") or reliability (``view`` "rel": the share of the month's days the SNR reaches the
    required value) by hour and frequency, with the MUF, FOT and LUF; on the reliability view also the most
    reliable frequency each hour."""
    import matplotlib.pyplot as plt

    if view not in ("snr", "rel"):
        raise ValueError("view is 'snr' or 'rel'")
    if view == "rel" and pred.rel is None:
        raise ValueError("this prediction has no reliability")
    fig, ax = plt.subplots(figsize=(9.5, 5.2), constrained_layout=True)
    ax.set_facecolor("#d9d9d9")                 # grey: no mode open
    df = pred.freqs[1] - pred.freqs[0] if len(pred.freqs) > 1 else 1.0
    dt = pred.ut[1] - pred.ut[0] if len(pred.ut) > 1 else 1.0
    xe = np.r_[pred.ut, pred.ut[-1] + dt] - dt / 2
    ye = np.r_[pred.freqs, pred.freqs[-1] + df] - df / 2
    if view == "snr":
        s = np.ma.masked_invalid(pred.snr_db.T)
        mesh = ax.pcolormesh(xe, ye, s, cmap="YlGnBu", vmin=pred.required_snr_db - 20,
                             vmax=pred.required_snr_db + 30, shading="flat")
        fig.colorbar(mesh, ax=ax, label=f"SNR in the receiver bandwidth, dB (needed: {pred.required_snr_db:g})")
    else:
        r = np.ma.masked_where(~np.isfinite(pred.snr_db.T), 100 * pred.rel.T)
        mesh = ax.pcolormesh(xe, ye, r, cmap="YlGnBu", vmin=0, vmax=100, shading="flat")
        fig.colorbar(mesh, ax=ax, label=f"reliability: % of days with SNR {pred.required_snr_db:g} dB or more")
        best = best_reliable(pred)
        ok = best[:, 1] >= 0.05                 # only where it works on at least one day in twenty
        ax.plot(pred.ut[ok], best[ok, 0], "o", color="#c0392b", ms=4, label="most reliable frequency (5 % of days or more)")
    ax.plot(pred.ut, pred.muf, color="#1a1a1a", lw=2, label="MUF")
    ax.plot(pred.ut, pred.fot, color="#1a1a1a", lw=1.4, ls="--", label="FOT (0.85 MUF)")
    ax.plot(pred.ut, pred.luf, color="#c47a00", lw=2, label="LUF")
    ax.set_xlim(pred.ut[0] - dt / 2, pred.ut[-1] + dt / 2)
    ax.set_ylim(pred.freqs[0], pred.freqs[-1])
    ax.set_xticks(np.arange(0, 25, 3))
    ax.set_xlabel("UT, hours")
    ax.set_ylabel("Frequency, MHz")
    ax.legend(loc="upper left", frameon=True, framealpha=0.85, fontsize=9)
    title = label or (f"{pred.tx[0]:.1f}, {pred.tx[1]:.1f} to {pred.rx[0]:.1f}, {pred.rx[1]:.1f}")
    ax.set_title(f"{title}: {pred.distance_km:.0f} km{' long path' if pred.long_path else ''}, {pred.day:%Y-%m-%d}, sunspot number {pred.ssn:g}"
                 "  (grey: no mode open)", fontsize=10)
    return fig


def best_reliable(pred: Prediction) -> np.ndarray:
    """(hour, 2): the frequency with the highest reliability each hour and that reliability (0 where none)."""
    if pred.rel is None:
        raise ValueError("this prediction has no reliability")
    r = np.where(np.isfinite(pred.snr_db), pred.rel, 0.0)
    j = np.argmax(r, axis=1)
    return np.c_[pred.freqs[j], r[np.arange(r.shape[0]), j]]
