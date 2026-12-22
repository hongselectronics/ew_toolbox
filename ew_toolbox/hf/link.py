"""Point-to-point HF circuit prediction through a day: MUF, FOT, LUF and SNR by frequency and hour.

The questions a VOACAP or ITU-R P.533 run answers for a fixed link (which frequencies work between two places,
and when), answered with the parts of this package:

* **Ionosphere at the control points.** An n-hop mode reflects at the middle of each hop; the profile there is
  the one IRI's maps give (:mod:`ew_toolbox.hf.ccir`) for that place and time. Each hop is ray-traced through
  its own profile (:func:`ew_toolbox.hf.skywave.hop_paths`), which gives the hop's skip distance, the elevation
  of the low ray that lands at the hop length, and its group path. A mode is open when every hop is.
* **MUF** of an n-hop mode is the lowest of its hops' MUFs; the circuit's MUF is the highest over modes. The
  optimum working frequency is taken as 0.85 MUF (the usual stand-in for the frequency the MUF exceeds on
  90 % of the days of the month) and the highest probable frequency as 1.15 MUF.
* **Signal.** Transmit power, the two antennas' gains at the mode's elevation over their ground
  (:mod:`ew_toolbox.hf.antennas`), free-space spreading over the group path, D-region absorption for each hop
  with the sun's zenith angle at its control point (George & Bradley / Lucas-Haydon form, as in
  :func:`ew_toolbox.hf.skywave.absorption_db`), the loss at each ground bounce between hops, and a lumped
  excess loss for what is not modelled (polarisation coupling, focusing, sporadic E, auroral and day-to-day
  variability).
* **Noise** at the receiver: atmospheric, galactic and man-made noise from ITU-R P.372's maps for the
  receiver's place, month and local time, combined as VOACAP does (:mod:`ew_toolbox.hf.p372`), in the receiver
  bandwidth.
* **LUF**: the lowest frequency whose SNR reaches the required value.

This is a median-day prediction with a horizontally stratified ionosphere at each control point. It has not
been compared with VOACAP or P.533 output; their day-to-day variability, reliability and E-layer screening are
not modelled. The atmospheric noise is a one-site, one-season curve.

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
from .noise import external_noise_fa_db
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


def _low_ray(ground, other, elev, d_km):
    """Elevation (and another ray quantity) of the low ray that lands at ``d_km``, per frequency; nan if none."""
    n_f = ground.shape[0]
    e_out = np.full(n_f, np.nan)
    o_out = np.full(n_f, np.nan)
    for i in range(n_f):
        g = ground[i]
        ok = np.isfinite(g)
        if not ok.any() or not ok[0] or g[0] < d_km:
            continue
        k = int(np.nanargmin(g))
        if g[k] > d_km:
            continue
        gl, el, ol = g[:k + 1], elev[:k + 1], other[i, :k + 1]
        keep = np.isfinite(gl)
        gl, el, ol = gl[keep][::-1], el[keep][::-1], ol[keep][::-1]
        e_out[i] = np.interp(d_km, gl, el)
        o_out[i] = np.interp(d_km, gl, ol)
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

    def budget_lines(self, hour: float, f_mhz: float) -> list[str]:
        """The strongest mode's link budget at one hour and frequency."""
        i = int(np.argmin(np.abs(self.ut - hour)))
        j = int(np.argmin(np.abs(self.freqs - f_mhz)))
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
                f"  excess loss           {-t['excess']:7.1f} dB",
                f"  signal                {t['signal_dbw']:7.1f} dBW",
                f"  noise in bandwidth    {t['noise_dbw']:7.1f} dBW (F_a {t['fa_db']:.1f} dB)",
                f"  SNR (all modes)       {self.snr_db[i, j]:7.1f} dB"]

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
        out = [f"{self.distance_km:.0f} km path, {self.day:%Y-%m-%d}, sunspot number {self.ssn:g}; "
               f"SNR needed {self.required_snr_db:g} dB",
               "   UT    MUF    FOT    LUF   best freq / SNR   mode"]
        luf = self.luf
        for i in range(0, len(self.ut), every):
            f, s = self.best(i)
            j = int(np.argmin(np.abs(self.freqs - f))) if np.isfinite(f) else None
            mode = self.mode[i, j] if j is not None else ""
            fmt = (lambda v: f"{v:5.1f}" if np.isfinite(v) else "    -")
            best = f"{f:5.1f} MHz / {s:5.1f} dB" if np.isfinite(f) else "           -     "
            out.append(f"  {self.ut[i]:4.1f}  {fmt(self.muf[i])}  {fmt(self.fot[i])}  {fmt(luf[i])}   {best}   {mode}")
        return out


def predict(tx, rx, day: datetime, ssn: float, freqs=None, hours=None, power_w: float = 100.0,
            tx_antenna: Antenna | str = "dipole", rx_antenna: Antenna | str = "dipole", design_mhz: float | None = None,
            tx_ground="wet", rx_ground="wet", bounce_ground="wet", bandwidth_hz: float = 3000.0,
            required_snr_db: float = 10.0, excess_db: float = 9.0, noise_env: str = "rural",
            max_hops: int = 3, elevations_deg=None, maps: str = "ursi") -> Prediction:
    """Predict a circuit from ``tx`` to ``rx`` (each (lat, lon)) through one UTC ``day``.

    Antennas are kit names (:func:`ew_toolbox.hf.antennas.kit`) or :class:`Antenna` objects, pointed along the
    path. A kit is cut for ``design_mhz``, or, when that is None, scaled to each frequency (a half-wave dipole
    half a wavelength up on every band). ``excess_db`` lumps the losses the model leaves out.
    """
    freqs = np.arange(2.0, 30.01, 0.5) if freqs is None else np.asarray(freqs, dtype=float)
    hours = np.arange(0.0, 24.0, 1.0) if hours is None else np.asarray(hours, dtype=float)
    elev = np.arange(1.0, 60.01, 0.5) if elevations_deg is None else np.asarray(elevations_deg, dtype=float)
    def ant(a, f):
        return kit(a, design_mhz or f) if isinstance(a, str) else a

    d = great_circle_km(*tx, *rx)
    n_min = max(1, int(np.ceil(d / MAX_HOP_KM)))
    hop_counts = list(range(n_min, n_min + max_hops))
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
    for ih, hr in enumerate(hours):
        when = base + timedelta(hours=float(hr))
        cache: dict[tuple[float, float], _Hop] = {}
        rx_local = (hr + rx[1] / 15.0) % 24.0
        fo_rx = ccir.peak(*rx, when, ssn, maps=maps).foF2
        fa = external_noise_fa_db(freqs, rx_local, noise_env, fo_mhz=fo_rx, lat_deg=rx[0], lon_deg=rx[1],
                                  month=day.month)
        noise_dbw = KT0_DBW_HZ + 10 * np.log10(bandwidth_hz) + fa
        best_lin = np.zeros(len(freqs))
        best_one = np.full(len(freqs), -np.inf)
        for n in hop_counts:
            hop = d / n
            pts = [intermediate(*tx, *rx, (2 * k + 1) / (2 * n)) for k in range(n)]
            fans = []
            for pt in pts:
                key = (round(pt[0], 3), round(pt[1], 3))
                if key not in cache:
                    cache[key] = _fan(ccir.peak(*pt, when, ssn, maps=maps), freqs, elev)
                fans.append(cache[key])
            muf_n[n][ih] = min(_hop_muf(fh.ground_km, freqs, hop) for fh in fans)
            absorb = np.zeros(len(freqs))
            bounce = np.zeros(len(freqs))
            group = np.zeros(len(freqs))
            elevs = []
            apex = np.zeros(len(freqs))
            for fh in fans:
                e, gp = _low_ray(fh.ground_km, fh.group_km, elev, hop)
                _, ap = _low_ray(fh.ground_km, fh.apex_km, elev, hop)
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
            s = 10 * np.log10(power_w) + g_t + g_r - lbf - absorb - bounce - excess_db
            s = np.where(open_, s, -np.inf)
            layer = np.where(apex < 160.0, "E", "F")
            better = s > best_one
            for k, v in (("power_dbw", np.full(len(freqs), 10 * np.log10(power_w))), ("g_tx", g_t), ("g_rx", g_r),
                         ("spreading", lbf), ("absorption", absorb), ("bounces", bounce),
                         ("excess", np.full(len(freqs), excess_db)), ("signal_dbw", s), ("noise_dbw", noise_dbw),
                         ("fa_db", fa), ("group_km", group)):
                terms[k][ih] = np.where(better & open_, v, terms[k][ih])
            best_one = np.where(better, s, best_one)
            mode[ih] = np.where(better & open_, [f"{n}{lay}" for lay in layer], mode[ih])
            elev_best[ih] = np.where(better & open_, e_mean, elev_best[ih])
            best_lin = best_lin + np.where(open_, 10 ** (s / 10), 0.0)
        with np.errstate(divide="ignore"):
            snr[ih] = np.where(best_lin > 0, 10 * np.log10(best_lin) - noise_dbw, np.nan)
    muf = np.nanmax(np.array(list(muf_n.values())), axis=0)
    return Prediction(tx=tuple(tx), rx=tuple(rx), distance_km=d, day=base, ut=hours, freqs=freqs, snr_db=snr,
                      mode=mode, elev_deg=elev_best, muf=muf, muf_by_hops=muf_n, required_snr_db=required_snr_db,
                      ssn=float(ssn), terms=terms)


def plot(pred: Prediction, label: str = ""):
    """SNR by hour and frequency, with the MUF, FOT and LUF."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 5.2), constrained_layout=True)
    ax.set_facecolor("#d9d9d9")                 # grey: no mode open
    s = np.ma.masked_invalid(pred.snr_db.T)
    df = pred.freqs[1] - pred.freqs[0] if len(pred.freqs) > 1 else 1.0
    dt = pred.ut[1] - pred.ut[0] if len(pred.ut) > 1 else 1.0
    mesh = ax.pcolormesh(np.r_[pred.ut, pred.ut[-1] + dt] - dt / 2, np.r_[pred.freqs, pred.freqs[-1] + df] - df / 2,
                         s, cmap="YlGnBu", vmin=pred.required_snr_db - 20, vmax=pred.required_snr_db + 30,
                         shading="flat")
    fig.colorbar(mesh, ax=ax, label=f"SNR in the receiver bandwidth, dB (needed: {pred.required_snr_db:g})")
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
    ax.set_title(f"{title}: {pred.distance_km:.0f} km, {pred.day:%Y-%m-%d}, sunspot number {pred.ssn:g}"
                 "  (grey: no mode open)", fontsize=10)
    return fig
