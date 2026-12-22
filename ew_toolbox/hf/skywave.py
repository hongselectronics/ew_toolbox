"""Skywave (over-the-horizon) radar: signal-to-noise ratio and detection range for a chosen pair of antennas.

The free-space radar equation does not hold for a path through the ionosphere:
the ionosphere focuses and spreads the beam, it puts nothing at all inside the
skip distance, and only the part of the antenna pattern that leaves at the right
elevation angle reaches a given range. The general form (Kolosov et al., ch. 2)
replaces the two ``4 pi R^2`` spreading terms by path losses found by ray tracing.
This module does that calculation:

1. Find the path of each ray in a dense fan (:func:`hop_paths`). Each pair of neighbouring rays
   bounds a *ray tube*; the power radiated into it is the transmit antenna's
   gain at that elevation times the solid angle of the tube.
2. That power lands on the strip of ground between the two rays. Power over
   area gives the power density there, so focusing, the skip-zone edge and the
   spreading of high rays all follow from the geometry. Tubes arriving by
   different modes (E or F layer, one hop or two) add in power.
3. Each tube loses power to D-region absorption (an empirical formula in the
   sun's zenith angle, sunspot number, frequency and obliquity) and, for a
   second hop, to the ground reflection in between.
4. The echo returns the same way, weighted by the receive antenna, so the
   received power is ``P sigma T_t T_r lambda^2 / 4 pi`` with one path sum for
   each antenna.
5. Noise is external (atmospheric, galactic, man-made: :mod:`.noise`). Because
   it enters through the same antenna, the receive antenna's *directivity*
   counts, not its efficiency: ground loss under a receive array costs nothing
   until the external noise falls to the receiver's own.

The antennas (:mod:`.antennas`) enter only through their gain at the take-off
angle, which is why the choice of antenna and of the ground it stands on moves
the detection range by so much.

What is left out: the Earth's magnetic field (so the two magnetoionic modes and
their Faraday rotation are one ray with an average polarization loss),
deviative absorption near the reflection height, sporadic E, auroral
absorption, horizontal gradients, and ground reflection close to the target.
The ionosphere changes by the hour; results are for the profile supplied.

:func:`fly` follows one aircraft through the coverage look by look, with the
frequency chosen for its range and the echo fading between looks.
:func:`rays_to` and :func:`ray_paths` give the rays that reach it, for drawing.

The default losses (3 dB of polarization mismatch and 10 dB of system losses),
the 15 dB taken as detection and the -20 dB surface backscatter coefficient are
the representative values in Fabrizio, ch. 1 and 4. ``tests/test_hf_skywave.py``
sets the model beside that book's worked example.

References: A. A. Kolosov et al., *Over-the-Horizon Radar*, Artech House, 1987,
ch. 2 (radar equation), ch. 5 (noise), ch. 9 (system parameters); G. A. Fabrizio,
*High Frequency Over-the-Horizon Radar*, McGraw-Hill, 2013, sec. 1.3 (radar
equation, worked example), sec. 4.1.2 (clutter); D. L. Lucas and G. W. Haydon,
"Predicting statistical performance indexes for high frequency ionospheric
telecommunications systems," ESSA Tech. Rep. IER 1-ITSA 1, 1966 (absorption);
ITU-R Rec. P.372 (noise).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .antennas import C_M_PER_US, Antenna, Ground, as_ground, azimuth_beamwidth_deg
from .ionosphere import EARTH_RADIUS_KM, Ionosphere, diurnal, solar_zenith_deg
from .noise import external_noise_fa_db

KT0_DBW_HZ = -203.977                              # 10 log10(k * 290 K)
DEFAULT_FAN = np.arange(0.25, 50.0, 0.05)          # elevation angles of the ray fan, degrees
DEFAULT_EDGES_KM = np.arange(400.0, 6025.0, 25.0)  # ground-range bins


def absorption_index(chi_deg: float, ssn: float) -> float:
    """Lucas-Haydon absorption index ``(1 + 0.0037 S) (cos 0.881 chi)^1.3``, with a night-time floor of 0.1."""
    c = np.cos(np.radians(0.881 * min(chi_deg, 102.0)))
    return float(max((1.0 + 0.0037 * ssn) * max(c, 0.0) ** 1.3, 0.1))


def absorption_db(f_mhz, elev_deg, chi_deg: float = 30.0, ssn: float = 100.0, gyro_mhz: float = 1.2,
                  height_km: float = 100.0, re_km: float = EARTH_RADIUS_KM):
    """D-region absorption for one hop (up and down through the layer), dB.

    ``677.2 I sec(phi) / ((f + f_H)^1.98 + 10.2)``: ``phi`` is the ray's angle from the vertical at the absorbing
    height, ``f_H`` the electron gyrofrequency there, ``I`` the absorption index. A median-day empirical fit.
    (The form and the index are from the 1966 report; the two constants are the commonly quoted values, whose
    integer parts are what the scanned report shows.)
    """
    sin_phi = re_km * np.cos(np.radians(np.asarray(elev_deg, dtype=float))) / (re_km + height_km)
    sec_phi = 1.0 / np.sqrt(1.0 - sin_phi ** 2)
    return 677.2 * absorption_index(chi_deg, ssn) * sec_phi / ((np.asarray(f_mhz, dtype=float) + gyro_mhz) ** 1.98 + 10.2)


def bounce_loss_db(elev_deg, f_mhz: float, ground="sea"):
    """Loss at a ground reflection between hops, dB, for a wave of mixed polarization."""
    rv, rh = as_ground(ground).reflection(np.radians(np.asarray(elev_deg, dtype=float)), f_mhz)
    return -10 * np.log10(np.maximum((np.abs(rv) ** 2 + np.abs(rh) ** 2) / 2.0, 1e-12))


@dataclass
class Conditions:
    """The ionosphere and the time-dependent inputs that go with it."""

    iono: object                       # an Ionosphere or a ProfileTable
    hour: float = 12.0                 # local time: sets the atmospheric noise
    chi_deg: float = 30.0              # sun's zenith angle: sets the absorption
    ssn: float = 100.0                 # sunspot number
    gyro_mhz: float = 1.2
    noise_env: str = "quiet rural"
    bounce_ground: str | Ground = "sea"
    site: tuple | None = None          # (lat, lon) of the receiver: ITU-R P.372 noise for that place and month
    month: int | None = None           # with ``site``; None takes June
    site_dt_h: float = 0.0             # the receiver's local time less ``hour`` (when ``hour`` is another place's)

    def fa_db(self, f_mhz) -> float:
        """External noise factor at the receiver, dB above k T0 B: P.372's maps for ``site`` if it is set,
        otherwise the one-site curves of :mod:`ew_toolbox.hf.noise` for ``noise_env``."""
        fo = getattr(self.iono, "fmax_mhz", 7.0)
        if self.site is None:
            return float(external_noise_fa_db(f_mhz, self.hour, self.noise_env, fo))
        return float(external_noise_fa_db(f_mhz, (self.hour + self.site_dt_h) % 24.0, self.noise_env, fo,
                                          lat_deg=self.site[0], lon_deg=self.site[1],
                                          month=6 if self.month is None else self.month))

    @classmethod
    def at(cls, iono, hour: float, lat_deg: float = 40.0, day_of_year: int = 172, **kw) -> "Conditions":
        """Conditions with the sun's zenith angle worked out from latitude, day and local time."""
        return cls(iono, hour=hour, chi_deg=solar_zenith_deg(lat_deg, day_of_year, hour), **kw)


@dataclass
class Tubes:
    """Ray tubes that come back to the ground at one frequency. One entry per tube and hop count."""

    f_mhz: float
    elev_deg: np.ndarray        # elevation at launch (and at landing)
    d_elev_rad: np.ndarray      # angular width of the tube
    lo_km: np.ndarray           # ground interval the tube lands on
    hi_km: np.ndarray
    hops: np.ndarray
    group_km: np.ndarray
    apex_km: np.ndarray
    loss_db: np.ndarray         # absorption, plus ground reflections between hops (one way)
    re_km: float = EARTH_RADIUS_KM
    cache: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def skip_km(self) -> float:
        return float(self.lo_km.min()) if self.lo_km.size else float("nan")


@dataclass
class Hops:
    """One-hop ray paths through a spherically layered ionosphere, one entry per launch elevation."""

    elevation_deg: np.ndarray
    landed: np.ndarray          # False where the ray goes through the ionosphere
    ground_km: np.ndarray       # nan where it does not land
    group_km: np.ndarray
    apex_km: np.ndarray


def hop_paths(iono, f_mhz: float, elevations_deg, dh_km: float = 0.25) -> Hops:
    """Ground range, group path and reflection height of each ray, by quadrature.

    In a spherically layered ionosphere ``r n cos(elevation)`` is constant along a ray (Bouguer's rule), so the
    path is an integral over height that ends where the ray turns. Taking ``r^2 n^2`` as linear across each height
    step makes each step's integral exact, including the one that holds the turning point. Ground range then
    varies smoothly with elevation, which the power-density calculation needs: it divides by the *difference* in
    landing range of neighbouring rays, and a stepped ray tracer's landing ranges are too noisy for that.
    :func:`ew_toolbox.hf.raytrace.trace_fan` gives the same paths to within its step error.
    """
    prof = iono.table() if isinstance(iono, Ionosphere) else iono
    re = prof.re_km
    elev = np.atleast_1d(np.asarray(elevations_deg, dtype=float))
    hb = max(prof.base_km - 1.0, 0.0)
    h = np.arange(hb, prof.top_km + dh_km, dh_km)
    r = re + h
    q = r ** 2 * (1.0 - prof.fp2_at(h) / f_mhz ** 2)
    p = re * np.cos(np.radians(elev))
    u = q[None, :] - (p ** 2)[:, None]
    below = u <= 0
    landed = below.any(axis=1)
    turn = np.where(landed, np.argmax(below, axis=1), u.shape[1])            # first height at or past the turn
    u0, u1 = u[:, :-1], u[:, 1:]
    cell = np.arange(u.shape[1] - 1)[None, :]
    whole = cell < (turn[:, None] - 1)
    last = cell == (turn[:, None] - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        root0 = np.sqrt(np.maximum(u0, 0.0))
        w_whole = 2.0 * dh_km / (root0 + np.sqrt(np.maximum(u1, 0.0)))
        frac = np.where(last, u0 / (u0 - u1), 0.0)                             # how far into its cell the ray turns
        w_last = 2.0 * root0 * dh_km / (u0 - u1)
    w = np.where(whole, w_whole, 0.0) + np.where(last, w_last, 0.0)
    r_mid = r[None, :-1] + 0.5 * dh_km * np.where(last, frac, 1.0)
    rb = r[0]
    theta = np.arccos(np.clip(p / rb, -1, 1)) - np.radians(elev) + np.sum(w * p[:, None] / r_mid, axis=1)
    path = np.sqrt(rb ** 2 - p ** 2) - np.sqrt(re ** 2 - p ** 2) + np.sum(w * r_mid, axis=1)
    apex = np.sum(np.where(last, h[None, :-1] + frac * dh_km, 0.0), axis=1)
    nan = np.where(landed, 1.0, np.nan)
    return Hops(elev, landed, 2 * re * theta * nan, 2 * path * nan, apex * nan)


def ray_paths(iono, f_mhz: float, elevations_deg, hops: int = 1, dh_km: float = 0.25) -> list:
    """(ground range, height) along each ray, in km, by the quadrature of :func:`hop_paths`: up to the turning
    point by Bouguer's rule, the mirror image down, and the same again for each further hop. Every path ends
    exactly at that function's landing range. A ray that goes through the ionosphere is followed to 50 km above
    the top of the profile. Points are a height step apart, so they thin out along the ground near the turning
    point, where the path is all but level.
    """
    prof = iono.table() if isinstance(iono, Ionosphere) else iono
    re = prof.re_km
    hb = max(prof.base_km - 1.0, 0.0)
    h = np.arange(hb, prof.top_km + dh_km, dh_km)
    r = re + h
    q = r ** 2 * (1.0 - prof.fp2_at(h) / f_mhz ** 2)
    paths = []
    for e in np.radians(np.atleast_1d(np.asarray(elevations_deg, dtype=float))):
        p = re * np.cos(e)
        u = q - p ** 2
        below = u <= 0
        turn = int(np.argmax(below)) if below.any() else u.size       # first height at or past the turn
        r_low = np.linspace(re, r[0], 16) if hb > 0 else np.array([re])  # free space under the ionosphere
        root = np.sqrt(u[:turn])
        step = 2.0 * dh_km / (root[:-1] + root[1:]) * p / (r[: turn - 1] + 0.5 * dh_km)
        theta = np.concatenate([np.arccos(np.clip(p / r_low, -1, 1)) - e, np.arccos(np.clip(p / r[0], -1, 1)) - e
                                + np.cumsum(step)])
        height = np.concatenate([r_low - re, h[1:turn]])
        if turn < u.size:                                                # the cell that holds the turning point
            frac = u[turn - 1] / (u[turn - 1] - u[turn])
            last = 2.0 * root[-1] * dh_km / (u[turn - 1] - u[turn]) * p / (r[turn - 1] + 0.5 * dh_km * frac)
            theta = np.append(theta, theta[-1] + last)
            height = np.append(height, h[turn - 1] + frac * dh_km)
            theta = np.concatenate([theta, 2 * theta[-1] - theta[-2::-1]])
            height = np.concatenate([height, height[-2::-1]])
            theta = np.concatenate([theta] + [theta[1:] + k * theta[-1] for k in range(1, hops)])
            height = np.concatenate([height] + [height[1:]] * (hops - 1))
        else:
            theta = np.append(theta, theta[-1] + np.arccos(p / (r[-1] + 50.0)) - np.arccos(p / r[-1]))
            height = np.append(height, h[-1] + 50.0)
        theta[0] = 0.0
        paths.append((re * theta, height))
    return paths


def ray_tubes(cond: Conditions, f_mhz: float, elevations_deg=DEFAULT_FAN, max_hops: int = 2) -> Tubes:
    """Pair neighbouring rays of the fan into tubes; repeat each for 2..``max_hops`` hops.

    A pair is dropped when its rays reflect from different layers (reflection heights more than 40 km apart) or
    land more than 500 km apart: the power in such a tube is spread too thinly to matter and no single strip
    of ground describes it.
    """
    elev = np.asarray(elevations_deg, dtype=float)
    fan = hop_paths(cond.iono, f_mhz, elev)
    re = getattr(cond.iono, "re_km", EARTH_RADIUS_KM)
    ok = fan.landed[:-1] & fan.landed[1:]
    with np.errstate(invalid="ignore"):
        ok &= np.abs(np.diff(fan.apex_km)) < 40.0
        ok &= np.abs(np.diff(fan.ground_km)) < 500.0
    i = np.nonzero(ok)[0]
    mid = 0.5 * (elev[i] + elev[i + 1])
    lo = np.minimum(fan.ground_km[i], fan.ground_km[i + 1])
    hi = np.maximum(fan.ground_km[i], fan.ground_km[i + 1])
    grp = 0.5 * (fan.group_km[i] + fan.group_km[i + 1])
    apex = 0.5 * (fan.apex_km[i] + fan.apex_km[i + 1])
    absorb = absorption_db(f_mhz, mid, cond.chi_deg, cond.ssn, cond.gyro_mhz, re_km=re)
    bounce = bounce_loss_db(mid, f_mhz, cond.bounce_ground)
    parts = {k: [] for k in ("elev", "de", "lo", "hi", "hops", "grp", "apex", "loss")}
    for n in range(1, max_hops + 1):
        keep = n * hi < 0.9 * np.pi * re
        for key, val in (("elev", mid), ("de", np.radians(elev[i + 1] - elev[i])), ("lo", n * lo), ("hi", n * hi),
                         ("hops", np.full(i.size, n)), ("grp", n * grp), ("apex", apex),
                         ("loss", n * absorb + (n - 1) * bounce)):
            parts[key].append(val[keep])
    cat = {k: np.concatenate(v) if v else np.zeros(0) for k, v in parts.items()}
    return Tubes(float(f_mhz), cat["elev"], cat["de"], cat["lo"], cat["hi"], cat["hops"].astype(int), cat["grp"],
                 cat["apex"], cat["loss"], re)


@dataclass
class Transfer:
    """One-way path sums per ground-range bin, for one antenna."""

    range_km: np.ndarray        # bin centres
    t: np.ndarray               # power density per radiated watt, 1/m^2, measured across the ray
    elev_deg: np.ndarray        # take-off angle, weighted by delivered power (nan where nothing arrives)
    loss_db: np.ndarray         # absorption and ground-reflection loss: delivered power without it, over with it
    group_km: np.ndarray
    one_hop: np.ndarray         # share of the power that arrives by one-hop modes
    geo: np.ndarray | None = None   # the same density for a lossless isotropic radiator: geometry alone

    @property
    def t_db(self) -> np.ndarray:
        return 10 * np.log10(np.maximum(self.t, 1e-300))

    @property
    def focus_db(self) -> np.ndarray:
        """Focusing gain: geometric power density over inverse-square spreading along the group path, dB.
        A property of the paths; the antenna enters only through the weighting of the mean group path."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return 10 * np.log10(self.geo * 4 * np.pi * (self.group_km * 1e3) ** 2)

    @property
    def antenna_db(self) -> np.ndarray:
        """Effective antenna gain (or directivity) over the take-off angles in use, dB: what is left of the
        path sum once spreading, focusing and loss are taken out."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return 10 * np.log10(self.t / self.geo) + self.loss_db


def overlap(lo_km, hi_km, edges_km, min_width_km=0.0) -> np.ndarray:
    """Fraction of each interval ``[lo, hi]`` that falls in each bin (bins x intervals).

    Intervals narrower than ``min_width_km`` (one value, or one per interval) are widened to it about their centre.
    """
    lo, hi = np.asarray(lo_km, dtype=float), np.asarray(hi_km, dtype=float)
    half = 0.5 * np.maximum(hi - lo, np.maximum(min_width_km, 1e-6))
    mid = 0.5 * (lo + hi)
    lo, hi = (mid - half)[None, :], (mid + half)[None, :]
    e0, e1 = np.asarray(edges_km[:-1])[:, None], np.asarray(edges_km[1:])[:, None]
    return np.clip(np.minimum(hi, e1) - np.maximum(lo, e0), 0.0, None) / (hi - lo)


def one_way(tubes: Tubes, antenna: Antenna, ground="wet", range_edges_km=DEFAULT_EDGES_KM, az_deg: float = 0.0,
            use: str = "gain", smooth_km: float = 100.0) -> Transfer:
    """Power density over the ground for one radiated watt (``use="gain"``), or the same sum weighted by the
    antenna's directivity (``use="directivity"``, for a receive antenna in external noise).

    At the edge of the skip zone neighbouring rays land on top of each other and ray theory gives an unbounded
    power density. ``smooth_km`` spreads every tube over at least that much ground per hop, which bounds the
    focusing gain there; the real ionosphere's irregularities blur the edge at least as much.
    """
    edges = np.asarray(range_edges_km, dtype=float)
    centre = 0.5 * (edges[:-1] + edges[1:])
    if tubes.elev_deg.size == 0:
        z = np.zeros(centre.size)
        return Transfer(centre, z, z * np.nan, z * np.nan, z * np.nan, z * np.nan, z)
    if use == "gain":
        gv, gh = antenna.gain(tubes.elev_deg, az_deg, tubes.f_mhz, ground)
        g = gv + gh
    elif use == "directivity":
        g = antenna.directivity(tubes.elev_deg, az_deg, tubes.f_mhz, ground)
    else:
        raise ValueError("use must be 'gain' or 'directivity'")
    e = np.radians(tubes.elev_deg)
    # Power per radian of azimuth in the tube, over sin(elevation) to turn ground area into area across the ray.
    bare = np.cos(e) * tubes.d_elev_rad / (4 * np.pi) / np.sin(e)          # isotropic, no loss
    w = g * bare * 10 ** (-tubes.loss_db / 10)
    a = tubes.re_km * 1e3
    strip = a * np.sin(centre / tubes.re_km) * np.diff(edges) * 1e3          # ground area per radian of azimuth
    key = (edges.size, float(edges[0]), float(edges[-1]), float(smooth_km))
    if key not in tubes.cache:
        tubes.cache[key] = overlap(tubes.lo_km, tubes.hi_km, edges, smooth_km * tubes.hops)
    share = tubes.cache[key]
    p = share @ w
    with np.errstate(invalid="ignore", divide="ignore"):
        def mean(x):
            return np.where(p > 0, (share @ (w * x)) / p, np.nan)

        loss = np.where(p > 0, 10 * np.log10((share @ (g * bare)) / p), np.nan)   # delivered power, without / with loss
        return Transfer(centre, p / strip, mean(tubes.elev_deg), loss, mean(tubes.group_km),
                        mean((tubes.hops == 1).astype(float)), (share @ bare) / strip)


def radar_equation_db(p_avg_w: float, gt_db: float, gr_db: float, f_mhz: float, rcs_dbsm: float, cit_s: float,
                      slant_km: float, noise_dbw_hz: float, loss_db: float = 0.0, propagation_db: float = 0.0) -> float:
    """The noise-limited skywave radar equation in its back-of-the-envelope form, in dB.

    ``P G_t G_r lambda^2 sigma F_p T / ((4 pi)^3 L N_0 R^4)`` with ``R`` the one-way slant range. The gains,
    the propagation factor ``F_p`` (focusing less polarization mismatch) and the losses ``L`` (absorption plus
    system losses) are numbers the user supplies; :class:`SkywaveRadar` computes them instead.
    """
    lam = C_M_PER_US / f_mhz
    return float(10 * np.log10(p_avg_w) + gt_db + gr_db + 20 * np.log10(lam) + rcs_dbsm + propagation_db
                 + 10 * np.log10(cit_s) - 30 * np.log10(4 * np.pi) - loss_db - noise_dbw_hz
                 - 40 * np.log10(slant_km * 1e3))


@dataclass
class Result:
    """Signal-to-noise ratio against ground range at one frequency."""

    f_mhz: float
    range_km: np.ndarray
    snr_db: np.ndarray              # after coherent integration; -inf where no ray lands
    density_dbw_m2: np.ndarray      # power density at the target
    tx: Transfer
    rx: Transfer
    rcs_m2: float
    fa_db: float                    # external noise factor
    noise_dbw_hz: float             # noise density, external plus receiver, referred to a lossless antenna
    skip_km: float
    cell_m2: np.ndarray             # ground area of one range-azimuth cell
    cnr_db: np.ndarray              # sea or ground clutter in that cell, over noise
    scr_db: np.ndarray              # target over that clutter, before Doppler processing
    terms_db: dict = field(default_factory=dict)

    def at(self, range_km: float) -> int:
        return int(np.argmin(np.abs(self.range_km - range_km)))


@dataclass
class Span:
    """Where the signal-to-noise ratio reaches the required value."""

    near_km: float
    far_km: float
    covered_km: float

    def __bool__(self) -> bool:
        return self.covered_km > 0


def detection_span(range_km, snr_db, need_db: float = 15.0) -> Span:
    r, s = np.asarray(range_km, dtype=float), np.asarray(snr_db, dtype=float)
    ok = s >= need_db
    if not ok.any():
        return Span(float("nan"), float("nan"), 0.0)
    step = np.gradient(r)
    return Span(float(r[ok][0] - step[ok][0] / 2), float(r[ok][-1] + step[ok][-1] / 2), float(step[ok].sum()))


@dataclass
class SkywaveRadar:
    """A transmit and a receive antenna, the grounds they stand on, and the radar's power and processing."""

    tx: Antenna
    rx: Antenna
    tx_ground: str | Ground = "wet"
    rx_ground: str | Ground = "wet"
    p_avg_w: float = 200e3
    cit_s: float = 4.0                  # coherent integration time
    bandwidth_hz: float = 10e3          # sets the range cell (15 km at 10 kHz)
    rx_noise_figure_db: float = 10.0
    loss_db: float = 13.0               # polarization mismatch (3 dB) and system losses (10 dB)
    az_deg: float = 0.0                 # look direction from both antennas' boresight
    max_hops: int = 2
    sigma0_db: float = -20.0            # surface scattering coefficient for the clutter estimate
    smooth_km: float = 100.0            # least ground extent of a ray tube, per hop (see one_way)

    def noise_dbw_hz(self, f_mhz: float, cond: Conditions) -> tuple[float, float]:
        """(noise density referred to a lossless receive antenna, external noise factor), both in dB."""
        fa_db = cond.fa_db(f_mhz)
        eta = 10 ** ((self.rx.ground_loss_db(f_mhz, self.rx_ground) + self.rx.efficiency_db) / 10)
        own = (10 ** (self.rx_noise_figure_db / 10) - eta) / eta
        return KT0_DBW_HZ + 10 * np.log10(10 ** (fa_db / 10) + own), fa_db

    def evaluate(self, cond: Conditions, f_mhz: float, rcs_m2, range_edges_km=DEFAULT_EDGES_KM,
                 tubes: Tubes | None = None) -> Result:
        """Signal-to-noise ratio against range. ``rcs_m2`` is a number or a function of frequency in MHz."""
        tubes = ray_tubes(cond, f_mhz, max_hops=self.max_hops) if tubes is None else tubes
        sigma = float(rcs_m2(f_mhz)) if callable(rcs_m2) else float(rcs_m2)
        sides = []
        for ant, ground, use in ((self.tx, self.tx_ground, "gain"), (self.rx, self.rx_ground, "directivity")):
            edges = np.asarray(range_edges_km, dtype=float)
            key = (id(ant), as_ground(ground), use, self.az_deg, self.smooth_km, edges.size, float(edges[0]),
                   float(edges[-1]))
            if key not in tubes.cache:                       # the same antenna serves many radars in a comparison
                side = one_way(tubes, ant, ground, edges, self.az_deg, use, self.smooth_km)
                lo, hi = ant.band_mhz(f_mhz)
                if not lo <= f_mhz <= hi:
                    side.t = np.zeros_like(side.t)           # outside the band the antenna is built for
                tubes.cache[key] = side, ant                 # holding the antenna keeps its id from being reused
            sides.append(tubes.cache[key][0])
        tt, tr = sides
        lam = C_M_PER_US / f_mhz
        n0, fa_db = self.noise_dbw_hz(f_mhz, cond)
        terms = {"power": 10 * np.log10(self.p_avg_w), "rcs": 10 * np.log10(sigma),
                 "aperture": 10 * np.log10(lam ** 2 / (4 * np.pi)), "integration": 10 * np.log10(self.cit_s),
                 "noise": -n0, "losses": -self.loss_db}
        fixed = sum(terms.values())
        with np.errstate(divide="ignore"):
            snr = fixed + 10 * np.log10(tt.t) + 10 * np.log10(tr.t)
            density = terms["power"] + 10 * np.log10(tt.t)
        width = np.radians(azimuth_beamwidth_deg(self.rx, f_mhz, self.rx_ground))
        cos_e = np.cos(np.radians(np.where(np.isfinite(tt.elev_deg), tt.elev_deg, 0.0)))
        cell = tt.range_km * 1e3 * width * (C_M_PER_US * 1e6 / (2 * self.bandwidth_hz)) / cos_e
        clutter = self.sigma0_db + 10 * np.log10(cell)
        return Result(float(f_mhz), tt.range_km, snr, density, tt, tr, sigma, fa_db, n0, tubes.skip_km, cell,
                      snr - terms["rcs"] + clutter, terms["rcs"] - clutter, terms)

    def scan(self, cond: Conditions, freqs_mhz, rcs_m2, range_edges_km=DEFAULT_EDGES_KM, tubes=None) -> "Scan":
        """Evaluate a set of frequencies. ``tubes`` (one per frequency, from :func:`ray_tubes`) can be reused
        across radars that differ only in their antennas."""
        freqs = np.asarray(freqs_mhz, dtype=float)
        tubes = [ray_tubes(cond, f, max_hops=self.max_hops) for f in freqs] if tubes is None else tubes
        res = [self.evaluate(cond, f, rcs_m2, range_edges_km, tb) for f, tb in zip(freqs, tubes)]
        return Scan(freqs, res[0].range_km, np.array([r.snr_db for r in res]), res)


@dataclass
class Scan:
    """Signal-to-noise ratio over frequency and range."""

    freqs_mhz: np.ndarray
    range_km: np.ndarray
    snr_db: np.ndarray              # frequencies x ranges
    results: list

    def best(self) -> tuple[np.ndarray, np.ndarray]:
        """(best signal-to-noise ratio at each range, the frequency that gives it)."""
        s = np.where(np.isfinite(self.snr_db), self.snr_db, -np.inf)
        i = np.argmax(s, axis=0)
        top = s[i, np.arange(s.shape[1])]
        return top, np.where(np.isfinite(top), self.freqs_mhz[i], np.nan)

    def span(self, need_db: float = 15.0) -> Span:
        """Range covered when the radar may pick the best frequency for each range."""
        return detection_span(self.range_km, self.best()[0], need_db)


def budget_lines(res: Result, range_km: float) -> list[str]:
    """The radar equation at one range, term by term, as text."""
    j = res.at(range_km)
    if not np.isfinite(res.snr_db[j]):
        return [f"{res.f_mhz:g} MHz, {res.range_km[j]:.0f} km: no ray lands here (skip distance {res.skip_km:.0f} km)"]
    t = res.terms_db
    free = -10 * np.log10(4 * np.pi * (res.tx.group_km[j] * 1e3) ** 2)
    rows = [
        (f"{res.f_mhz:g} MHz, ground range {res.range_km[j]:.0f} km", None),
        ("average power", t["power"], "dBW"),
        ("spreading over the group path, one way", free, f"dB(1/m^2)   path {res.tx.group_km[j]:.0f} km"),
        ("absorption and ground reflections, out", -res.tx.loss_db[j],
         f"dB   {100 * res.tx.one_hop[j]:.0f} % of power by one hop"),
        ("focusing by the ionosphere, out", res.tx.focus_db[j], "dB"),
        ("transmit gain over the take-off angles in use", res.tx.antenna_db[j],
         f"dB   take-off {res.tx.elev_deg[j]:.1f} deg"),
        ("  = power density at the target", res.density_dbw_m2[j], "dBW/m^2"),
        ("target cross-section", t["rcs"], f"dBsm ({res.rcs_m2:.0f} m^2)"),
        ("spreading over the group path, back", -10 * np.log10(4 * np.pi * (res.rx.group_km[j] * 1e3) ** 2), "dB(1/m^2)"),
        ("absorption and ground reflections, back", -res.rx.loss_db[j], "dB"),
        ("focusing by the ionosphere, back", res.rx.focus_db[j], "dB"),
        ("receive directivity over the arrival angles in use", res.rx.antenna_db[j], "dB"),
        ("wavelength^2 / 4 pi", t["aperture"], "dB(m^2)"),
        ("coherent integration", t["integration"], "dB(s)"),
        ("noise density", -t["noise"], f"dBW/Hz   external noise factor {res.fa_db:.1f} dB"),
        ("polarization and system losses", t["losses"], "dB"),
        ("  = signal-to-noise ratio", res.snr_db[j], "dB"),
        ("clutter in the same cell, over noise", res.cnr_db[j], f"dB   cell {res.cell_m2[j] / 1e6:.0f} km^2"),
        ("target over that clutter, before Doppler", res.scr_db[j], "dB"),
    ]
    out = []
    for row in rows:
        out.append(row[0] if row[1] is None else f"  {row[0]:<52s}{row[1]:9.1f} {row[2]}")
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_patterns(antennas: dict, f_mhz: float, grounds=("dry", "wet", "sea"), max_elev_deg: float = 40.0,
                  width_in: float = 11.5):
    """Gain against elevation for each antenna, one panel per ground. ``antennas`` maps a label to an antenna."""
    import matplotlib.pyplot as plt

    from .plots import INK, INK2, SERIES, _style
    elev = np.linspace(0.25, max_elev_deg, 400)
    fig, axes = plt.subplots(1, len(grounds), figsize=(width_in, width_in * 0.4), facecolor="white", sharey=True)
    axes = np.atleast_1d(axes)
    floor = -10.0
    for ax, gname in zip(axes, grounds):
        g = as_ground(gname)
        for (label, ant), col in zip(antennas.items(), SERIES):
            ax.plot(elev, np.maximum(ant.gain_dbi(elev, 0.0, f_mhz, g), floor - 5), color=col, lw=1.8, label=label)
        ax.axvspan(3.0, 20.0, color="#eeeeee", lw=0, zorder=0)
        ax.set_xlim(0, max_elev_deg)
        ax.set_ylim(floor, None)
        ax.set_xlabel("elevation angle (deg)")
        ax.set_title(g.name or gname, fontsize=10, loc="left", color=INK)
        if not g.perfect:
            ax.text(1.0, 1.02, f"vertical polarization cancels below {g.brewster_deg(f_mhz):.0f} deg", fontsize=7.5,
                    transform=ax.transAxes, ha="right", va="bottom", color=INK2)
        _style(ax)
    axes[0].set_ylabel("gain (dBi)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, frameon=False, loc="lower left", bbox_to_anchor=(0.055, 0.0),
               ncol=len(labels))
    fig.suptitle(f"The ground decides the low-angle gain ({f_mhz:g} MHz)", x=0.06, y=0.98, ha="left", fontsize=12,
                 color=INK, weight="bold")
    fig.text(0.06, 0.885, "Shaded: 3 to 20 deg, the take-off angles that reach 1500 to 3500 km by one F-layer hop",
             fontsize=8.5, color=INK2, ha="left")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.8, bottom=0.2, wspace=0.08)
    return fig


def compare(cases, rx: Antenna, cond: Conditions, rcs_m2, freqs_mhz, rx_ground="wet",
            range_edges_km=DEFAULT_EDGES_KM, **radar_kw) -> list:
    """One frequency scan per transmit case, all with the same receive antenna and the same ray tubes.

    ``cases`` is a list of ``(label, transmit antenna, transmit ground)``; other keywords go to
    :class:`SkywaveRadar`. Returns one :class:`Scan` per case.
    """
    freqs = np.asarray(freqs_mhz, dtype=float)
    tubes = [ray_tubes(cond, f, max_hops=radar_kw.get("max_hops", 2)) for f in freqs]
    return [SkywaveRadar(tx, rx, gnd, rx_ground, **radar_kw).scan(cond, freqs, rcs_m2, range_edges_km, tubes)
            for _, tx, gnd in cases]


def plot_detection(cases, scans, f_mhz: float | None = None, need_db: float = 15.0, main: int = 0,
                   width_in: float = 11.5):
    """Four panels comparing transmit antennas: elevation patterns, signal-to-noise ratio against range at one
    frequency, the frequency-range map for one of them, and the range each covers at its best frequency.

    ``cases`` and ``scans`` are the input and output of :func:`compare`; ``main`` picks the case mapped in the
    third panel; ``f_mhz`` (default: mid-band) is moved to the nearest scanned frequency.
    """
    import matplotlib.pyplot as plt

    from .plots import DENSITY_CMAP, INK, INK2, SERIES, _style
    freqs = scans[0].freqs_mhz
    k0 = freqs.size // 2 if f_mhz is None else int(np.argmin(np.abs(freqs - f_mhz)))
    f_mhz = float(freqs[k0])
    single = [sc.results[k0] for sc in scans]
    rng = single[0].range_km
    step = np.gradient(rng)
    lo_edge, hi_edge = rng[0] - step[0] / 2, rng[-1] + step[-1] / 2
    fig, axes = plt.subplots(2, 2, figsize=(width_in, width_in * 0.72), facecolor="white")
    (a, b), (c, d) = axes

    elev = np.linspace(0.25, 40.0, 400)
    path = single[main].tx
    serve = (path.one_hop > 0.5) & (rng > 1500.0) & (rng < 3500.0) & np.isfinite(path.elev_deg)
    note = ""
    if serve.any():
        a.axvspan(path.elev_deg[serve].min(), path.elev_deg[serve].max(), color="#eeeeee", lw=0, zorder=0)
        note = "; shaded: angles that reach 1500 to 3500 km in one hop"
    for (label, tx, gnd), col in zip(cases, SERIES):
        a.plot(elev, np.maximum(tx.gain_dbi(elev, 0.0, f_mhz, gnd), -15), color=col, lw=1.8, label=label)
    a.set_xlim(0, 40)
    a.set_ylim(-10, None)
    a.set_xlabel("elevation angle (deg)" + note)
    a.set_ylabel("transmit gain (dBi)")
    a.set_title(f"Transmit gain against elevation, {f_mhz:g} MHz", fontsize=10, loc="left", color=INK)

    for res, (label, _, _), col in zip(single, cases, SERIES):
        b.plot(rng, np.where(np.isfinite(res.snr_db), res.snr_db, np.nan), color=col, lw=1.6, label=label)
    b.axhline(need_db, color=INK2, lw=0.6, ls="--")
    b.text(rng[-1], need_db + 1, f"{need_db:g} dB needed", ha="right", va="bottom", fontsize=7.5, color=INK2)
    if np.isfinite(single[0].skip_km) and single[0].skip_km > lo_edge:
        b.axvspan(lo_edge, single[0].skip_km, color="#eeeeee", lw=0, zorder=0)
        b.text(0.5 * (lo_edge + single[0].skip_km), need_db - 18, "skip\nzone", ha="center", va="center",
               fontsize=7.5, color=INK2)
    b.set_xlim(lo_edge, hi_edge)
    b.set_ylim(need_db - 25, None)
    b.set_xlabel("ground range (km)")
    b.set_ylabel("signal-to-noise ratio (dB)")
    b.set_title(f"Signal-to-noise ratio against range, {f_mhz:g} MHz", fontsize=10, loc="left", color=INK)
    b.legend(fontsize=7.5, frameon=False, loc="upper right")

    sc = scans[main]
    z = np.where(np.isfinite(sc.snr_db), sc.snr_db, np.nan)
    df = freqs[1] - freqs[0] if freqs.size > 1 else 1.0
    im = c.imshow(z, origin="lower", aspect="auto", cmap=DENSITY_CMAP, vmin=need_db - 12, vmax=need_db + 30,
                  extent=(lo_edge, hi_edge, freqs[0] - df / 2, freqs[-1] + df / 2))
    c.contour(rng, freqs, np.nan_to_num(z, nan=-99.0), levels=[need_db], colors=[INK], linewidths=0.9)
    top, fbest = sc.best()
    line = np.where(top >= need_db, fbest, np.nan)
    line[1:][np.abs(np.diff(line)) > 2.5] = np.nan               # break the line where the best mode changes
    c.plot(rng, line, color="#ffffff", lw=2.8)
    c.plot(rng, line, color=SERIES[1], lw=1.4, label="best frequency")
    c.set_xlabel("ground range (km)")
    c.set_ylabel("frequency (MHz)")
    c.set_title(f"Frequency-range map: {cases[main][0]}", fontsize=10, loc="left", color=INK)
    c.legend(fontsize=7.5, frameon=False, loc="upper left")
    cb = fig.colorbar(im, ax=c, pad=0.02)
    cb.set_label(f"signal-to-noise ratio (dB); line: {need_db:g} dB", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)

    for k, (scan, (label, _, _), col) in enumerate(zip(scans, cases, SERIES)):
        ok = scan.best()[0] >= need_db
        y = len(cases) - 1 - k
        edge = np.diff(np.concatenate([[0], ok.astype(int), [0]]))
        runs = [(rng[i0] - step[i0] / 2, rng[i1 - 1] + step[i1 - 1] / 2 - rng[i0] + step[i0] / 2)
                for i0, i1 in zip(np.nonzero(edge == 1)[0], np.nonzero(edge == -1)[0])]
        d.broken_barh(runs, (y - 0.22, 0.44), facecolors=col, edgecolors="white", linewidth=0.8)
        d.text(hi_edge + 60, y, f"{step[ok].sum():,.0f} km", va="center", ha="left", fontsize=8, color=INK)
    d.set_yticks(range(len(cases)))
    d.set_yticklabels([lab for lab, _, _ in cases][::-1], fontsize=8)
    d.set_xlim(lo_edge, hi_edge)
    d.set_ylim(-0.6, len(cases) - 0.4)
    d.set_xlabel("ground range (km)")
    d.set_title(f"Range covered at {need_db:g} dB or better, best frequency {freqs[0]:g}-{freqs[-1]:g} MHz",
                fontsize=10, loc="left", color=INK)
    for ax in (a, b, c, d):
        _style(ax)
    d.grid(axis="y", visible=False)
    fig.suptitle("Skywave radar detection range by transmit antenna and site ground", x=0.06, ha="left",
                 fontsize=12, color=INK, weight="bold")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Animations
# ---------------------------------------------------------------------------

def animate_detection(cases, scans, out_path, need_db: float = 15.0, main: int = 0, stride: int = 3, fps: int = 9,
                      width_in: float = 10.0, dpi: int = 80) -> int:
    """Animated GIF stepping up through the scanned frequencies: the frequency-range map of one case with a
    marker at the current frequency, beside every case's signal-to-noise ratio against range at that frequency.
    The skip zone pushes outwards as the frequency rises. Returns the number of frames written.

    ``cases`` and ``scans`` are the input and output of :func:`compare`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from ..gif import animate_figure
    from .plots import DENSITY_CMAP, INK, INK2, SERIES, _style
    freqs = scans[0].freqs_mhz
    rng = scans[0].range_km
    step = np.gradient(rng)
    lo_edge, hi_edge = rng[0] - step[0] / 2, rng[-1] + step[-1] / 2
    lit = [k for k in range(freqs.size) if np.isfinite(scans[main].snr_db[k]).any()]
    ks = lit[::max(stride, 1)]
    finite = np.concatenate([sc.snr_db[np.isfinite(sc.snr_db)] for sc in scans])
    top = float(np.ceil(finite.max() / 5.0) * 5.0 + 2.0)

    fig, (a, b) = plt.subplots(1, 2, figsize=(width_in, width_in * 0.42), facecolor="white")
    sc = scans[main]
    z = np.where(np.isfinite(sc.snr_db), sc.snr_db, np.nan)
    df = freqs[1] - freqs[0] if freqs.size > 1 else 1.0
    a.imshow(z, origin="lower", aspect="auto", cmap=DENSITY_CMAP, vmin=need_db - 12, vmax=need_db + 30,
             extent=(lo_edge, hi_edge, freqs[0] - df / 2, freqs[-1] + df / 2))
    a.contour(rng, freqs, np.nan_to_num(z, nan=-99.0), levels=[need_db], colors=[INK], linewidths=0.8)
    mark = a.axhline(freqs[ks[0]], color=SERIES[1], lw=1.6)
    a.set_xlabel("ground range (km)")
    a.set_ylabel("frequency (MHz)")
    a.set_title(f"{cases[main][0]}: frequency-range map", fontsize=9.5, loc="left", color=INK)
    lines = [b.plot(rng, np.full(rng.size, np.nan), color=col, lw=1.6, label=label)[0]
             for (label, _, _), col in zip(cases, SERIES)]
    zone = Rectangle((lo_edge, 0.0), 0.0, 1.0, transform=b.get_xaxis_transform(), color="#eeeeee", lw=0, zorder=0)
    b.add_patch(zone)
    b.axhline(need_db, color=INK2, lw=0.6, ls="--")
    b.text(hi_edge, need_db + 0.8, f"{need_db:g} dB needed", ha="right", va="bottom", fontsize=7.5, color=INK2)
    b.set_xlim(lo_edge, hi_edge)
    b.set_ylim(need_db - 25, top)
    b.set_xlabel("ground range (km)")
    b.set_ylabel("signal-to-noise ratio (dB)")
    title = b.set_title("", fontsize=9.5, loc="left", color=INK)
    b.legend(fontsize=7, frameon=False, loc="upper right")
    for ax in (a, b):
        _style(ax)
    fig.tight_layout()

    def update(i):
        k = ks[i]
        mark.set_ydata([freqs[k], freqs[k]])
        for line, s in zip(lines, scans):
            line.set_ydata(np.where(np.isfinite(s.snr_db[k]), s.snr_db[k], np.nan))
        skip = scans[main].results[k].skip_km
        edge = skip if np.isfinite(skip) else lo_edge
        zone.set_width(max(edge, lo_edge) - lo_edge)
        title.set_text(f"{freqs[k]:.1f} MHz: skip zone to {edge:,.0f} km")
        return lines

    animate_figure(fig, update, len(ks), out_path, fps, dpi)
    plt.close(fig)
    return len(ks)


def animate_patterns(antennas: dict, f_mhz: float, out_path, steps: int = 14, hold: int = 5, fps: int = 9,
                     floor_db: float = -10.0, dpi: int = 80) -> int:
    """Animated GIF of gain against elevation while the ground changes from dry soil through wet soil to sea
    water and back. Vertically polarized antennas fill in at low angles as the pseudo-Brewster angle falls;
    horizontally polarized ones hardly change. ``antennas`` maps a label to an antenna. Returns the frame count.
    """
    import matplotlib.pyplot as plt

    from ..gif import animate_figure
    from .antennas import GROUNDS
    from .plots import INK, INK2, SERIES, _style
    anchors = [GROUNDS["dry"], GROUNDS["wet"], GROUNDS["sea"]]
    seq = []
    for g0, g1 in zip(anchors[:-1], anchors[1:]):
        seq += [g0] * hold
        for u in np.linspace(0.0, 1.0, steps + 2)[1:-1]:
            seq.append(Ground(g0.eps_r + u * (g1.eps_r - g0.eps_r),
                              float(np.exp(np.log(g0.sigma) + u * (np.log(g1.sigma) - np.log(g0.sigma)))),
                              f"{g0.name} to {g1.name}"))
    seq += [anchors[-1]] * hold
    seq += seq[-hold - 1:hold - 1:-1]                       # and back, so the loop closes
    elev = np.linspace(0.25, 60.0, 300)
    peak = max(float(np.max(ant.gain_dbi(elev, 0.0, f_mhz, "perfect"))) for ant in antennas.values())

    fig, ax = plt.subplots(figsize=(7.6, 4.4), facecolor="white")
    lines = [ax.plot(elev, elev * np.nan, color=col, lw=1.9, label=label)[0]
             for label, col in zip(antennas, SERIES)]
    brew = ax.axvline(0.0, color=INK2, lw=0.8, ls="--")
    note = ax.text(0.0, floor_db + 1.0, "", fontsize=7.5, color=INK2, ha="left", va="bottom")
    ax.axvspan(3.0, 20.0, color="#eeeeee", lw=0, zorder=0)
    ax.text(11.5, np.ceil(peak) + 1.2, "take-off angles for 1500-3500 km", ha="center", va="top", fontsize=7.5, color=INK2)
    ground = ax.text(0.985, 0.04, "", transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, color=INK,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=3.0))
    ax.set_xlim(0, elev[-1])
    ax.set_ylim(floor_db, np.ceil(peak) + 2.0)
    ax.set_xlabel("elevation angle (deg)")
    ax.set_ylabel("gain (dBi)")
    ax.set_title(f"Gain against elevation as the ground changes, {f_mhz:g} MHz", fontsize=10, loc="left", color=INK)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right", ncol=2)
    _style(ax)
    fig.tight_layout()

    def update(i):
        g = seq[i]
        for line, ant in zip(lines, antennas.values()):
            line.set_ydata(np.maximum(ant.gain_dbi(elev, 0.0, f_mhz, g), floor_db - 5))
        b = g.brewster_deg(f_mhz)
        brew.set_xdata([b, b])
        note.set_position((b + 0.6, floor_db + 1.0))
        note.set_text(f"vertical polarization\ncancels below {b:.1f} deg")
        ground.set_text(f"{g.name}\npermittivity {g.eps_r:.0f}, conductivity {g.sigma:.2g} S/m")
        return lines

    animate_figure(fig, update, len(seq), out_path, fps, dpi)
    plt.close(fig)
    return len(seq)


# ---------------------------------------------------------------------------
# An aircraft followed dwell by dwell
# ---------------------------------------------------------------------------

@dataclass
class Track:
    """One aircraft on a radial course, as the radar sees it on each revisit."""

    time_s: np.ndarray
    range_km: np.ndarray
    f_mhz: np.ndarray            # frequency chosen for that range (nan where none lights it)
    index: np.ndarray            # that frequency's index in the scan, -1 where none
    median_db: np.ndarray        # signal-to-noise ratio for the median cross-section
    snr_db: np.ndarray           # the same with this dwell's fading
    closing_ms: np.ndarray       # speed along the ray, positive inbound
    doppler_hz: np.ndarray
    detected: np.ndarray
    need_db: float
    speed_ms: float = float("nan")   # ground speed

    def first_detection_km(self) -> float:
        return float(self.range_km[self.detected][0]) if self.detected.any() else float("nan")


def fly(scan: Scan, start_km: float = 3400.0, end_km: float = 700.0, speed_ms: float = 250.0,
        revisit_s: float = 150.0, need_db: float = 15.0, fading: bool = True, seed: int = 1) -> Track:
    """Fly an aircraft along the boresight from ``start_km`` to ``end_km`` and look at it every ``revisit_s``.

    On each look the radar uses the scanned frequency that gives the best signal-to-noise ratio at the
    aircraft's range: frequency management that follows the target, which a real radar approaches by
    lighting each range band with a suitable frequency. With ``fading`` the echo power varies from look to
    look with an exponential distribution about the median (Swerling I: steady within a dwell, independent
    between revisits), which is how skywave echoes from aircraft usually behave.
    """
    rng = np.random.default_rng(seed)
    step = -speed_ms if end_km < start_km else speed_ms
    n = int(abs(end_km - start_km) * 1e3 / (speed_ms * revisit_s)) + 1
    t = np.arange(n) * revisit_s
    d = start_km + step * t / 1e3
    snr = np.where(np.isfinite(scan.snr_db), scan.snr_db, -np.inf)
    j = np.argmin(np.abs(scan.range_km[None, :] - d[:, None]), axis=1)
    k = np.argmax(snr[:, j], axis=0)
    median = snr[k, j]
    lit = np.isfinite(median)
    elev = np.array([scan.results[kk].tx.elev_deg[jj] if ok else np.nan for kk, jj, ok in zip(k, j, lit)])
    closing = -np.sign(step) * speed_ms * np.cos(np.radians(elev))
    f = np.where(lit, scan.freqs_mhz[k], np.nan)
    fade = 10 * np.log10(rng.exponential(1.0, n) / np.log(2.0)) if fading else np.zeros(n)
    faded = median + fade
    return Track(t, d, f, np.where(lit, k, -1), median, faded, closing, 2 * closing * f / C_M_PER_US,
                 lit & (faded >= need_db), need_db, speed_ms)


def track_lines(track: Track, every: int = 6) -> list[str]:
    """A table of the track, one row every ``every`` looks, and a summary line."""
    out = [f"{'min':>5} {'range km':>9} {'MHz':>6} {'median dB':>10} {'this look dB':>13} {'Doppler Hz':>11}  seen"]
    for i in range(0, track.time_s.size, every):
        if track.index[i] < 0:
            out.append(f"{track.time_s[i] / 60:5.0f} {track.range_km[i]:9.0f} {'-':>6} {'no path':>10}")
            continue
        out.append(f"{track.time_s[i] / 60:5.0f} {track.range_km[i]:9.0f} {track.f_mhz[i]:6.1f} {track.median_db[i]:10.1f} "
                   f"{track.snr_db[i]:13.1f} {track.doppler_hz[i]:11.1f}  {'yes' if track.detected[i] else 'no'}")
    seen = track.detected
    if seen.any():
        out.append(f"detected on {seen.sum()} of {seen.size} looks; first at {track.first_detection_km():.0f} km, "
                   f"last at {track.range_km[seen][-1]:.0f} km")
    else:
        out.append(f"never reaches {track.need_db:g} dB")
    return out


def _look_power(scan: Scan, track: Track, i: int, cells: np.ndarray, speeds: np.ndarray, seed: int) -> np.ndarray:
    """One look's range and closing-speed display, as power over the mean noise (speeds x range cells):
    noise, the clutter in each range cell spread over the speed of the sea's Bragg lines, and the echo."""
    noise = np.random.default_rng(seed + 1000 + i)
    power = noise.exponential(1.0, (speeds.size, cells.size))
    if track.index[i] < 0:
        return power
    res = scan.results[int(track.index[i])]
    cnr = np.where(np.isfinite(res.cnr_db[cells]), 10 ** (res.cnr_db[cells] / 10), 0.0)
    spread = 0.23 * C_M_PER_US / res.f_mhz                          # Bragg lines as a speed: 3.4 m/s at 20 MHz
    ridge = np.exp(-0.5 * (speeds[:, None] / spread) ** 2)
    power += cnr[None, :] * ridge * noise.exponential(1.0, power.shape)
    jr = int(np.argmin(np.abs(scan.range_km[cells] - track.range_km[i])))
    jv = int(np.argmin(np.abs(speeds - track.closing_ms[i])))
    echo = 10 ** (track.snr_db[i] / 10)
    for dv in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if 0 <= jv + dv < speeds.size and 0 <= jr + dr < cells.size:
                power[jv + dv, jr + dr] += echo * (1.0 if dv == dr == 0 else 0.25)
    return power


def animate_track(scan: Scan, track: Track, out_path, label: str = "", fps: int = 8, dpi: int = 80,
                  seed: int = 1, speed_cell_ms: float = 4.0) -> int:
    """Animated GIF of the track: the signal-to-noise ratio against range at the frequency in use, with the
    aircraft on it; the history of looks; and a range and closing-speed display with the ground clutter ridge
    at zero speed and the aircraft's echo away from it. Returns the number of frames.

    The display is drawn from the model's own numbers (noise, clutter in each cell, the echo), in cells of
    25 km by ``speed_cell_ms``. Range and Doppler ambiguities and window sidelobes are not drawn.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from ..gif import animate_figure
    from .plots import DENSITY_CMAP, INK, INK2, SERIES, _style
    need = track.need_db
    rng_km = scan.range_km
    step = np.gradient(rng_km)
    lo_edge = rng_km[0] - step[0] / 2
    hi_edge = min(rng_km[-1] + step[-1] / 2, max(track.range_km.max(), track.range_km.min()) + 700.0)
    keep = rng_km <= hi_edge
    closing = track.closing_ms[np.isfinite(track.closing_ms)]
    speeds = np.arange(speed_cell_ms * np.floor((closing.min(initial=0.0) - 80.0) / speed_cell_ms),      # outbound: negative
                       closing.max(initial=0.0) + 80.0, speed_cell_ms)
    finite = track.snr_db[np.isfinite(track.snr_db)]
    top = float(np.ceil((max(finite.max(), np.nanmax(track.median_db[np.isfinite(track.median_db)])) + 4) / 5.0) * 5.0)
    minutes = track.time_s / 60.0

    fig = plt.figure(figsize=(10.0, 5.4), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.15), left=0.07, right=0.945, top=0.9, bottom=0.1, hspace=0.42,
                          wspace=0.2)
    a, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])

    curve, = a.plot(rng_km, rng_km * np.nan, color=SERIES[0], lw=1.6)
    zone = Rectangle((lo_edge, 0.0), 0.0, 1.0, transform=a.get_xaxis_transform(), color="#eeeeee", lw=0, zorder=0)
    a.add_patch(zone)
    a.axhline(need, color=INK2, lw=0.6, ls="--")
    plane, = a.plot([], [], marker="<" if track.range_km[-1] < track.range_km[0] else ">", ms=11, mec=INK, mew=1.4,
                    mfc=INK, ls="none", zorder=5)
    a.set_xlim(lo_edge, hi_edge)
    a.set_ylim(need - 25, top)
    a.set_xlabel("ground range (km)")
    a.set_ylabel("signal-to-noise (dB)")
    head = a.set_title(" ", fontsize=9.5, loc="left", color=INK)

    b.plot(minutes, np.where(np.isfinite(track.median_db), track.median_db, np.nan), color=INK2, lw=0.9,
           label="median")
    hits, = b.plot([], [], "o", ms=4.5, color=INK, ls="none", label="look: detected")
    misses, = b.plot([], [], "o", ms=4.5, mfc="white", mec=INK2, ls="none", label="look: missed")
    b.axhline(need, color=INK2, lw=0.6, ls="--")
    b.text(minutes[-1], need + 0.8, f"{need:g} dB needed", ha="right", va="bottom", fontsize=7.5, color=INK2)
    b.set_xlim(minutes[0], minutes[-1])
    b.set_ylim(need - 25, top)
    b.set_xlabel("time (min)")
    b.set_ylabel("signal-to-noise (dB)")
    b.legend(fontsize=7, frameon=False, loc="lower right", ncol=3, handletextpad=0.3, columnspacing=0.9)

    image = c.imshow(np.zeros((speeds.size, int(keep.sum()))), origin="lower", aspect="auto", cmap=DENSITY_CMAP,
                     vmin=8.0, vmax=50.0, interpolation="nearest",
                     extent=(lo_edge, hi_edge, speeds[0] - speed_cell_ms / 2, speeds[-1] + speed_cell_ms / 2))
    trail, = c.plot([], [], ".", ms=4, color=SERIES[1], ls="none")
    ring, = c.plot([], [], "o", ms=15, mfc="none", mec=SERIES[1], mew=1.6)
    c.text(0.985, 0.03, "ground clutter at zero speed, from the skip zone outwards", transform=c.transAxes,
           ha="right", va="bottom", fontsize=7.5, color=INK2)
    c.set_xlabel("ground range (km)")
    c.set_ylabel("closing speed (m/s)")
    c.set_title("Range and closing-speed display of each look", fontsize=9.5, loc="left", color=INK)
    bar = fig.colorbar(image, ax=c, pad=0.02, fraction=0.045)
    bar.set_label("dB over noise", fontsize=8)
    bar.ax.tick_params(labelsize=7.5)
    for ax in (a, b):
        _style(ax)
    c.tick_params(colors=INK2, labelsize=8)
    fig.suptitle(f"A {track.speed_ms:.0f} m/s aircraft followed by a skywave radar{': ' + label if label else ''}",
                 x=0.07, ha="left", fontsize=11, color=INK, weight="bold")

    cells = np.nonzero(keep)[0]

    def update(i):
        k = int(track.index[i])
        d, lit = track.range_km[i], track.index[i] >= 0
        power = _look_power(scan, track, i, cells, speeds, seed)
        if lit:
            res = scan.results[k]
            curve.set_ydata(np.where(np.isfinite(res.snr_db), res.snr_db, np.nan))
            zone.set_width(max(res.skip_km if np.isfinite(res.skip_km) else lo_edge, lo_edge) - lo_edge)
            plane.set_data([d], [np.clip(track.snr_db[i], need - 24, top - 1)])
            state = "detected" if track.detected[i] else "missed"
            head.set_text(f"{minutes[i]:.0f} min: {d:,.0f} km on {track.f_mhz[i]:.1f} MHz, {track.snr_db[i]:.0f} dB, {state}")
        else:
            curve.set_ydata(rng_km * np.nan)
            zone.set_width(0.0)
            plane.set_data([d], [need - 24])
            head.set_text(f"{minutes[i]:.0f} min: {d:,.0f} km, no frequency lights this range")
        plane.set_markerfacecolor(INK if track.detected[i] else "white")
        image.set_data(10 * np.log10(power))
        past = np.arange(i + 1)
        seen, lost = past[track.detected[past]], past[~track.detected[past] & (track.index[past] >= 0)]
        hits.set_data(minutes[seen], track.snr_db[seen])
        misses.set_data(minutes[lost], np.maximum(track.snr_db[lost], need - 24.5))
        trail.set_data(track.range_km[seen], track.closing_ms[seen])
        ring.set_data([d] if track.detected[i] else [], [track.closing_ms[i]] if track.detected[i] else [])
        return [curve]

    animate_figure(fig, update, track.time_s.size, out_path, fps, dpi)
    plt.close(fig)
    return int(track.time_s.size)


def rays_to(iono, f_mhz: float, range_km: float, alt_km: float = 10.0, max_hops: int = 2,
            nearest_km: float = 0.0) -> tuple[np.ndarray, int]:
    """Take-off angles (degrees) of the rays of one frequency that pass ``alt_km`` above the ground at ``range_km``
    on their way down, and the number of hops they take to get there.

    One-hop rays are returned if any reach the point, otherwise two-hop rays, up to ``max_hops``. Beyond the skip
    distance there are usually two, a low ray and a high one, which meet at the skip distance itself. Each is
    bracketed on a quarter-degree fan of :func:`hop_paths` and closed in on by false position, to a few metres.
    With no ray through the point the result is an empty array and 0, unless ``nearest_km`` is set: then the
    one-hop ray that comes down nearest is returned if it passes within that distance, as one does just inside
    the skip distance.
    """
    prof = iono.table() if isinstance(iono, Ionosphere) else iono
    re = prof.re_km
    fan = np.arange(0.25, 60.01, 0.25)

    def past(hop: Hops, hops: int) -> np.ndarray:       # how far beyond the point each ray comes down through alt_km
        e = np.radians(hop.elevation_deg)
        return hops * hop.ground_km - re * (np.arccos(re * np.cos(e) / (re + alt_km)) - e) - range_km

    first = hop_paths(prof, f_mhz, fan)
    for hops in range(1, max_hops + 1):
        s = past(first, hops)
        ok = (s[:-1] * s[1:] <= 0) & (np.abs(np.diff(first.apex_km)) < 40.0)      # false wherever a ray escapes
        if not ok.any():
            continue
        lo, hi, s_lo, s_hi = fan[:-1][ok], fan[1:][ok], s[:-1][ok], s[1:][ok]
        best, miss = np.where(np.abs(s_lo) < np.abs(s_hi), lo, hi), np.minimum(np.abs(s_lo), np.abs(s_hi))
        for _ in range(12):
            mid = lo + (hi - lo) * s_lo / np.where(s_lo == s_hi, 1.0, s_lo - s_hi)
            s_mid = past(hop_paths(prof, f_mhz, mid), hops)
            closer = np.abs(s_mid) < miss
            best, miss = np.where(closer, mid, best), np.where(closer, np.abs(s_mid), miss)
            left = np.isfinite(s_mid) & (s_mid * s_lo > 0)
            right = np.isfinite(s_mid) & ~left
            lo, s_lo, s_hi = np.where(left, mid, lo), np.where(left, s_mid, s_lo), np.where(left, 0.5 * s_hi, s_hi)
            hi, s_hi, s_lo = np.where(right, mid, hi), np.where(right, s_mid, s_hi), np.where(right, 0.5 * s_lo, s_lo)
        return np.unique(np.round(best, 5)), hops
    miss = np.abs(past(first, 1))
    if nearest_km > 0 and np.isfinite(miss).any() and np.nanmin(miss) <= nearest_km:
        return fan[[int(np.nanargmin(miss))]], 1
    return np.array([]), 0


def animate_track_fan(scan: Scan, track: Track, iono, out_path, label: str = "", alt_km: float = 10.0,
                      coast_km: float | None = None, vex: float = 3.0, fps: int = 8, dpi: int = 80, seed: int = 1,
                      speed_cell_ms: float = 4.0, width_in: float = 10.0) -> int:
    """The track drawn on the ray picture: a cross-section of the Earth and ionosphere with the ray fan of the
    frequency in use, the rays that reach the aircraft picked out, and the aircraft moving through it. Under it,
    the history of looks and the range and closing-speed display of :func:`animate_track`. Returns the frame count.

    ``iono`` is the ionosphere the scan was made with. The rays are the detection model's own: the ones to the
    aircraft come from :func:`rays_to`, and all are drawn with :func:`ray_paths`. ``coast_km`` draws land out to
    that range and sea beyond it, for orientation only: the clutter estimate does not tell land from sea.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.transforms import Affine2D

    from ..gif import animate_figure
    from .plots import (
        AIRCRAFT,
        DENSITY_CMAP,
        ESCAPED,
        HIT,
        INK,
        INK2,
        RAY_CMAP,
        SERIES,
        _draw_background,
        _draw_radar,
        _frame_limits,
        _style,
        _xy,
    )

    prof = iono.table() if isinstance(iono, Ionosphere) else iono
    re, need, looks = prof.re_km, track.need_db, track.time_s.size
    lit = track.index >= 0
    reach = float(track.range_km.max() + 300.0)
    minutes = track.time_s / 60.0

    # The rays: a fan at each frequency in use, and the ones that reach the aircraft on each look
    coarse = np.arange(2.0, 62.0, 2.0)
    fans, found, beams_of = {}, {}, {}

    def line(g, h):                 # a point for every km of height or 20 km of ground, out to the picture's edge
        along = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(g)) / 20.0 + np.abs(np.diff(h)))])
        marks = np.append(np.arange(0.0, along[-1], 1.0), along[-1])
        g, h = np.interp(marks, along, g), np.interp(marks, along, h)
        return _xy(g[g <= reach * 1.02], h[g <= reach * 1.02], re, vex)

    for k in np.unique(track.index[lit]):
        fans[int(k)] = [(line(g, h), h[-1] < 1.0) for g, h in ray_paths(prof, float(scan.freqs_mhz[k]), coarse)]
    for i in np.nonzero(lit)[0]:
        f = float(track.f_mhz[i])
        elev, hops = found[int(i)] = rays_to(prof, f, float(track.range_km[i]), alt_km, nearest_km=100.0)
        beams_of[int(i)] = []
        for e, (g, h) in zip(np.radians(elev), ray_paths(prof, f, elev, hops)):
            if h.max() < alt_km:
                continue
            end = int(np.nonzero(h >= alt_km)[0][-1]) + 1                 # down to the aircraft's height on the last hop
            g = np.append(g[:end], g[-1] - re * (np.arccos(re * np.cos(e) / (re + alt_km)) - e))
            beams_of[int(i)].append(line(g, np.append(h[:end], alt_km)))

    def angles(i: int) -> str:
        elev, hops = found[i]
        if elev.size == 0:
            return ""
        degrees = [f"{e:.0f}" for e in elev]
        listed = degrees[0] if len(degrees) == 1 else ", ".join(degrees[:-1]) + " and " + degrees[-1]
        return f", ray{'s' if len(degrees) > 1 else ''} leaving at {listed}°" + (", two hops" if hops == 2 else "")

    # The figure, sized to the cross-section so that no space is wasted beside it
    rng_km = scan.range_km
    step = np.gradient(rng_km)
    lo_edge, hi_edge = rng_km[0] - step[0] / 2, min(rng_km[-1] + step[-1] / 2, reach + 400.0)
    cells = np.nonzero(rng_km <= hi_edge)[0]
    closing = track.closing_ms[np.isfinite(track.closing_ms)]
    speeds = np.arange(speed_cell_ms * np.floor((closing.min(initial=0.0) - 80.0) / speed_cell_ms),      # outbound: negative
                       closing.max(initial=0.0) + 80.0, speed_cell_ms)
    finite = np.concatenate([track.snr_db[np.isfinite(track.snr_db)], track.median_db[np.isfinite(track.median_db)], [need]])
    top = float(np.ceil((finite.max() + 4) / 5.0) * 5.0)
    xl, yl = _frame_limits(prof, reach, vex)
    title_h, strip_h = 0.55, 2.7
    w_px = int(round(width_in * dpi / 2)) * 2
    h_px = int(round((width_in * (yl[1] - yl[0]) / (xl[1] - xl[0]) + title_h + strip_h) * dpi / 2)) * 2
    height = h_px / dpi
    fig = plt.figure(figsize=((w_px + 0.5) / dpi, (h_px + 0.5) / dpi), dpi=dpi, facecolor="white")
    ax = fig.add_axes([0.0, strip_h / height, 1.0, 1.0 - (title_h + strip_h) / height])
    _draw_background(ax, prof, reach, vex, coast_km)
    _draw_radar(ax, prof, vex)
    fig.text(0.01, 1 - 0.27 * title_h / height, f"A {track.speed_ms:.0f} m/s aircraft followed by a skywave radar"
             f"{': ' + label if label else ''}", fontsize=11, color=INK, va="center", weight="bold")
    title = fig.text(0.01, 1 - 0.78 * title_h / height, "", fontsize=9.5, color=INK, va="center")
    status = fig.text(0.972, 1 - 0.78 * title_h / height, "", fontsize=9.5, color=INK, va="center", ha="right")
    lamp = fig.add_artist(Line2D([0.986], [1 - 0.78 * title_h / height], marker="o", ms=7, ls="none", mew=1.2,
                                 transform=fig.transFigure))
    norm = plt.Normalize(coarse.min(), coarse.max())
    rays = [ax.plot([], [], lw=0.9)[0] for _ in coarse]
    beams = [ax.plot([], [], lw=2.2, color=HIT, zorder=5)[0] for _ in range(4)]
    plane, = ax.plot([], [], marker=AIRCRAFT if track.range_km[-1] <= track.range_km[0]
                     else AIRCRAFT.transformed(Affine2D().scale(-1.0, 1.0)), ms=15, color=INK, zorder=7, ls="none")
    tag = ax.annotate("", (0.0, 0.0), (0, 20), textcoords="offset points", ha="center", fontsize=8, color=INK, zorder=8,
                      bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.legend(handles=[Line2D([], [], color=HIT, lw=2.2, label="reaches the aircraft (green: echo detected)"),
                       Line2D([], [], color=RAY_CMAP(0.5), lw=0.9, label="comes back to the ground"),
                       Line2D([], [], color=ESCAPED, lw=0.9, ls=(0, (3, 2)), label="goes through the ionosphere")],
              title=f"Rays at the frequency in use (heights drawn ×{vex:g})", loc="upper right",
              bbox_to_anchor=(0.995, 1.0), frameon=False, fontsize=8, title_fontsize=8, labelcolor=INK2,
              handlelength=2.4, alignment="left")

    y0, tall = 0.2 * strip_h / height, 0.66 * strip_h / height
    b = fig.add_axes([0.07, y0, 0.39, tall])
    c = fig.add_axes([0.545, y0, 0.39, tall])
    b.plot(minutes, np.where(np.isfinite(track.median_db), track.median_db, np.nan), color=INK2, lw=0.9, label="median")
    hits, = b.plot([], [], "o", ms=4.5, color=INK, ls="none", label="look: detected")
    misses, = b.plot([], [], "o", ms=4.5, mfc="white", mec=INK2, ls="none", label="look: missed")
    b.axhline(need, color=INK2, lw=0.6, ls="--")
    b.text(0.5 * (minutes[0] + minutes[-1]), need - 0.8, f"{need:g} dB needed", ha="center", va="top", fontsize=7.5,
           color=INK2)
    b.set_xlim(minutes[0], max(minutes[-1], minutes[0] + 1e-6))
    b.set_ylim(need - 25, top)
    b.set_xlabel("time (min)", fontsize=8.5)
    b.set_ylabel("signal-to-noise (dB)", fontsize=8.5)
    b.legend(fontsize=7, frameon=False, loc="lower right", ncol=3, handletextpad=0.3, columnspacing=0.9)
    _style(b)
    image = c.imshow(np.zeros((speeds.size, cells.size)), origin="lower", aspect="auto", cmap=DENSITY_CMAP, vmin=8.0,
                     vmax=50.0, interpolation="nearest",
                     extent=(lo_edge, hi_edge, speeds[0] - speed_cell_ms / 2, speeds[-1] + speed_cell_ms / 2))
    trail, = c.plot([], [], ".", ms=4, color=SERIES[1], ls="none")
    ring, = c.plot([], [], "o", ms=14, mfc="none", mec=SERIES[1], mew=1.6)
    c.text(0.985, 0.04, "surface clutter at zero speed", transform=c.transAxes, ha="right", va="bottom", fontsize=7.5,
           color=INK2)
    c.set_xlabel("ground range (km)", fontsize=8.5)
    c.set_ylabel("closing speed (m/s)", fontsize=8.5)
    c.tick_params(colors=INK2, labelsize=8)
    bar = fig.colorbar(image, cax=fig.add_axes([0.943, y0, 0.012, tall]))
    bar.set_label("dB over noise", fontsize=8)
    bar.ax.tick_params(labelsize=7.5)

    def update(i: int) -> None:
        d, seen = float(track.range_km[i]), bool(track.detected[i])
        for line in rays + beams:
            line.set_data([], [])
        if lit[i]:
            for line, ((x, y), back), e in zip(rays, fans[int(track.index[i])], coarse):
                line.set_data(x, y)
                line.set_color(RAY_CMAP(norm(e)) if back else ESCAPED)
                line.set_linestyle("-" if back else (0, (3, 2)))
            for line, (x, y) in zip(beams, beams_of[i]):
                line.set_data(x, y)
                line.set_color(HIT if seen else INK2)
            title.set_text(f"{minutes[i]:.0f} min: aircraft at {d:,.0f} km, radar on {track.f_mhz[i]:.1f} MHz{angles(i)}")
            status.set_text(f"DETECTED: {track.snr_db[i]:.0f} dB" if seen
                            else f"missed: echo at {track.snr_db[i]:.0f} dB, {need:g} dB needed")
        else:
            title.set_text(f"{minutes[i]:.0f} min: aircraft at {d:,.0f} km")
            status.set_text("no frequency lights this range")
        lamp.set_markerfacecolor(HIT if seen else "white")
        lamp.set_markeredgecolor(HIT if seen else INK2)
        px, py = _xy([d], [alt_km], re, vex)
        plane.set_data(px, py)
        plane.set_color(HIT if seen else INK)
        tag.xy = (px[0], py[0])
        over = "" if coast_km is None else (", over the sea" if d > coast_km else ", over land")
        tag.set_text(f"{d:,.0f} km, {alt_km:g} km up{over}")
        image.set_data(10 * np.log10(_look_power(scan, track, i, cells, speeds, seed)))
        past = np.arange(i + 1)
        got, lost = past[track.detected[past]], past[~track.detected[past] & lit[past]]
        hits.set_data(minutes[got], track.snr_db[got])
        misses.set_data(minutes[lost], np.maximum(track.snr_db[lost], need - 24.5))
        trail.set_data(track.range_km[got], track.closing_ms[got])
        ring.set_data([d] if seen else [], [track.closing_ms[i]] if seen else [])

    animate_figure(fig, update, looks, out_path, fps, dpi)
    plt.close(fig)
    return int(looks)


# ---------------------------------------------------------------------------
# Coverage through a day
# ---------------------------------------------------------------------------

@dataclass
class DayScan:
    """Signal-to-noise ratio at the best frequency, by local time and range."""

    hours: np.ndarray
    range_km: np.ndarray
    snr_db: np.ndarray              # hours x ranges, nan where no ray lands
    best_mhz: np.ndarray            # hours x ranges, the frequency that gives it
    freqs_mhz: np.ndarray           # the frequencies tried
    spans: list                     # the range covered at each hour
    chi_deg: np.ndarray             # sun's zenith angle
    foF2_mhz: np.ndarray            # highest plasma frequency of the ionosphere
    foE_mhz: np.ndarray             # nan if the ionosphere has no layer called E
    fa_10mhz_db: np.ndarray         # external noise factor at 10 MHz
    need_db: float = 15.0


def scan_day(radar: SkywaveRadar, rcs_m2, freqs_mhz, hours=None, lat_deg: float = 40.0, day_of_year: int = 172,
             ssn: float = 100.0, noise_env: str = "quiet rural", need_db: float = 15.0, iono_at=None,
             progress=None, workers: int = 1, site=None, site_dt_h: float = 0.0, **day) -> DayScan:
    """Scan the frequencies at each local time of a day, with the ionosphere, the sun's zenith angle (absorption)
    and the external noise of that time. ``iono_at(hour)`` supplies the ionosphere; by default it is
    :func:`ew_toolbox.hf.ionosphere.diurnal` with ``**day`` passed on (``foF2_day``, ``foF2_night`` and so on).
    ``progress(done, total)`` is called after each hour. ``workers`` above 1 runs the hours on that many threads;
    the result is the same. ``site`` (lat, lon of the receiver) takes the noise from ITU-R P.372's maps for that
    place and the month of ``day_of_year``; ``site_dt_h`` is its local time less the hours of the scan.
    """
    from datetime import date, timedelta

    month = (date(2001, 1, 1) + timedelta(days=int(day_of_year) - 1)).month
    hours = np.arange(0.0, 24.0, 0.5) if hours is None else np.asarray(hours, dtype=float)
    freqs = np.asarray(freqs_mhz, dtype=float)
    if iono_at is None:
        def iono_at(hour):
            return diurnal(hour, lat_deg, day_of_year, ssn, **day)
    done = [0]

    def one(hour: float):
        iono = iono_at(hour)
        cond = Conditions.at(iono, hour, lat_deg, day_of_year, ssn=ssn, noise_env=noise_env, site=site, month=month,
                             site_dt_h=site_dt_h)
        scan = radar.scan(cond, freqs, rcs_m2)
        top, best = scan.best()
        layers = {layer.name: layer.fo_mhz for layer in getattr(iono, "layers", [])}
        fa = cond.fa_db(10.0)
        done[0] += 1
        if progress is not None:
            progress(done[0], hours.size)
        return (np.where(np.isfinite(top), top, np.nan), best, scan.span(need_db), cond.chi_deg, iono.fmax_mhz,
                layers.get("E", np.nan), fa, scan.range_km)

    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            rows = list(pool.map(one, [float(h) for h in hours]))
    else:
        rows = [one(float(h)) for h in hours]
    return DayScan(hours, rows[0][7], np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), freqs,
                   [r[2] for r in rows], np.array([r[3] for r in rows]), np.array([r[4] for r in rows]),
                   np.array([r[5] for r in rows]), np.array([r[6] for r in rows]), need_db)


def day_lines(day: DayScan, every_h: float = 2.0, at_km=(1000.0, 2000.0, 3000.0)) -> list[str]:
    """The day as a table: the sun, the ionosphere, the noise, the range covered and the frequency to use."""
    head = (f"{'hour':>5} {'sun deg':>8} {'foF2':>5} {'foE':>5} {'Fa 10 MHz':>10} {'covered km':>14} "
            + " ".join(f"{'MHz ' + format(r, '.0f') + ' km':>12}" for r in at_km))
    out = [head]
    cols = [int(np.argmin(np.abs(day.range_km - r))) for r in at_km]
    for i, hour in enumerate(day.hours):
        if abs(hour / every_h - round(hour / every_h)) > 1e-6:
            continue
        span = day.spans[i]
        covered = f"{span.near_km:.0f}-{span.far_km:.0f}" if span else "none"
        use = " ".join(f"{day.best_mhz[i, j]:12.1f}" if day.snr_db[i, j] >= day.need_db else f"{'-':>12}" for j in cols)
        out.append(f"{hour:5.1f} {90.0 - day.chi_deg[i]:8.0f} {day.foF2_mhz[i]:5.1f} {day.foE_mhz[i]:5.1f} "
                   f"{day.fa_10mhz_db[i]:10.1f} {covered:>14} {use}")
    widest, narrowest = (f(range(day.hours.size), key=lambda i: day.spans[i].covered_km) for f in (max, min))
    out.append(f"widest at {day.hours[widest]:04.1f} h ({day.spans[widest].covered_km:.0f} km covered), narrowest at "
               f"{day.hours[narrowest]:04.1f} h ({day.spans[narrowest].covered_km:.0f} km); frequencies in use "
               f"{np.nanmin(np.where(day.snr_db >= day.need_db, day.best_mhz, np.nan)):.1f} to "
               f"{np.nanmax(np.where(day.snr_db >= day.need_db, day.best_mhz, np.nan)):.1f} MHz")
    return out


def _day_grids(day: DayScan):
    """The day's two maps closed up to 24 h for drawing: hours, extent, signal-to-noise ratio, frequency in use."""
    step = float(np.median(np.diff(day.hours))) if day.hours.size > 1 else 1.0
    wrap = day.hours.size > 1 and abs(day.hours[0] + 24.0 - day.hours[-1] - step) < 1e-6
    hours = np.append(day.hours, day.hours[0] + 24.0) if wrap else day.hours
    snr = np.vstack([day.snr_db, day.snr_db[:1]]) if wrap else day.snr_db
    use = np.where(day.snr_db >= day.need_db, day.best_mhz, np.nan)
    use = np.vstack([use, use[:1]]) if wrap else use
    dr = np.gradient(day.range_km)
    extent = (hours[0] - step / 2, hours[-1] + step / 2, day.range_km[0] - dr[0] / 2, day.range_km[-1] + dr[-1] / 2)
    return hours, extent, snr, use


def _draw_day_maps(day: DayScan, ax_snr, ax_use, fig, far_km: float, bar_labels: bool = True):
    """Signal-to-noise ratio and frequency in use against local time and range, on two axes."""
    from .plots import DENSITY_CMAP, INK, INK2, RAY_CMAP, _style

    hours, extent, snr, use = _day_grids(day)
    need = day.need_db
    im = ax_snr.imshow(snr.T, origin="lower", aspect="auto", cmap=DENSITY_CMAP, vmin=need - 12, vmax=need + 30,
                       extent=extent, interpolation="nearest")
    ax_snr.contour(hours, day.range_km, np.nan_to_num(snr.T, nan=-99.0), levels=[need], colors=[INK], linewidths=0.9)
    bar = fig.colorbar(im, ax=ax_snr, pad=0.015, fraction=0.05)
    bar.set_label(f"signal-to-noise ratio (dB); line: {need:g} dB" if bar_labels else "", fontsize=7.5)
    bar.ax.tick_params(labelsize=7)
    im = ax_use.imshow(use.T, origin="lower", aspect="auto", cmap=RAY_CMAP, vmin=day.freqs_mhz[0],
                       vmax=day.freqs_mhz[-1], extent=extent, interpolation="nearest")
    bar = fig.colorbar(im, ax=ax_use, pad=0.015, fraction=0.05)
    bar.set_label(f"frequency to use where {need:g} dB is reached (MHz)" if bar_labels else "", fontsize=7.5)
    bar.ax.tick_params(labelsize=7)
    for ax in (ax_snr, ax_use):
        ax.set_xlim(hours[0], min(hours[-1], hours[0] + 24.0))
        ax.set_ylim(extent[2], far_km)
        ax.set_xticks(np.arange(np.ceil(hours[0] / 3) * 3, hours[-1] + 0.01, 3))
        ax.set_ylabel("ground range (km)", fontsize=8.5)
        ax.tick_params(colors=INK2, labelsize=8)
        _style(ax)
        ax.grid(False)
    ax_use.set_xlabel("local time (h)", fontsize=8.5)


def _far_edge_km(day: DayScan) -> float:
    reach = [s.far_km for s in day.spans if s]
    return float(min(day.range_km[-1], (max(reach) if reach else day.range_km[-1]) + 600.0))


def plot_day(day: DayScan, label: str = "", width_in: float = 9.0):
    """Three stacked panels over one day: the ionosphere's critical frequencies, the signal-to-noise ratio at the
    best frequency against range, and the frequency that gives it wherever the needed ratio is reached."""
    import matplotlib.pyplot as plt

    from .plots import INK, INK2, SERIES, _style

    fig, (a, b, c) = plt.subplots(3, 1, figsize=(width_in, width_in * 0.9), facecolor="white", sharex=True,
                                  gridspec_kw=dict(height_ratios=[0.55, 1, 1], hspace=0.16, left=0.09, right=0.98,
                                                   top=0.9, bottom=0.07))
    _draw_day_maps(day, b, c, fig, _far_edge_km(day))
    hours = _day_grids(day)[0]
    close = hours.size > day.hours.size
    for values, name, col in ((day.foF2_mhz, "foF2", SERIES[0]), (day.foE_mhz, "foE", SERIES[2])):
        y = np.append(values, values[0]) if close else values
        if np.isfinite(y).any():
            a.plot(hours, y, color=col, lw=1.8)
            k = int(np.nanargmax(y))
            a.annotate(name, (hours[k], y[k]), (0, 5), textcoords="offset points", ha="center", fontsize=8, color=INK)
    night = np.append(day.chi_deg, day.chi_deg[0]) > 90.0 if close else day.chi_deg > 90.0
    edge = np.diff(np.concatenate([[0], night.astype(int), [0]]))
    for i0, i1 in zip(np.nonzero(edge == 1)[0], np.nonzero(edge == -1)[0]):
        a.axvspan(hours[i0], hours[i1 - 1], color="#eeeeee", lw=0, zorder=0)
    if night.any():
        k = int(np.nonzero(night)[0][0])
        a.text(hours[k] + 0.15, 1.0, "sun below the horizon", fontsize=7.5, color=INK2, va="bottom")
    a.set_ylim(0, None)
    a.set_ylabel("critical frequency (MHz)", fontsize=8.5)
    a.tick_params(colors=INK2, labelsize=8)
    _style(a)
    bar = fig.colorbar(b.images[0], ax=a, pad=0.015, fraction=0.05)          # keeps the three panels the same width
    bar.ax.set_visible(False)
    fig.suptitle("Skywave radar coverage through a day" + (f": {label}" if label else ""), x=0.09, ha="left",
                 fontsize=12, color=INK, weight="bold")
    fig.text(0.09, 0.925, "The radar picks the best frequency for each range at each hour, from "
             f"{day.freqs_mhz[0]:g} to {day.freqs_mhz[-1]:g} MHz.", fontsize=8.5, color=INK2)
    return fig


def animate_day(day: DayScan, out_path, label: str = "", fps: int = 6, dpi: int = 80, width_in: float = 10.0) -> int:
    """The day played hour by hour: on the left the signal-to-noise ratio at the best frequency against range, and
    the frequency that gives it, at the time shown; on the right the same two quantities over the whole day, with
    a line marking the time. Returns the frame count."""
    import matplotlib.pyplot as plt

    from ..gif import animate_figure
    from .plots import INK, INK2, SERIES, _style

    need, rng = day.need_db, day.range_km
    far = _far_edge_km(day)
    w_px, h_px = int(round(width_in * dpi / 2)) * 2, int(round(width_in * 0.66 * dpi / 2)) * 2
    fig = plt.figure(figsize=((w_px + 0.5) / dpi, (h_px + 0.5) / dpi), dpi=dpi, facecolor="white")
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], left=0.075, right=0.985, top=0.83, bottom=0.09, hspace=0.36,
                            wspace=0.2)
    a, b, c, d = (fig.add_subplot(grid[i, j]) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)))
    _draw_day_maps(day, b, d, fig, far, bar_labels=False)
    fig.text(0.012, 0.958, "Skywave radar coverage through a day" + (f": {label}" if label else ""), fontsize=11,
             color=INK, weight="bold", va="center")
    status = fig.text(0.012, 0.908, "", fontsize=9.5, color=INK, va="center")
    cursors = [ax.axvline(day.hours[0], color=INK, lw=1.2) for ax in (b, d)]
    top = float(np.ceil((np.nanmax(day.snr_db) + 4) / 5.0) * 5.0)
    curve, = a.plot(rng, np.full(rng.size, np.nan), color=SERIES[6], lw=1.8)
    a.axhline(need, color=INK2, lw=0.6, ls="--")
    a.text(far, need + 0.8, f"{need:g} dB needed", ha="right", va="bottom", fontsize=7.5, color=INK2, zorder=5,
           bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    a.set_xlim(rng[0], far)
    a.set_ylim(need - 25, top)
    a.set_ylabel("signal-to-noise ratio (dB)", fontsize=8.5)
    a.set_title("Signal-to-noise ratio at the best frequency, now", fontsize=9, loc="left", color=INK)
    b.set_title(f"The same through the day (dB; line: {need:g} dB)", fontsize=9, loc="left", color=INK)
    c.set_title("Frequency to use, now", fontsize=9, loc="left", color=INK)
    d.set_title(f"The same through the day (MHz, where {need:g} dB is reached)", fontsize=9, loc="left", color=INK)
    use, = c.plot(rng, np.full(rng.size, np.nan), color=SERIES[1], lw=1.8)
    c.set_xlim(rng[0], far)
    c.set_ylim(day.freqs_mhz[0] - 1, day.freqs_mhz[-1] + 1)
    c.set_xlabel("ground range (km)", fontsize=8.5)
    c.set_ylabel("frequency to use (MHz)", fontsize=8.5)
    for ax in (a, c):
        ax.tick_params(colors=INK2, labelsize=8)
        _style(ax)
    shade = [None]

    def update(i: int) -> None:
        snr = day.snr_db[i]
        curve.set_ydata(snr)
        line = np.where(snr >= need, day.best_mhz[i], np.nan)
        line[1:][np.abs(np.diff(line)) > 2.5] = np.nan               # break the line where the best mode changes
        use.set_ydata(line)
        if shade[0] is not None:
            shade[0].remove()
        shade[0] = a.fill_between(rng, need, np.where(snr >= need, snr, need), color=SERIES[6], alpha=0.18, lw=0)
        for cursor in cursors:
            cursor.set_xdata([day.hours[i], day.hours[i]])
        span, sun = day.spans[i], 90.0 - day.chi_deg[i]
        clock = f"{int(day.hours[i]) % 24:02d}:{int(round(60 * (day.hours[i] % 1))):02d}"
        where = f"covered {span.near_km:,.0f} to {span.far_km:,.0f} km" if span else f"nothing reaches {need:g} dB"
        status.set_text(f"{clock} local, sun {abs(sun):.0f}° {'above' if sun >= 0 else 'below'} the horizon, "
                        f"foF2 {day.foF2_mhz[i]:.1f} MHz: {where}")

    frames = animate_figure(fig, update, day.hours.size, out_path, fps, dpi)
    plt.close(fig)
    return frames

