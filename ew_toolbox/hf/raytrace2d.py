"""HF rays through an ionosphere that changes along the path.

The rest of :mod:`ew_toolbox.hf` treats the ionosphere as spherically stratified: one profile, the same at every
ground range. On a long path, and above all one that crosses the day/night line, the layer is higher or denser
at one end than the other. That tilts the reflecting surface, bends rays sideways in the vertical plane, and
changes where they land and which frequencies get through.

Here the ionosphere is a vertical slice along the great circle from the transmitter: IRI's profile
(:mod:`ew_toolbox.hf.ccir`) every ``step_km`` of ground range, interpolated between. Rays are traced in that
plane over a spherical Earth with the 2-D ray equations in polar coordinates (s the path length, beta the
elevation above the local horizontal, n^2 = 1 - fp^2 / f^2, no magnetic field):

    dr/ds     = sin(beta)
    dtheta/ds = cos(beta) / r
    dbeta/ds  = cos(beta) / r + (cos(beta) dn/dr - sin(beta) / r dn/dtheta) / n

and the group path dP'/ds = 1/n. A ray that comes down is reflected by the ground and goes on, for as many hops
as asked. Rays stay in the plane of the great circle: lateral gradients (off-great-circle propagation) are left
out, as are the O and X modes. With the same profile everywhere this reduces to the stratified tracer, which the
tests check.

:func:`modes` finds the rays that land on a receiver after one, two or more hops ("homing"), and :func:`muf`
the highest frequency that gets through by each number of hops.

References: Jones, R. M. & Stephenson, J. J. (1975) "A versatile three-dimensional ray tracing computer program
for radio waves in the ionosphere", OT Report 75-76, US Dept. of Commerce (the Hamiltonian ray equations this
is the 2-D, no-field case of). Davies, K. (1990) "Ionospheric Radio", chapter 6 (tilts and gradients).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from . import ccir
from .ionosphere import EARTH_RADIUS_KM
from .link import great_circle_km, intermediate

N2_FLOOR = 1e-6


@dataclass
class Slice:
    """Plasma frequency squared on a (ground range, height) grid along a great circle from a transmitter."""

    range_km: np.ndarray      # (nr,)
    h_km: np.ndarray          # (nh,)
    fp2: np.ndarray           # (nr, nh) MHz^2
    re_km: float = EARTH_RADIUS_KM
    tx: tuple | None = None
    rx: tuple | None = None
    when: datetime | None = None
    peaks: list = field(default_factory=list)
    _d_h: np.ndarray | None = field(default=None, repr=False)
    _d_r: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        self._d_h = np.gradient(self.fp2, self.h_km, axis=1)
        self._d_r = np.gradient(self.fp2, self.range_km, axis=0) if len(self.range_km) > 1 else np.zeros_like(self.fp2)

    @property
    def top_km(self) -> float:
        return float(self.h_km[-1])

    @property
    def base_km(self) -> float:
        nz = np.nonzero(self.fp2.max(axis=0) > 0)[0]
        return float(self.h_km[nz[0]]) if nz.size else self.top_km

    def sample(self, ground_km, h_km):
        """fp^2 and its derivatives along height (per km) and along ground range (per km of ground)."""
        g = np.clip(np.asarray(ground_km, dtype=float), self.range_km[0], self.range_km[-1])
        h = np.asarray(h_km, dtype=float)
        inside = (h >= self.h_km[0]) & (h <= self.h_km[-1])
        hc = np.clip(h, self.h_km[0], self.h_km[-1])
        if len(self.range_km) > 1:
            i = np.clip(np.searchsorted(self.range_km, g) - 1, 0, len(self.range_km) - 2)
            u = (g - self.range_km[i]) / (self.range_km[i + 1] - self.range_km[i])
        else:
            i = np.zeros(g.shape, int)
            u = np.zeros(g.shape)
        j = np.clip(np.searchsorted(self.h_km, hc) - 1, 0, len(self.h_km) - 2)
        v = (hc - self.h_km[j]) / (self.h_km[j + 1] - self.h_km[j])
        i1 = np.minimum(i + 1, len(self.range_km) - 1)

        def bil(a):
            return ((1 - u) * ((1 - v) * a[i, j] + v * a[i, j + 1]) + u * ((1 - v) * a[i1, j] + v * a[i1, j + 1]))

        z = np.where(inside, 1.0, 0.0)
        return bil(self.fp2) * z, bil(self._d_h) * z, bil(self._d_r) * z

    @classmethod
    def stratified(cls, h_km, plasma_freq_mhz, length_km: float = 20000.0, re_km: float = EARTH_RADIUS_KM) -> "Slice":
        """The same profile at every range (for checks against the stratified tracer)."""
        h = np.asarray(h_km, dtype=float)
        fp2 = np.asarray(plasma_freq_mhz, dtype=float) ** 2
        return cls(np.array([0.0, length_km]), h, np.vstack([fp2, fp2]), re_km)


def path_slice(tx, rx, when: datetime, ssn, step_km: float = 200.0, beyond_km: float = 600.0,
               top_km: float = 700.0, dh_km: float = 1.0, **peak_kw) -> Slice:
    """IRI's profile every ``step_km`` along the great circle from ``tx`` to ``rx`` (and ``beyond_km`` past it)."""
    d = great_circle_km(*tx, *rx)
    ranges = np.arange(0.0, d + beyond_km + step_km, step_km)
    h = np.arange(0.0, top_km + dh_km, dh_km)
    rows, peaks = [], []
    for g in ranges:
        lat, lon = intermediate(*tx, *rx, g / d)
        p = ccir.peak(lat, lon, when, ssn, **peak_kw)
        peaks.append(p)
        rows.append(p.plasma_freq_mhz(h) ** 2)
    return Slice(ranges, h, np.array(rows), EARTH_RADIUS_KM, tuple(tx), tuple(rx), when, peaks)


@dataclass
class Rays:
    f_mhz: float
    elevation_deg: np.ndarray
    landings_km: list        # per ray: ground ranges where it came down, in order
    group_km: list           # per ray: group path at each landing
    apex_km: list            # per ray: highest point of each hop
    escaped: np.ndarray      # went through the ionosphere
    paths: list              # per ray (ground_km, height_km) if recorded


def trace(sl: Slice, f_mhz: float, elevations_deg, max_hops: int = 1, step_km: float = 2.0,
          vacuum_step_km: float = 10.0, max_range_km: float | None = None, record: bool = False) -> Rays:
    """Trace a fan of rays from the start of the slice, ground-reflecting up to ``max_hops`` hops."""
    elev = np.atleast_1d(np.asarray(elevations_deg, dtype=float))
    m = elev.size
    re = sl.re_km
    f2 = float(f_mhz) ** 2
    far = float(sl.range_km[-1]) if max_range_km is None else max_range_km
    r_top = re + sl.top_km
    st = np.zeros((4, m))           # r, theta, beta, group path
    st[0] = re
    st[2] = np.radians(elev)
    active = np.ones(m, bool)
    hops = np.zeros(m, int)
    escaped = np.zeros(m, bool)
    land = [[] for _ in range(m)]
    grp = [[] for _ in range(m)]
    apex = [[] for _ in range(m)]
    cur_apex = np.zeros(m)
    paths = [([0.0], [0.0]) for _ in range(m)] if record else []

    def deriv(s):
        r, th, b = s[0], s[1], s[2]
        fp2, dh, dg = sl.sample(th * re, r - re)
        n2 = np.maximum(1.0 - fp2 / f2, N2_FLOOR)
        n = np.sqrt(n2)
        dn_dr = -dh / (2.0 * n * f2)
        dn_dth = -dg * re / (2.0 * n * f2)
        cb, sb = np.cos(b), np.sin(b)
        return np.stack([sb, cb / r, cb / r + (cb * dn_dr - sb * dn_dth / r) / n, 1.0 / n]), fp2

    base = re + max(sl.base_km - 5.0, 0.0)
    for _ in range(200000):
        if not active.any():
            break
        idx = np.nonzero(active)[0]
        s = st[:, idx]
        _, fp2_now = deriv(s)
        h = np.where((fp2_now <= 0) & (s[0] < base), vacuum_step_km, step_km)
        k1, _ = deriv(s)
        k2, _ = deriv(s + 0.5 * h * k1)
        k3, _ = deriv(s + 0.5 * h * k2)
        k4, _ = deriv(s + h * k3)
        new = s + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        cur_apex[idx] = np.maximum(cur_apex[idx], new[0] - re)
        down = new[0] <= re
        if down.any():
            # interpolate to the ground, reflect, count the hop
            frac = (s[0, down] - re) / np.maximum(s[0, down] - new[0, down], 1e-12)
            new[:, down] = s[:, down] + frac * (new[:, down] - s[:, down])
            new[0, down] = re
            new[2, down] = -new[2, down]
            for k_local, k in zip(np.nonzero(down)[0], idx[down]):
                land[k].append(float(new[1, k_local] * re))
                grp[k].append(float(new[3, k_local]))
                apex[k].append(float(cur_apex[k]))
                cur_apex[k] = 0.0
                hops[k] += 1
        if record:
            for k_local, k in enumerate(idx):
                paths[k][0].append(float(new[1, k_local] * re))
                paths[k][1].append(float(max(new[0, k_local] - re, 0.0)))
        st[:, idx] = new
        gone = (new[0] > r_top) & (new[2] > 0)
        escaped[idx[gone]] = True
        done = gone | (hops[idx] >= max_hops) | (new[1] * re > far)
        active[idx[done]] = False
    if not record:
        paths = []
    return Rays(float(f_mhz), elev, land, grp, apex, escaped,
                [(np.array(a), np.array(b)) for a, b in paths])


@dataclass
class Mode:
    hops: int
    elevation_deg: float
    group_km: float
    landing_km: float
    apex_km: list

    @property
    def label(self) -> str:
        layers = "".join("E" if a < 160.0 else "F" for a in self.apex_km)
        return f"{self.hops}{layers[0] if len(set(layers)) == 1 else layers}"


def modes(sl: Slice, f_mhz: float, target_km: float | None = None, max_hops: int = 3,
          elevations_deg=None, tolerance_km: float = 10.0, step_km: float = 2.0) -> list[Mode]:
    """Rays from the transmitter that land on the receiver (``target_km`` along the path, default the slice's
    receiver) after 1 to ``max_hops`` hops, found by bracketing in a fan and refining by secant steps."""
    if target_km is None:
        target_km = great_circle_km(*sl.tx, *sl.rx)
    elev = np.arange(1.0, 50.0, 0.5) if elevations_deg is None else np.asarray(elevations_deg, dtype=float)
    fan = trace(sl, f_mhz, elev, max_hops=max_hops, step_km=step_km, max_range_km=target_km + 1500.0)
    found = []
    for n in range(1, max_hops + 1):
        g = np.array([lst[n - 1] if len(lst) >= n else np.nan for lst in fan.landings_km])
        for i in range(len(elev) - 1):
            a, b = g[i] - target_km, g[i + 1] - target_km
            if not (np.isfinite(a) and np.isfinite(b)) or a * b > 0:
                continue
            e0, e1, d0, d1 = elev[i], elev[i + 1], a, b
            best = None
            for _ in range(6):
                e = e0 - d0 * (e1 - e0) / (d1 - d0) if d1 != d0 else 0.5 * (e0 + e1)
                r = trace(sl, f_mhz, [e], max_hops=n, step_km=step_km, max_range_km=target_km + 1500.0)
                if len(r.landings_km[0]) < n:
                    break
                d = r.landings_km[0][n - 1] - target_km
                best = Mode(n, float(e), r.group_km[0][n - 1], r.landings_km[0][n - 1], r.apex_km[0][:n])
                if abs(d) < tolerance_km:
                    break
                if d * d0 > 0:
                    e0, d0 = e, d
                else:
                    e1, d1 = e, d
            if best is not None and abs(best.landing_km - target_km) < 3 * tolerance_km:
                found.append(best)
    return found


def _reaches(sl: Slice, f_mhz: float, hops: int, target_km: float, elev, step_km: float) -> bool:
    fan = trace(sl, f_mhz, elev, max_hops=hops, step_km=step_km, max_range_km=target_km + 1500.0)
    g = np.array([lst[hops - 1] if len(lst) >= hops else np.nan for lst in fan.landings_km]) - target_km
    ok = np.isfinite(g[:-1]) & np.isfinite(g[1:]) & (g[:-1] * g[1:] <= 0)
    return bool(ok.any())


def muf(sl: Slice, hops: int, target_km: float | None = None, f_lo: float = 2.0, f_hi: float = 40.0,
        coarse_mhz: float = 2.0, tol_mhz: float = 0.25, step_km: float = 2.0, elevations_deg=None) -> float:
    """Highest frequency with an ``hops``-hop mode to the receiver: a coarse scan down from ``f_hi``, then
    bisection. nan if no frequency down to ``f_lo`` gets there."""
    if target_km is None:
        target_km = great_circle_km(*sl.tx, *sl.rx)
    elev = np.arange(1.0, 50.0, 0.5) if elevations_deg is None else np.asarray(elevations_deg, dtype=float)
    for f in np.arange(f_hi, f_lo - 1e-9, -coarse_mhz):
        if _reaches(sl, f, hops, target_km, elev, step_km):
            lo, hi = float(f), float(min(f + coarse_mhz, f_hi))
            if hi == lo:
                return lo
            while hi - lo > tol_mhz:
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if _reaches(sl, mid, hops, target_km, elev, step_km) else (lo, mid)
            return lo
    return float("nan")


def plot(sl: Slice, rays: Rays, found: list[Mode] | None = None, title: str = ""):
    """The slice's plasma frequency as a picture, the fan of rays over it, and the modes that reach the receiver."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4.6), constrained_layout=True)
    fp = np.sqrt(sl.fp2.T)
    im = ax.pcolormesh(sl.range_km, sl.h_km, fp, cmap="Blues", shading="gouraud", vmin=0)
    fig.colorbar(im, ax=ax, label="plasma frequency, MHz", pad=0.01)
    for g, h in rays.paths:
        ax.plot(g, h, color="#555555", lw=0.6, alpha=0.6)
    if found:
        colors = ["#c47a00", "#a0287d", "#1a7a4c", "#333333"]
        for k, md in enumerate(found):
            r = trace(sl, rays.f_mhz, [md.elevation_deg], max_hops=md.hops, record=True,
                      max_range_km=md.landing_km + 10)
            g, h = r.paths[0]
            ax.plot(g, h, color=colors[k % len(colors)], lw=2.0,
                    label=f"{md.label}: {md.elevation_deg:.1f} deg, group path {md.group_km:.0f} km")
        ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    if sl.rx is not None:
        d = great_circle_km(*sl.tx, *sl.rx)
        ax.axvline(d, color="#1a1a1a", lw=1, ls=":")
        ax.text(d, min(sl.top_km, 600) * 0.96, " receiver", fontsize=8, va="top")
    ax.set_xlim(0, sl.range_km[-1])
    ax.set_ylim(0, min(sl.top_km, 600))
    ax.set_xlabel("ground range from the transmitter, km")
    ax.set_ylabel("height, km")
    ax.set_title(title or f"{rays.f_mhz:g} MHz", fontsize=10)
    return fig
