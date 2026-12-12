"""2-D HF ray tracing over a spherical Earth through a spherically stratified ionosphere.

Ray equations, with s the path length and beta the elevation angle above the
local horizontal (this form conserves Bouguer's invariant n r cos(beta)):

    dr/ds     = sin(beta)
    dtheta/ds = cos(beta) / r
    dbeta/ds  = cos(beta) * (1/r + (1/n) dn/dr)

with n^2 = 1 - fp^2/f^2. Along the ray we also integrate:

    group path  P' = int ds / n   (group refractive index 1/n, no field)
    phase path  P  = int n ds

All rays in a fan are stepped together with fixed-step RK4. A ray **lands**
when it comes back to r = Re (the crossing is interpolated), and **escapes**
when it climbs above the top of the ionosphere still going up. Below the
lowest ionization the ray is a straight line, so those legs are computed in
closed form from the impact parameter p = r cos(beta).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ionosphere import EARTH_RADIUS_KM, Ionosphere, ProfileTable

N2_FLOOR = 1e-6  # avoid the 1/n singularity at exact vertical reflection


@dataclass
class RayFan:
    f_mhz: float | np.ndarray
    elevation_deg: np.ndarray
    landed: np.ndarray  # bool per ray
    ground_km: np.ndarray  # ground range at landing (nan if not landed)
    group_km: np.ndarray  # group path P' at landing
    phase_km: np.ndarray
    apex_km: np.ndarray  # highest point of the ray (height above ground)
    paths: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # (ground_km, height_km) per ray
    land_p_km: np.ndarray | None = None  # impact parameter r*cos(beta) of the final straight leg


def _as_table(iono) -> ProfileTable:
    return iono.table() if isinstance(iono, Ionosphere) else iono


def _derivs(state, f2, prof: ProfileTable):  # f2: scalar or per-ray array
    r, b = state[0], state[2]
    fp2, dfp2 = prof.fp2_and_grad(r - prof.re_km)
    n2 = np.maximum(1.0 - fp2 / f2, N2_FLOOR)
    n = np.sqrt(n2)
    dn_dr = -dfp2 / (2.0 * n * f2)
    cb, sb = np.cos(b), np.sin(b)
    return np.stack([sb, cb / r, cb * (1.0 / r + dn_dr / n), 1.0 / n, n])


def _vacuum_leg(r0, r1, p, n_pts=24):
    """Straight-line leg between radii r0 -> r1 with impact parameter p = r cos(beta).

    Returns (dtheta, ds, sample radii, sample dtheta). Works for up (r1 > r0)
    and down (r1 < r0) legs on the same side of the perigee.
    """
    a0 = np.arccos(np.clip(p / r0, -1, 1))
    a1 = np.arccos(np.clip(p / r1, -1, 1))
    dtheta = np.abs(a1 - a0)
    ds = np.abs(np.sqrt(np.maximum(r1 ** 2 - p ** 2, 0)) - np.sqrt(np.maximum(r0 ** 2 - p ** 2, 0)))
    rr = np.linspace(r0, r1, n_pts)
    th = np.abs(np.arccos(np.clip(p / rr, -1, 1)) - a0)
    return dtheta, ds, rr, th


def trace_fan(iono, f_mhz, elevations_deg, step_km: float = 0.5,
              max_path_km: float = 15000.0, record_paths: bool = False) -> RayFan:
    """Trace rays launched from the ground at ``elevations_deg`` (degrees).

    ``f_mhz`` is one frequency for the whole fan, or an array with one
    frequency per ray (same length as ``elevations_deg``). Tracing many
    (frequency, elevation) pairs in one call is much faster than looping.

    ``iono`` is an :class:`Ionosphere` or a :class:`ProfileTable`. Legs below
    the lowest ionization are straight lines and are computed in closed form;
    only the ionospheric part is integrated (RK4, ``step_km``).
    """
    prof = _as_table(iono)
    elev = np.atleast_1d(np.asarray(elevations_deg, dtype=float))
    m = elev.size
    re = prof.re_km
    hb = max(prof.base_km - 1.0, 0.0)
    rb = re + hb
    r_top = re + prof.top_km + 50.0
    f_arr = np.broadcast_to(np.asarray(f_mhz, dtype=float), elev.shape).copy()
    f2_all = f_arr ** 2
    b0 = np.radians(elev)
    p0 = re * np.cos(b0)
    state = np.zeros((5, m))
    # Up-leg in closed form
    dth, ds, rr_up, th_up = _vacuum_leg(np.full(m, re), np.full(m, rb), p0)
    state[0] = rb
    state[1] = dth
    state[2] = np.arccos(np.clip(p0 / rb, -1, 1))
    state[3] = ds
    state[4] = ds
    active = np.ones(m, dtype=bool)
    landed = np.zeros(m, dtype=bool)
    ground = np.full(m, np.nan)
    group = np.full(m, np.nan)
    phase = np.full(m, np.nan)
    apex = np.full(m, hb)
    land_p = np.full(m, np.nan)
    steps_th, steps_h, steps_act = [], [], []
    down_legs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    ds_ = step_km
    for k in range(int(max_path_km / step_km)):
        if not active.any():
            break
        idx = np.nonzero(active)[0]
        s = state[:, idx]
        f2 = f2_all[idx]
        k1 = _derivs(s, f2, prof)
        k2 = _derivs(s + 0.5 * ds_ * k1, f2, prof)
        k3 = _derivs(s + 0.5 * ds_ * k2, f2, prof)
        k4 = _derivs(s + ds_ * k3, f2, prof)
        new = s + ds_ / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        sin_b = np.sin(new[2])
        exits = (new[0] < rb) & (sin_b < 0)
        if exits.any():
            if hb > 0:
                # interpolate to r = rb, then fall to the ground in closed form
                frac = (s[0, exits] - rb) / (s[0, exits] - new[0, exits])
                at_b = s[:, exits] + frac * (new[:, exits] - s[:, exits])
                p = at_b[0] * np.cos(at_b[2])
                land_p[idx[exits]] = p
                dth2, ds2, rr_dn, th_dn = _vacuum_leg(at_b[0], np.full(p.size, re), p)
                at_b[1] += dth2
                at_b[3] += ds2
                at_b[4] += ds2
                new[:, exits] = at_b
                if record_paths:
                    for q, j in enumerate(idx[exits]):
                        down_legs[j] = (re * (at_b[1, q] - dth2[q] + th_dn[:, q]), rr_dn[:, q] - re)
            else:
                frac = (s[0, exits] - re) / (s[0, exits] - new[0, exits])
                new[:, exits] = s[:, exits] + frac * (new[:, exits] - s[:, exits])
            ii = idx[exits]
            landed[ii] = True
            ground[ii] = re * new[1, exits]
            group[ii] = new[3, exits]
            phase[ii] = new[4, exits]
        escaped = (new[0] > r_top) & (sin_b > 0)
        state[:, idx] = new
        apex[idx] = np.maximum(apex[idx], new[0] - re)
        active[idx[exits | escaped]] = False
        if record_paths:
            act = np.zeros(m, dtype=bool)
            act[idx[~exits]] = True
            steps_th.append(state[1].copy())
            steps_h.append(state[0] - re)
            steps_act.append(act)
    paths = []
    if record_paths:
        th = np.array(steps_th) if steps_th else np.zeros((0, m))
        hh = np.array(steps_h) if steps_h else np.zeros((0, m))
        ac = np.array(steps_act) if steps_act else np.zeros((0, m), dtype=bool)
        for j in range(m):
            g_up, h_up = re * th_up[:, j], rr_up[:, j] - re
            sel = ac[:, j]
            g = [g_up, re * th[sel, j]]
            h = [h_up, hh[sel, j]]
            if j in down_legs:
                g.append(down_legs[j][0])
                h.append(down_legs[j][1])
            paths.append((np.concatenate(g), np.concatenate(h)))
    f_out = float(f_arr[0]) if np.ndim(f_mhz) == 0 else f_arr
    return RayFan(f_out, elev, landed, ground, group, phase, apex, paths, land_p)


# ---------------------------------------------------------------------------
# Derived quantities
# ---------------------------------------------------------------------------

DEFAULT_ELEVATIONS = np.concatenate([np.arange(0.5, 10, 0.25), np.arange(10, 89.5, 0.5)])


def skip_distances(iono, freqs_mhz, elevations_deg=DEFAULT_ELEVATIONS, step_km: float = 1.0) -> np.ndarray:
    """Skip distance for each frequency (0 at or below the peak plasma frequency; inf if no ray lands)."""
    prof = _as_table(iono)
    f = np.atleast_1d(np.asarray(freqs_mhz, dtype=float))
    out = np.zeros(f.size)
    need = f > prof.fmax_mhz
    if need.any():
        ff, ee = np.meshgrid(f[need], np.asarray(elevations_deg), indexing="ij")
        fan = trace_fan(prof, ff.ravel(), ee.ravel(), step_km)
        g = np.where(fan.landed, fan.ground_km, np.inf).reshape(ff.shape)
        out[need] = g.min(axis=1)
    return out


def skip_distance(iono, f_mhz: float, elevations_deg=DEFAULT_ELEVATIONS, step_km: float = 0.5) -> float:
    """Shortest ground range reached by any ray at ``f_mhz`` (0 below foF2; inf if none land)."""
    return float(skip_distances(iono, [f_mhz], elevations_deg, step_km)[0])


def muf(iono, ground_km: float, f_lo: float | None = None, f_hi: float = 60.0,
        tol_mhz: float = 0.05, step_km: float = 0.5) -> float:
    """Maximum usable frequency for a one-hop path of ``ground_km`` (bisection on skip distance)."""
    prof = _as_table(iono)
    lo = f_lo or prof.fmax_mhz
    hi = f_hi
    if skip_distance(prof, hi, step_km=step_km) <= ground_km:
        return hi
    while hi - lo > tol_mhz:
        mid = 0.5 * (lo + hi)
        if skip_distance(prof, mid, step_km=step_km) <= ground_km:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def muf_vs_range(iono, ranges_km, freqs_mhz=None, step_km: float = 1.0) -> np.ndarray:
    """MUF for each range by inverting skip distance on a frequency grid (fast, ~grid resolution)."""
    prof = _as_table(iono)
    f = np.arange(prof.fmax_mhz, 60.0, 0.25) if freqs_mhz is None else np.asarray(freqs_mhz, dtype=float)
    sk = skip_distances(prof, f, step_km=step_km)
    out = []
    for d in np.atleast_1d(ranges_km):
        ok = sk <= d
        out.append(f[ok].max() if ok.any() else np.nan)
    return np.array(out)


def vertical_ionogram(iono, freqs_mhz, dh_km: float = 0.02) -> np.ndarray:
    """Virtual height h'(f) = int_0^{h_r} dh / n for vertical incidence (nan where f > fmax).

    Each grid cell is integrated exactly assuming X = fp^2/f^2 varies linearly
    across it, which also handles the integrable 1/sqrt singularity at the
    reflection height.
    """
    prof = _as_table(iono)
    h = np.arange(0.0, prof.top_km + dh_km, dh_km)
    fp2 = prof.fp2_at(h)
    out = np.full(len(np.atleast_1d(freqs_mhz)), np.nan)
    for i, f in enumerate(np.atleast_1d(freqs_mhz)):
        x = fp2 / f ** 2
        above = np.nonzero(x >= 1.0)[0]
        if above.size == 0:
            continue
        j = above[0]  # first grid point at or beyond reflection
        u = 1.0 - x[:j]
        su = np.sqrt(u)
        # exact integral of dh/sqrt(u) over each cell with u linear in h
        hv = float(np.sum(2.0 * dh_km / (su[1:] + su[:-1]))) if j > 1 else 0.0
        # partial cell from h[j-1] to the reflection height (u -> 0)
        uk = u[-1]
        frac = uk / (uk - (1.0 - x[j]))
        hv += 2.0 * frac * dh_km / np.sqrt(uk)
        out[i] = hv
    return out


@dataclass
class ObliqueTrace:
    f_mhz: np.ndarray
    group_km: np.ndarray
    elevation_deg: np.ndarray
    ray: np.ndarray  # "low" or "high"
    mode: np.ndarray  # "E" or "F" (by ray apex height)
    apex_km: np.ndarray


def oblique_ionogram(iono, ground_km: float, freqs_mhz, elevations_deg=None,
                     step_km: float = 1.0, e_f_split_km: float = 150.0) -> ObliqueTrace:
    """Synthetic one-hop oblique ionogram: group path vs frequency at a fixed range.

    For each frequency, landing range as a function of elevation is searched
    for crossings of ``ground_km``. Each reflecting layer gives two solutions
    below its MUF, the low ray and the high (Pedersen) ray, which merge at
    the MUF (the "nose"). Modes are labelled E or F by apex height.
    """
    prof = _as_table(iono)
    elev = np.linspace(0.5, 60.0, 360) if elevations_deg is None else np.asarray(elevations_deg)
    f = np.atleast_1d(np.asarray(freqs_mhz, dtype=float))
    ff, ee = np.meshgrid(f, elev, indexing="ij")
    fan = trace_fan(prof, ff.ravel(), ee.ravel(), step_km)
    shape = ff.shape
    G = np.where(fan.landed, fan.ground_km, np.nan).reshape(shape)
    P = fan.group_km.reshape(shape)
    A = fan.apex_km.reshape(shape)
    fs, gs, es, rs, ms, aps = [], [], [], [], [], []
    for k in range(f.size):
        d = G[k] - ground_km
        for i in range(elev.size - 1):
            if np.isnan(d[i]) or np.isnan(d[i + 1]) or d[i] * d[i + 1] > 0:
                continue
            # don't interpolate across a jump between modes
            if (A[k, i] < e_f_split_km) != (A[k, i + 1] < e_f_split_km):
                continue
            w = d[i] / (d[i] - d[i + 1])
            apex = A[k, i] + w * (A[k, i + 1] - A[k, i])
            fs.append(f[k])
            gs.append(P[k, i] + w * (P[k, i + 1] - P[k, i]))
            es.append(elev[i] + w * (elev[i + 1] - elev[i]))
            rs.append("low" if d[i] > 0 else "high")  # range falls with elevation on the low branch
            ms.append("E" if apex < e_f_split_km else "F")
            aps.append(apex)
    return ObliqueTrace(np.array(fs), np.array(gs), np.array(es), np.array(rs), np.array(ms), np.array(aps))


def coverage_map(iono, freqs_mhz, range_edges_km, elevations_deg=None, step_km: float = 1.0) -> np.ndarray:
    """Ray-landing density: counts[f_index, range_bin] for a uniform elevation fan.

    Empty cells inside the band are the skip zone; ridges are caustics where
    rays bunch up near the skip distance (focusing gain).
    """
    prof = _as_table(iono)
    elev = np.linspace(1.0, 89.0, 353) if elevations_deg is None else np.asarray(elevations_deg)
    f = np.atleast_1d(np.asarray(freqs_mhz, dtype=float))
    ff, ee = np.meshgrid(f, elev, indexing="ij")
    fan = trace_fan(prof, ff.ravel(), ee.ravel(), step_km)
    G = np.where(fan.landed, fan.ground_km, np.nan).reshape(ff.shape)
    out = np.zeros((f.size, len(range_edges_km) - 1))
    for i in range(f.size):
        g = G[i][np.isfinite(G[i])]
        out[i], _ = np.histogram(g, range_edges_km)
    return out


def target_hits(fan: RayFan, target_range_km: float, target_alt_km: float = 10.0,
                window_km: float = 50.0, re_km: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which rays illuminate a target at (ground range, altitude), and the echo's group range.

    A ray illuminates the target when its **descending** leg crosses the
    target altitude within +/- ``window_km`` of the target's ground range
    (think of the window as the radar's range cell). For a monostatic
    over-the-horizon radar the echo returns along the same path, so the
    measured (one-way) **group range** is the group path from the radar to
    the crossing point: the landing group path minus the final straight leg
    from the target altitude down to the ground. Requires a fan traced with
    ``record_paths=True``.

    Returns (hit mask, ground range of the crossing, group range at the
    target); the last two are nan for rays that never cross.
    """
    if not fan.paths:
        raise ValueError("trace the fan with record_paths=True")
    n = len(fan.paths)
    cross = np.full(n, np.nan)
    group_t = np.full(n, np.nan)
    for j, (g, h) in enumerate(fan.paths):
        if not fan.landed[j] or h.size < 2:
            continue
        down = np.nonzero((h[:-1] >= target_alt_km) & (h[1:] < target_alt_km))[0]
        if down.size:
            i = down[-1]
            w = (h[i] - target_alt_km) / (h[i] - h[i + 1])
            cross[j] = g[i] + w * (g[i + 1] - g[i])
            p = fan.land_p_km[j] if fan.land_p_km is not None else np.nan
            if np.isfinite(p):
                re = re_km if re_km is not None else EARTH_RADIUS_KM
                rt = re + target_alt_km
                leg = np.sqrt(max(rt ** 2 - p ** 2, 0.0)) - np.sqrt(max(re ** 2 - p ** 2, 0.0))
                group_t[j] = fan.group_km[j] - leg
            else:
                group_t[j] = fan.group_km[j]
    hits = np.abs(cross - target_range_km) <= window_km
    return hits, cross, group_t
