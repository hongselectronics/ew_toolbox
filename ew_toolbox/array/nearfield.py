"""Arrays in the near field: focusing on a point instead of steering to infinity, and planar arrays in two dimensions.

Within a few array lengths, the lines from the elements to a point are no longer parallel, so the far-field rule
(element phase ``2 pi x sin(theta0) / lambda``) puts the elements' contributions out of step where they meet. Phases
from the exact distance to the point, ``2 pi |F - r_m| / lambda``, bring them back into step: that is focusing, and
far-field steering is its limit as the point recedes (Chen and Schmiedel, ch. 3 and 4).

The regions are the usual ones for an aperture ``D`` long:

* reactive near field within ``0.62 sqrt(D^3 / lambda)``;
* radiating near field (Fresnel) out to the Fraunhofer (Rayleigh) distance ``2 D^2 / lambda``, where the far-field
  rule's quadratic phase error across the aperture, ``pi D^2 / (4 lambda R)``, has fallen to ``pi / 8``.

Everything here is computed from the field of every element at every point (``exp(-j k r) / r`` times an element
pattern), with no far-field approximation. Elements are patches (``cos^q`` of the angle from their boresight, nothing
behind) or isotropic. Positions and distances are in wavelengths.

What is measured, and against what:

* the gain lost at the focus by steering with far-field phases, against the quadratic phase error;
* the focal spot's width across range, against ``0.886 lambda R / D`` for a uniform aperture;
* the focal shift: aimed farther than about a tenth of the Fraunhofer distance, the brightest point on axis falls
  short of the aim, and beyond the Fraunhofer distance focusing and steering are the same thing;
* the book's asymmetric amplitude weights (eq. 4.7 to 4.10) on top of Chebyshev ones, for sidelobes of a steered,
  focused beam.

Planar arrays use separable weights (a Chebyshev or binomial line in each direction), steered in two angles or
focused on a point; the far-field pattern is drawn over direction cosines ``(u, v)``.

References
----------
* S.-P. Chen and H. Schmiedel, *RF Antenna Beam Forming: Focusing and Steering in Near and Far Field*, 2nd ed.,
  Springer, 2024 (1st ed. 2023), ch. 1, 3 and 4.
* R. C. Hansen, *Phased Array Antennas*, 2nd ed., Wiley, 2009 (near-field focusing, focal shift).
* J. W. Sherman, "Properties of focused apertures in the Fresnel region," *IRE Trans. Antennas Propag.*, 10(4),
  399-408, 1962.
"""

from __future__ import annotations

import math
from math import comb

import numpy as np

from .core import chebyshev

# ------------------------------------------------------------------ distances and weights

def fraunhofer_distance(d_wl: float) -> float:
    """``2 D^2 / lambda`` in wavelengths, for an aperture ``d_wl`` wavelengths long."""
    return 2.0 * d_wl ** 2


def reactive_distance(d_wl: float) -> float:
    """``0.62 sqrt(D^3 / lambda)`` in wavelengths."""
    return 0.62 * math.sqrt(d_wl ** 3)


def quadratic_phase_error(d_wl: float, r_wl: float) -> float:
    """The far-field rule's phase error at the aperture's ends, ``pi D^2 / (4 lambda R)``, radians."""
    return math.pi * d_wl ** 2 / (4.0 * r_wl)


def binomial(n: int) -> np.ndarray:
    """Binomial weights (no sidelobes at all, a wide beam). Peak 1."""
    w = np.array([comb(n - 1, k) for k in range(n)], float)
    return w / w.max()


def taper(name: str, n: int, sll_db: float = 25.0) -> np.ndarray:
    """``uniform``, ``binomial`` or ``chebyshev`` weights for ``n`` elements."""
    if name == "uniform":
        return np.ones(n)
    if name == "binomial":
        return binomial(n)
    if name == "chebyshev":
        return chebyshev(n, sll_db)
    raise ValueError(f"unknown taper {name!r}")


def asymmetric(n: int, scan_deg: float, s: float) -> np.ndarray:
    """The book's extra asymmetric amplitude weights (Chen and Schmiedel, eq. 4.7 to 4.9): a ramp rising by ``s``
    an element up to element ``n_s = (180 - theta0) / 180 * n`` and falling back after, with ``theta0`` the beam's
    angle from the array axis (90 degrees at broadside, so ``n_s`` is the middle there)."""
    theta0 = 90.0 - scan_deg
    ns = max(1, min(n - 1, int(round((180.0 - theta0) / 180.0 * n))))
    i = np.arange(1, n + 1)
    a = np.where(i <= ns, 1 + s * (i - 1), 1 + s * (n - i) * ns / max(n - ns, 1))
    return a / a.max()


# ------------------------------------------------------------------ geometry and fields

def line(n: int, spacing_wl: float = 0.5) -> np.ndarray:
    """``n`` elements along x, centred, as (n, 3) positions in wavelengths; boresight along +y."""
    x = (np.arange(n) - (n - 1) / 2) * spacing_wl
    return np.column_stack([x, np.zeros(n), np.zeros(n)])


def grid(m: int, n: int, dx_wl: float = 0.5, dz_wl: float = 0.5) -> np.ndarray:
    """An ``m`` by ``n`` planar array in the x-z plane, (m n, 3) positions, x varying fastest along each row."""
    x = (np.arange(m) - (m - 1) / 2) * dx_wl
    z = (np.arange(n) - (n - 1) / 2) * dz_wl
    X, Z = np.meshgrid(x, z, indexing="ij")
    return np.column_stack([X.ravel(), np.zeros(m * n), Z.ravel()])


def aperture(pos: np.ndarray) -> float:
    """The largest dimension of an array (wavelengths): the span between its outermost elements, as Chen and
    Schmiedel take it (8 elements half a wavelength apart: 3.5 wavelengths, Fraunhofer distance 24.5)."""
    return float(np.max(np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)))


def point(r_wl: float, scan_deg: float = 0.0, elev_deg: float = 0.0) -> np.ndarray:
    """The point ``r_wl`` wavelengths from the origin, ``scan_deg`` toward +x from boresight (+y) and ``elev_deg``
    toward +z."""
    a, e = math.radians(scan_deg), math.radians(elev_deg)
    return np.array([r_wl * math.cos(e) * math.sin(a), r_wl * math.cos(e) * math.cos(a), r_wl * math.sin(e)])


def focus_phases(pos: np.ndarray, focus: np.ndarray) -> np.ndarray:
    """Phases (radians) that bring every element into step at ``focus``: ``2 pi |F - r_m|``, relative to the
    origin's distance."""
    return 2 * np.pi * (np.linalg.norm(focus[None, :] - pos, axis=1) - np.linalg.norm(focus))


def steer_phases(pos: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Far-field phases toward the direction of ``direction`` (any vector): ``-2 pi r_m . u``."""
    u = direction / np.linalg.norm(direction)
    return -2 * np.pi * pos @ u


def field(points: np.ndarray, pos: np.ndarray, amps: np.ndarray, phases: np.ndarray, q: float = 1.0) -> np.ndarray:
    """Complex field at ``points`` (..., 3) from elements at ``pos`` with amplitudes and phases: the sum of
    ``a exp(j alpha) g exp(-j 2 pi r) / r``, with ``g`` = ``cos^q`` of the angle from the element's boresight (+y),
    zero behind (``q = 0``: isotropic)."""
    p = np.asarray(points, float)
    shape = p.shape[:-1]
    p = p.reshape(-1, 3)
    out = np.zeros(len(p), complex)
    w = np.asarray(amps) * np.exp(1j * np.asarray(phases))
    for k in range(0, len(pos), 64):                     # in blocks, to bound memory on big grids
        d = p[:, None, :] - pos[None, k:k + 64, :]
        r = np.linalg.norm(d, axis=2)
        g = np.ones_like(r) if q == 0 else np.clip(d[..., 1] / r, 0, None) ** q
        out += (g * np.exp(-2j * np.pi * r) / r) @ w[k:k + 64]
    return out.reshape(shape)


def arc(r_wl: float, angles_deg: np.ndarray) -> np.ndarray:
    """Points on an arc of radius ``r_wl`` round the origin in the x-y plane, at angles from boresight."""
    a = np.radians(angles_deg)
    return np.stack([r_wl * np.sin(a), r_wl * np.cos(a), np.zeros_like(a)], axis=-1)


def db(e: np.ndarray, ref: float | None = None) -> np.ndarray:
    p = np.abs(e) ** 2
    return 10 * np.log10(p / (p.max() if ref is None else ref) + 1e-30)


# ------------------------------------------------------------------ measurements

def arc_pattern(pos, amps, phases, r_wl, angles_deg=None, q=1.0):
    """The pattern on the arc at ``r_wl`` (as measured on a turntable at that distance), dB from its peak, with
    the angles."""
    angles_deg = np.linspace(-90, 90, 1441) if angles_deg is None else angles_deg
    e = field(arc(r_wl, angles_deg), pos, amps, phases, q)
    return angles_deg, db(e)


def peak_and_sidelobe(angles_deg, p_db, scan_deg):
    """The pattern's peak direction and its highest sidelobe (outside the main lobe's first nulls), dB."""
    i = int(np.argmax(p_db))
    j = i
    while j > 0 and p_db[j - 1] < p_db[j]:
        j -= 1
    k = i
    while k < len(p_db) - 1 and p_db[k + 1] < p_db[k]:
        k += 1
    side = np.r_[p_db[:j], p_db[k + 1:]]
    return float(angles_deg[i]), float(side.max()) if side.size else -np.inf


def focus_gain_db(pos, amps, focus, q=1.0) -> float:
    """How much weaker the field at ``focus`` is with far-field steering phases than with focusing phases, dB."""
    ef = field(focus[None, :], pos, amps, focus_phases(pos, focus), q)[0]
    es = field(focus[None, :], pos, amps, steer_phases(pos, focus), q)[0]
    return float(20 * np.log10(abs(es) / abs(ef)))


def axial_profile(pos, amps, phases, direction, r_wl, q=1.0) -> np.ndarray:
    """|field| along the ray toward ``direction`` at distances ``r_wl``."""
    u = direction / np.linalg.norm(direction)
    return np.abs(field(np.outer(r_wl, u), pos, amps, phases, q))


def focal_spot(pos, amps, focus, q=1.0, n: int = 801) -> dict:
    """The focused spot: the brightest point on axis (and how far it falls short of the aim), the depth of focus
    (along the axis, -3 dB) and the width across range at the brightest point (-3 dB), against
    ``0.886 lambda R / D``."""
    ph = focus_phases(pos, focus)
    rf = float(np.linalg.norm(focus))
    u = focus / rf
    d0 = aperture(pos)
    r = np.geomspace(max(0.5 * d0, 1.0), 4.0 * max(rf, d0), n)
    a = axial_profile(pos, amps, ph, focus, r, q) ** 2
    # the axial maximum whose hill holds the aim (close to the array the field ripples through Fresnel zones, which
    # are not the focus)
    ipk = int(np.argmin(np.abs(np.log(r / rf))))
    while True:
        nxt = ipk + (1 if ipk < n - 1 and a[ipk + 1] > a[ipk] else -1 if ipk > 0 and a[ipk - 1] > a[ipk] else 0)
        if nxt == ipk:
            break
        ipk = nxt
    above = a >= 0.5 * a[ipk]
    lo, hi = ipk, ipk
    while lo > 0 and above[lo - 1]:
        lo -= 1
    while hi < n - 1 and above[hi + 1]:
        hi += 1
    rp = float(r[ipk])
    d = aperture(pos)
    # across range, through the brightest point, in the plane of the array's long axis
    perp = np.cross(u, [0, 0, 1.0])
    if np.linalg.norm(perp) < 1e-9:
        perp = np.array([1.0, 0, 0])
    perp = perp / np.linalg.norm(perp)
    halfw = 3.0 * rp / d + 2.0
    s = np.linspace(-halfw, halfw, n)
    c = np.abs(field(rp * u[None, :] + np.outer(s, perp), pos, amps, ph, q)) ** 2
    jpk = int(np.argmax(c))
    ab = c >= 0.5 * c[jpk]
    a0, a1 = jpk, jpk
    while a0 > 0 and ab[a0 - 1]:
        a0 -= 1
    while a1 < n - 1 and ab[a1 + 1]:
        a1 += 1
    return {"aim_wl": rf, "peak_wl": rp, "shift": rp / rf - 1.0, "depth_wl": float(r[hi] - r[lo]),
            "width_wl": float(s[a1] - s[a0]), "width_theory_wl": 0.886 * rp / d, "aperture_wl": d}


def best_asymmetry(pos_line, base, scan_deg, r_wl, s_values=np.linspace(0.0, 1.0, 41), q=1.0):
    """The book's asymmetric weight factor ``s`` (eq. 4.7 to 4.10) that gives the lowest sidelobe on the focal
    arc, with the sidelobe level for each ``s``."""
    n = len(pos_line)
    focus = point(r_wl, scan_deg)
    ph = focus_phases(pos_line, focus)
    levels = []
    for s in s_values:
        a = base * asymmetric(n, scan_deg, s)
        ang, p = arc_pattern(pos_line, a, ph, r_wl, q=q)
        levels.append(peak_and_sidelobe(ang, p, scan_deg)[1])
    levels = np.array(levels)
    return float(s_values[int(np.argmin(levels))]), s_values, levels


# ------------------------------------------------------------------ planar arrays

def planar_weights(m: int, n: int, taper_x: str = "chebyshev", taper_z: str = "chebyshev",
                   sll_db: float = 25.0) -> np.ndarray:
    """Separable amplitudes for an ``m`` by ``n`` grid (the same order as :func:`grid`)."""
    return np.outer(taper(taper_x, m, sll_db), taper(taper_z, n, sll_db)).ravel()


def far_pattern_uv(pos, amps, phases, u, v) -> np.ndarray:
    """Far-field array factor over direction cosines ``u`` (toward x) and ``v`` (toward z), with
    ``w = sqrt(1 - u^2 - v^2)`` toward y; nan outside real space."""
    U, V = np.meshgrid(u, v, indexing="xy")
    real = U ** 2 + V ** 2 <= 1
    ph = 2 * np.pi * (np.multiply.outer(U, pos[:, 0]) + np.multiply.outer(V, pos[:, 2]))
    af = np.exp(1j * ph) @ (np.asarray(amps) * np.exp(1j * np.asarray(phases)))
    af = np.where(real, af, np.nan)
    return af


def steer_planar(pos, scan_deg: float, elev_deg: float) -> np.ndarray:
    """Far-field phases for a planar array toward ``scan_deg`` (toward x) and ``elev_deg`` (toward z)."""
    return steer_phases(pos, point(1.0, scan_deg, elev_deg))


# ------------------------------------------------------------------ demo and figures

def run_focus(plots: bool = True):
    """The book's 8-patch array at 5.8 GHz in near and far field, a 32-element array's focal spot, and the focal
    shift. Returns (lines, figures, data)."""
    lines = []
    pos8 = line(8)
    d8 = aperture(pos8)
    lines.append(f"8 patches half a wavelength apart (as in Chen and Schmiedel, 5.8 GHz): aperture {d8:.1f} wavelengths, "
                 f"reactive field to {reactive_distance(d8):.1f}, Fraunhofer distance {fraunhofer_distance(d8):.1f} "
                 f"wavelengths ({fraunhofer_distance(d8) * 0.0517:.2f} m)")
    rows = []
    for r in (5.6, 10.0, 35.0):
        for scan in (0.0, 15.0, 30.0):
            f = point(r, scan)
            for tname in ("uniform", "binomial", "chebyshev"):
                a = taper(tname, 8)
                angf, pf = arc_pattern(pos8, a, focus_phases(pos8, f), r)
                angs, ps = arc_pattern(pos8, a, steer_phases(pos8, f), r)
                pk_f, sl_f = peak_and_sidelobe(angf, pf, scan)
                pk_s, sl_s = peak_and_sidelobe(angs, ps, scan)
                rows.append((r, scan, tname, pk_f, sl_f, pk_s, sl_s, focus_gain_db(pos8, a, f)))
    lines.append("  distance  scan  weights     focused: peak  sidelobe   steered: peak  sidelobe   loss at the point")
    for r, scan, tname, pk_f, sl_f, pk_s, sl_s, g in rows:
        lines.append(f"  {r:5.1f} wl  {scan:4.0f}  {tname:10s}  {pk_f:+6.1f} deg {sl_f:6.1f} dB    {pk_s:+6.1f} deg "
                     f"{sl_s:6.1f} dB   {g:6.2f} dB")
    pos32 = line(32)
    d32 = aperture(pos32)
    spots = []
    lines.append(f"\n32 elements: aperture {d32:.0f} wavelengths, Fraunhofer distance {fraunhofer_distance(d32):.0f}")
    lines.append("  aimed at   brightest on axis   depth of focus   width across   0.886 lambda R / D   steering loses")
    for r in (16.0, 32.0, 64.0, 128.0, 256.0):
        f = point(r, 0.0)
        sp = focal_spot(pos32, np.ones(32), f)
        g = focus_gain_db(pos32, np.ones(32), f)
        spots.append((r, sp, g))
        lines.append(f"  {r:6.0f} wl   {sp['peak_wl']:7.1f} wl ({100 * sp['shift']:+5.1f} %)   {sp['depth_wl']:8.1f} wl"
                     f"     {sp['width_wl']:6.2f} wl     {sp['width_theory_wl']:6.2f} wl        {g:6.2f} dB")
    pos10 = line(10)
    f10 = point(10.0, 30.0)
    best_s, s_vals, levels = best_asymmetry(pos10, taper("chebyshev", 10), 30.0, 10.0)
    base_level = levels[0]

    def width(a):
        ang, p = arc_pattern(pos10, a, focus_phases(pos10, f10), 10.0)
        return float(np.ptp(ang[p >= -3.0]))
    a_asym = taper("chebyshev", 10) * asymmetric(10, 30.0, best_s)
    w_asym = width(a_asym)
    # the plain Chebyshev taper with the same beamwidth, for a fair comparison
    cands = []
    for sll in np.arange(25.0, 70.0, 1.0):
        ang, p = arc_pattern(pos10, chebyshev(10, float(sll)), focus_phases(pos10, f10), 10.0)
        cands.append((abs(width(chebyshev(10, float(sll))) - w_asym), float(sll), peak_and_sidelobe(ang, p, 30.0)[1]))
    _, sll_eq, sl_eq = min(cands)
    lines.append(f"\nAsymmetric weights (eq. 4.7-4.10) on 10 elements, Chebyshev 25 dB, focused 10 wavelengths away at 30 "
                 f"degrees: highest sidelobe {base_level:.1f} dB without, {levels.min():.1f} dB with s = {best_s:.2f}, "
                 f"the beam widening from {width(taper('chebyshev', 10)):.1f} to {w_asym:.1f} deg. A plain Chebyshev "
                 f"taper as wide ({sll_eq:.0f} dB) gives {sl_eq:.1f} dB.")
    data = {"rows": rows, "spots": spots, "asym": (s_vals, levels)}
    figs = {}
    if plots:
        figs["focus"] = figure_focus(pos8, pos32, data)
    return lines, figs, data


def figure_focus(pos8, pos32, data):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.3))
    a = taper("chebyshev", 8)
    f = point(5.6, 30.0)
    for ph, lab, col in ((focus_phases(pos8, f), "focused on the point", "#1c7ed6"),
                         (steer_phases(pos8, f), "far-field steering", "#e03131")):
        ang, p = arc_pattern(pos8, a, ph, 5.6)
        ax[0].plot(ang, p, color=col, lw=1.2, label=lab)
    ax[0].axvline(30, color="0.6", ls=":")
    ax[0].set_ylim(-35, 1)
    ax[0].set_xlabel("angle on the arc, deg")
    ax[0].set_ylabel("dB")
    ax[0].legend(fontsize=7.5)
    ax[0].set_title("8 patches, Chebyshev, point 5.6 wl away at 30 deg", fontsize=9, loc="left")
    r = np.geomspace(4, 2000, 200)
    for n, col in ((8, "#2f9e44"), (16, "#f08c00"), (32, "#7048e8")):
        pos = line(n)
        loss = [focus_gain_db(pos, np.ones(n), point(x, 0.0)) for x in r]
        ax[1].semilogx(r / fraunhofer_distance(aperture(pos)), loss, color=col, label=f"{n} elements")
    ax[1].axvline(1, color="0.6", ls=":")
    ax[1].set_xlabel("distance / Fraunhofer distance")
    ax[1].set_ylabel("loss at the point, dB")
    ax[1].legend(fontsize=7.5)
    ax[1].set_title("What far-field phases lose at a near point", fontsize=9, loc="left")
    rf = 24.0
    f = point(rf, 0.0)
    xs = np.linspace(-8, 8, 241)
    ys = np.linspace(12, 60, 400)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    P = np.stack([X, Y, np.zeros_like(X)], axis=-1)
    e = field(P, pos32, np.ones(32), focus_phases(pos32, f))
    ax[2].imshow(db(e), origin="lower", aspect="auto", extent=[xs[0], xs[-1], ys[0], ys[-1]], vmin=-20, vmax=0,
                 cmap="magma")
    ax[2].plot(0, rf, "c+", ms=12)
    ax[2].set_xlabel("across, wavelengths")
    ax[2].set_ylabel("range, wavelengths")
    ax[2].set_title("32 elements focused 24 wl away (+): the spot", fontsize=9, loc="left")
    for rf, col in ((24.0, "#1c7ed6"), (128.0, "#f08c00"), (512.0, "#e03131")):
        f = point(rf, 0.0)
        r = np.geomspace(16, 1500, 1500)                    # from one aperture out: closer, the field ripples
        prof = axial_profile(pos32, np.ones(32), focus_phases(pos32, f), f, r) ** 2
        ax[3].plot(r, 10 * np.log10(prof / prof.max()), color=col, label=f"aimed at {rf:.0f} wl")
        ax[3].axvline(rf, color=col, ls=":", lw=0.8)
    ax[3].set_xscale("log")
    ax[3].set_ylim(-15, 1)
    ax[3].set_xlabel("range on axis, wavelengths")
    ax[3].set_ylabel("dB")
    ax[3].legend(fontsize=7.5)
    ax[3].set_title("Focal shift: aimed far, the brightest point falls short", fontsize=9, loc="left")
    fig.tight_layout()
    return fig


def run_planar(plots: bool = True, m: int = 16, n: int = 16):
    """A planar array steered in two angles (far field) and focused on a near point. Returns (lines, figures,
    data)."""
    pos = grid(m, n)
    amps = planar_weights(m, n)
    lines = []
    scan, elev = 30.0, 20.0
    u = np.linspace(-1, 1, 401)
    v = np.linspace(-1, 1, 401)
    af = far_pattern_uv(pos, amps, steer_planar(pos, scan, elev), u, v)
    p = 20 * np.log10(np.abs(af) / np.nanmax(np.abs(af)) + 1e-12)
    iy, ix = np.unravel_index(int(np.nanargmax(p)), p.shape)
    u0, v0 = u[ix], v[iy]
    want_u = math.cos(math.radians(elev)) * math.sin(math.radians(scan))
    want_v = math.sin(math.radians(elev))
    lines.append(f"{m} by {n} elements half a wavelength apart, Chebyshev 25 dB both ways, steered {scan:.0f} deg across "
                 f"and {elev:.0f} up: peak at u = {u0:.3f}, v = {v0:.3f} (aimed {want_u:.3f}, {want_v:.3f})")
    d = aperture(pos)
    rf = 20.0
    f = point(rf, scan, elev)
    g = focus_gain_db(pos, amps, f)
    lines.append(f"Aperture {d:.1f} wavelengths (Fraunhofer {fraunhofer_distance(d):.0f}); focused on a point {rf:.0f} "
                 f"wavelengths away in the same direction, far-field phases would lose {-g:.1f} dB there")
    figs = {}
    if plots:
        figs["planar"] = figure_planar(pos, amps, p, u, v, f)
    return lines, figs, {"uv_db": p, "focus": f, "loss_db": g}


def figure_planar(pos, amps, p_uv, u, v, f):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))
    im = ax[0].imshow(p_uv, origin="lower", extent=[u[0], u[-1], v[0], v[-1]], vmin=-50, vmax=0, cmap="viridis")
    ax[0].set_xlabel("u (toward x)")
    ax[0].set_ylabel("v (toward z)")
    ax[0].set_title("Far field over direction cosines, steered 30 / 20 deg", fontsize=9, loc="left")
    fig.colorbar(im, ax=ax[0], fraction=0.046, label="dB")
    u_ = f / np.linalg.norm(f)
    rf = float(np.linalg.norm(f))
    e1 = np.cross(u_, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e1, u_)
    s = np.linspace(-4, 4, 161)
    S1, S2 = np.meshgrid(s, s, indexing="xy")
    P = rf * u_ + S1[..., None] * e1 + S2[..., None] * e2
    for k, (ph, lab) in enumerate(((focus_phases(pos, f), "focused"), (steer_phases(pos, f), "far-field phases"))):
        e = field(P, pos, amps, ph)
        ref = np.abs(field(f[None, :], pos, amps, focus_phases(pos, f))[0]) ** 2
        ax[1 + k].imshow(db(e, ref), origin="lower", extent=[s[0], s[-1], s[0], s[-1]], vmin=-25, vmax=0,
                         cmap="magma")
        ax[1 + k].plot(0, 0, "c+", ms=12)
        ax[1 + k].set_xlabel("across, wavelengths")
        ax[1 + k].set_ylabel("up, wavelengths")
        ax[1 + k].set_title(f"At the point 20 wl away: {lab} (dB from the focused peak)", fontsize=9, loc="left")
    fig.tight_layout()
    return fig
