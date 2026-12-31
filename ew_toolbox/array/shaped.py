"""Arrays that aren't flat and full: elements on an arc (convex or concave), and thinned arrays.

**Conformal arrays** (Chen and Schmiedel, ch. 5). The elements sit on an arc of a circle and each looks along its
own normal, outward on a convex arc and inward on a concave one. A concave arc puts every element the same distance
from the circle's centre, so it focuses there with no phase shifts at all. A convex arc, carried all the way
round a mast, can serve every direction: for each direction the elements facing it within a sector are switched on
and phased, so the beam keeps nearly the same gain all the way round. Flat faces lose gain toward their edges as
their projected aperture shrinks. :func:`ring_coverage` measures both. Element patterns are a patch's ``cos^q`` of
the angle from its own normal, and nothing behind it.

**Thinned arrays** (Chen and Schmiedel, ch. 7; the statistics after Skolnik, Steinberg and Mailloux). Leaving
elements out of a full array keeps the beamwidth of the full aperture but not its sidelobes:

* wider uniform spacing brings grating lobes in; uneven spacing spreads them into a raised floor;
* leaving out elements at random keeps a fraction ``f`` of ``N``; the average sidelobe power then sits near
  ``(1 - f) / (f N)`` of the peak, and the highest sidelobe a few dB above that average, depending on how many
  sidelobes there are;
* density tapering (Willey 1962) keeps each element with a probability that follows a low-sidelobe taper, so the
  array's average illumination is the taper even though every element left has the same amplitude.

Positions are in wavelengths, in the x-y plane, with the middle of an arc at the origin looking along +y.

References
----------
* S.-P. Chen and H. Schmiedel, *RF Antenna Beam Forming*, 2nd ed., Springer, 2024, ch. 5 and 7.
* L. Josefsson and P. Persson, *Conformal Array Antenna Theory and Design*, Wiley-IEEE, 2006.
* M. I. Skolnik, J. W. Sherman and F. C. Ogg, "Statistically designed density-tapered arrays," *IEEE Trans.
  Antennas Propag.*, 12(4), 408-417, 1964.
* R. E. Willey, "Space tapering of linear and planar arrays," *IRE Trans. Antennas Propag.*, 10(4), 369-377, 1962.
* B. D. Steinberg, *Principles of Aperture and Array System Design*, Wiley, 1976.
* R. J. Mailloux, *Phased Array Antenna Handbook*, 3rd ed., Artech House, 2018.
"""

from __future__ import annotations

import math

import numpy as np

from .core import chebyshev, taylor
from .nearfield import db, line, peak_and_sidelobe, taper

# ------------------------------------------------------------------ conformal geometry and fields


def arc_array(n: int, spacing_wl: float = 0.5, radius_wl: float = 5.0, kind: str = "convex") -> tuple:
    """``n`` elements ``spacing_wl`` apart along an arc of radius ``radius_wl``: (positions (n, 3), normals (n, 3)).
    The middle of the arc is at the origin looking along +y; ``kind`` is ``convex`` (normals outward, the circle's
    centre behind at -y) or ``concave`` (normals inward, the centre in front at +y)."""
    beta = (np.arange(n) - (n - 1) / 2) * spacing_wl / radius_wl
    R = radius_wl
    if kind == "convex":
        pos = np.column_stack([R * np.sin(beta), R * np.cos(beta) - R, np.zeros(n)])
        nrm = np.column_stack([np.sin(beta), np.cos(beta), np.zeros(n)])
    elif kind == "concave":
        pos = np.column_stack([R * np.sin(beta), R - R * np.cos(beta), np.zeros(n)])
        nrm = np.column_stack([-np.sin(beta), np.cos(beta), np.zeros(n)])
    elif kind == "flat":
        pos = line(n, spacing_wl)
        nrm = np.tile([0.0, 1.0, 0.0], (n, 1))
    else:
        raise ValueError(f"unknown arc {kind!r}")
    return pos, nrm


def ring(n: int, radius_wl: float) -> tuple:
    """``n`` elements all the way round a circle of radius ``radius_wl`` (a mast), normals outward."""
    beta = 2 * np.pi * np.arange(n) / n
    pos = np.column_stack([radius_wl * np.sin(beta), radius_wl * np.cos(beta), np.zeros(n)])
    nrm = np.column_stack([np.sin(beta), np.cos(beta), np.zeros(n)])
    return pos, nrm


def element_gain(nrm: np.ndarray, u: np.ndarray, q: float = 1.0) -> np.ndarray:
    """``cos^q`` of the angle between each element's normal and the directions ``u`` (..., 3); zero behind."""
    c = np.tensordot(u, nrm.T, axes=(-1, 0))
    return np.clip(c, 0, None) ** q


def far_pattern(pos, nrm, amps, phases, az_deg, q: float = 1.0) -> np.ndarray:
    """Far-field pattern in the x-y plane at azimuths from +y (toward +x): the sum over elements of
    ``a exp(j alpha) g exp(j 2 pi r . u)``."""
    a = np.radians(az_deg)
    u = np.stack([np.sin(a), np.cos(a), np.zeros_like(a)], axis=-1)
    g = element_gain(nrm, u, q)
    ph = 2 * np.pi * (u @ pos.T)
    return (g * np.exp(1j * ph)) @ (np.asarray(amps) * np.exp(1j * np.asarray(phases)))


def steer(pos, az_deg: float) -> np.ndarray:
    """Far-field phases toward azimuth ``az_deg``: ``-2 pi r . u`` (works on any shape: the curvature is in r)."""
    a = math.radians(az_deg)
    return -2 * np.pi * pos @ np.array([math.sin(a), math.cos(a), 0.0])


def near_field_normals(points, pos, nrm, amps, phases, q: float = 1.0) -> np.ndarray:
    """Field at ``points`` (..., 3) from elements with their own normals, ``exp(-j 2 pi r) / r`` each."""
    p = np.asarray(points, float)
    shape = p.shape[:-1]
    p = p.reshape(-1, 3)
    d = p[:, None, :] - pos[None, :, :]
    r = np.linalg.norm(d, axis=2)
    g = np.clip(np.einsum("pnk,nk->pn", d, nrm) / r, 0, None) ** q
    out = (g * np.exp(-2j * np.pi * r) / r) @ (np.asarray(amps) * np.exp(1j * np.asarray(phases)))
    return out.reshape(shape)


# ------------------------------------------------------------------ the full circle: sectors and faces

def sector_weights(pos, nrm, az_deg: float, half_sector_deg: float = 60.0, sll_db: float = 25.0) -> tuple:
    """For a ring: switch on the elements whose normals point within ``half_sector_deg`` of ``az_deg``, give them a
    Chebyshev taper in order round the ring, and phase them toward ``az_deg``. Returns (amplitudes, phases)."""
    a = math.radians(az_deg)
    u = np.array([math.sin(a), math.cos(a), 0.0])
    cosang = nrm @ u
    on = cosang >= math.cos(math.radians(half_sector_deg)) - 1e-9
    idx = np.flatnonzero(on)
    ang = np.arctan2(nrm[idx, 0], nrm[idx, 1])
    ang = (ang - a + np.pi) % (2 * np.pi) - np.pi                 # the active elements in order round the ring
    order = idx[np.argsort(ang)]
    amps = np.zeros(len(pos))
    amps[order] = chebyshev(len(order), sll_db) if len(order) > 2 else 1.0
    return amps, steer(pos, az_deg)


def directivity_db(pos, nrm, amps, phases, az_deg, q: float = 1.0) -> float:
    """Directivity in the azimuth plane toward ``az_deg``: the pattern's power there over its average round the
    circle (a 2-D directivity, enough to compare shapes; dB)."""
    az = np.linspace(-180, 180, 3601)[:-1]
    p = np.abs(far_pattern(pos, nrm, amps, phases, az, q)) ** 2
    p0 = np.abs(far_pattern(pos, nrm, amps, phases, np.array([az_deg]), q))[0] ** 2
    return float(10 * np.log10(p0 / p.mean()))


def ring_coverage(n: int = 64, radius_wl: float | None = None, half_sector_deg: float = 60.0, q: float = 1.0,
                  az_step: float = 1.0) -> dict:
    """Gain toward every azimuth from a ring of ``n`` elements (half a wavelength apart round the circle unless
    ``radius_wl`` is given) using the facing sector, against four flat faces of ``n / 4`` elements, each covering a
    quarter. Returns the azimuths and both directivities (dB)."""
    radius_wl = radius_wl or n * 0.5 / (2 * np.pi)
    pos, nrm = ring(n, radius_wl)
    az = np.arange(-45.0, 45.0 + 1e-9, az_step)
    ring_db = np.array([directivity_db(pos, nrm, *sector_weights(pos, nrm, a, half_sector_deg), a, q) for a in az])
    m = n // 4
    fpos, fnrm = arc_array(m, 0.5, kind="flat")
    w = chebyshev(m, 25.0)
    face_db = np.array([directivity_db(fpos, fnrm, w, steer(fpos, a), a, q) for a in az])
    return {"az": az, "ring_db": ring_db, "face_db": face_db, "radius_wl": radius_wl,
            "ring_ripple_db": float(np.ptp(ring_db)), "face_loss_db": float(face_db.max() - face_db.min())}


# ------------------------------------------------------------------ thinned arrays

def thin_random(n: int, fill: float, rng) -> np.ndarray:
    """Keep each of ``n`` elements with probability ``fill`` (the two ends always kept, so the aperture stays)."""
    keep = rng.random(n) < fill
    keep[0] = keep[-1] = True
    return keep


def thin_density(n: int, fill: float, rng, sll_db: float = 35.0) -> np.ndarray:
    """Density tapering: keep element ``k`` with probability proportional to a Taylor taper, scaled so about
    ``fill`` of them are kept (Willey 1962; Skolnik et al. 1964)."""
    w = taylor(n, sll_db, 6)
    p = np.clip(w / w.mean() * fill, 0, 1)
    keep = rng.random(n) < p
    keep[0] = keep[-1] = True
    return keep


def linear_pattern(x_wl: np.ndarray, amps: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Array factor of elements at ``x_wl`` over ``u = sin(theta)``, normalised to the sum of the amplitudes."""
    return (np.exp(2j * np.pi * np.outer(u, x_wl)) @ amps) / np.sum(amps)


def peak_sidelobe(x_wl, amps, n_u: int = 8001) -> float:
    """Highest sidelobe over all of real space (dB), outside the main lobe's first nulls."""
    u = np.linspace(-1, 1, n_u)
    p = 20 * np.log10(np.abs(linear_pattern(x_wl, amps, u)) + 1e-12)
    return peak_and_sidelobe(u, p, 0.0)[1]


def thinning_statistics(n: int = 100, fills=(0.3, 0.5, 0.7, 0.9), trials: int = 200, seed: int = 1) -> dict:
    """Random and density-tapered thinning of an ``n``-element half-wavelength array: the median and spread of the
    highest sidelobe over ``trials`` arrays at each fill, and the average sidelobe power against
    ``(1 - f) / (f N)``."""
    rng = np.random.default_rng(seed)
    x = (np.arange(n) - (n - 1) / 2) * 0.5
    u = np.linspace(-1, 1, 8001)
    out = {"fills": list(fills), "random": [], "density": [], "average_db": [], "average_theory_db": []}
    for f in fills:
        psl_r, psl_d, avg = [], [], []
        for _ in range(trials):
            k = thin_random(n, f, rng)
            p = np.abs(linear_pattern(x[k], np.ones(k.sum()), u)) ** 2
            pdb = 10 * np.log10(p + 1e-30)
            psl_r.append(peak_and_sidelobe(u, pdb, 0.0)[1])
            side = np.abs(u) > 4.0 / (n * 0.5)                      # well off the main lobe
            avg.append(p[side].mean())
            kd = thin_density(n, f, rng)
            psl_d.append(peak_sidelobe(x[kd], np.ones(kd.sum())))
        out["random"].append((float(np.median(psl_r)), float(np.percentile(psl_r, 10)), float(np.percentile(psl_r, 90))))
        out["density"].append((float(np.median(psl_d)), float(np.percentile(psl_d, 10)), float(np.percentile(psl_d, 90))))
        out["average_db"].append(float(10 * np.log10(np.mean(avg))))
        out["average_theory_db"].append(float(10 * np.log10((1 - f) / (f * n))))
    return out


def book_layouts() -> dict:
    """The four layouts of Chen and Schmiedel's Fig. 7.1: 8 elements at half a wavelength, 8 at a wavelength, 8
    unevenly spaced (gaps of 1, 2, 3 ... half wavelengths from the middle out, an aperture of 13 half wavelengths),
    and 15 at half a wavelength over the same aperture as the 8 at a wavelength."""
    uneven_gaps = np.array([3, 2, 1, 1, 1, 2, 3]) * 0.5                # 13 half-wavelengths in all
    uneven = np.r_[0, np.cumsum(uneven_gaps)]
    return {"8 at lambda/2": (np.arange(8) - 3.5) * 0.5, "8 at lambda": (np.arange(8) - 3.5) * 1.0,
            "8 uneven": uneven - uneven.mean(), "15 at lambda/2": (np.arange(15) - 7) * 0.5}


def linear_directivity_db(x_wl, amps=None, q: float = 1.0) -> float:
    """Directivity (dB) of elements on the x axis looking along +y with ``cos^q`` patterns (``q = 0``: isotropic),
    from the pattern integrated over the whole sphere."""
    amps = np.ones(len(x_wl)) if amps is None else np.asarray(amps, float)
    th = np.linspace(0, np.pi, 1201)                     # from the array axis
    ph = np.linspace(-np.pi, np.pi, 361)                 # round it
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    ux, uy = np.cos(TH), np.sin(TH) * np.cos(PH)
    af = np.abs(np.exp(2j * np.pi * np.multiply.outer(np.cos(th), x_wl)) @ amps) ** 2
    g = (np.clip(uy, 0, None) ** (2 * q)) if q else np.ones_like(uy)
    p = af[:, None] * g
    w = np.sin(TH)
    integ = np.sum(p * w) * (th[1] - th[0]) * (ph[1] - ph[0])
    del ux
    return float(10 * np.log10(4 * np.pi * p.max() / integ))


def linear_pattern_q(x_wl, amps, theta_deg, q: float = 1.0) -> np.ndarray:
    """Pattern in the plane of the array (x-y) at angles from broadside, with ``cos^q`` elements."""
    th = np.radians(theta_deg)
    return linear_pattern(x_wl, amps, np.sin(th)) * np.clip(np.cos(th), 0, None) ** q


# ------------------------------------------------------------------ demos and figures

def run_conformal(plots: bool = True):
    """Flat, convex and concave arcs of 8 patches; a concave arc focusing at its centre; and a ring round a mast
    against four flat faces. Returns (lines, figures, data)."""
    lines = []
    az = np.linspace(-90, 90, 1801)
    rows = []
    for kind in ("flat", "convex", "concave"):
        pos, nrm = arc_array(8, 0.5, 2.5, kind)
        for scan in (0.0, 30.0, 60.0):
            w = taper("chebyshev", 8)
            p = db(far_pattern(pos, nrm, w, steer(pos, scan), az))
            pk, sl = peak_and_sidelobe(az, p, scan)
            bw = float(np.ptp(az[p >= -3]))
            rows.append((kind, scan, pk, sl, bw, directivity_db(pos, nrm, w, steer(pos, scan), scan)))
    lines.append("8 patches half a wavelength apart, Chebyshev 25 dB; arcs of radius 2.5 wavelengths; far field")
    lines.append("  shape     scan   peak     highest sidelobe   beamwidth   directivity (azimuth plane)")
    for kind, scan, pk, sl, bw, d in rows:
        lines.append(f"  {kind:8s} {scan:4.0f}   {pk:+5.1f}    {sl:7.1f} dB        {bw:5.1f} deg    {d:5.2f} dB")
    pos, nrm = arc_array(16, 0.5, 5.0, "concave")
    centre = np.array([0.0, 5.0, 0.0])
    e_eq = near_field_normals(centre[None, :], pos, nrm, np.ones(16), np.zeros(16))[0]
    d = np.linalg.norm(centre - pos, axis=1)
    lines.append(f"\n16 patches on a concave arc of radius 5 wavelengths: every element is {d.min():.3f} to {d.max():.3f}"
                 f" wavelengths from the centre, so equal phases focus there (|E| = {abs(e_eq):.3f}, the sum of "
                 f"magnitudes {np.sum(1 / d):.3f})")
    cov = ring_coverage(64)
    lines.append(f"\nA ring of 64 patches half a wavelength apart round a mast {2 * cov['radius_wl']:.1f} wavelengths "
                 f"across, the facing 120 degrees switched on: directivity {cov['ring_db'].mean():.1f} dB, varying by "
                 f"{cov['ring_ripple_db']:.2f} dB over a quarter turn. Four flat faces of 16 each: "
                 f"{cov['face_db'].max():.1f} dB at broadside, {cov['face_loss_db']:.2f} dB less at 45 degrees, where "
                 "the next face takes over.")
    figs = {}
    if plots:
        figs["conformal"] = figure_conformal(az, cov)
    return lines, figs, {"rows": rows, "coverage": cov}


def figure_conformal(az, cov):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.3))
    for kind, col in (("flat", "0.4"), ("convex", "#1c7ed6"), ("concave", "#e03131")):
        pos, nrm = arc_array(8, 0.5, 2.5, kind)
        ax[0].plot(pos[:, 0], pos[:, 1], "o-", color=col, label=kind)
        ax[0].quiver(pos[:, 0], pos[:, 1], nrm[:, 0], nrm[:, 1], color=col, scale=12, width=0.004)
        p = db(far_pattern(pos, nrm, taper("chebyshev", 8), steer(pos, 60.0), az))
        ax[1].plot(az, p, color=col, label=kind, ls="--" if kind == "concave" else "-")
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("x, wavelengths")
    ax[0].set_ylabel("y, wavelengths")
    ax[0].legend(fontsize=7.5)
    ax[0].set_title("Arcs of radius 2.5 wl, with element normals", fontsize=9, loc="left")
    ax[1].set_ylim(-40, 1)
    ax[1].axvline(60, color="0.6", ls=":")
    ax[1].set_xlabel("azimuth, deg")
    ax[1].set_ylabel("dB")
    ax[1].legend(fontsize=7.5)
    ax[1].set_title("Steered to 60 deg, Chebyshev 25 dB", fontsize=9, loc="left")
    pos, nrm = arc_array(16, 0.5, 5.0, "concave")
    xs = np.linspace(-4, 4, 161)
    ys = np.linspace(1, 12, 221)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    P = np.stack([X, Y, np.zeros_like(X)], axis=-1)
    e = np.abs(near_field_normals(P, pos, nrm, np.ones(16), np.zeros(16)))
    clear = np.min(np.linalg.norm(P[..., None, :] - pos, axis=-1), axis=-1) > 1.0   # leave out the elements' own fields
    e_db = 20 * np.log10(np.maximum(e, 1e-12) / e[clear].max())
    ax[2].imshow(np.where(clear, e_db, np.nan), origin="lower", aspect="auto", extent=[xs[0], xs[-1], ys[0], ys[-1]], vmin=-20, vmax=0,
                 cmap="magma")
    ax[2].plot(pos[:, 0], pos[:, 1], "c.", ms=4)
    ax[2].plot(0, 5, "w+", ms=10)
    ax[2].set_ylim(ys[0], ys[-1])
    ax[2].set_xlabel("x, wavelengths")
    ax[2].set_ylabel("y, wavelengths")
    ax[2].set_title("Concave arc, 16 patches, equal phases: focus at the centre (+)", fontsize=9, loc="left")
    ax[3].plot(cov["az"], cov["ring_db"], color="#1c7ed6", label="ring of 64, facing 120 deg on")
    ax[3].plot(cov["az"], cov["face_db"], color="#e03131", label="one of four flat faces of 16")
    ax[3].set_xlabel("azimuth from a face's broadside, deg")
    ax[3].set_ylabel("directivity in azimuth, dB")
    ax[3].legend(fontsize=7.5)
    ax[3].set_title("Round a mast: a ring keeps its gain, faces lose it", fontsize=9, loc="left")
    fig.tight_layout()
    return fig


def run_thinned(plots: bool = True, trials: int = 200):
    """The book's four layouts, then random and density-tapered thinning of a 100-element array. Returns (lines,
    figures, data)."""
    lines = ["Chen and Schmiedel's layouts (Fig. 7.1), patch elements (cos), uniform amplitudes:",
             "  layout            aperture   highest sidelobe   directivity   (isotropic elements)"]
    lay = book_layouts()
    th = np.linspace(-90, 90, 3601)
    for name, x in lay.items():
        p = 20 * np.log10(np.abs(linear_pattern_q(x, np.ones(len(x)), th)) + 1e-12)
        sl = peak_and_sidelobe(th, p, 0.0)[1]
        lines.append(f"  {name:16s}  {np.ptp(x):5.1f} wl     {sl:7.1f} dB       {linear_directivity_db(x):5.2f} dB"
                     f"      ({linear_directivity_db(x, q=0):5.2f} dB)")
    st = thinning_statistics(trials=trials)
    lines.append(f"\n100 elements half a wavelength apart, thinned at random and by density tapering, {trials} arrays a "
                 "fill (highest sidelobe: median, 10th to 90th percentile):")
    lines.append("  kept   random                       density-tapered               average sidelobe  (1-f)/(f N)")
    for f, r, d, a, t in zip(st["fills"], st["random"], st["density"], st["average_db"], st["average_theory_db"]):
        lines.append(f"  {f:4.0%}   {r[0]:6.1f} dB ({r[1]:6.1f} to {r[2]:6.1f})   {d[0]:6.1f} dB ({d[1]:6.1f} to "
                     f"{d[2]:6.1f})   {a:7.1f} dB        {t:7.1f} dB")
    figs = {}
    if plots:
        figs["thinned"] = figure_thinned(lay, st)
    return lines, figs, st


def figure_thinned(lay, st):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    u = np.linspace(-1, 1, 4001)
    th = np.degrees(np.arcsin(u))
    for (name, x), col in zip(lay.items(), ("0.3", "#e03131", "#f08c00", "#1c7ed6")):
        ax[0].plot(th, 20 * np.log10(np.abs(linear_pattern_q(x, np.ones(len(x)), th)) + 1e-9), color=col, lw=1.1,
                   label=name)
    ax[0].set_ylim(-30, 1)
    ax[0].set_xlabel("angle from broadside, deg")
    ax[0].set_ylabel("dB")
    ax[0].legend(fontsize=7.5)
    ax[0].set_title("The book's four layouts, patch elements", fontsize=9, loc="left")
    rng = np.random.default_rng(3)
    x = (np.arange(100) - 49.5) * 0.5
    for keep, lab, col in ((np.ones(100, bool), "full, uniform", "0.4"), (thin_random(100, 0.5, rng), "half kept at random", "#e03131"),
                           (thin_density(100, 0.5, rng), "half kept, density-tapered", "#1c7ed6")):
        ax[1].plot(th, 20 * np.log10(np.abs(linear_pattern(x[keep], np.ones(keep.sum()), u)) + 1e-9), color=col,
                   lw=0.9, label=lab)
    ax[1].set_ylim(-45, 1)
    ax[1].set_xlabel("angle from broadside, deg")
    ax[1].set_ylabel("dB")
    ax[1].legend(fontsize=7.5)
    ax[1].set_title("100 elements, half of them left in", fontsize=9, loc="left")
    f = np.array(st["fills"]) * 100
    for key, col, lab in (("random", "#e03131", "random"), ("density", "#1c7ed6", "density-tapered")):
        med = np.array([v[0] for v in st[key]])
        lo = np.array([v[1] for v in st[key]])
        hi = np.array([v[2] for v in st[key]])
        ax[2].plot(f, med, "o-", color=col, label=f"highest sidelobe, {lab}")
        ax[2].fill_between(f, lo, hi, color=col, alpha=0.15)
    ax[2].plot(f, st["average_db"], "s--", color="0.4", label="average sidelobe, random")
    ax[2].plot(f, st["average_theory_db"], ":", color="k", label="(1 - f) / (f N)")
    ax[2].set_xlabel("elements kept, %")
    ax[2].set_ylabel("dB")
    ax[2].legend(fontsize=7)
    ax[2].set_title("Sidelobes against fill (10th to 90th percentile shaded)", fontsize=9, loc="left")
    fig.tight_layout()
    return fig
