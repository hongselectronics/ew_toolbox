"""Modified refractivity profiles over the sea: standard air, evaporation ducts and surface ducts.

Radio waves bend toward denser air. In the parabolic-equation picture the curvature of the Earth
and the bending are folded into one number, the modified refractivity ``M(z) = N(z) + 0.157 z``
(``z`` in m). Where ``M`` falls with height the air bends rays down faster than the Earth curves away
beneath them, and the layer traps energy: a duct.

* :func:`standard` is the standard atmosphere, ``dM/dz = 0.118`` M-units per m, the same bending as
  an Earth of 4/3 its radius.
* :func:`evaporation` is the log-linear profile of Paulus and Jeske for an evaporation duct of height
  ``delta`` over the sea: ``M(z) = M0 + 0.125 (z - delta ln((z + z0) / z0))`` with roughness length
  ``z0 = 1.5e-4`` m. ``M`` is lowest at ``z = delta``, the duct height. Over open ocean ``delta`` is about
  10 to 15 m on average and often 20 to 40 m in the tropics.
* :func:`surface_duct` is a trilinear profile for a duct made by a trapping layer aloft, such as warm
  dry air sliding over a cool sea.
* :func:`trapped_cutoff_hz` estimates the lowest frequency a duct traps, from the rule of thumb
  ``lambda_max ~ 2.5 d sqrt(dM 1e-6)`` for a duct ``d`` m deep with an ``M`` deficit ``dM``. Below it the
  energy leaks out; :mod:`.pe` shows the transition directly.

References: R. A. Paulus, "Practical application of an evaporation duct model", Radio Science 20(4),
1985; M. Levy, *Parabolic Equation Methods for Electromagnetic Wave Propagation*, IET, 2000;
Recommendation ITU-R P.453 (radio refractive index).
"""

from __future__ import annotations

import numpy as np

STANDARD_GRADIENT = 0.118      # M-units per m: N falls 39 per km and the Earth adds 157
Z0_M = 1.5e-4                   # aerodynamic roughness length of the sea used in the evaporation profile


def standard(z_m, m0: float = 330.0):
    """Standard atmosphere: ``M = M0 + 0.118 z``."""
    return m0 + STANDARD_GRADIENT * np.asarray(z_m, dtype=float)


def evaporation(z_m, duct_m: float, m0: float = 330.0):
    """Evaporation duct of height ``duct_m`` (Paulus-Jeske log-linear profile); a standard atmosphere
    above about twice the duct height takes over smoothly because the log term flattens."""
    z = np.maximum(np.asarray(z_m, dtype=float), 0.0)
    if duct_m <= 0:
        return standard(z, m0)
    return m0 + 0.125 * (z - duct_m * np.log((z + Z0_M) / Z0_M))


def surface_duct(z_m, top_m: float = 150.0, thickness_m: float = 50.0, deficit: float = 40.0, m0: float = 330.0):
    """Trilinear surface-based duct: standard air up to ``top_m - thickness_m``, a trapping layer in
    which ``M`` falls by ``deficit`` over ``thickness_m``, then standard air again."""
    z = np.asarray(z_m, dtype=float)
    base = top_m - thickness_m
    m_base = m0 + STANDARD_GRADIENT * base
    m_top = m_base - deficit
    return np.where(z < base, m0 + STANDARD_GRADIENT * z,
                    np.where(z < top_m, m_base - deficit * (z - base) / thickness_m,
                             m_top + STANDARD_GRADIENT * (z - top_m)))


def duct_deficit(profile, zmax_m: float = 300.0) -> tuple[float, float]:
    """Depth of the duct a profile makes: ``(thickness_m, deficit)``.

    The trapping region runs from the sea up to where ``M`` climbs back to its surface value ``M(0)``
    after its minimum; the deficit is ``M(0) - min M``. ``(0, 0)`` if ``M`` never falls below ``M(0)``.
    """
    z = np.linspace(0.0, zmax_m, 6001)
    m = profile(z)
    i = int(np.argmin(m))
    deficit = float(m[0] - m[i])
    if deficit <= 0:
        return 0.0, 0.0
    above = np.nonzero(m[i:] >= m[0])[0]
    top = float(z[i + above[0]]) if above.size else zmax_m
    return top, deficit


def trapped_cutoff_hz(profile, zmax_m: float = 300.0) -> float:
    """Lowest frequency the duct traps, from ``lambda_max ~ 2.5 d sqrt(dM 1e-6)`` (inf if no duct).

    For an evaporation duct ``d`` is taken as the duct height (the trapping layer reaches down to the
    sea) and ``dM`` as the deficit from the surface to the minimum. An estimate, good to a factor of
    order one; :func:`ew_toolbox.sea.pe.solve` shows the leak directly.
    """
    top, deficit = duct_deficit(profile, zmax_m)
    if deficit <= 0:
        return float("inf")
    z = np.linspace(0.0, zmax_m, 6001)
    thickness = float(z[int(np.argmin(profile(z)))])
    lam = 2.5 * thickness * np.sqrt(deficit * 1e-6)
    return 299_792_458.0 / lam
