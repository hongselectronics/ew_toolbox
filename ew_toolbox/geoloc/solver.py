"""One solver for every observable: weighted least squares on the Earth's surface.

Every observable class (:mod:`.observables`) provides a measurement model
``model(X)`` (vectorized over ECEF points), a whitening matrix ``Linv``
(``C = L L^T``, so whitened residuals have unit variance and correlated errors
are handled properly) and an ``angular`` mask for residuals that must wrap.

:func:`locate` runs a coarse grid search (TDOA/FDOA costs can have several
minima, because hyperbolas can cross twice), then Levenberg-Marquardt over the
two surface coordinates: each step moves east/north in the local tangent plane
and drops back onto the ellipsoid at the known height. At the solution
``P = (J^T J)^-1`` is the 2x2 east/north covariance (m^2). The confidence
ellipse scales its axes by ``sqrt(chi2_2(p))``: 2.45 sigma for 95 %, not 2,
because the ellipse is two-dimensional.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geodesy import LocalFrame, ecef2lla, enu_basis, project_to_surface


def chi2_2dof_ppf(p: float) -> float:
    """Quantile of chi-square with 2 degrees of freedom (closed form)."""
    return -2.0 * np.log1p(-p)


def wrap_angle(a):
    """Wrap radians to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def whitened_residual(problem, z, X):
    """Whitened residuals L^-1 (z - h(X)), wrapping angular components; X may be (..., 3)."""
    d = np.asarray(z) - problem.model(X)
    mask = getattr(problem, "angular", None)
    if mask is not None and np.any(mask):
        d = np.where(mask, wrap_angle(d), d)
    return d @ np.asarray(problem.Linv).T


@dataclass
class Fix:
    ecef: np.ndarray
    cov_en: np.ndarray          # 2x2 east/north covariance at the fix, m^2
    chi2: float
    dof: int
    iterations: int

    @property
    def lla(self):
        lat, lon, h = ecef2lla(self.ecef)
        return float(lat), float(lon), float(h)

    def ellipse(self, conf: float = 0.95, npts: int = 120):
        return error_ellipse(self.cov_en, conf, npts)

    def summary(self, conf: float = 0.95):
        """(major semi-axis m, minor semi-axis m, major-axis azimuth deg from north)."""
        return ellipse_axes(self.cov_en, conf)

    def offset_en(self, x):
        """(east, north) metres of ECEF point ``x`` relative to the fix, in the fix's tangent plane."""
        lat, lon, _ = ecef2lla(self.ecef)
        e, n, _ = enu_basis(lat, lon)
        d = np.asarray(x) - self.ecef
        return np.array([d @ e, d @ n])

    def contains(self, x, conf: float = 0.95) -> bool:
        d = self.offset_en(x)
        return bool(d @ np.linalg.solve(self.cov_en, d) <= chi2_2dof_ppf(conf))


def error_ellipse(P, conf: float = 0.95, npts: int = 120):
    """2 x npts ellipse (east, north metres) of the 2-D Gaussian with covariance P."""
    k = np.sqrt(chi2_2dof_ppf(conf))
    w, V = np.linalg.eigh(P)
    t = np.linspace(0, 2 * np.pi, npts)
    return V @ (k * np.sqrt(w)[:, None] * np.stack([np.cos(t), np.sin(t)]))


def ellipse_axes(P, conf: float = 0.95):
    k = np.sqrt(chi2_2dof_ppf(conf))
    w, V = np.linalg.eigh(P)
    return float(k * np.sqrt(w[1])), float(k * np.sqrt(w[0])), float(np.degrees(np.arctan2(V[0, 1], V[1, 1])) % 180)


def surface_lm(resid, x0, h_m: float, iters: int = 40, eps_m: float = 1.0):
    """Levenberg-Marquardt on the surface at height h_m. ``resid(x)`` returns whitened residuals.

    Returns (x_hat ECEF, P_en m^2, chi2, iterations).
    """
    x = project_to_surface(x0, h_m)
    r = resid(x)
    c = float(r @ r)
    lam = 1e-3

    def jac(x, r):
        lat, lon, _ = ecef2lla(x)
        e, n, _ = enu_basis(lat, lon)
        J = np.column_stack([-(resid(project_to_surface(x + eps_m * d, h_m)) - r) / eps_m for d in (e, n)])
        return J, e, n

    it = 0
    for it in range(iters):
        J, e, n = jac(x, r)
        A, g = J.T @ J, J.T @ r
        step = np.zeros(2)
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A)), g)
            xn = project_to_surface(x + step[0] * e + step[1] * n, h_m)
            rn = resid(xn)
            cn = float(rn @ rn)
            if cn < c:
                x, r, c, lam = xn, rn, cn, max(lam / 10, 1e-12)
                break
            lam *= 10
            if lam > 1e12:
                break
        if np.hypot(*step) < 1e-3 or lam > 1e12:
            break
    J, _, _ = jac(x, r)
    return x, np.linalg.inv(J.T @ J), c, it + 1


def grid_search(problem, z, frame: LocalFrame, h_m: float, half_km: float = 80.0, n: int = 161,
                center_km=(0.0, 0.0)):
    """Coarse grid search. Returns (best ECEF point, (grid_km, cost map))."""
    g = np.linspace(-half_km, half_km, n)
    E, N = np.meshgrid(g + center_km[0], g + center_km[1])
    G = frame.ground(E, N, h_m)
    cost = np.sum(whitened_residual(problem, z, G) ** 2, axis=-1)
    i = np.unravel_index(np.argmin(cost), cost.shape)
    return G[i], (g, cost)


def locate(problem, z, frame: LocalFrame, h_m: float | None = None, x0=None, half_km: float = 80.0,
           n_grid: int = 161) -> Fix:
    """Maximum-likelihood surface fix from measurements z. Grid search first unless ``x0`` is given."""
    h = frame.h if h_m is None else h_m
    if x0 is None:
        x0, _ = grid_search(problem, z, frame, h, half_km, n_grid)
    x, P, c2, its = surface_lm(lambda x: whitened_residual(problem, z, x), x0, h)
    return Fix(x, P, c2, len(np.atleast_1d(z)) - 2, its)


def monte_carlo_coverage(problem, x_true, frame: LocalFrame, h_m: float | None = None, trials: int = 400,
                         conf: float = 0.95, assumed=None, rng=None, start_jitter_m: float = 300.0):
    """Fraction of noisy fixes whose ``conf`` ellipse contains the truth, plus the (east, north) errors.

    ``assumed`` is an optional problem with the same model but a different (possibly wrong) covariance,
    used for solving while ``problem`` generates the noise. A 95 % ellipse that is honest covers ~95 %.
    """
    rng = np.random.default_rng() if rng is None else rng
    h = frame.h if h_m is None else h_m
    solver = problem if assumed is None else assumed
    inside, errs = 0, []
    for _ in range(trials):
        z = problem.measure(x_true, rng)
        fix = locate(solver, z, frame, h, x0=x_true + start_jitter_m * rng.standard_normal(3))
        d = fix.offset_en(x_true)
        errs.append(d)
        inside += d @ np.linalg.solve(fix.cov_en, d) <= chi2_2dof_ppf(conf)
    return inside / trials, np.array(errs)


def gdop_map(problem, frame: LocalFrame, h_m: float | None = None, half_km: float = 60.0, n: int = 121,
             conf: float = 0.95, eps_m: float = 1.0):
    """Geometry-only accuracy: the ``conf`` ellipse major semi-axis (m) for an emitter at every grid point.

    P = (J^T C^-1 J)^-1 with no noise and no solving. Uses the frame's ENU axes for the Jacobian.
    """
    h = frame.h if h_m is None else h_m
    g = np.linspace(-half_km, half_km, n)
    E, N = np.meshgrid(g, g)
    G = frame.ground(E, N, h)
    base = problem.model(G)
    Je = (problem.model(G + eps_m * frame.e) - base) / eps_m
    Jn = (problem.model(G + eps_m * frame.n) - base) / eps_m
    mask = getattr(problem, "angular", None)
    if mask is not None and np.any(mask):
        Je, Jn = np.where(mask, wrap_angle(Je * eps_m) / eps_m, Je), np.where(mask, wrap_angle(Jn * eps_m) / eps_m, Jn)
    J = np.einsum("ij,...jk->...ik", np.asarray(problem.Linv), np.stack([Je, Jn], -1))
    P = np.linalg.inv(np.einsum("...ji,...jk->...ik", J, J))
    lam = np.linalg.eigvalsh(P)[..., -1]
    return g, np.sqrt(chi2_2dof_ppf(conf)) * np.sqrt(lam)
