"""Air-to-ground and UAV links: line of sight over built-up ground, coverage, links over the sea, and jamming a
UAV's control link.

* **Line of sight over buildings**, :func:`los_probability_geometric`. Recommendation ITU-R P.1410 describes a
  built-up area by three numbers: ``alpha``, the fraction of land covered by buildings; ``beta``, buildings per
  square kilometre; and ``gamma``, the scale of their Rayleigh-distributed heights. A ray from a UAV at height
  ``h`` to a ground terminal ``r`` away crosses about ``r sqrt(alpha beta)`` buildings, and clears each one with
  probability ``1 - exp(-h_n^2 / (2 gamma^2))`` at the ray's height ``h_n`` above it. Al-Hourani et al. (2014)
  fitted this with a sigmoid in the elevation angle, ``1 / (1 + a exp(-b (theta - a)))`` (theta in degrees);
  :func:`fit_sigmoid` refits it here, and the urban fit lands near their published (9.61, 0.16).
* **Mean path loss**, :func:`mean_path_loss_db`: free space plus an excess loss of ``eta_los`` dB in line of
  sight and ``eta_nlos`` without, weighted by the probability of each. The excess depends on the elevation
  angle alone, so the elevation that maximises the covered radius for any loss budget is a property of the
  environment (:func:`optimal_elevation_deg`), and the best altitude scales with the radius it buys.
* **Over the sea**, :func:`sea_loss_db`: an aircraft and a ground or ship station over a curved, rough sea, using
  :mod:`ew_toolbox.sea` (two rays, diffraction past the horizon, an optional evaporation duct), and
  :func:`specular_delay_s`, the delay of the sea reflection behind the direct ray.
* **Jamming a control link**, :func:`js_db`: a ground jammer and the ground control station both reach a UAV
  through the same elevation-dependent loss, so the jammer-to-signal ratio at the UAV depends on where it flies.

References
----------
* Recommendation ITU-R P.1410, *Propagation data and prediction methods required for the design of terrestrial
  broadband radio access systems*: the statistical building model.
* A. Al-Hourani, S. Kandeepan and S. Lardner, "Optimal LAP altitude for maximum coverage," *IEEE Wireless Commun.
  Lett.*, 3(6), 569-572, 2014.
* Y. S. Meng and Y. H. Lee, "Measurements and characterizations of air-to-ground channel over sea surface at
  C-band with low airborne altitudes," *IEEE Trans. Veh. Technol.*, 60(4), 1943-1948, 2011.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..sea import rays

C = 299_792_458.0


@dataclass(frozen=True)
class Environment:
    """A built-up area in ITU-R P.1410 terms, and the excess losses of a link in and out of line of sight (dB)."""

    name: str
    alpha: float            # fraction of land covered by buildings
    beta: float             # buildings per km^2
    gamma: float            # Rayleigh scale of building heights (m)
    eta_los: float = 1.0
    eta_nlos: float = 20.0


ENVIRONMENTS = {
    "suburban": Environment("suburban", 0.1, 750.0, 8.0),
    "urban": Environment("urban", 0.3, 500.0, 15.0),
    "dense urban": Environment("dense urban", 0.5, 300.0, 20.0),
    "high-rise urban": Environment("high-rise urban", 0.5, 300.0, 50.0),
}
"""ITU-R P.1410's four standard areas. The excess losses default to Al-Hourani's urban pair (1 and 20 dB) for all;
set your own for other areas."""

PUBLISHED_URBAN_SIGMOID = (9.61, 0.16)


def _env(env) -> Environment:
    return ENVIRONMENTS[env] if isinstance(env, str) else env


def los_probability_geometric(h_m, r_m, env="urban", h_ground_m: float = 1.5):
    """Probability of a clear line of sight from height ``h_m`` to a terminal at ``h_ground_m`` a ground range
    ``r_m`` away, from the P.1410 building statistics. Broadcasts over ``h_m`` and ``r_m``.

    The number of buildings crossed is ``floor(r sqrt(alpha beta) / 1000)``; each is cleared if its Rayleigh height
    is below the ray's height over it, taken at the middle of each building's slot along the path.
    """
    e = _env(env)
    h, r = np.broadcast_arrays(np.asarray(h_m, float), np.asarray(r_m, float))
    n = np.floor(r * np.sqrt(e.alpha * e.beta) / 1000.0).astype(int)
    out = np.ones(h.shape)
    nmax = int(n.max()) if n.size else 0
    for i in range(nmax):
        active = i < n
        frac = (i + 0.5) / np.maximum(n, 1)
        hi = h - frac * (h - h_ground_m)
        clear = 1 - np.exp(-np.maximum(hi, 0) ** 2 / (2 * e.gamma ** 2))
        out = np.where(active, out * clear, out)
    return out


def sigmoid(theta_deg, a: float, b: float):
    """Al-Hourani's line-of-sight probability, ``1 / (1 + a exp(-b (theta - a)))``, theta in degrees."""
    return 1.0 / (1.0 + a * np.exp(-b * (np.asarray(theta_deg, float) - a)))


def los_curve(env="urban", h_m: float = 1000.0, theta_deg=None, h_ground_m: float = 1.5):
    """The geometric line-of-sight probability against elevation angle, from a platform at ``h_m``."""
    th = np.linspace(1.0, 89.0, 177) if theta_deg is None else np.asarray(theta_deg, float)
    r = (h_m - h_ground_m) / np.tan(np.radians(th))
    return th, los_probability_geometric(h_m, r, env, h_ground_m)


def fit_sigmoid(env="urban", h_m: float = 1000.0) -> tuple[float, float]:
    """Least-squares fit of :func:`sigmoid` to :func:`los_curve` (a grid search refined twice)."""
    th, p = los_curve(env, h_m)
    a_grid, b_grid = np.linspace(1, 40, 157), np.linspace(0.02, 1.0, 197)
    best = (np.inf, 0, 0)
    for _ in range(3):
        for a in a_grid:
            err = np.sum((sigmoid(th[:, None], a, b_grid[None, :]) - p[:, None]) ** 2, axis=0)
            j = int(np.argmin(err))
            if err[j] < best[0]:
                best = (float(err[j]), float(a), float(b_grid[j]))
        _, a0, b0 = best
        da, db = (a_grid[1] - a_grid[0]) * 2, (b_grid[1] - b_grid[0]) * 2
        a_grid = np.linspace(max(a0 - da, 0.1), a0 + da, 81)
        b_grid = np.linspace(max(b0 - db, 1e-3), b0 + db, 81)
    return best[1], best[2]


def fspl_db(d_m, freq_hz):
    """Free-space loss between isotropic antennas (dB)."""
    return 20 * np.log10(4 * np.pi * np.maximum(np.asarray(d_m, float), 1e-3) * freq_hz / C)


def mean_path_loss_db(h_m, r_m, freq_hz, env="urban", ab=None):
    """Al-Hourani's mean loss: free space plus ``P_los eta_los + (1 - P_los) eta_nlos``.

    ``ab`` is the sigmoid's (a, b); by default it is fitted to the environment's P.1410 statistics.
    """
    e = _env(env)
    a, b = fit_sigmoid(e) if ab is None else ab
    h, r = np.broadcast_arrays(np.asarray(h_m, float), np.asarray(r_m, float))
    th = np.degrees(np.arctan2(h, r))
    p = sigmoid(th, a, b)
    return fspl_db(np.hypot(h, r), freq_hz) + p * e.eta_los + (1 - p) * e.eta_nlos


def coverage_radius_m(h_m, max_loss_db: float, freq_hz: float, env="urban", ab=None, r_max_m: float = 200e3):
    """Ground radius within which the mean loss stays under ``max_loss_db`` for a platform at ``h_m`` (0 if none).

    The loss grows with range at a fixed height, so the edge is found by bisection on each height.
    """
    e = _env(env)
    ab = fit_sigmoid(e) if ab is None else ab
    hs = np.atleast_1d(np.asarray(h_m, float))
    out = np.zeros(hs.shape)
    for i, h in enumerate(hs):
        if mean_path_loss_db(h, 0.0, freq_hz, e, ab) > max_loss_db:
            continue
        lo, hi = 0.0, r_max_m
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if mean_path_loss_db(h, mid, freq_hz, e, ab) <= max_loss_db:
                lo = mid
            else:
                hi = mid
        out[i] = lo
    return out if np.ndim(h_m) else float(out[0])


def optimal_elevation_deg(env="urban", ab=None) -> float:
    """Elevation angle at the edge of the largest coverage disc, the same for every loss budget.

    At angle ``theta`` the allowed slant range is ``10^((L - C - eta(theta)) / 20)`` and the ground radius that range
    times ``cos theta``; maximising ``cos(theta) 10^(-eta(theta) / 20)`` gives the angle.
    """
    e = _env(env)
    a, b = fit_sigmoid(e) if ab is None else ab
    th = np.linspace(0.5, 89.5, 17801)
    p = sigmoid(th, a, b)
    eta = p * e.eta_los + (1 - p) * e.eta_nlos
    return float(th[np.argmax(np.cos(np.radians(th)) * 10 ** (-eta / 20))])


def optimal_altitude_m(max_loss_db: float, freq_hz: float, env="urban", ab=None) -> tuple[float, float]:
    """(altitude, radius) of the largest coverage disc for a loss budget, both in metres."""
    e = _env(env)
    ab = fit_sigmoid(e) if ab is None else ab
    th = np.radians(optimal_elevation_deg(e, ab))
    p = sigmoid(np.degrees(th), *ab)
    eta = p * e.eta_los + (1 - p) * e.eta_nlos
    d = 10 ** ((max_loss_db - eta - fspl_db(1.0, freq_hz)) / 20)
    return float(d * np.sin(th)), float(d * np.cos(th))


# ---------------------------------------------------------------- over the sea

def sea_loss_db(d_m, altitude_m: float, station_m: float, freq_hz: float, pol: str = "V", wind_ms: float = 2.1,
                duct_m: float = 0.0):
    """Basic transmission loss (dB) from an aircraft at ``altitude_m`` to a station ``station_m`` above the sea,
    ``d_m`` away over a curved, rough sea (two rays inside the horizon, smooth-earth diffraction past it)."""
    path = rays.SeaPath(freq_hz, altitude_m, station_m, pol=pol, wind_ms=wind_ms, duct_m=duct_m)
    return rays.path_loss_db(path, d_m)


def specular_delay_s(d_m, altitude_m: float, station_m: float, k_factor: float = 4.0 / 3.0):
    """Delay of the sea-reflected ray behind the direct one (s); NaN past the horizon. Flat-Earth limit
    ``2 h1 h2 / (c d)``."""
    g = rays.geometry(d_m, altitude_m, station_m, k_factor)
    return g.delta / C


def horizon_m(altitude_m, station_m, k_factor: float = 4.0 / 3.0):
    """Radio horizon between the two heights over a smooth Earth of radius ``k a`` (m)."""
    return rays.horizon_m(altitude_m, station_m, k_factor)


# ---------------------------------------------------------------- jamming the control link

@dataclass
class ControlLink:
    """A UAV's uplink: control station and jammer on the ground, powers and antenna gains toward the UAV (dBW, dBi).

    ``required_db`` is the signal-to-jamming ratio the link needs; the UAV loses control where J/S exceeds
    ``-required_db``. ``spread_db`` is any processing gain (frequency hopping or spreading) the jammer cannot
    match, which is subtracted from J/S.
    """

    gcs_xy_m: tuple = (0.0, 0.0)
    jammer_xy_m: tuple = (15e3, 0.0)
    gcs_eirp_dbw: float = 10.0
    jammer_eirp_dbw: float = 20.0
    freq_hz: float = 2.4e9
    required_db: float = 10.0
    spread_db: float = 0.0
    env: str = "suburban"


def js_db(link: ControlLink, x_m, y_m, h_m, ab=None):
    """Jammer-to-signal ratio (dB) at a UAV at ``(x, y, h)``, each path with :func:`mean_path_loss_db`."""
    ab = fit_sigmoid(link.env) if ab is None else ab
    x, y, h = np.broadcast_arrays(np.asarray(x_m, float), np.asarray(y_m, float), np.asarray(h_m, float))
    rs = np.hypot(x - link.gcs_xy_m[0], y - link.gcs_xy_m[1])
    rj = np.hypot(x - link.jammer_xy_m[0], y - link.jammer_xy_m[1])
    ls = mean_path_loss_db(h, rs, link.freq_hz, link.env, ab)
    lj = mean_path_loss_db(h, rj, link.freq_hz, link.env, ab)
    return (link.jammer_eirp_dbw - lj) - (link.gcs_eirp_dbw - ls) - link.spread_db


def denied(link: ControlLink, x_m, y_m, h_m, ab=None):
    """True where the jammer takes the UAV's control link: J/S above ``-required_db``."""
    return js_db(link, x_m, y_m, h_m, ab) > -link.required_db


def free_space_denial_circle(link: ControlLink) -> tuple[np.ndarray, float]:
    """Where J/S equals the threshold with free-space loss on both paths (ignoring height): an Apollonius circle.
    Returns (centre xy, radius) in metres; the link holds inside it, around the control station."""
    k = 10 ** ((link.jammer_eirp_dbw - link.gcs_eirp_dbw - link.spread_db + link.required_db) / 20)  # rj / rs on the edge
    g, j = np.asarray(link.gcs_xy_m, float), np.asarray(link.jammer_xy_m, float)
    # |p - j| = k |p - g|  ->  circle with centre (k^2 g - j) / (k^2 - 1), radius k |g - j| / |k^2 - 1|
    centre = (k ** 2 * g - j) / (k ** 2 - 1)
    radius = k * np.linalg.norm(g - j) / abs(k ** 2 - 1)
    return centre, float(radius)
