"""Measurement models for TDOA, TDOA+FDOA from moving platforms, and AOA.

| Observable | Measures | One measurement constrains the emitter to |
|---|---|---|
| TDOA | difference in range between two receivers | a hyperbola on the ground (isochron) |
| FDOA | difference in range rate (receivers must move) | an isodop curve |
| AOA | bearing from one receiver | a line of bearing |

Each class exposes ``model(X)`` (vectorized over ECEF points, shape (..., 3) -> (..., M)),
``Linv`` (whitening matrix), ``angular`` (mask of residuals that wrap) and
``measure(x_true, rng)`` (a noisy measurement vector), which is all
:func:`.solver.locate` needs.

References: D. J. Torrieri, "Statistical theory of passive location systems,"
IEEE TAES 20(2), 1984; K. C. Ho and Y. T. Chan, "Geolocation of a known
altitude object from TDOA and FDOA measurements," IEEE TAES 33(3), 1997.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geodesy import C, LocalFrame, ecef2lla, enu_basis, project_to_surface


class TDOA:
    """Time differences against receiver 0 from synchronized receivers with TOA error ``sigma_toa_s``.

    The differences share receiver 0's error, so they are correlated:
    C = sigma^2 (I + 1 1^T). ``correlated=False`` uses the (wrong) independent
    covariance sigma^2 I, which gives an overconfident ellipse. ``cov`` supplies
    a full covariance instead.
    """

    def __init__(self, receivers_ecef, sigma_toa_s: float, correlated: bool = True, cov=None):
        self.S = np.atleast_2d(np.asarray(receivers_ecef, dtype=float))
        self.sigma = float(sigma_toa_s)
        m = len(self.S) - 1
        if cov is not None:  # a full TDOA covariance (s^2), e.g. from averaging different pulse counts per pair
            self.cov = np.asarray(cov, dtype=float).reshape(m, m)
        else:
            self.cov = self.sigma ** 2 * (np.eye(m) + (np.ones((m, m)) if correlated else 0.0))
        self.Linv = np.linalg.inv(np.linalg.cholesky(self.cov))
        self.angular = np.zeros(m, bool)

    def model(self, X):
        R = np.linalg.norm(np.asarray(X, dtype=float)[..., None, :] - self.S, axis=-1)
        return (R[..., 1:] - R[..., :1]) / C

    def measure(self, x, rng=None, bias_s=None):
        """Noisy TDOAs; ``bias_s`` (per receiver) adds clock biases, which are not noise."""
        rng = np.random.default_rng() if rng is None else rng
        toa = np.linalg.norm(np.asarray(x) - self.S, axis=-1) / C + self.sigma * rng.standard_normal(len(self.S))
        if bias_s is not None:
            toa = toa + np.asarray(bias_s, dtype=float)
        return toa[1:] - toa[0]


@dataclass
class LinearTrack:
    """A platform flying a straight line at constant height in a local frame (start and velocity in ENU)."""

    frame: LocalFrame
    start_en_m: tuple
    velocity_en_ms: tuple
    h_m: float

    def state(self, t: float):
        p = np.asarray(self.start_en_m, float) + np.asarray(self.velocity_en_ms, float) * t
        pos = project_to_surface(self.frame.enu2ecef(p[0], p[1]), self.h_m)
        vel = self.velocity_en_ms[0] * self.frame.e + self.velocity_en_ms[1] * self.frame.n
        return pos, vel


class TDOAFDOA:
    """TDOA and FDOA between moving platforms (all against platform 0) over a list of snapshot times.

    FDOA_i = -(f0 / c) (rdot_i - rdot_0), rdot_i = v_i . (s_i - x) / |s_i - x|.
    """

    def __init__(self, platforms, f0_hz: float, times_s, sigma_tdoa_s: float, sigma_fdoa_hz: float):
        self.platforms = list(platforms)
        self.f0 = float(f0_hz)
        self.times = [float(t) for t in np.atleast_1d(times_s)]
        self.sig = np.array([sigma_tdoa_s, sigma_fdoa_hz], float)
        k = (len(self.platforms) - 1) * len(self.times)
        self.Linv = np.diag(1.0 / np.tile(np.repeat(self.sig, len(self.platforms) - 1), len(self.times)))
        self.angular = np.zeros(2 * k, bool)

    def snapshot(self, X, t: float):
        X = np.asarray(X, dtype=float)
        states = [p.state(t) for p in self.platforms]
        r, rd = [], []
        for s, v in states:
            d = s - X
            rr = np.linalg.norm(d, axis=-1)
            r.append(rr)
            rd.append(np.sum(d * v, -1) / rr)
        tdoa = [(r[i] - r[0]) / C for i in range(1, len(r))]
        fdoa = [-self.f0 / C * (rd[i] - rd[0]) for i in range(1, len(r))]
        return np.stack(tdoa + fdoa, -1)

    def model(self, X):
        return np.concatenate([self.snapshot(X, t) for t in self.times], -1)

    def measure(self, x, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        clean = self.model(x)
        return clean + rng.standard_normal(clean.shape) / np.diag(self.Linv)

    def doppler_hz(self, x, t: float = 0.0):
        """Received Doppler at each platform, -(f0/c) * range rate, for signal simulation."""
        out = []
        for s, v in (p.state(t) for p in self.platforms):
            d = s - np.asarray(x)
            out.append(-self.f0 / C * (v @ d) / np.linalg.norm(d))
        return np.array(out)


class AOA:
    """Bearings (azimuth from north, clockwise, radians) from direction-finding sites, error ``sigma_rad``.

    Angles wrap: a measured 359 deg against a predicted 1 deg is a 2 deg residual, not 358.
    """

    def __init__(self, sites_ecef, sigma_rad: float):
        self.S = np.atleast_2d(np.asarray(sites_ecef, dtype=float))
        self.sigma = float(sigma_rad)
        self.Linv = np.eye(len(self.S)) / self.sigma
        self.angular = np.ones(len(self.S), bool)
        self._bases = []
        for s in self.S:
            lat, lon, _ = ecef2lla(s)
            e, n, _ = enu_basis(lat, lon)
            self._bases.append((e, n))

    def model(self, X):
        X = np.asarray(X, dtype=float)
        return np.stack([np.arctan2((X - s) @ e, (X - s) @ n) for s, (e, n) in zip(self.S, self._bases)], -1)

    def measure(self, x, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        return self.model(x) + self.sigma * rng.standard_normal(len(self.S))
