"""Received power as a measurement of range: fixes from signal strength, alone or with bearings.

A receiver that knows how strong a transmitter is can turn the power it receives into a
distance. The model is the log-distance path loss of every propagation textbook:

    P_r = EIRP + G_r - L(d),   L(d) = 20 log10(4 pi d0 f / c) + 10 n log10(d / d0)

free space out to a reference distance ``d0`` (1 km here) and a slope of ``10 n`` dB per decade
beyond it. ``n`` is 2 in free space and 3 to 4 over ground with obstructions. What the model
leaves out (hills, buildings, foliage) is treated as shadowing: a Gaussian error in dB, typically
4 to 12 dB.

The consequences, which the solver's ellipses show directly:

* One power reading gives the range to within a *factor*: ``sigma_d / d = ln(10) / (10 n) x sigma_dB``.
  With 6 dB of shadowing and n = 3 that is 46 % of the range, at any range.
* :class:`RSS` needs the transmitter's power. One reading puts the emitter on a circle round the
  site; with a bearing from the same site (:class:`~ew_toolbox.geoloc.observables.Stacked` with
  ``AOA``) one site alone gives a fix, long along the bearing and narrow across it.
* :class:`DRSS` uses power *differences* between sites, so the unknown transmitter power cancels.
  A difference puts the emitter on a circle of Apollonius (constant ratio of distances).
* :func:`range_band_km` is the one-site answer when the power is only known between bounds.

References: T. S. Rappaport, *Wireless Communications*, 2nd ed., ch. 4 (log-distance model and
log-normal shadowing); N. Patwari et al., "Relative location estimation in wireless sensor
networks," IEEE Trans. Signal Processing 51(8), 2003 (the Cramer-Rao bound for RSS);
D. J. Torrieri, "Statistical theory of passive location systems," IEEE TAES 20(2), 1984.
"""

from __future__ import annotations

import numpy as np

from .geodesy import C

LN10 = float(np.log(10.0))


def watts_to_dbm(p_w) -> float:
    return 10.0 * np.log10(np.asarray(p_w, dtype=float) * 1e3)


def path_loss_db(d_m, f_hz: float, exponent: float = 2.0, d0_m: float = 1000.0):
    """Log-distance path loss: free space to ``d0_m``, then ``10 x exponent`` dB per decade."""
    return 20 * np.log10(4 * np.pi * d0_m * f_hz / C) + 10 * exponent * np.log10(np.asarray(d_m, dtype=float) / d0_m)


def range_from_power_m(p_rx_dbm, f_hz: float, eirp_dbm: float, exponent: float = 3.0, gain_dbi: float = 0.0,
                       d0_m: float = 1000.0):
    """Distance at which the model predicts the received power ``p_rx_dbm``."""
    excess = eirp_dbm + gain_dbi - np.asarray(p_rx_dbm, dtype=float) - 20 * np.log10(4 * np.pi * d0_m * f_hz / C)
    return d0_m * 10 ** (excess / (10 * exponent))


def range_band_km(p_rx_dbm: float, f_hz: float, eirp_dbm_min: float, eirp_dbm_max: float, exponent: float = 3.0,
                  gain_dbi: float = 0.0, sigma_db: float = 0.0, n_sigma: float = 2.0) -> tuple[float, float, float]:
    """(nearest, most likely, farthest) range in km for a transmitter whose power lies between two bounds.

    The most likely range is for the geometric mean of the bounds. ``sigma_db`` of shadowing widens the band
    by ``n_sigma`` standard deviations at each end.
    """
    lo = range_from_power_m(p_rx_dbm + n_sigma * sigma_db, f_hz, eirp_dbm_min, exponent, gain_dbi)
    hi = range_from_power_m(p_rx_dbm - n_sigma * sigma_db, f_hz, eirp_dbm_max, exponent, gain_dbi)
    mid = range_from_power_m(p_rx_dbm, f_hz, (eirp_dbm_min + eirp_dbm_max) / 2, exponent, gain_dbi)
    return float(lo) / 1e3, float(mid) / 1e3, float(hi) / 1e3


def range_sigma_fraction(sigma_db: float, exponent: float) -> float:
    """Standard deviation of a range from one power reading, as a fraction of the range."""
    return LN10 / (10.0 * exponent) * sigma_db


class RSS:
    """Received power (dBm) at each site from an emitter of known radiated power.

    Errors are ``sigma_db`` of shadowing, independent from site to site.
    """

    def __init__(self, sites_ecef, f_hz: float, eirp_dbm: float, sigma_db: float = 6.0, exponent: float = 3.0,
                 gain_dbi: float = 0.0, d0_m: float = 1000.0):
        self.S = np.atleast_2d(np.asarray(sites_ecef, dtype=float))
        self.f, self.eirp, self.sigma_db = float(f_hz), float(eirp_dbm), float(sigma_db)
        self.n, self.gain, self.d0 = float(exponent), float(gain_dbi), float(d0_m)
        self.Linv = np.eye(len(self.S)) / self.sigma_db
        self.angular = np.zeros(len(self.S), bool)

    def power_dbm(self, X):
        X = np.asarray(X, dtype=float)[..., None, :]
        d = np.maximum(np.linalg.norm(X - self.S, axis=-1), 1.0)
        return self.eirp + self.gain - path_loss_db(d, self.f, self.n, self.d0)

    def model(self, X):
        return self.power_dbm(X)

    def measure(self, x, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        return self.model(x) + self.sigma_db * rng.standard_normal(len(self.S))


class DRSS(RSS):
    """Power differences (dB) between each site and site 0: the transmitter's power need not be known.

    Every difference shares site 0's shadowing, so their covariance is ``sigma_db^2 (I + 1 1^T)``.
    """

    def __init__(self, sites_ecef, f_hz: float, sigma_db: float = 6.0, exponent: float = 3.0, d0_m: float = 1000.0):
        super().__init__(sites_ecef, f_hz, 0.0, sigma_db, exponent, 0.0, d0_m)
        m = len(self.S) - 1
        self.cov = self.sigma_db ** 2 * (np.eye(m) + np.ones((m, m)))
        self.Linv = np.linalg.inv(np.linalg.cholesky(self.cov))
        self.angular = np.zeros(m, bool)

    def model(self, X):
        p = self.power_dbm(X)
        return p[..., 1:] - p[..., :1]

    def measure(self, x, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        p = self.power_dbm(x) + self.sigma_db * rng.standard_normal(len(self.S))
        return p[1:] - p[0]
