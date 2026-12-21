"""Detecting ships in sea clutter: clutter models, CFAR thresholds, and a double-threshold detector.

* **Sea clutter.** Radar sea clutter at high resolution is spikier than Gaussian noise. Two standard models:
  the **K distribution** (Ward), a compound of exponential speckle with a gamma-distributed local power
  (``shape`` nu: small is spiky, infinite is plain noise), and the **generalized gamma distribution** (GGD) of
  the amplitude, ``p(x) = |v| k^k / (s Gamma(k)) (x/s)^(k v - 1) exp(-k (x/s)^v)``, which contains Rayleigh
  (v = 2, k = 1), Weibull (k = 1) and gamma (v = 1) as special cases. Its parameters come from the sample
  log-cumulants (the method of log-cumulants, MoLC), solved here numerically.
* **Cell-averaging CFAR** (:func:`ca_cfar`): the threshold is ``alpha`` times the mean of ``N`` training cells,
  with ``alpha = N (Pfa^(-1/N) - 1)`` exact for exponential noise. In spiky clutter it raises false alarms well
  above the design; a threshold from the clutter's own distribution (:func:`k_threshold`, :func:`ggd_threshold`)
  restores them.
* **Order-statistic CFAR** (:func:`os_cfar`): the k-th smallest training cell instead of the mean, robust to a
  second target in the training window.
* **Extended double threshold** (:func:`edt_detect`, after Li et al. 2026). A target trace in range-compressed
  data lies along many pulses in one range cell, each too weak to see. The first threshold, set from the fitted
  GGD at a loose ``Pfa1``, keeps the cells that might be target; the second sums, per range cell, how far the
  survivors exceed the first threshold in the GGD's gamma-variable scale, with a threshold that depends on how
  many survived, so the overall false-alarm rate per range cell stays at ``Pfa``. Li et al. use a saddle-point
  approximation for the second threshold; here the sum's distribution is computed by numerical convolution.

References
----------
* K. D. Ward, R. J. A. Tough and S. Watts, *Sea Clutter: Scattering, the K Distribution and Radar Performance*,
  2nd ed., IET, 2013.
* M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014, ch. 7 (CFAR).
* H. Rohling, "Radar CFAR thresholding in clutter and multiple target situations," *IEEE Trans. AES*, 19(4), 1983.
* Z. Li, X. Qiu, C. Song, M. Shang and J. Chong, "An extended double threshold-based detection method for low-SNR
  maritime scene targets in range-compressed spaceborne SAR data," *IEEE Trans. Geosci. Remote Sens.*, vol. 64,
  5212615, 2026.
* J.-M. Nicolas, "Introduction aux statistiques de deuxième espèce," *Traitement du Signal*, 19(3), 2002 (MoLC).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import _special as special

# ---------------------------------------------------------------- clutter


def k_clutter(shape: float, size, mean: float = 1.0, texture_cells: int = 1, rng=None) -> np.ndarray:
    """K-distributed clutter power (intensity): gamma texture of ``shape`` times exponential speckle, mean ``mean``.

    ``shape = inf`` gives plain exponential (Gaussian noise). ``texture_cells`` holds the texture (the local power
    of the sea, set by the swell) constant over that many consecutive cells along the last axis; the speckle
    changes every cell.
    """
    rng = np.random.default_rng(rng)
    speckle = rng.exponential(1.0, size)
    if np.isinf(shape):
        return mean * speckle
    shp = np.atleast_1d(size)
    n = int(shp[-1])
    blocks = -(-n // texture_cells)
    tex = rng.gamma(shape, 1.0 / shape, tuple(shp[:-1]) + (blocks,))
    tex = np.repeat(tex, texture_cells, axis=-1)[..., :n]
    return mean * speckle * tex.reshape(speckle.shape)


def k_pfa(threshold, shape: float, mean: float = 1.0):
    """Probability that K-distributed power exceeds ``threshold``: ``2 / Gamma(nu) (nu t / mu)^(nu/2) K_nu(2 sqrt(nu t / mu))``."""
    t = np.asarray(threshold, float)
    if np.isinf(shape):
        return np.exp(-t / mean)
    z = shape * t / mean
    return 2.0 / math.gamma(shape) * z ** (shape / 2) * special.kv(shape, 2 * np.sqrt(z))


def k_threshold(pfa: float, shape: float, mean: float = 1.0) -> float:
    """Power threshold giving ``pfa`` in K clutter of known shape and mean (bisection in log threshold)."""
    if np.isinf(shape):
        return float(-mean * np.log(pfa))
    lo, hi = np.log(1e-6 * mean), np.log(1e4 * mean / min(shape, 1.0) * -np.log(pfa))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if k_pfa(np.exp(mid), shape, mean) > pfa:
            lo = mid
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi)))


@dataclass(frozen=True)
class GGD:
    """Generalized gamma amplitude distribution: power ``nu`` (sign allowed), shape ``kappa``, scale ``sigma``."""

    nu: float
    kappa: float
    sigma: float

    def sample(self, size, rng=None) -> np.ndarray:
        g = np.random.default_rng(rng).gamma(self.kappa, 1.0, size)
        return self.sigma * (g / self.kappa) ** (1.0 / self.nu)

    def pdf(self, x):
        x = np.asarray(x, float)
        v, k, s = self.nu, self.kappa, self.sigma
        return abs(v) * k ** k / (s * math.gamma(k)) * (x / s) ** (k * v - 1) * np.exp(-k * (x / s) ** v)

    def to_gamma(self, x):
        """The gamma(kappa, 1) variable ``kappa (x / sigma)^nu`` that the amplitude maps to."""
        return self.kappa * (np.asarray(x, float) / self.sigma) ** self.nu

    def sf(self, x):
        """Probability of exceeding amplitude ``x``."""
        u = self.to_gamma(x)
        return special.gammaincc(self.kappa, u) if self.nu > 0 else special.gammainc(self.kappa, u)

    def threshold(self, pfa: float) -> float:
        """Amplitude exceeded with probability ``pfa`` (Li et al., eq. 47)."""
        u = special.gammainccinv(self.kappa, pfa) if self.nu > 0 else special.gammaincinv(self.kappa, pfa)
        return float(self.sigma * (u / self.kappa) ** (1.0 / self.nu))


def ggd_fit(x) -> GGD:
    """Method-of-log-cumulants fit of a GGD to amplitudes ``x``.

    With ``ln x = ln sigma + (ln G - ln kappa) / nu`` and ``G ~ gamma(kappa)``, the log-cumulants are
    ``c2 = psi1(kappa) / nu^2`` and ``c3 = psi2(kappa) / nu^3``; ``c3^2 / c2^3 = psi2^2 / psi1^3`` falls with kappa,
    which is solved by bisection, then ``|nu| = sqrt(psi1 / c2)`` with the sign of ``-c3``, then sigma from ``c1``.
    """
    lx = np.log(np.asarray(x, float).ravel())
    c1 = lx.mean()
    c2 = np.mean((lx - c1) ** 2)
    c3 = np.mean((lx - c1) ** 3)
    target = c3 ** 2 / c2 ** 3

    def ratio(k):
        return special.polygamma(2, k) ** 2 / special.polygamma(1, k) ** 3

    lo, hi = -9.0, 9.0                                   # log10 kappa
    if target <= ratio(10 ** hi):
        kappa = 10 ** hi
    elif target >= ratio(10 ** lo):
        kappa = 10 ** lo
    else:
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if ratio(10 ** mid) > target:
                lo = mid
            else:
                hi = mid
        kappa = 10 ** (0.5 * (lo + hi))
    nu = np.sign(-c3 if c3 != 0 else -1.0) * np.sqrt(special.polygamma(1, kappa) / c2)
    sigma = np.exp(c1 - (special.digamma(kappa) - np.log(kappa)) / nu)
    return GGD(float(nu), float(kappa), float(sigma))


# ---------------------------------------------------------------- CFAR

def ca_alpha(n: int, pfa: float) -> float:
    """Cell-averaging multiplier for ``n`` training cells in exponential noise: ``n (pfa^(-1/n) - 1)``."""
    return float(n * (pfa ** (-1.0 / n) - 1.0))


def _windows(x, guard: int, train: int):
    """Leading and lagging training cells around every cell of a 1-D power profile: (cells, 2 train)."""
    x = np.asarray(x, float)
    n = len(x)
    pad = guard + train
    xp = np.pad(x, pad, mode="wrap")
    idx = np.arange(n)[:, None] + pad
    lead = idx - guard - 1 - np.arange(train)[None, :]
    lag = idx + guard + 1 + np.arange(train)[None, :]
    return xp[np.concatenate([lead, lag], axis=1)]


def ca_cfar(x, guard: int = 2, train: int = 16, pfa: float = 1e-4):
    """Cell-averaging CFAR on a power profile: (detections, thresholds). Wraps around at the ends."""
    w = _windows(x, guard, train)
    thr = ca_alpha(w.shape[1], pfa) * w.mean(axis=1)
    return np.asarray(x) > thr, thr


def os_alpha(n: int, k: int, pfa: float) -> float:
    """Order-statistic multiplier for exponential noise: solves ``prod_{i=0}^{k-1} (n - i) / (n - i + alpha) = pfa``."""
    lo, hi = 0.0, 1e6
    for _ in range(200):
        a = 0.5 * (lo + hi)
        p = np.prod([(n - i) / (n - i + a) for i in range(k)])
        if p > pfa:
            lo = a
        else:
            hi = a
    return 0.5 * (lo + hi)


def os_cfar(x, guard: int = 2, train: int = 16, pfa: float = 1e-4, k: int | None = None):
    """Order-statistic CFAR: threshold from the ``k``-th smallest training cell (default 3/4 of them)."""
    w = _windows(x, guard, train)
    n = w.shape[1]
    k = int(round(0.75 * n)) if k is None else k
    thr = os_alpha(n, k, pfa) * np.sort(w, axis=1)[:, k - 1]
    return np.asarray(x) > thr, thr


def binary_pfa(p: float, m: int, n: int) -> float:
    """Probability that at least ``m`` of ``n`` independent cells cross a threshold each crosses with ``p``."""
    k = np.arange(m, n + 1)
    return float(np.sum(special.comb(n, k) * p ** k * (1 - p) ** (n - k)))


# ---------------------------------------------------------------- extended double threshold

def _excess_pdf(kappa: float, u1: float, du: float, umax: float) -> np.ndarray:
    """Density, on a grid of step ``du`` from 0, of ``U - u1`` for ``U ~ gamma(kappa)`` given ``U > u1``."""
    u = np.arange(0.0, umax, du) + u1
    logp = (kappa - 1) * np.log(np.maximum(u, 1e-300)) - u - special.gammaln(kappa)
    p = np.exp(logp) / special.gammaincc(kappa, u1)
    return p * du


@dataclass
class EDT:
    """Thresholds of an extended double-threshold detector for one fitted clutter model and window length ``L``."""

    clutter: GGD
    L: int
    pfa1: float
    pfa: float
    t1: float                    # first threshold, amplitude
    u1: float                    # the same in the gamma variable
    t2: np.ndarray               # second threshold for each count 1..L (in summed gamma-variable excess)

    @classmethod
    def design(cls, clutter: GGD, L: int, pfa: float = 1e-6, pfa1: float = 5e-3, du: float | None = None) -> "EDT":
        """Thresholds for an overall false-alarm probability ``pfa`` per range cell (ν > 0 clutter).

        Given ``n`` survivors, the sum of their excesses is the ``n``-fold convolution of one excess's density; the
        second threshold for ``n`` is where its tail equals ``pfa / (1 - (1 - pfa1)^L)``.
        """
        if clutter.nu <= 0:
            raise ValueError("the double threshold is built here for nu > 0 clutter")
        t1 = clutter.threshold(pfa1)
        u1 = float(clutter.to_gamma(t1))
        cond = pfa / (1 - (1 - pfa1) ** L)
        if cond >= 1:
            raise ValueError("pfa too large for this pfa1 and L")
        scale = max(1.0, clutter.kappa)
        du = scale / 400 if du is None else du
        umax = 40.0 * scale
        one = _excess_pdf(clutter.kappa, u1, du, umax)
        nfft = 1 << int(np.ceil(np.log2(2 * len(one) * min(L, 64) + 1)))
        f1 = np.fft.rfft(one, nfft)
        t2 = np.full(L, np.inf)
        f = np.ones_like(f1)
        for n in range(1, L + 1):
            f = f * f1
            dens = np.clip(np.fft.irfft(f, nfft), 0, None)
            tail = np.cumsum(dens[::-1])[::-1]
            tail = tail / tail[0]
            above = np.where(tail <= cond)[0]
            t2[n - 1] = above[0] * du if above.size else np.inf
            if n >= 64:                          # past 64 survivors, a Gaussian approximation of the sum
                m1 = np.sum(np.arange(len(one)) * du * one) / one.sum()
                m2 = np.sum((np.arange(len(one)) * du) ** 2 * one) / one.sum() - m1 ** 2
                z = special.ndtri(1 - cond)
                for nn in range(n + 1, L + 1):
                    t2[nn - 1] = nn * m1 + z * np.sqrt(nn * m2)
                break
        return cls(clutter, L, pfa1, pfa, t1, u1, t2)

    def statistic(self, amplitudes):
        """Per range cell (columns of an ``(L, K)`` window): the count of survivors and their summed excess."""
        a = np.asarray(amplitudes, float)
        u = self.clutter.to_gamma(a)
        keep = u > self.u1
        return keep.sum(axis=0), np.where(keep, u - self.u1, 0.0).sum(axis=0)

    def detect(self, amplitudes):
        """True for each range cell (column) where the second threshold is crossed."""
        n, s = self.statistic(amplitudes)
        t = np.where(n > 0, self.t2[np.maximum(n, 1) - 1], np.inf)
        return s > t


def edt_detect(amplitudes, pfa: float = 1e-6, pfa1: float = 5e-3, clutter: GGD | None = None):
    """Fit the clutter (unless given), design the double threshold for the window's ``L`` rows, and detect."""
    a = np.asarray(amplitudes, float)
    g = ggd_fit(a) if clutter is None else clutter
    d = EDT.design(g, a.shape[0], pfa, pfa1)
    return d.detect(a), d
