"""The few special functions the clutter models need, in NumPy alone (the toolbox does not depend on SciPy).

Regularized incomplete gamma by series and continued fraction (Numerical Recipes, section 6.2), its inverse by
bisection on the logarithm, digamma and trigamma/tetragamma by recurrence and asymptotic series, and the modified
Bessel function ``K_nu`` from its integral ``int_0^inf exp(-z cosh t) cosh(nu t) dt``.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np


def gammaln(a: float) -> float:
    return math.lgamma(a)


def _gammainc_scalar(a: float, x: float) -> float:
    """Regularized lower incomplete gamma ``P(a, x)``."""
    if x <= 0:
        return 0.0
    lead = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1:
        term = total = 1.0 / a
        ap = a
        for _ in range(100_000):
            ap += 1
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return min(1.0, total * math.exp(lead))
    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 100_000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return max(0.0, 1.0 - math.exp(lead) * h)


def _gammaincc_scalar(a: float, x: float) -> float:
    """Regularized upper incomplete gamma ``Q(a, x)``, computed directly in the tail so small values keep precision."""
    if x <= 0:
        return 1.0
    if x < a + 1:
        return 1.0 - _gammainc_scalar(a, x)
    lead = a * math.log(x) - x - math.lgamma(a)
    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 100_000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(lead) * h


gammainc = np.vectorize(_gammainc_scalar, otypes=[float])
gammaincc = np.vectorize(_gammaincc_scalar, otypes=[float])


def _invert(f, p: float, a: float) -> float:
    """Solve ``f(a, x) = p`` for ``x > 0`` where ``f`` is monotone in ``x``, by bisection on ``log x``."""
    lo, hi = math.log(1e-300), math.log(max(1e3, 50 * a + 1e3))
    rising = f(a, math.exp(hi)) > f(a, math.exp(lo))
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if (f(a, math.exp(mid)) < p) == rising:
            lo = mid
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


def gammaincinv(a: float, p: float) -> float:
    return _invert(_gammainc_scalar, p, a)


def gammainccinv(a: float, p: float) -> float:
    return _invert(_gammaincc_scalar, p, a)


def _shifted(k: float, order: int):
    """Recurrence: polygamma(order, k) = polygamma(order, k + n) + sum of the shifted terms; returns (k + n, sum)."""
    acc = 0.0
    while k < 10:
        if order == 0:
            acc -= 1 / k
        elif order == 1:
            acc += 1 / k ** 2
        else:
            acc -= 2 / k ** 3
        k += 1
    return k, acc


def digamma(k: float) -> float:
    x, acc = _shifted(float(k), 0)
    x2 = 1 / x ** 2
    return acc + math.log(x) - 0.5 / x - x2 * (1 / 12 - x2 * (1 / 120 - x2 * (1 / 252 - x2 * (1 / 240 - x2 / 132))))


def polygamma(order: int, k: float) -> float:
    """Trigamma (order 1) and tetragamma (order 2) for ``k > 0``."""
    if order == 0:
        return digamma(k)
    x, acc = _shifted(float(k), order)
    if order == 1:
        return acc + 1 / x + 1 / (2 * x ** 2) + 1 / (6 * x ** 3) - 1 / (30 * x ** 5) + 1 / (42 * x ** 7) - 1 / (30 * x ** 9)
    return acc - 1 / x ** 2 - 1 / x ** 3 - 1 / (2 * x ** 4) + 1 / (6 * x ** 6) - 1 / (6 * x ** 8) + 3 / (10 * x ** 10)


def kv(nu: float, z):
    """Modified Bessel function of the second kind, real order ``nu``, for ``z > 0`` (array)."""
    z = np.atleast_1d(np.asarray(z, float))
    out = np.empty_like(z)
    for i, zi in enumerate(z):
        tmax = math.acosh(max(1.0, 750.0 / zi)) + 2.0 if zi < 750 else 2.0
        t = np.linspace(0.0, tmax, 20001)
        y = np.exp(-zi * np.cosh(t) + abs(nu) * t) * 0.5 * (1 + np.exp(-2 * abs(nu) * t))
        out[i] = float(np.sum((y[1:] + y[:-1]) * 0.5 * np.diff(t)))
    return out


def ndtri(p: float) -> float:
    return NormalDist().inv_cdf(p)


def comb(n: int, k):
    return np.array([math.comb(int(n), int(kk)) for kk in np.atleast_1d(k)], float)
