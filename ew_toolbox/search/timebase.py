"""Timestamps that do not drift: double-double arithmetic.

A float64 holds about 15.9 significant digits. At 1.8e9 s since the epoch its step is
about 0.24 us, so at 1 GS/s neighbouring samples cannot be told apart, and accumulating
``t += 1/fs`` adds a rounding error every step. A double-double keeps a number as an
unevaluated sum hi + lo of two float64s, which roughly doubles the precision.
"""

from __future__ import annotations


def two_sum(a: float, b: float) -> tuple[float, float]:
    """a + b as (rounded sum, exact rounding error), Knuth's error-free transformation."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def dd_add(hi: float, lo: float, b: float) -> tuple[float, float]:
    """Add a float64 to the double-double (hi, lo)."""
    s, e = two_sum(hi, b)
    return two_sum(s, e + lo)


class SampleClock:
    """Absolute time of sample n as a double-double: t0 + n / fs without accumulated error."""

    def __init__(self, t0: float, fs: float):
        self.t0, self.fs = float(t0), float(fs)

    def time(self, n: int) -> tuple[float, float]:
        whole, rem = divmod(int(n), int(self.fs)) if self.fs == int(self.fs) else (0, int(n))
        return dd_add(*two_sum(self.t0, float(whole)), rem / self.fs)

    def offset(self, n: int) -> float:
        """Seconds since t0, recovered from the double-double (exact to float64 precision of the offset)."""
        hi, lo = self.time(n)
        return (hi - self.t0) + lo
