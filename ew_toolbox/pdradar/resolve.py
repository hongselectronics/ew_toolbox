"""Resolving range and Doppler ambiguities from several PRFs.

In one PRF a detection's true range is ``apparent + k * Ru`` for some whole number ``k``, and its true closing
speed is ``apparent + j * blind speed``. Each PRF has a different ``Ru`` and blind speed, so the true value is the
one candidate that most PRFs agree on.

* :func:`crt`: the Chinese remainder theorem, exact for whole-number range cells when each PRF's count of range
  cells is coprime with the others (the classic textbook scheme). It needs a detection in every PRF and fails with
  a one-cell error.
* :func:`coincidence`: unfold each PRF's detections into all candidates up to a maximum, and look for values where
  candidates from at least ``m`` PRFs fall within a tolerance. Tolerant of misses and of measurement error, and of
  several targets at once, at the price of ghosts: candidates of different targets can agree by chance.
* :func:`resolve_2d`: the same in range and closing speed together, as a medium-PRF radar has to do: every
  detection marks all its unfolded (range, speed) cells, and cells marked by at least ``m`` PRFs are targets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd

import numpy as np


def crt(residues, moduli) -> int:
    """The smallest non-negative ``x`` with ``x % moduli[i] == residues[i]`` for all ``i``; the moduli must be
    pairwise coprime."""
    x, n = 0, 1
    for r, m in zip(residues, moduli):
        r, m = int(r) % int(m), int(m)
        if gcd(n, m) != 1:
            raise ValueError("the moduli must be pairwise coprime")
        # find t with x + n*t = r (mod m)
        t = ((r - x) * pow(n, -1, m)) % m
        x += n * t
        n *= m
    return x


def unfold(apparent, period: float, max_value: float, min_value: float = 0.0) -> np.ndarray:
    """Every ``apparent + k * period`` in ``[min_value, max_value]``."""
    a = float(apparent) % period
    k0 = int(np.floor((min_value - a) / period))
    k1 = int(np.floor((max_value - a) / period))
    v = a + period * np.arange(k0, k1 + 1)
    return v[(v >= min_value) & (v <= max_value)]


@dataclass
class Resolved:
    value: float
    support: int                                   # how many PRFs agree
    members: list = field(default_factory=list)    # (PRF index, detection index)
    spread: float = 0.0


def coincidence(measurements, periods, max_value: float, tol: float, m: int, min_value: float = 0.0) -> list:
    """Values that at least ``m`` PRFs agree on to within ``tol``. ``measurements[i]`` holds PRF ``i``'s apparent
    values (any number, none for a miss); ``periods[i]`` its folding period. Each detection is used once: the best
    agreement (most PRFs, then the tightest) is taken first."""
    cand = []
    for i, (meas, per) in enumerate(zip(measurements, periods)):
        for j, a in enumerate(np.atleast_1d(meas)):
            for v in unfold(a, per, max_value, min_value):
                cand.append((v, i, j))
    if not cand:
        return []
    cand.sort()
    vals = np.array([c[0] for c in cand])
    used, out = set(), []
    while True:
        best = None
        for a in range(len(cand)):
            if (cand[a][1], cand[a][2]) in used:
                continue
            b = np.searchsorted(vals, vals[a] + 2 * tol, side="right")
            pick = {}
            for k in range(a, b):
                v, i, j = cand[k]
                if (i, j) in used:
                    continue
                centre = vals[a] + tol
                if i not in pick or abs(v - centre) < abs(pick[i][0] - centre):
                    pick[i] = (v, j)
            if len(pick) >= m:
                vv = np.array([p[0] for p in pick.values()])
                key = (len(pick), -np.ptp(vv))
                if best is None or key > best[0]:
                    best = (key, pick)
        if best is None:
            break
        pick = best[1]
        vv = np.array([p[0] for p in pick.values()])
        out.append(Resolved(float(vv.mean()), len(pick), [(i, p[1]) for i, p in pick.items()], float(np.ptp(vv))))
        used |= {(i, p[1]) for i, p in pick.items()}
    return out


@dataclass
class Resolved2D:
    range_m: float
    closing_ms: float
    support: int


def resolve_2d(detections, range_periods, speed_periods, range_cell: float, speed_cells, max_range: float,
               speed_span=(-400.0, 1000.0), m: int = 3, speed_step: float | None = None) -> list:
    """Targets in range and closing speed from detections in several PRFs. ``detections[i]`` is an array of
    (apparent range, apparent closing speed) for PRF ``i``; ``range_periods[i]`` its unambiguous range and
    ``speed_periods[i]`` its blind speed; ``range_cell`` the range resolution and ``speed_cells[i]`` the speed
    width of one Doppler filter in PRF ``i``. Each detection marks every unfolded cell (one cell either side, for
    the cell edges); cells marked by at least ``m`` PRFs, at a local peak, are reported strongest first."""
    v0, v1 = speed_span
    dv = speed_step or min(speed_cells) / 2
    nr = int(np.ceil(max_range / range_cell)) + 1
    nv = int(np.ceil((v1 - v0) / dv)) + 1
    count = np.zeros((nr, nv), np.int16)
    for dets, ru, vb, vc in zip(detections, range_periods, speed_periods, speed_cells):
        mark = np.zeros((nr, nv), bool)
        hv = int(np.ceil(vc / dv / 2)) + 1
        for r_a, v_a in np.atleast_2d(dets).reshape(-1, 2) if len(dets) else []:
            rr = np.round(unfold(r_a, ru, max_range) / range_cell).astype(int)
            vv = np.round((unfold(v_a - v0, vb, v1 - v0)) / dv).astype(int)
            for di in (-1, 0, 1):
                ri = rr + di
                ri = ri[(ri >= 0) & (ri < nr)]
                for dj in range(-hv, hv + 1):
                    vj = vv + dj
                    vj = vj[(vj >= 0) & (vj < nv)]
                    mark[np.ix_(ri, vj)] = True
        count += mark
    out = []
    hits = np.argwhere(count >= m)
    if hits.size == 0:
        return out
    # group neighbouring cells; keep the centre of each group's highest count
    taken = np.zeros_like(count, bool)
    order = np.argsort(-count[hits[:, 0], hits[:, 1]], kind="stable")
    for k in order:
        i, j = hits[k]
        if taken[i, j]:
            continue
        top = count[i, j]
        stack, cells = [(i, j)], []
        taken[i, j] = True
        while stack:
            a, b = stack.pop()
            cells.append((a, b))
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    x, y = a + da, b + db
                    if 0 <= x < nr and 0 <= y < nv and not taken[x, y] and count[x, y] >= m:
                        taken[x, y] = True
                        stack.append((x, y))
        best = np.array([c for c in cells if count[c] == top])
        out.append(Resolved2D(float(best[:, 0].mean() * range_cell), float(v0 + best[:, 1].mean() * dv), int(top)))
    out.sort(key=lambda r: -r.support)
    return out
