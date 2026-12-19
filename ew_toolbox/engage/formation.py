"""Aircraft in formation against one radar and one homing missile: what can be told apart, and where a seeker ends up.

**What a radar counts.** Two aircraft are separate targets when they differ by more than a resolution
cell: ``c / 2B`` along the line of sight, or the range times the beamwidth across it. Aircraft closer
than that in both are one target, so the shape of a formation decides how many the radar reports and
at what range it learns the truth.

**Where a seeker points.** Inside one cell the echoes add as phasors. The angle a tracker reports is
the real part of the phasor-weighted mean position (the two-target glint formula of the radar
textbooks, for any number of echoes). With steady, equal echoes that is the middle of the formation;
with echoes that fluctuate it wanders, sometimes outside the formation altogether.

**What that does to a missile.** A homing missile steers on what its seeker reports. While its own
beam holds both aircraft it flies toward the wandering middle; once the range times its beamwidth is
less than their spacing it sees two, picks the stronger and turns for it with whatever seconds and
acceleration it has left. A pair close enough to be told apart too late, and far enough apart that
the middle is outside the warhead's reach of both, is passed between. Jammers that take turns
("blinking") show a seeker that homes on jamming one source at a time, and swing it from one to the
other faster than it can follow.

The engagement is two-dimensional and the numbers are notional: a seeker with one beamwidth, a
missile with one time constant and one limit, aircraft that fly straight. It describes no real
missile.
"""

from __future__ import annotations

import numpy as np

C = 299_792_458.0
G = 9.80665


def cell(range_km, bandwidth_hz: float, beamwidth_deg: float) -> tuple:
    """Depth and width (m) of a radar's resolution cell at ``range_km``: c/2B, and the range times the beamwidth."""
    return C / (2.0 * bandwidth_hz), np.asarray(range_km, float) * 1e3 * np.radians(beamwidth_deg)


def groups(offsets_m, range_km: float, bandwidth_hz: float, beamwidth_deg: float) -> list:
    """Which aircraft a radar reports as one target.

    ``offsets_m`` is one row for each aircraft: metres along the line of sight and metres across it, from
    the formation's centre. Two aircraft less than a cell apart both ways are one target, and so is any
    chain of such pairs. Returns a list of lists of aircraft numbers.
    """
    p = np.atleast_2d(np.asarray(offsets_m, float))
    depth, width = cell(range_km, bandwidth_hz, beamwidth_deg)
    owner = list(range(len(p)))

    def root(i):
        while owner[i] != i:
            i = owner[i]
        return i

    for i in range(len(p)):
        for j in range(i):
            if abs(p[i, 0] - p[j, 0]) < depth and abs(p[i, 1] - p[j, 1]) < float(width):
                owner[root(i)] = root(j)
    out = {}
    for i in range(len(p)):
        out.setdefault(root(i), []).append(i)
    return sorted(out.values())


def count(offsets_m, range_km: float, bandwidth_hz: float, beamwidth_deg: float) -> int:
    """How many targets the radar reports for the formation at this range."""
    return len(groups(offsets_m, range_km, bandwidth_hz, beamwidth_deg))


def split_km(spacing_m: float, beamwidth_deg: float) -> float:
    """The range at which two aircraft ``spacing_m`` apart across the line of sight become two targets."""
    return spacing_m / np.radians(beamwidth_deg) / 1e3


def apparent(positions_m, amplitudes, phases_rad) -> float:
    """Where a tracker points among echoes it cannot separate: the real part of their phasor-weighted mean position."""
    z = np.asarray(amplitudes, float) * np.exp(1j * np.asarray(phases_rad, float))
    total = np.sum(z)
    if abs(total) < 1e-12:
        return float(np.mean(positions_m))
    return float(np.real(np.sum(z * np.asarray(positions_m, float)) / total))


def intercept(spacing_m: float, seeker_deg: float = 8.0, closing_ms: float = 900.0, start_km: float = 12.0, nav: float = 4.0,
              lag_s: float = 0.3, limit_g: float = 20.0, look_s: float = 0.05, smooth_s: float = 0.2, lethal_m: float = 15.0,
              blink_s: float | None = None, blink_phase_s: float | None = 0.0, steady: bool = False, seed: int = 0) -> dict:
    """A homing missile flown head-on at two aircraft ``spacing_m`` apart across its path.

    The seeker looks every ``look_s``. While its beam (``seeker_deg``) holds both aircraft it reports
    :func:`apparent` of two echoes whose amplitudes are Rayleigh draws and whose phases are uniform draws
    (``steady=True`` gives two equal, steady echoes instead), no farther out than the edge of its beam.
    From the range where it can tell them apart it reports the one that was stronger at that moment.
    With ``blink_s`` the aircraft jam in turn for that long each and the seeker, homing on the jamming,
    reports whichever is on, whatever the range; ``blink_phase_s`` is how far into the first turn the flight
    starts (``None`` draws it). The report is smoothed over ``smooth_s`` and the missile
    steers by proportional navigation (``nav``) through a lag of ``lag_s``, up to ``limit_g``.

    Returns the flight (``t``, ``range_km``, the missile's ``across_m`` and the seeker's ``aim_m``), the
    range at which it told them apart (``split_km``), the miss from each aircraft, the least of them
    (``miss_m``), whether that is inside ``lethal_m`` (``kill``), and ``chose``: which aircraft it went for.
    """
    rng = np.random.default_rng(seed)
    half = spacing_m / 2.0
    spots = np.array([-half, half])
    split = split_km(spacing_m, seeker_deg)
    dt, total = look_s / 5.0, start_km * 1e3 / closing_ms
    steps = int(round(total / dt))
    y = v = a = aim = report = 0.0
    phase = (rng.uniform(0, 2 * blink_s) if blink_phase_s is None else blink_phase_s) if blink_s else 0.0
    chose = None
    out = {"t": [], "range_km": [], "across_m": [], "aim_m": []}
    for k in range(steps + 1):
        t = k * dt
        left = max(start_km * 1e3 - closing_ms * t, 0.0)
        if k % 5 == 0:                                                        # one look
            if blink_s:
                chose = int((t + phase) // blink_s) % 2                       # whichever jammer is on
                report = spots[chose]
            elif left / 1e3 > split:
                amp = np.ones(2) if steady else rng.rayleigh(1.0, 2)
                edge = left * np.radians(seeker_deg) / 2.0
                report = float(np.clip(apparent(spots, amp, np.zeros(2) if steady else rng.uniform(0, 2 * np.pi, 2)), -edge, edge))
                strong = int(np.argmax(amp))
            else:
                if chose is None:
                    chose = strong if not steady else int(rng.integers(2))
                report = spots[chose]
            out["t"].append(round(t, 3))
            out["range_km"].append(round(left / 1e3, 4))
            out["across_m"].append(round(y, 2))
            out["aim_m"].append(round(report, 2))
        aim += (report - aim) * min(dt / smooth_s, 1.0)
        go = max(left / closing_ms, dt)
        want = float(np.clip(nav * (aim - y - v * go) / go ** 2, -limit_g * G, limit_g * G))
        a += (want - a) * min(dt / lag_s, 1.0)
        y, v = y + v * dt, v + a * dt
    misses = np.abs(y - spots)
    near = int(np.argmin(misses))
    return {**out, "spacing_m": spacing_m, "split_km": round(float(split), 3), "blink_s": blink_s, "end_m": round(float(y), 2),
            "misses_m": [round(float(m), 2) for m in misses], "miss_m": round(float(misses[near]), 2), "kill": bool(misses[near] <= lethal_m),
            "chose": chose, "passed": "between" if abs(y) < half - lethal_m else ("beside" if misses[near] > lethal_m else "hit")}


def spacing_curve(spacings_m, seeds: int = 40, **kwargs) -> dict:
    """The median miss, its quartiles and the share of kills against pairs of each spacing, over ``seeds`` flights."""
    rows = [[intercept(float(s), seed=i, **kwargs) for i in range(seeds)] for s in spacings_m]
    miss = np.array([[r["miss_m"] for r in row] for row in rows])
    return {"spacing_m": [float(s) for s in spacings_m], "median_m": np.round(np.median(miss, axis=1), 1).tolist(),
            "low_m": np.round(np.percentile(miss, 25, axis=1), 1).tolist(), "high_m": np.round(np.percentile(miss, 75, axis=1), 1).tolist(),
            "kill": np.round([np.mean([r["kill"] for r in row]) for row in rows], 3).tolist(), "seeds": seeds}


def cross_s(spacing_m: float, limit_g: float = 20.0, lag_s: float = 0.3) -> float:
    """About how long the missile needs to move from one aircraft to the other: its lag, then a hard turn there and back."""
    return float(lag_s + 2.0 * np.sqrt(spacing_m / (limit_g * G)))


def blink_curve(periods_s, spacing_m: float, seeds: int = 40, **kwargs) -> dict:
    """The share of kills and the median miss against a pair that jams in turn, for each time a jammer stays on, over ``seeds`` starting moments."""
    rows = [[intercept(spacing_m, blink_s=float(p), blink_phase_s=None, seed=i, **kwargs) for i in range(seeds)] for p in periods_s]
    return {"blink_s": [float(p) for p in periods_s], "kill": np.round([np.mean([r["kill"] for r in row]) for row in rows], 3).tolist(),
            "median_m": np.round([np.median([r["miss_m"] for r in row]) for row in rows], 1).tolist(), "spacing_m": spacing_m, "seeds": seeds}
