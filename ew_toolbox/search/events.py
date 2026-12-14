"""From hot bins to signals: grouping in frequency, hysteresis in time, lockouts and channel leasing.

* **In frequency**, the bins above threshold in one frame are joined into runs, closing
  small gaps so the dips inside one wide signal do not split it.
* **In time**, a tracker associates runs from frame to frame. A track must persist for
  ``min_up_s`` before it counts (rejects noise spikes) and may vanish for ``min_down_s``
  before it ends (the hang time that keeps a fading signal in one piece).
* **Lockouts** are frequency masks for emitters already known: discard, or keep at low priority.
* **Leasing** hands out a fixed pool of narrowband channels; a normal-priority event may
  preempt a deprioritized one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Event:
    t1: float
    t2: float
    f1: float
    f2: float
    priority: int = 1          # 0 = deprioritized by a lockout
    channel: int | None = None
    lease: tuple | None = None   # (t1, t2) the channel was held

    @property
    def fc(self) -> float:
        return 0.5 * (self.f1 + self.f2)

    @property
    def bw(self) -> float:
        return self.f2 - self.f1


def frame_runs(mask_row: np.ndarray, f: np.ndarray, gap_bins: int = 3, min_bins: int = 3) -> list[tuple[float, float]]:
    """(f_low, f_high) of each run of hot bins; hot bins fewer than ``gap_bins`` apart are joined."""
    idx = np.flatnonzero(mask_row)
    if idx.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > gap_bins) + 1
    return [(float(f[g[0]]), float(f[g[-1]])) for g in np.split(idx, cuts) if g[-1] - g[0] + 1 >= min_bins]


@dataclass
class _Track:
    start: int
    last: int
    f1: float
    f2: float
    state: str = "pending"
    edges: dict = field(default_factory=dict)


class Tracker:
    """Frame-to-frame association with up/down hysteresis. Call :meth:`step` per frame, then :meth:`finish`."""

    def __init__(self, times: np.ndarray, min_up_s: float = 0.03, min_down_s: float = 0.25,
                 init_timeout_s: float = 0.10, f_tol_hz: float = 2e3):
        self.times = np.asarray(times)
        dt = float(self.times[1] - self.times[0])
        self.f_tol = f_tol_hz
        self.min_up = max(1, int(round(min_up_s / dt)))
        self.min_down = max(1, int(round(min_down_s / dt)))
        self.init_to = max(1, int(round(init_timeout_s / dt)))
        self.tracks: list[_Track] = []
        self.events: list[Event] = []

    def _overlap(self, tr: _Track, f1: float, f2: float) -> bool:
        return f1 <= tr.f2 + self.f_tol and f2 >= tr.f1 - self.f_tol

    def _refresh(self, tr: _Track) -> None:
        recent = list(tr.edges.values())[-20:]          # robust edges from the last ~20 looks
        tr.f1 = float(np.median([e[0] for e in recent]))
        tr.f2 = float(np.median([e[1] for e in recent]))
        if tr.state == "pending" and len(tr.edges) >= self.min_up:
            tr.state = "up"

    def step(self, k: int, runs) -> None:
        for f1, f2 in runs:                              # 1) each run joins the first track it overlaps
            tr = next((t for t in self.tracks if self._overlap(t, f1, f2)), None)
            if tr is None:
                tr = _Track(k, k, f1, f2)
                self.tracks.append(tr)
            a, b = tr.edges.get(k, (f1, f2))
            tr.edges[k] = (min(a, f1), max(b, f2))
            tr.last = k
            self._refresh(tr)
        merged: list[_Track] = []                        # 2) merge tracks that have grown into each other
        for tr in sorted(self.tracks, key=lambda z: z.start):
            host = next((h for h in merged if self._overlap(h, tr.f1, tr.f2)), None)
            if host is None:
                merged.append(tr)
                continue
            for kk, (a, b) in tr.edges.items():
                c, d = host.edges.get(kk, (a, b))
                host.edges[kk] = (min(a, c), max(b, d))
            host.edges = dict(sorted(host.edges.items()))
            host.start, host.last = min(host.start, tr.start), max(host.last, tr.last)
            self._refresh(host)
        keep = []                                        # 3) drop unconfirmed tracks, end confirmed ones
        for tr in merged:
            if tr.state == "pending" and k - tr.start > self.init_to:
                continue
            if tr.state == "up" and k - tr.last > self.min_down:
                self._emit(tr)
                continue
            keep.append(tr)
        self.tracks = keep

    def _emit(self, tr: _Track) -> None:
        f1 = float(np.median([e[0] for e in tr.edges.values()]))
        f2 = float(np.median([e[1] for e in tr.edges.values()]))
        self.events.append(Event(float(self.times[tr.start]), float(self.times[tr.last]), f1, f2))

    def finish(self) -> list[Event]:
        for tr in self.tracks:
            if tr.state == "up":
                self._emit(tr)
        self.tracks = []
        return sorted(self.events, key=lambda e: e.t1)


@dataclass
class Lockout:
    f1: float
    f2: float
    mode: str = "discard"        # or "deprioritize"
    why: str = ""


def apply_lockouts(events: list[Event], lockouts: list[Lockout]) -> tuple[list[Event], list[str]]:
    """Drop events inside a ``discard`` lockout; mark those inside a ``deprioritize`` one as priority 0."""
    out, log = [], []
    for e in events:
        hit = next((lk for lk in lockouts if e.f1 <= lk.f2 and e.f2 >= lk.f1), None)
        if hit is not None and hit.mode == "discard":
            log.append(f"discard  fc={e.fc / 1e3:8.2f} kHz  ({hit.why})")
            continue
        e.priority = 0 if hit is not None else 1
        out.append(e)
    return out, log


def schedule_leases(events: list[Event], n_channels: int) -> list[str]:
    """Assign each event a channel from a pool of ``n_channels``; sets ``event.channel`` and ``event.lease``."""
    timeline = sorted([(e.t1, "start", i) for i, e in enumerate(events)] + [(e.t2, "end", i) for i, e in enumerate(events)],
                      key=lambda z: (z[0], z[1] == "start"))
    active: dict[int, int] = {}
    free = list(range(n_channels))
    log = []
    for tt, kind, i in timeline:
        e = events[i]
        if kind == "end":
            if i in active:
                ch = active.pop(i)
                free.append(ch)
                e.lease = (e.lease[0], tt)
                log.append(f"t={tt:5.2f}  return  ch{ch}  fc={e.fc / 1e3:7.1f} kHz")
            continue
        if free:
            ch = free.pop(0)
        else:
            victims = [j for j in active if events[j].priority < e.priority]
            if not victims:
                log.append(f"t={tt:5.2f}  DENIED        fc={e.fc / 1e3:7.1f} kHz  (all {n_channels} channels in use)")
                continue
            j = victims[0]
            ch = active.pop(j)
            events[j].lease = (events[j].lease[0], tt)
            log.append(f"t={tt:5.2f}  PREEMPT ch{ch}  fc={events[j].fc / 1e3:7.1f} kHz -> {e.fc / 1e3:7.1f} kHz")
        active[i] = ch
        e.channel, e.lease = ch, (tt, e.t2)
        log.append(f"t={tt:5.2f}  lease   ch{ch}  fc={e.fc / 1e3:7.1f} kHz  prio={e.priority}")
    return log
