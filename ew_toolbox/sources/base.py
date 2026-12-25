"""What every source gives: a receiver, and captures from it."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Receiver:
    """One receiver on the internet. ``host``/``port`` for those reached by address; ``lat``/``lon`` in degrees
    (nan if unknown); ``users``/``users_max`` as its listing gave them (-1 if not)."""

    name: str
    host: str = ""
    port: int = 0
    lat: float = math.nan
    lon: float = math.nan
    kind: str = "kiwisdr"
    users: int = -1
    users_max: int = -1
    mhz: tuple = (0.0, 30.0)
    antenna: str = ""
    gps: bool = False                   # the listing says it has GNSS time (needed to locate by time difference)
    url: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}" if self.host else ""

    @property
    def free(self) -> bool:
        return self.users < 0 or self.users_max < 0 or self.users < self.users_max

    def covers(self, hz: float) -> bool:
        return self.mhz[0] * 1e6 <= hz <= self.mhz[1] * 1e6


@dataclass
class Capture:
    """IQ from one receiver. ``times_s`` (if the source time-stamps its samples) holds, for each block start in
    ``block_starts``, the GNSS time in seconds of the week; ``fs_measured`` is the rate those stamps imply."""

    x: np.ndarray
    fs: float
    tuned_hz: float
    receiver: Receiver | None = None
    block_starts: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    times_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fs_measured: float = math.nan
    t0_s: float = math.nan              # GNSS time of sample 0, from the fit through all the stamps
    timing_rms_s: float = math.nan      # scatter of the stamps about that fit
    source: str = ""

    @property
    def timestamped(self) -> bool:
        return np.isfinite(self.t0_s)

    def time_of(self, i) -> np.ndarray:
        """GNSS time of sample(s) ``i``, from the fit."""
        return self.t0_s + np.asarray(i, float) / self.fs_measured

    def write_sigmf(self, base) -> tuple:
        """Save as SigMF, with the receiver, its position and the GNSS timing in the metadata."""
        from ..recordings import write_sigmf
        extra = {}
        r = self.receiver
        if r is not None and np.isfinite(r.lat):
            extra["core:geolocation"] = {"type": "Point", "coordinates": [r.lon, r.lat]}
        if self.timestamped:
            extra["ew_toolbox:gnss_t0_s"] = float(self.t0_s)
            extra["ew_toolbox:fs_measured"] = float(self.fs_measured)
            extra["ew_toolbox:gnss_timing_rms_s"] = float(self.timing_rms_s)
        return write_sigmf(Path(base), self.x, self.fs, center_freq=self.tuned_hz,
                           hw=(f"{r.kind} {r.name} ({r.address})" if r else ""), extra=extra)
