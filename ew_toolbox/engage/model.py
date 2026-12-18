"""An aircraft with a self-protection jammer flying past search-and-track radars.

This is a small, generic engagement model for studying when jamming helps and when it gives
the aircraft away. Nothing in it represents a real system.

**Radar.** Each radar is described by the range at which a 1 m^2 target gives it a stated
signal-to-noise ratio on one scan, and that ratio falls as the fourth power of range. Detection
on a scan has the probability of a steady target in noise (North's approximation). A radar
searches by rotating; two detections in three scans start a track, in which it looks at the
target every step with a few dB more signal (it dwells instead of sweeping past), and three
misses in a row drop the track.

**Jammer.** Noise from the aircraft reaches the radar through its main beam, so the jamming to
signal ratio is the self-protection one, ``J/S = ERP_j 4 pi R^2 / (ERP_r sigma)``, less the part
of the jammer's bandwidth that falls outside the receiver's. The radar then sees
``S / (N + J)``. Because the echo grows as ``1/R^4`` and the jamming as ``1/R^2``, the radar wins
inside the burn-through range. *Barrage* noise covers every radar's frequency thinly;
*spot* noise is concentrated on one radar and leaves the others alone.

**What jamming costs.** A radar that cannot measure range through noise still sees which way
the noise comes from (a strobe). One strobe is a bearing; strobes at two radars cross at the
aircraft. So jamming a radar that had not detected the aircraft tells it where to look, and
jamming two at once lets them triangulate.

**Score.** Each second costs 1 for every radar tracking the aircraft. If none tracks it, a second
costs 0.5 when two or more radars hold strobes (they have a coarse position) and 0.1 when one does
(it has a bearing). Transmitting costs 0.01 a second, which only breaks ties in favour of silence.
Lower is better. These weights are a judgement, not physics: they are fields of :class:`Costs`,
and the best policy changes with them.

The model is deliberately plain: flat ground and no terrain masking, a steady cross-section,
noise jamming only (no deception), and radars that do not share tracks.

References: D. O. North, "An analysis of the factors which determine signal/noise discrimination
in pulsed-carrier systems," Proc. IEEE 51(7), 1963; W. J. Albersheim, "A closed-form approximation
to Robertson's detection characteristics," Proc. IEEE 69(7), 1981; M. I. Skolnik, *Introduction
to Radar Systems*, 3rd ed., ch. 2; D. C. Schleher, *Electronic Warfare in the Information Age*, ch. 4 (self-protection
jamming, burn-through, strobes); D. Adamy, *EW 101*, ch. 9.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..calculators import jammer_to_signal_ratio_db
from ..geoloc.geodesy import LocalFrame

ACTIONS = ("silent", "barrage", "spot")
SILENT, BARRAGE, SPOT = 0, 1, 2
SEARCH, TRACK = 0, 1
STROBE_JN_DB = 10.0
_erfc = np.frompyfunc(math.erfc, 1, 1)


@dataclass(frozen=True)
class Costs:
    """What a second of each condition costs the aircraft."""

    track: float = 1.0                   # per radar tracking it
    triangulated: float = 0.5            # no track, but strobes at two or more radars
    bearing: float = 0.1                 # no track, a strobe at one radar
    transmit: float = 0.01

    def step(self, n_track: int, n_strobe: int, transmitting: bool) -> float:
        seen = self.track * n_track if n_track else (self.triangulated if n_strobe >= 2 else self.bearing * n_strobe)
        return seen + (self.transmit if transmitting else 0.0)


def albersheim_snr_db(pd, pfa: float = 1e-6, n: int = 1):
    """Signal-to-noise ratio per pulse needed for detection probability ``pd`` (steady target, ``n`` pulses)."""
    a = np.log(0.62 / pfa)
    b = np.log(np.asarray(pd, dtype=float) / (1 - np.asarray(pd, dtype=float)))
    return -5 * np.log10(n) + (6.2 + 4.54 / np.sqrt(n + 0.44)) * np.log10(a + 0.12 * a * b + 1.7 * b)


def detection_probability(snr_db, pfa: float = 1e-6):
    """Probability of detecting a steady target on one look: North's approximation to the Marcum Q function.

    ``Pd = erfc(sqrt(ln(1 / Pfa)) - sqrt(SNR + 1/2)) / 2``. Unlike Albersheim's equation turned round, it
    stays right far below threshold, where the engagement spends much of its time. At 50 % and 90 %
    the two agree to about 0.1 dB.
    """
    snr = 10 ** (np.asarray(snr_db, dtype=float) / 10)
    return 0.5 * np.asarray(_erfc(np.sqrt(np.log(1.0 / pfa)) - np.sqrt(snr + 0.5)), dtype=float)


@dataclass
class Radar:
    name: str
    en_km: tuple                         # east, north of the scene's origin
    freq_hz: float = 3.0e9
    erp_dbw: float = 80.0                # transmitter power times antenna gain
    bandwidth_hz: float = 1.0e6
    detect_km: float = 30.0              # a 1 m^2 target gives snr_ref_db on one scan at this range
    snr_ref_db: float = 13.0
    pfa: float = 1e-6
    scan_s: float = 4.0
    beamwidth_deg: float = 2.0
    track_gain_db: float = 6.0
    phase: float = 0.0                   # where the scan is at t = 0, as a fraction of a turn

    def snr_db(self, range_km, rcs_m2: float):
        return self.snr_ref_db + 40 * np.log10(self.detect_km / np.asarray(range_km, dtype=float)) + 10 * np.log10(rcs_m2)

    def boresight_deg(self, t):
        return (360.0 * (np.asarray(t, dtype=float) / self.scan_s + self.phase)) % 360.0


@dataclass
class Jammer:
    erp_dbw: float = 5.0
    barrage_hz: float = 400e6
    spot_hz: float = 10e6

    def js_db(self, radar: Radar, range_km, rcs_m2: float, bandwidth_hz: float):
        """Jamming over echo at the radar: the toolbox's self-protection J/S, less the bandwidth mismatch."""
        r = np.asarray(range_km, dtype=float) * 1e3
        js = np.vectorize(lambda x: jammer_to_signal_ratio_db(self.erp_dbw, radar.erp_dbw, rcs_m2, radar.freq_hz, x, x))(r)
        return js + min(0.0, 10 * np.log10(radar.bandwidth_hz / bandwidth_hz))

    def burn_through_km(self, radar: Radar, rcs_m2: float, bandwidth_hz: float) -> float:
        """Range inside which the echo beats the jamming by the radar's reference signal-to-noise ratio."""
        return float(10 ** ((-radar.snr_ref_db - self.js_db(radar, 1.0, rcs_m2, bandwidth_hz)) / 20))


@dataclass
class Scenario:
    radars: list
    path_en_km: np.ndarray               # waypoints, (n, 2)
    speed_ms: float = 250.0
    alt_m: float = 3000.0
    rcs_m2: float = 5.0
    jammer: Jammer = field(default_factory=Jammer)
    costs: Costs = field(default_factory=Costs)
    dt_s: float = 2.0
    frame: LocalFrame = field(default_factory=lambda: LocalFrame(35.0, -106.5, 1600.0))

    def __post_init__(self) -> None:
        self.path_en_km = np.atleast_2d(np.asarray(self.path_en_km, dtype=float))
        legs = np.hypot(*np.diff(self.path_en_km, axis=0).T)
        self._along = np.concatenate([[0.0], np.cumsum(legs)])

    @property
    def duration_s(self) -> float:
        return float(self._along[-1] * 1e3 / self.speed_ms)

    def position(self, t):
        """(east km, north km, heading deg) of the aircraft at time(s) ``t``."""
        s = np.clip(np.asarray(t, dtype=float) * self.speed_ms / 1e3, 0.0, self._along[-1])
        e = np.interp(s, self._along, self.path_en_km[:, 0])
        n = np.interp(s, self._along, self.path_en_km[:, 1])
        k = np.clip(np.searchsorted(self._along, s, side="right") - 1, 0, len(self._along) - 2)
        d = self.path_en_km[k + 1] - self.path_en_km[k]
        return e, n, np.degrees(np.arctan2(d[..., 0], d[..., 1])) % 360.0

    def geometry(self, t):
        """Slant range (km) and bearing from each radar (deg) to the aircraft: arrays (radars, times)."""
        e, n, _ = self.position(t)
        rk = np.array([r.en_km for r in self.radars], float)
        de, dn = e[None, :] - rk[:, :1], n[None, :] - rk[:, 1:]
        return np.sqrt(de ** 2 + dn ** 2 + (self.alt_m / 1e3) ** 2), np.degrees(np.arctan2(de, dn)) % 360.0


@dataclass
class History:
    """One flight, step by step."""

    t: np.ndarray
    action: np.ndarray                   # per step: SILENT, BARRAGE or SPOT
    target: np.ndarray                   # radar the spot noise is on (-1 when not spot)
    mode: np.ndarray                     # (steps, radars): SEARCH or TRACK
    strobe: np.ndarray                   # (steps, radars): the radar holds a strobe on the aircraft
    cost: np.ndarray                     # per step
    range_km: np.ndarray                 # (steps, radars)
    obs: np.ndarray                      # (steps,) the state index the policy saw

    @property
    def total(self) -> float:
        return float(self.cost.sum())

    @property
    def tracked_s(self) -> float:
        """Radar-seconds under track."""
        return float(self.mode.sum() * (self.t[1] - self.t[0]))


N_OBS = 3 * 3 * 3


def describe_obs(index: int) -> str:
    trk, near, zone = index // 9, (index // 3) % 3, index % 3
    return (f"{('no radar', 'one radar', 'two or more radars')[trk]} tracking; in range of "
            f"{('no', 'one', 'two or more')[near]} searching radar{'' if near == 1 else 's'}; nearest threat "
            f"{('inside spot burn-through', 'inside barrage burn-through', 'beyond burn-through')[zone]}")


class Engagement:
    """Runs a scenario under a jamming policy. Everything that depends only on geometry is worked out once."""

    def __init__(self, scenario: Scenario):
        sc = self.sc = scenario
        self.t = np.arange(0.0, sc.duration_s, sc.dt_s)
        self.range_km, self.bearing = sc.geometry(self.t)
        m, n = self.range_km.shape
        snr = np.array([r.snr_db(self.range_km[i], sc.rcs_m2) for i, r in enumerate(sc.radars)])
        self.pd = np.zeros((3, 2, m, n))                      # jamming level, radar mode, radar, step
        self.strobes = np.zeros((3, m, n), bool)
        self.in_range = np.zeros((m, n), bool)
        self.zone = np.zeros((m, n), int)
        for i, r in enumerate(sc.radars):
            js = [None, sc.jammer.js_db(r, self.range_km[i], sc.rcs_m2, sc.jammer.barrage_hz),
                  sc.jammer.js_db(r, self.range_km[i], sc.rcs_m2, sc.jammer.spot_hz)]
            for level in range(3):
                jn = -np.inf if js[level] is None else js[level] + snr[i]
                sinr = snr[i] - 10 * np.log10(1 + 10 ** (np.asarray(jn) / 10))
                self.pd[level, SEARCH, i] = detection_probability(sinr, r.pfa)
                self.pd[level, TRACK, i] = detection_probability(sinr + r.track_gain_db, r.pfa)
                self.strobes[level, i] = np.asarray(jn) >= STROBE_JN_DB
            self.in_range[i] = detection_probability(snr[i], r.pfa) >= 0.02       # it has a real chance of a detection
            bt_spot = sc.jammer.burn_through_km(r, sc.rcs_m2, sc.jammer.spot_hz)
            bt_barrage = sc.jammer.burn_through_km(r, sc.rcs_m2, sc.jammer.barrage_hz)
            self.zone[i] = np.where(self.range_km[i] < bt_spot, 0, np.where(self.range_km[i] < bt_barrage, 1, 2))
        sweep = 360.0 * sc.dt_s / np.array([r.scan_s for r in sc.radars])[:, None]
        start = np.array([r.boresight_deg(self.t) for r in sc.radars])
        self.passes = ((self.bearing - start) % 360.0) < sweep  # the search beam crosses the aircraft this step
        self.scan_steps = np.array([max(1, int(round(r.scan_s / sc.dt_s))) for r in sc.radars])

    def run(self, policy, seed: int = 0, learn=None) -> History:
        """Fly the scenario. ``policy(obs, step)`` returns an action; ``learn(obs, action, reward, next_obs)`` is optional."""
        sc, rng = self.sc, np.random.default_rng(seed)
        m, n = self.range_km.shape
        draws = rng.random((m, n))
        mode = np.zeros(m, int)
        hits = np.zeros((m, 3), bool)
        misses = np.zeros(m, int)
        last_strobe = np.full(m, -10**9)
        hist = History(self.t, np.zeros(n, int), np.full(n, -1), np.zeros((n, m), int), np.zeros((n, m), bool),
                       np.zeros(n), self.range_km.T.copy(), np.zeros(n, int))
        obs = self._observe(mode, 0)
        for k in range(n):
            act = int(policy(obs, k))
            threat = self._threat(mode, k)
            for i in range(m):
                level = act if act != SPOT else (SPOT if i == threat else SILENT)
                if mode[i] == TRACK:
                    if draws[i, k] < self.pd[level, TRACK, i, k]:
                        misses[i] = 0
                    else:
                        misses[i] += 1
                        if misses[i] >= 3:
                            mode[i], hits[i] = SEARCH, False
                    if level and self.strobes[level, i, k]:
                        last_strobe[i] = k
                elif self.passes[i, k]:
                    hits[i] = np.roll(hits[i], 1)
                    hits[i, 0] = draws[i, k] < self.pd[level, SEARCH, i, k]
                    if hits[i].sum() >= 2:
                        mode[i], misses[i] = TRACK, 0
                    if level and self.strobes[level, i, k]:
                        last_strobe[i] = k
            held = (k - last_strobe) < self.scan_steps
            n_track = int(mode.sum())
            cost = sc.costs.step(n_track, int(held.sum()), bool(act)) * sc.dt_s
            hist.action[k], hist.target[k] = act, (threat if act == SPOT else -1)
            hist.mode[k], hist.strobe[k], hist.cost[k], hist.obs[k] = mode, held, cost, obs
            nxt = self._observe(mode, min(k + 1, n - 1))
            if learn is not None:
                learn(obs, act, -cost, nxt, k == n - 1)
            obs = nxt
        return hist

    def _threat(self, mode, k: int) -> int:
        """The radar spot noise goes on: the nearest one that tracks, or failing that the nearest."""
        r = self.range_km[:, k]
        tracking = np.flatnonzero(mode == TRACK)
        return int(tracking[np.argmin(r[tracking])]) if tracking.size else int(np.argmin(r))

    def _observe(self, mode, k: int) -> int:
        """What the aircraft's warning receiver tells it, as one of ``N_OBS`` states."""
        searching_near = int(np.sum(self.in_range[:, k] & (mode == SEARCH)))
        return int(min(int(mode.sum()), 2) * 9 + min(searching_near, 2) * 3 + self.zone[self._threat(mode, k), k])
