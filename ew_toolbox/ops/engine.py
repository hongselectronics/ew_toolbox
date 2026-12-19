"""A small scenario engine: units with radars, jammers, data links and missiles, stepped through time.

It is a game-level model in the manner of an operational wargame, built from the toolbox's own
radar and jamming equations. Every unit has a path. Each second the engine works out, in order:

**Who radiates.** A radar radiates unless it is destroyed or has gone dark on purpose.

**What the search radars see.** Once a turn, a search radar looks at every aircraft of the other
side that it has a line of sight to over the relief. The echo follows the radar equation from a
reference range; noise jammers in its band add to the noise, a stand-off jammer through the
sidelobes unless it lies in the beam. Detection is a draw against North's detection curve, and
two hits in three turns make a track.

**What the network knows.** A track is in the defender's picture when the radar that holds it can
reach the command post: by land line, by radio when it has a line of sight, or else through a
relay satellite. A link jammer in sight of the command post adds noise at its radio receiver, and
the radio link fails when that noise comes within a set margin of the sender's signal; the same
jammer can fill the relay satellite's uplink, where it competes with the sender's terminal at the
same range. A sensor with both links jammed is cut off: its tracks stay out of the picture, and
the batteries search alone. Frequency hopping makes the jammer spread over the band the link hops
in, which is worth a fixed number of decibels.

**What the fire-control radars do.** A battery's radar acquires an aircraft in a few seconds when
the picture cues it. Searching alone it is slower and sees less far, because it must sweep a
sector instead of staring where the cue points. Once locked it looks every second, and it can
hold several aircraft at once. Seconds an aircraft spends locked inside the battery's envelope
are counted as *exposure*.

**What the attackers hear and shoot.** Escorts with receivers measure a bearing to every radar
that radiates in their sight; two bearings shared over their link give a position. An escort
fires an anti-radiation missile at a fire-control radar that has locked someone, once it is in
range with that position in hand. The missile homes while the radar radiates. If the radar goes
dark the missile flies on to where it last pointed, and its miss grows with the range it had left
and with its own navigation drift, which is larger where satellite navigation is jammed. A decoy
that radiates beside a dark radar draws the missile to itself.

**What the batteries shoot.** A battery fires at an aircraft it has held for a few seconds inside
its envelope, one missile at a time for each aircraft, while it has rounds. The missile needs the
battery's lock all the way: if the lock breaks, because the relief comes between, the radar goes
dark or it is destroyed, the missile flies wide. An aircraft that carries countermeasures gives its
towed decoy to the first missile that arrives, and widens the miss of later ones with chaff and a
hard turn.

**What the defender does about it.** With emission control on, a fire-control radar that detects
the missile coming goes dark for a set time and its decoy comes on. Sidelobe cancellers add
isolation against a jammer outside the beam, and a frequency-agile radar makes a noise jammer
spread its power over the whole band. A navigation jammer denies satellite navigation to
receivers in its sight within the range the link budget gives.

The parameters are notional and each kill rule is a single lethal radius. Nothing here describes a
real radar, jammer or missile.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..calculators import free_space_path_loss_db, jammer_to_signal_ratio_db
from ..engage.model import detection_probability

GNSS_HZ, GNSS_RECEIVED_DBW = 1575.42e6, -158.5       # the civil signal's frequency and its specified minimum power on the ground


@dataclass
class RadarSet:
    role: str                       # "search": turns and reports. "fire": acquires, then stares at one aircraft
    band: str
    freq_hz: float
    erp_dbw: float
    bandwidth_hz: float
    detect_km: float                # a 1 m^2 target gives snr_ref_db on one look at this range
    scan_s: float = 8.0
    beamwidth_deg: float = 2.0
    sidelobe_db: float = 28.0       # how far below the beam a jammer outside it comes in
    snr_ref_db: float = 13.0
    reach_km: float = 400.0         # instrumented range
    engage_km: float = 0.0          # fire: a lock inside this range counts as exposure
    cue_s: float = 6.0              # fire: seconds to acquire with a cue from the picture
    alone_s: float = 45.0           # fire: seconds to acquire searching alone
    alone_db: float = 12.0          # fire: what searching a whole sector costs in signal, against staring where the cue points
    channels: int = 4               # fire: aircraft it can hold at once

    def snr_db(self, range_km, rcs_m2: float):
        return self.snr_ref_db + 40 * np.log10(self.detect_km / np.maximum(range_km, 1e-3)) + 10 * np.log10(rcs_m2)


@dataclass
class NoiseJammer:
    erp_dbw: float
    bandwidth_hz: float
    bands: tuple                    # the radar bands it covers
    standoff: bool = True           # False: carried by the aircraft it protects, so always in the beam that looks at it
    on_s: float = 0.0               # when it starts to radiate
    off_s: float = float("inf")     # and when it stops


@dataclass
class LinkJammer:
    """Noise on the defender's data links: at radio receivers in its sight, and up to the relay satellite."""
    erp_dbw: float = 33.0           # toward a radio receiver
    uplink_dbw: float = 50.0        # toward the relay satellite; None for no uplink jamming
    on_s: float = 0.0
    off_s: float = float("inf")


@dataclass
class Unit:
    id: str
    name: str
    side: str                       # "blue" attacks, "red" defends
    role: str                       # striker, escort, jammer, aew, search, battery, command, relay, decoy, gnss
    path: np.ndarray                # (steps, 3): east km, north km, metres above sea level
    rcs_m2: float = 5.0
    radar: RadarSet | None = None
    jammer: NoiseJammer | None = None
    linkjam: LinkJammer | None = None
    esm: bool = False
    arms: int = 0
    link: str = ""                  # how its tracks reach the command post: "land", "radio" (else the relay satellite) or ""
    guards: str = ""                # decoy: the radar it stands in for
    sams: int = 0                   # battery: rounds it can fire
    towed: int = 0                  # aircraft: towed decoys
    chaff: int = 0                  # aircraft: chaff bundles
    erp_dbw: float = 0.0            # gnss: the navigation jammer's radiated power

    @property
    def flies(self) -> bool:
        return self.role in ("striker", "escort", "jammer", "aew")


@dataclass
class Rules:
    """The notional numbers the engine plays by."""

    arm_range_km: float = 70.0
    arm_speed_kms: float = 0.7
    arm_rcs_m2: float = 0.1
    seeker_deg: float = 0.4          # bearing accuracy of the seeker when the radar goes dark
    homing_m: float = 6.0            # spread of the miss when it homes all the way
    nav_m: float = 10.0              # navigation spread with satellite navigation
    drift_mps: float = 1.5           # growth of the navigation spread without it
    lethal_m: float = 25.0
    dark_s: float = 60.0             # how long a warned radar stays off
    react_s: float = 3.0             # from seeing the missile to going dark
    bearing_deg: float = 1.0         # accuracy of an escort's bearing
    gnss_threshold_db: float = 40.0  # jamming over signal at which a receiver loses lock
    ins_mps: float = 0.5             # growth of an aircraft's position error without satellite navigation
    relay: bool = True               # a relay satellite carries the link when radio cannot
    canceller_db: float = 20.0       # extra isolation a sidelobe canceller gives against a jammer outside the beam
    link_hold_s: float = 20.0        # a radio link is used once it has held this long
    link_erp_dbw: float = 17.0       # a sensor's radio toward the command post (50 W)
    relay_erp_dbw: float = 45.0      # and its terminal toward the relay satellite
    link_need_db: float = 10.0       # signal over jamming that either link needs
    hop_db: float = 25.0             # what frequency hopping takes off a jammer that cannot follow the hops
    sam_speed_kms: float = 1.0
    sam_after_s: float = 8.0         # a battery fires once it has held an aircraft this long inside its envelope
    sam_reload_s: float = 12.0       # between one battery's shots
    sam_sigma_m: float = 8.0         # spread of the miss when the lock holds to the end
    sam_lethal_m: float = 15.0
    chaff_x: float = 3.0             # how much a chaff cloud and a hard turn widen that miss
    agile_db: float = 10.0           # what frequency agility takes off a noise jammer, which must then cover the whole band


def gnss_js_db(erp_dbw: float, range_km) -> np.ndarray:
    """Navigation jamming over the satellite signal at a receiver in sight of the jammer, dB."""
    r = np.maximum(np.asarray(range_km, float), 1e-3) * 1e3
    return erp_dbw - np.vectorize(lambda x: free_space_path_loss_db(GNSS_HZ, x))(r) - GNSS_RECEIVED_DBW


def gnss_denied_km(erp_dbw: float, threshold_db: float = 40.0) -> float:
    """Range inside which a receiver in sight of the jammer loses lock."""
    return float(10 ** ((erp_dbw - GNSS_RECEIVED_DBW - threshold_db - free_space_path_loss_db(GNSS_HZ, 1000.0)) / 20.0))


def gnss_footprint(sheet, jammer, erp_dbw: float, height_m: float = 150.0, threshold_db: float = 40.0, every: int = 2) -> np.ndarray:
    """Where a receiver ``height_m`` above the surface loses satellite navigation to a jammer at ``jammer`` (east km, north km, metres).

    Returns dB over the threshold on the sheet's grid thinned by ``every`` (row 0 at the north edge), zero where the
    receiver keeps its lock: outside the range the link budget gives, or in the relief's shadow.
    """
    w, h = sheet.size
    e = sheet.e0 + (np.arange(0, w, every) + every / 2.0) * sheet.step
    n = sheet.n1 - (np.arange(0, h, every) + every / 2.0) * sheet.step
    ee, nn = np.meshgrid(e, n)
    up = sheet.ground_m(ee, nn) + height_m
    jam = np.asarray(jammer, float)
    rng = np.sqrt((ee - jam[0]) ** 2 + (nn - jam[1]) ** 2 + ((up - jam[2]) / 1e3) ** 2)
    margin = erp_dbw - (20 * np.log10(np.maximum(rng, 1e-3) * 1e3) + free_space_path_loss_db(GNSS_HZ, 1.0)) - GNSS_RECEIVED_DBW - threshold_db
    near = margin >= 0
    seen = np.zeros(near.shape, bool)
    seen[near] = sheet.sees(jam, np.c_[ee[near], nn[near], up[near]])
    return np.where(seen, margin, 0.0)


def cross_bearings(sites, bearings_deg) -> np.ndarray:
    """The point nearest (least squares) to bearing lines drawn from ``sites`` (east, north); bearings from north."""
    s, b = np.asarray(sites, float), np.radians(np.asarray(bearings_deg, float))
    normal = np.c_[np.cos(b), -np.sin(b)]                                  # across each line
    return np.linalg.lstsq(normal, np.sum(normal * s, axis=1), rcond=None)[0]


def _runs(flags) -> list:
    """A yes/no series as [start, stop) step pairs."""
    f = np.asarray(flags, bool)
    edges = np.flatnonzero(np.diff(np.r_[False, f, False]))
    return [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])]


class Engine:
    def __init__(self, sheet, units, rules: Rules | None = None, dt: float = 1.0):
        self.sheet, self.units, self.rules, self.dt = sheet, list(units), rules or Rules(), dt
        self.by_id = {u.id: u for u in self.units}
        self.steps = len(self.units[0].path)
        self.red_radars = [u for u in self.units if u.side == "red" and u.radar]
        self.blue_air = [u for u in self.units if u.side == "blue" and u.flies]
        self.command = next((u for u in self.units if u.role == "command"), None)
        self._sight, self._agile = {}, 0.0

    def sight(self, a: Unit, b: Unit) -> np.ndarray:
        """Line of sight between two units at every step, worked out once."""
        key = (a.id, b.id) if a.id < b.id else (b.id, a.id)
        if key not in self._sight:
            self._sight[key] = np.asarray(self.sheet.sees(a.path, b.path))
        return self._sight[key]

    @staticmethod
    def _range_km(p, q):
        return np.sqrt((p[..., 0] - q[..., 0]) ** 2 + (p[..., 1] - q[..., 1]) ** 2 + ((p[..., 2] - q[..., 2]) / 1e3) ** 2)

    def _jam_over_noise(self, radar_unit, target, k, jammers, rng_km, missile=False, extra_db: float = 0.0, in_beam=None) -> float:
        """Total jamming over receiver noise at a radar looking at a target, as a ratio.

        ``in_beam`` True takes every stand-off jammer as in the beam, False as outside it; left alone, the geometry decides.
        """
        r, total = radar_unit.radar, 0.0
        rp, tp = radar_unit.path[k], target if missile else target.path[k]
        to_target = np.degrees(np.arctan2(tp[0] - rp[0], tp[1] - rp[1]))
        for j in jammers:
            jm = j.jammer
            if r.band not in jm.bands or not jm.on_s <= k * self.dt < jm.off_s or not self.sight(radar_unit, j)[k]:
                continue
            if not jm.standoff and (missile or j.id != target.id):
                continue                                                    # a self-protection jammer covers only its own aircraft
            jp = j.path[k]
            js = jammer_to_signal_ratio_db(jm.erp_dbw, r.erp_dbw, 1.0, r.freq_hz, rng_km * 1e3, float(self._range_km(rp, jp)) * 1e3)
            js += min(0.0, 10 * np.log10(r.bandwidth_hz / jm.bandwidth_hz))
            off = abs((np.degrees(np.arctan2(jp[0] - rp[0], jp[1] - rp[1])) - to_target + 180) % 360 - 180)
            if jm.standoff and (off > 1.5 * r.beamwidth_deg if in_beam is None else not in_beam):
                js -= r.sidelobe_db + extra_db
            js -= self._agile
            total += 10 ** ((js + r.snr_db(rng_km, 1.0)) / 10.0)            # J/S for 1 m^2 times S/N for 1 m^2: the jamming over noise
        return total

    def run(self, jam: bool = False, arm: bool = False, emcon: bool = False, gnss: bool = False, cancel: bool = False, net: bool = True,
            shoot: bool = True, cm: bool = False, agile: bool = False, linkjam: bool = False, hop: bool = False, seed: int = 0) -> dict:
        R, dt, K, rng = self.rules, self.dt, self.steps, np.random.default_rng(seed)
        extra = R.canceller_db if cancel else 0.0                             # sidelobe cancellers: more isolation against a jammer outside the beam
        self._agile = R.agile_db if agile else 0.0                            # frequency agility: the noise is spread over the band the radar hops in
        jammers = [u for u in self.units if u.jammer and u.side == "blue"] if jam else []
        cutters = [u for u in self.units if u.linkjam and u.side == "blue"] if linkjam else []
        allow_db = (R.hop_db if hop else 0.0) - R.link_need_db                # a link holds while jamming over signal stays under this
        search = [u for u in self.red_radars if u.radar.role == "search"]
        fire = [u for u in self.red_radars if u.radar.role == "fire"]
        escorts = [u for u in self.blue_air if u.esm]
        decoys = {u.guards: u for u in self.units if u.role == "decoy"} if emcon else {}
        navjam = [u for u in self.units if u.role == "gnss"] if gnss else []
        dead_at = {u.id: np.inf for u in self.units}
        dark_until = {u.id: -1.0 for u in self.red_radars}
        go_dark_at = {u.id: np.inf for u in self.red_radars}
        hits = {(s.id, a.id): [] for s in search for a in self.blue_air}
        tracked = {(s.id, a.id): False for s in search for a in self.blue_air}
        locked = {(f.id, a.id): False for f in fire for a in self.blue_air}
        progress = {key: 0.0 for key in locked}
        misses = {key: 0 for key in locked}
        exposed = {a.id: 0.0 for a in self.blue_air}
        exposure_t = np.zeros(K)
        arms = {u.id: u.arms for u in escorts}
        rounds, ready_at = {u.id: u.sams for u in fire}, {u.id: 0.0 for u in fire}
        held_for = {key: 0.0 for key in locked}
        towed, chaff = {a.id: a.towed for a in self.blue_air}, {a.id: a.chaff for a in self.blue_air}
        missiles, events, fixes = [], [], {}
        S = {"radiating": {u.id: np.zeros(K, bool) for u in self.red_radars + list(decoys.values())},
             "track": {key: np.zeros(K, bool) for key in tracked}, "picture": {a.id: np.zeros(K, bool) for a in self.blue_air},
             "lock": {key: np.zeros(K, bool) for key in locked}, "link": {u.id: np.zeros(K, int) for u in search}, "link_js": {u.id: np.full(K, np.nan) for u in search if u.link == "radio"},
             "reach": {u.id: np.zeros(K) for u in search}, "notch": {u.id: np.zeros(K) for u in search}, "cover": {u.id: np.zeros(K) for u in search}, "denied": {a.id: np.zeros(K, bool) for a in self.blue_air},
             "hear": {(e.id, r.id): np.zeros(K, bool) for e in escorts for r in self.red_radars}}
        first_seen, lead = None, self.blue_air[0]
        hold = int(round(R.link_hold_s / dt))                                 # a radio link is used once it has held this long, so it does not flicker
        steady = {}
        for s in search:
            if s.link == "radio" and self.command is not None:
                up = np.asarray(self.sight(s, self.command), bool)
                gaps = np.cumsum(~up)
                steady[s.id] = up & (np.r_[np.full(hold, -1), gaps[:-hold]] == gaps)

        def say(k, kind, text, unit="", target=""):
            events.append({"t": round(k * dt, 1), "kind": kind, "text": text, "unit": unit, "target": target})

        for k in range(K):
            t = k * dt
            alive = lambda u: dead_at[u.id] > t                              # noqa: E731
            for j in jammers:
                if j.jammer.standoff:
                    if 0.0 < j.jammer.on_s and abs(t - j.jammer.on_s) < dt / 2:
                        say(k, "jam", f"{j.name} switches its noise on", j.id)
                    if abs(t - j.jammer.off_s) < dt / 2:
                        say(k, "jam", f"{j.name} switches its noise off", j.id)
            for u in fire:                                                   # a radar that went dark for a missile stays dark until that missile is down
                if abs(dark_until[u.id] - t) < 1e-9 and any(m["kind"] == "arm" and m["target"] == u.id and m["t1"] is None and m["seen"] for m in missiles):
                    dark_until[u.id] = t + dt
            on = {u.id: alive(u) and dark_until[u.id] <= t for u in self.red_radars}
            for u in self.red_radars:
                if alive(u) and go_dark_at[u.id] <= t and dark_until[u.id] <= t:
                    dark_until[u.id], go_dark_at[u.id], on[u.id] = t + R.dark_s, np.inf, False
                    say(k, "dark", f"{u.name} stops radiating for {R.dark_s:.0f} s", u.id)
                    if u.id in decoys:
                        say(k, "decoy", f"{decoys[u.id].name} comes on beside it", decoys[u.id].id)
                S["radiating"][u.id][k] = on[u.id]
            for rid, d in decoys.items():
                S["radiating"][d.id][k] = alive(d) and alive(self.by_id[rid]) and not on[rid]

            # links from the sensors to the command post: 1 land line, 2 radio in sight, 3 relay satellite, 4 jammed (nothing gets through)
            cutting = [j for j in cutters if alive(j) and j.linkjam.on_s <= t < j.linkjam.off_s]
            for j in cutters:
                for at, word in ((j.linkjam.on_s, "starts to jam the links"), (j.linkjam.off_s, "stops jamming the links")):
                    if abs(t - at) < dt / 2:
                        say(k, "linkjam", f"{j.name} {word}", j.id)
            up_js = max((j.linkjam.uplink_dbw for j in cutting if j.linkjam.uplink_dbw is not None), default=-np.inf) - R.relay_erp_dbw
            for s in search:
                mode = 0
                if net and self.command is not None and alive(s):
                    if s.link == "land":
                        mode = 1
                    elif s.link == "radio":
                        radio, relay, cut = bool(steady[s.id][k]), R.relay, False
                        here = [j for j in cutting if self.sight(j, self.command)[k]]
                        if here:                                             # jamming over this sender's signal at the command post's receiver: powers, and the two ranges squared
                            rs = max(float(self._range_km(s.path[k], self.command.path[k])), 0.1)
                            js = max(j.linkjam.erp_dbw - 20 * np.log10(float(self._range_km(j.path[k], self.command.path[k])) / rs) for j in here) - R.link_erp_dbw
                            S["link_js"][s.id][k] = js
                            if radio and js > allow_db:
                                radio, cut = False, True
                        if not radio and relay and up_js > allow_db:
                            relay, cut = False, True
                        mode = 2 if radio else 3 if relay else 4 if cut else 0
                if k and mode != S["link"][s.id][k - 1] and s.link == "radio" and mode:
                    say(k, "cut" if mode == 4 else "link", f"{s.name} is cut off from the command post: its links are jammed" if mode == 4 else
                        f"{s.name} reaches the command post {'by radio' if mode == 2 else 'through the relay satellite'}", s.id)
                S["link"][s.id][k] = mode

            # search radars: one look a turn
            for s in search:
                r = s.radar
                if on[s.id]:                                                 # how far it sees a 1 m^2 target toward the lead aircraft, for the picture of its reach
                    rk = float(self._range_km(s.path[k], lead.path[k]))
                    jn = self._jam_over_noise(s, lead, k, [j for j in jammers if j.jammer.standoff and alive(j)], rk, extra_db=extra)
                    S["reach"][s.id][k] = min(r.detect_km * (1.0 + jn) ** -0.25, r.reach_km)
                    for key, beam in (("cover", False), ("notch", True)):       # its reach all round, and toward the jammer itself, where no sidelobe protects it
                        jb = self._jam_over_noise(s, lead, k, [j for j in jammers if j.jammer.standoff and alive(j)], rk, extra_db=extra, in_beam=beam)
                        S[key][s.id][k] = min(r.detect_km * (1.0 + jb) ** -0.25, r.reach_km)
                if not on[s.id] or k % max(1, int(round(r.scan_s / dt))) != (sum(map(ord, s.id)) % max(1, int(round(r.scan_s / dt)))):
                    for a in self.blue_air:
                        S["track"][(s.id, a.id)][k] = tracked[(s.id, a.id)] and on[s.id]
                    continue
                for a in self.blue_air:
                    key, hit = (s.id, a.id), False
                    if alive(a) and self.sight(s, a)[k]:
                        rk = float(self._range_km(s.path[k], a.path[k]))
                        if rk <= r.reach_km:
                            snr = float(r.snr_db(rk, a.rcs_m2))
                            jn = self._jam_over_noise(s, a, k, [j for j in jammers if alive(j)], rk, extra_db=extra) if jammers else 0.0
                            hit = rng.random() < float(detection_probability(snr - 10 * np.log10(1.0 + jn)))
                    h = hits[key]
                    h.append(hit)
                    del h[:-3]
                    was = tracked[key]
                    tracked[key] = sum(h) >= 2 if not was else any(h)
                    S["track"][key][k] = tracked[key]
            for a in self.blue_air:
                seen = any(tracked[(s.id, a.id)] and 0 < S["link"][s.id][k] < 4 for s in search)
                S["picture"][a.id][k] = seen
                if seen and first_seen is None and a.role != "jammer":
                    first_seen = t
                    holder = next(s for s in search if tracked[(s.id, a.id)] and 0 < S["link"][s.id][k] < 4)
                    say(k, "warning", f"{holder.name} puts {a.name} in the defender's picture", holder.id, a.id)

            # fire-control radars: acquire, lock, count exposure
            for f in fire:
                r = f.radar
                if not on[f.id]:
                    for a in self.blue_air:
                        locked[(f.id, a.id)], progress[(f.id, a.id)], held_for[(f.id, a.id)] = False, 0.0, 0.0
                    continue
                held = before = sum(locked[(f.id, a.id)] for a in self.blue_air)
                newest = None
                for a in sorted(self.blue_air, key=lambda a: float(self._range_km(f.path[k], a.path[k]))):
                    key = (f.id, a.id)
                    if not alive(a):                                          # nothing left to hold
                        held -= int(locked[key])
                        locked[key], progress[key], held_for[key] = False, 0.0, 0.0
                        continue
                    rk = float(self._range_km(f.path[k], a.path[k]))
                    seen = rk <= r.reach_km and bool(self.sight(f, a)[k])
                    jn = self._jam_over_noise(f, a, k, [j for j in jammers if alive(j)], rk, extra_db=extra) if jammers and seen else 0.0
                    s_db = float(r.snr_db(rk, a.rcs_m2)) - 10 * np.log10(1.0 + jn)
                    if locked[key]:
                        ok = seen and rng.random() < float(detection_probability(s_db + 6.0))
                        misses[key] = 0 if ok else misses[key] + 1
                        if misses[key] >= 4:
                            locked[key], progress[key], held = False, 0.0, held - 1
                        elif rk <= r.engage_km:
                            exposed[a.id] += dt
                        held_for[key] = held_for[key] + dt if locked[key] and rk <= r.engage_km else 0.0
                    else:
                        cued = bool(S["picture"][a.id][k])
                        if not seen or float(detection_probability(s_db - (0.0 if cued else r.alone_db))) < 0.5:
                            progress[key] = max(0.0, progress[key] - dt)
                        else:
                            progress[key] += dt * (1.0 if cued else r.cue_s / r.alone_s)
                            if progress[key] >= r.cue_s and held < r.channels:
                                locked[key], misses[key], held = True, 0, held + 1
                                newest = newest or (a, cued)
                    S["lock"][key][k] = locked[key]
                if before == 0 and held:                                     # the log notes a battery gaining and losing its targets, not every aircraft
                    say(k, "lock", f"{f.name} locks {newest[0].name}" + (", cued by the picture" if newest[1] else ", searching alone"), f.id, newest[0].id)
                elif before and held == 0:
                    say(k, "break", f"{f.name} has no aircraft left in its beam", f.id)

            exposure_t[k] = sum(exposed.values())

            # the batteries shoot: one missile at a time for each aircraft they have held long enough
            for f in fire if shoot else []:
                if not on[f.id] or rounds[f.id] <= 0 or t < ready_at[f.id]:
                    continue
                for a in sorted(self.blue_air, key=lambda a: float(self._range_km(f.path[k], a.path[k]))):
                    if not alive(a) or held_for[(f.id, a.id)] < R.sam_after_s or any(m["kind"] == "sam" and m["target"] == a.id and m["t1"] is None for m in missiles):
                        continue
                    rounds[f.id], ready_at[f.id] = rounds[f.id] - 1, t + R.sam_reload_s
                    missiles.append({"id": f"M{len(missiles) + 1}", "kind": "sam", "shooter": f.id, "target": a.id, "t0": t, "t1": None, "pos": f.path[k].copy(),
                                     "from": f.path[k].tolist(), "track": [f.path[k].tolist()], "step_s": 2 * dt})
                    say(k, "fire", f"{f.name} fires at {a.name}", f.id, a.id)
                    break
            for m in missiles:
                if m["kind"] != "sam" or m["t1"] is not None or m["t0"] == t:
                    continue
                f, a, pos = self.by_id[m["shooter"]], self.by_id[m["target"]], m["pos"]
                tp = a.path[k]
                step, left = R.sam_speed_kms * dt, float(self._range_km(pos, tp))
                d = np.array([tp[0] - pos[0], tp[1] - pos[1], (tp[2] - pos[2]) / 1e3])
                d *= step / max(float(np.linalg.norm(d)), 1e-9)
                if not (alive(a) and on[f.id] and locked[(f.id, a.id)]):       # it needs the battery's lock all the way: without it, it flies straight on for a few seconds
                    on_s = 6.0
                    end = pos + np.array([d[0], d[1], d[2] * 1e3]) * (on_s / dt)
                    why = "destroyed" if not alive(f) else "dark" if not on[f.id] else "lock"          # what took the guidance away
                    m.update(t1=t + on_s, outcome="unguided", why=why, miss_m=None, kill=False, end=end.tolist())
                    m["track"].append(m["end"])
                    say(k, "wide", {"destroyed": f"{f.name} is destroyed", "dark": f"{f.name} goes dark", "lock": f"{f.name} loses {a.name}"}[why] + ", and its missile flies wide", f.id, a.id)
                    continue
                if left > step:
                    m["pos"] = pos + np.array([d[0], d[1], d[2] * 1e3])
                    if int(round((t - m["t0"]) / dt)) % 2 == 0:
                        m["track"].append(m["pos"].tolist())
                    continue
                m["track"].append(tp.tolist())
                if cm and towed[a.id] > 0:                                    # the towed decoy is the brighter target at the end
                    towed[a.id] -= 1
                    m.update(t1=t, outcome="towed", miss_m=None, kill=False, end=tp.tolist())
                    say(k, "towed", f"The missile takes {a.name}'s towed decoy", f.id, a.id)
                    continue
                widened = cm and chaff[a.id] > 0
                chaff[a.id] -= int(widened)
                sigma = R.sam_sigma_m * (R.chaff_x if widened else 1.0)
                miss = float(sigma * np.sqrt(-2.0 * np.log(1.0 - rng.random())))
                m.update(t1=t, sigma_m=round(sigma, 1), outcome="chaff" if widened else "guided", miss_m=round(miss, 1), kill=bool(miss <= R.sam_lethal_m), end=tp.tolist())
                if m["kill"]:
                    dead_at[a.id] = t
                    say(k, "down", f"{f.name}'s missile passes {miss:.0f} m from {a.name} and brings it down" + (", chaff or not" if widened else ""), f.id, a.id)
                else:
                    say(k, "miss", f"{f.name}'s missile passes {miss:.0f} m from {a.name}" + (", thrown off by chaff" if widened else ": a miss"), f.id, a.id)

            # navigation jamming
            for a in self.blue_air:
                for g in navjam:
                    if self.sight(g, a)[k] and gnss_js_db(g.erp_dbw, self._range_km(g.path[k], a.path[k])) >= R.gnss_threshold_db:
                        S["denied"][a.id][k] = True

            # escorts: bearings, a shared position, and missiles
            for r_u in self.red_radars:
                heard = [e for e in escorts if alive(e) and on[r_u.id] and self.sight(e, r_u)[k]]
                for e in heard:
                    S["hear"][(e.id, r_u.id)][k] = True
                if len(heard) >= 2 and k % 5 == 0:
                    rp = r_u.path[k]
                    brg = [np.degrees(np.arctan2(rp[0] - e.path[k][0], rp[1] - e.path[k][1])) + rng.normal(0, R.bearing_deg) for e in heard]
                    p = cross_bearings([e.path[k][:2] for e in heard], brg)
                    err = float(np.hypot(*(p - rp[:2])))
                    if r_u.id not in fixes and r_u.radar.role == "fire":
                        say(k, "fix", f"The escorts hear {r_u.name}: their two bearings cross {err:.1f} km from it", heard[0].id, r_u.id)
                    fixes.setdefault(r_u.id, [])
                    if k % 20 == 0 or not fixes[r_u.id]:
                        fixes[r_u.id].append([t, round(float(p[0]), 2), round(float(p[1]), 2), round(err, 2)])
                if not arm or r_u.radar.role != "fire" or r_u.id not in fixes or not any(locked[(r_u.id, a.id)] for a in self.blue_air):
                    continue
                if any(m["target"] == r_u.id and m["t1"] is None for m in missiles):
                    continue
                shooters = [e for e in heard if arms[e.id] > 0 and float(self._range_km(e.path[k], r_u.path[k])) <= R.arm_range_km]
                if shooters:
                    e = min(shooters, key=lambda e: float(self._range_km(e.path[k], r_u.path[k])))
                    arms[e.id] -= 1
                    missiles.append({"id": f"M{len(missiles) + 1}", "kind": "arm", "shooter": e.id, "target": r_u.id, "t0": t, "t1": None, "pos": e.path[k].copy(),
                                     "from": e.path[k].tolist(), "lost": None, "seen": False, "decoy": False, "denied_s": 0.0, "track": [e.path[k].tolist()], "step_s": 4 * dt})
                    say(k, "launch", f"{e.name} fires an anti-radiation missile at {r_u.name}", e.id, r_u.id)

            for m in missiles:
                if m["kind"] != "arm" or m["t1"] is not None or m["t0"] == t:
                    continue
                tu = self.by_id[m["target"]]
                tp, pos = tu.path[k], m["pos"]
                left = float(self._range_km(pos, tp))
                sees = bool(self.sheet.sees(pos, tp))
                decoy = decoys.get(tu.id)
                if on[tu.id] and sees:
                    m["lost"], m["decoy"], aim = None, False, tp
                else:
                    if m["lost"] is None:
                        m["lost"] = {"t": t, "left_km": left}
                    if decoy is not None and S["radiating"][decoy.id][k] and bool(self.sheet.sees(pos, decoy.path[k])):
                        m["decoy"] = True
                    aim = decoy.path[k] if m["decoy"] and decoy is not None else tp
                    if any(bool(self.sheet.sees(g.path[k], pos)) and gnss_js_db(g.erp_dbw, self._range_km(g.path[k], pos)) >= R.gnss_threshold_db for g in navjam):
                        m["denied_s"] += dt
                # the defender's warning: its own radar picks the missile up
                if emcon and on[tu.id] and sees and not m["seen"]:
                    snr = float(tu.radar.snr_db(left, R.arm_rcs_m2))
                    jn = self._jam_over_noise(tu, pos, k, [j for j in jammers if alive(j)], left, missile=True, extra_db=extra) if jammers else 0.0
                    if rng.random() < float(detection_probability(snr - 10 * np.log10(1.0 + jn))):
                        m["seen"] = True
                        go_dark_at[tu.id] = min(go_dark_at[tu.id], t + R.react_s)
                        say(k, "alarm", f"{tu.name} sees the missile {left:.0f} km out", tu.id)
                step = R.arm_speed_kms * dt
                if left <= step:
                    if m["decoy"]:
                        sigma, outcome = R.homing_m, "decoy"
                    elif m["lost"] is None:
                        sigma, outcome = R.homing_m, "homing"
                    else:
                        nav = np.hypot(R.nav_m, R.drift_mps * m["denied_s"])
                        sigma, outcome = float(np.hypot(np.radians(R.seeker_deg) * m["lost"]["left_km"] * 1e3, nav)), "memory"
                    miss = float(sigma * np.sqrt(-2.0 * np.log(1.0 - rng.random())))
                    m.update(t1=t, sigma_m=round(sigma, 1), outcome=outcome, miss_m=round(miss, 1), end=(decoy.path[k] if m["decoy"] else tp).tolist())
                    m["track"].append(m["end"])
                    victim = decoy if m["decoy"] else tu
                    m["kill"] = bool(miss <= R.lethal_m)
                    if m["kill"]:
                        dead_at[victim.id] = t
                        say(k, "kill", f"The missile lands {miss:.0f} m from {victim.name} and destroys it", m["shooter"], victim.id)
                    else:
                        say(k, "miss", f"The missile lands {miss:.0f} m from {tu.name}: a miss", m["shooter"], tu.id)
                else:
                    d = np.array([aim[0] - pos[0], aim[1] - pos[1], (aim[2] - pos[2]) / 1e3])
                    d *= step / np.linalg.norm(d)
                    m["pos"] = pos + np.array([d[0], d[1], d[2] * 1e3])
                    if int(round((t - m["t0"]) / dt)) % 4 == 0:
                        m["track"].append(m["pos"].tolist())

        for m in missiles:
            m.pop("pos")
            if m["t1"] is None:
                m.update(t1=(K - 1) * dt, outcome="flying", miss_m=None, kill=False, end=m["track"][-1])
        runs = lambda d: {("|".join(key) if isinstance(key, tuple) else key): _runs(v) for key, v in d.items() if np.any(v)}   # noqa: E731
        link_runs = {sid: [[a, b, int(v[a])] for mode in (2, 3, 4) for a, b in _runs(v == mode)] for sid, v in S["link"].items() if self.by_id[sid].link == "radio"}
        noise = [j.jammer for j in jammers if j.jammer.standoff]
        ups = [j.linkjam.uplink_dbw for j in cutters if j.linkjam.uplink_dbw is not None]
        blue = {a.id for a in self.blue_air}
        return {"flags": {"jam": jam, "arm": arm, "emcon": emcon, "gnss": gnss, "cancel": cancel, "net": net, "shoot": shoot, "cm": cm, "agile": agile, "linkjam": linkjam, "hop": hop},
                "jam_s": [min(j.on_s for j in noise), min(max(j.off_s for j in noise), (K - 1) * dt)] if noise else None,   # when the stand-off noise is on
                "linkjam_s": [min(j.linkjam.on_s for j in cutters), min(max(j.linkjam.off_s for j in cutters), (K - 1) * dt)] if cutters else None,
                "link_js": {sid: [None if np.isnan(x) else round(float(x), 1) for x in v[::4]] for sid, v in S["link_js"].items()} if cutters else {},
                "uplink_js_db": round(max(ups) - R.relay_erp_dbw, 1) if ups else None,
                "summary": {"exposure_s": round(sum(exposed.values()), 1), "exposed_s": exposed, "first_seen_s": first_seen, "missiles": sum(m["kind"] == "arm" for m in missiles),
                            "sams": sum(m["kind"] == "sam" for m in missiles), "lost": [u for u, td in dead_at.items() if np.isfinite(td) and u in blue],
                            "kills": [u for u, td in dead_at.items() if np.isfinite(td) and u not in blue],
                            "off_air_s": {u.id: round(float(np.sum(~S["radiating"][u.id]) * dt), 1) for u in fire}},
                "events": events, "missiles": missiles, "dead_at": {u: td for u, td in dead_at.items() if np.isfinite(td)},
                "radiating": runs(S["radiating"]), "track": runs(S["track"]), "picture": runs(S["picture"]), "lock": runs(S["lock"]), "link": link_runs,
                "denied": runs(S["denied"]), "hear": runs(S["hear"]), "exposure_t": np.round(exposure_t[::4]).astype(int).tolist(), "notch": {sid: np.round(v[::4], 1).tolist() for sid, v in S["notch"].items()}, "cover": {sid: np.round(v[::4], 1).tolist() for sid, v in S["cover"].items()}, "reach": {sid: np.round(v[::4], 1).tolist() for sid, v in S["reach"].items()}, "fixes": fixes}
