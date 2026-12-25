"""Turn bridge snapshots from CMO into a scene the spectrum analyzer can show.

The analyzer (``docs/specan``, :mod:`ew_toolbox.specan.core`) wants units with tracks, emitters with
signal parameters and timelines, receivers, and the loss on every path. CMO's Lua gives positions, which
sensors are on and what the player's side has heard, but no frequencies or pulse parameters. So each active
sensor becomes a generic emitter of a class chosen from its role and range: search, surface/navigation,
acquisition or fire control. Its band, pulse width, repetition interval and scan come from that class, and
the exact frequency from a hash of its database id, so every radar of a type sits on the same frequency
and different types are spread across the band. All of it is invented; only the names come from the game.

There is no relief here: the loss on each path is diffraction over a smooth 4/3 Earth (ITU-R P.526) once
the path is beyond the radio horizon. Positions are on a flat east/north grid around the player's units.
"""

from __future__ import annotations

import base64
import hashlib
import math
from collections import OrderedDict

import numpy as np

from ..sea.rays import smooth_earth_db
from ..terrain.model import radio_horizon_km
from .bridge import Snapshot

STEP_S = 2.0
WINDOW_S = 900.0
LOSS_STEPS_PER_DB = 2
KM_PER_DEG_LAT = 110.574

# Generic emitter classes. band is the frequency range the class spreads over, by database id.
CLASSES = {
    "search": dict(erp_dbw=80.0, ref_km=200.0, band=((1.215e9, 1.40e9), (2.70e9, 3.10e9)), pw_s=(10e-6, 30e-6), pri_s=(1.5e-3, 3.0e-3), scan_s=(6.0, 12.0), beam_deg=2.5, floor_db=-27.0),
    "nav": dict(erp_dbw=48.0, ref_km=40.0, band=((9.30e9, 9.50e9),), pw_s=(0.1e-6, 0.5e-6), pri_s=(0.5e-3, 1.0e-3), scan_s=(2.0, 3.0), beam_deg=1.5, floor_db=-25.0),
    "acq": dict(erp_dbw=72.0, ref_km=150.0, band=((5.40e9, 5.90e9),), pw_s=(1e-6, 3e-6), pri_s=(200e-6, 400e-6), scan_s=(2.0, 4.0), beam_deg=2.0, floor_db=-28.0),
    "fire": dict(erp_dbw=78.0, ref_km=100.0, band=((8.50e9, 9.90e9),), pw_s=(0.3e-6, 1e-6), pri_s=(40e-6, 120e-6), scan_s=(1.0, 2.0), beam_deg=1.5, floor_db=-30.0),
}
RADAR_TYPES = range(2001, 2100)          # CMO's sensor type codes for radars (2001 in every scenario seen so far)


def sensor_class(role: int, max_range_nm: float) -> str:
    """Generic class from CMO's sensor role code (as far as the codes seen so far go) and its range."""
    if role == 2028:                     # surface search and navigation
        return "nav"
    if 2200 <= role < 2300:              # fire control, illumination
        return "fire"
    if 2100 <= role < 2200:              # target acquisition
        return "acq"
    if 2000 <= role < 2100:              # air and surface search
        return "search" if max_range_nm >= 60 else "nav"
    return "search" if max_range_nm >= 120 else "acq"


def _u(key: str, salt: str) -> float:
    return int.from_bytes(hashlib.sha1(f"{key}|{salt}".encode()).digest()[:4], "big") / 2**32


def emitter_params(dbid: int, role: int, max_range_nm: float) -> dict:
    """Notional signal parameters for one sensor type; the same database id always gets the same ones."""
    cls = sensor_class(role, max_range_nm)
    c, key = CLASSES[cls], str(dbid)
    bands = c["band"]
    lo, hi = bands[int(_u(key, "band") * len(bands)) % len(bands)]
    f = round((lo + (hi - lo) * _u(key, "f")) / 1e6) * 1e6
    span = lambda r, s: r[0] + (r[1] - r[0]) * _u(key, s)          # noqa: E731
    range_km = max(5.0, max_range_nm * 1.852)
    erp = c["erp_dbw"] + float(np.clip(20 * math.log10(range_km / c["ref_km"]), -10.0, 10.0))   # a longer-ranged set of a class is stronger
    return dict(kind="pulse", f_hz=f, pw_s=float(span(c["pw_s"], "pw")), pri_s=float(span(c["pri_s"], "pri")), erp_dbw=round(erp, 1),
                ant=dict(type="scan", period_s=round(float(span(c["scan_s"], "scan")), 2), phase=0.0, beam_deg=c["beam_deg"], floor_db=c["floor_db"]),
                cls=cls)


def _mast_m(unit_type: str) -> float:
    t = unit_type.lower()
    if "aircraft" in t or "air" == t or "helo" in t:
        return 0.0
    if "ship" in t or "sub" in t:
        return 20.0
    return 10.0


class LiveScene:
    """Collects snapshots and writes the analyzer's scene from the last ``window_s`` of them."""

    def __init__(self, receivers=None, max_receivers: int = 8, step_s: float = STEP_S, window_s: float = WINDOW_S, nf_db: float = 8.0,
                 db_paths=None, log=None):
        self.want = [r.lower() for r in receivers] if receivers else None
        self.max_receivers, self.step_s, self.window_s, self.nf_db = max_receivers, step_s, window_s, nf_db
        self.snaps: OrderedDict = OrderedDict()                     # scenario time -> Snapshot
        self.t0 = None
        self.ref = None
        self.names: dict = {}
        self.types: dict = {}
        self.sides: dict = {}
        self.player = ""
        self.skipped_types: dict = {}
        self.db_paths, self.db, self.log = list(db_paths or []), None, log

    def add(self, snap: Snapshot) -> None:
        if self.t0 is None:
            self.t0 = snap.time
            mine = [u for u in snap.units.values() if u.side == snap.player] or list(snap.units.values())
            if mine:
                self.ref = (float(np.mean([u.lat for u in mine])), float(np.mean([u.lon for u in mine])))
            else:
                self.ref = (0.0, 0.0)
        self.player = snap.player
        if self.db is None and self.db_paths:
            sensors = [(d, nm) for u in snap.units.values() for d, _, _, _, nm in u.sensors]
            if sensors:
                from .db import choose

                self.db = choose(self.db_paths, sensors, log=self.log)
                self.db_paths = []                                  # choose once
        self.snaps[snap.time] = snap
        for u in snap.units.values():
            self.names[u.guid], self.types[u.guid], self.sides[u.guid] = u.name, u.type, u.side
        while self.snaps and next(iter(self.snaps)) < snap.time - self.window_s:
            self.snaps.popitem(last=False)

    def enu(self, lat, lon):
        lat0, lon0 = self.ref
        return (np.asarray(lon) - lon0) * KM_PER_DEG_LAT * 1.00336 * math.cos(math.radians(lat0)), (np.asarray(lat) - lat0) * KM_PER_DEG_LAT

    def _receivers(self, last: Snapshot) -> list:
        mine = [u for u in last.units.values() if u.side == last.player]
        if self.want:
            chosen = [u for u in mine if any(w in u.name.lower() for w in self.want)]
        else:
            # airborne aircraft first (moving and off the ground), then the rest of the aircraft, then everything else
            def rank(u):
                air = "aircraft" in u.type.lower()
                flying = air and (u.speed_kt > 30 or u.alt_m > 100)
                return (0 if flying else 1 if air else 2, -u.speed_kt)

            chosen = sorted(mine, key=rank)[: self.max_receivers]
        return chosen

    def scene(self) -> dict | None:
        """The analyzer's scene, or None before the first snapshot. Times run from the first snapshot."""
        if not self.snaps:
            return None
        snaps = list(self.snaps.values())
        last = snaps[-1]
        t_first = snaps[0].time - self.t0
        t_last = last.time - self.t0
        grid = np.arange(0.0, t_last + 1e-9, self.step_s)
        steps = len(grid)
        times = np.array([s.time - self.t0 for s in snaps])
        guids = list(OrderedDict.fromkeys(g for s in snaps for g in s.units))

        # tracks: each unit's position on the grid, held before it first shows and after it last shows
        tracks = {}
        for g in guids:
            ts, la, lo, al = [], [], [], []
            for s, t in zip(snaps, times):
                u = s.units.get(g)
                if u is not None:
                    ts.append(t)
                    la.append(u.lat)
                    lo.append(u.lon)
                    al.append(u.alt_m + _mast_m(u.type))
            e, n = self.enu(np.interp(grid, ts, la), np.interp(grid, ts, lo))
            z = np.interp(grid, ts, al)
            tracks[g] = [np.round(e, 3).tolist(), np.round(n, 3).tolist(), np.round(z, 1).tolist()]

        # emitters: one per unit and sensor type that was on at any time in the window
        emitters, on = OrderedDict(), {}
        for s, t in zip(snaps, times):
            for u in s.units.values():
                for dbid, role, stype, rng, name in u.sensors:
                    eid = f"{u.guid}-{dbid}"
                    if eid not in emitters:
                        p = self.db.params(dbid, name) if self.db is not None else None
                        if p is None and stype not in RADAR_TYPES:
                            self.skipped_types[stype] = name
                            continue
                        p = p or emitter_params(dbid, role, rng)
                        p["ant"]["phase"] = round(_u(u.guid + str(dbid), "phase"), 4)
                        emitters[eid] = dict(id=eid, unit=u.guid, name=f"{u.name}: {name}", sensor=name, dbid=dbid, role=role, **p)
                    on.setdefault(eid, []).append(t)
        runs = {}
        for eid, ts in on.items():
            r = []
            for t in sorted(set(ts)):
                if r and t - r[-1][1] <= self.step_s * 1.5 + 1e-9:
                    r[-1][1] = t + self.step_s
                else:
                    r.append([t, t + self.step_s])
            runs[eid] = [[round(float(a), 3), round(float(b), 3)] for a, b in r]

        # a fire-control radar stares at what it is engaging; CMO's Lua does not say what that is, so take the
        # nearest platform of another side when the radar was last on
        for eid, e in emitters.items():
            if e["cls"] != "fire":
                continue
            k = int(round(min(runs[eid][-1][0], t_last) / self.step_s))
            ex, ey = tracks[e["unit"]][0][min(k, steps - 1)], tracks[e["unit"]][1][min(k, steps - 1)]
            others = [g for g in guids if self.sides[g] != self.sides[e["unit"]]]
            if others:
                near = min(others, key=lambda g: math.hypot(tracks[g][0][min(k, steps - 1)] - ex, tracks[g][1][min(k, steps - 1)] - ey))
                e["ant"] = dict(type="toward", toward=near, beam_deg=e["ant"]["beam_deg"], floor_db=e["ant"]["floor_db"])
                e["target"] = self.names[near]

        # what the player's side heard, matched to emitters by the real unit and the sensor's database id
        heard = {}
        for em in last.emissions:
            eid = f"{em.actual}-{em.dbid}" if em.actual else ""
            if eid in emitters:
                heard[eid] = round(em.age_s, 1)

        receivers = self._receivers(last)
        rx_out, loss = [], {}
        for r in receivers:
            own = [eid for eid, e in emitters.items() if e["unit"] == r.guid]
            rx_out.append(dict(id=r.guid, name=r.name, nf_db=self.nf_db, blank=own))
            rt = np.asarray(tracks[r.guid], float)
            loss[r.guid] = {}
            for eid, e in emitters.items():
                if eid in own:
                    continue
                et = np.asarray(tracks[e["unit"]], float)
                d_km = np.hypot(rt[0] - et[0], rt[1] - et[1])
                h1, h2 = np.maximum(et[2], 1.0), np.maximum(rt[2], 1.0)
                horizon = np.array([radio_horizon_km(a, b) for a, b in zip(h1, h2)])
                beyond = d_km > horizon
                db = np.zeros(steps)
                if beyond.any():
                    db[beyond] = np.clip(-smooth_earth_db(d_km[beyond] * 1e3, h1[beyond], h2[beyond], e["f_hz"]), 0.0, 127.0)
                q = np.clip(np.rint(db * LOSS_STEPS_PER_DB), 0, 255).astype(np.uint8)
                loss[r.guid][eid] = base64.b64encode(q.tobytes()).decode("ascii")

        units = [dict(id=g, name=self.names[g], label=self.names[g][:18], side="blue" if self.sides[g] == self.player else "red",
                      role=self.types[g].lower(), flies="aircraft" in self.types[g].lower()) for g in guids]
        allpos = np.array([[min(v[0]), max(v[0]), min(v[1]), max(v[1])] for v in tracks.values()])
        pad = 20.0
        extent = [float(allpos[:, 0].min() - pad), float(allpos[:, 1].max() + pad), float(allpos[:, 2].min() - pad), float(allpos[:, 3].max() + pad)]
        variant = dict(label=f"Live from CMO ({self.player})", route="live", agile=False, hop=False, on=runs, lock={}, dead={},
                       events=[], heard=heard)
        return dict(id="specan", live=True, sheet="cmo", duration=float(t_last), first=float(t_first), step_s=self.step_s, steps=steps,
                    scenario_time=last.time, extent=extent, coast=self.coast(extent),
                    units=units, tracks={"live": tracks}, emitters=list(emitters.values()), receivers=rx_out, loss={"live": loss},
                    loss_steps_per_db=LOSS_STEPS_PER_DB, variants={"live": variant}, order=["live"], default="live")

    def coast(self, extent) -> list:
        """The world's coastlines (Natural Earth 1:110m, bundled) inside the extent, on the same grid."""
        from pathlib import Path

        d = np.load(Path(__file__).resolve().parent.parent / "data" / "world_110m.npz")
        out, i = [], 0
        for n in d["lengths"]:
            lonlat = d["lonlat"][i:i + n].astype(float)
            i += n
            e, nn = self.enu(lonlat[:, 1], lonlat[:, 0])
            inside = (e > extent[0]) & (e < extent[1]) & (nn > extent[2]) & (nn < extent[3])
            if inside.any():
                out.append(np.round(np.c_[e, nn], 1).tolist())
        return out
