"""Read the snapshots that ``ewtb_snap.lua`` writes from inside Command: Modern Operations.

The Steam edition of CMO turns Lua's file access off, but ``ScenEdit_ExportInst`` still writes a unit
file into the game's ``ImportExport`` folder, and the file's ``Comments`` field takes any text. The bridge
script puts one snapshot of the scenario there every few seconds of scenario time (``EWTB2;...``, the
format is described at the top of ``lua/ewtb_snap.lua``). This module finds that file, reads it when it
changes and parses the snapshot.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

DEFAULT_CMO = r"C:\Program Files (x86)\Steam\steamapps\common\Command - Modern Operations"
LUA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lua")
LUA_FILES = ("ewtb_install.lua", "ewtb_snap.lua", "ewtb_uninstall.lua")


@dataclass
class Unit:
    guid: str
    side: str
    name: str
    type: str
    lat: float
    lon: float
    alt_m: float
    heading: float
    speed_kt: float
    sensors: list = field(default_factory=list)       # (dbid, role, type, max range nm, name), active only


@dataclass
class Emission:
    contact: str
    name: str
    type: str
    lat: float
    lon: float
    alt_m: float
    dbid: int
    role: int
    age_s: float
    emitter: str
    actual: str                                       # the real unit's guid, when CMO gives it


@dataclass
class Snapshot:
    time: float                                       # scenario time, seconds (CMO's clock)
    player: str
    units: dict                                       # guid -> Unit
    emissions: list
    raw: str = ""


def _f(x: str, default: float = 0.0) -> float:
    try:
        return float(x)
    except ValueError:
        return default


def parse(comment: str) -> Snapshot:
    """One ``EWTB2;...`` snapshot."""
    parts = comment.split(";")
    if len(parts) < 3 or parts[0] != "EWTB2":
        raise ValueError("not an ew_toolbox bridge snapshot (it should start with EWTB2;)")
    snap = Snapshot(time=_f(parts[1]), player=parts[2], units={}, emissions=[], raw=comment)
    last = None
    for rec in parts[3:]:
        f = rec.split(",")
        kind = f[0]
        if kind == "U" and len(f) >= 10:
            last = Unit(f[1], f[2], f[3], f[4], _f(f[5]), _f(f[6]), _f(f[7]), _f(f[8]), _f(f[9]))
            snap.units[last.guid] = last
        elif kind == "S" and len(f) >= 7:
            unit = snap.units.get(f[1], last)
            if unit is not None:
                unit.sensors.append((int(_f(f[2])), int(_f(f[3])), int(_f(f[4])), _f(f[5]), f[6]))
        elif kind == "E" and len(f) >= 11:
            snap.emissions.append(Emission(f[1], f[2], f[3], _f(f[4]), _f(f[5]), _f(f[6]), int(_f(f[7])), int(_f(f[8])),
                                           _f(f[9]), f[10], f[11] if len(f) > 11 else ""))
    return snap


def read_inst(path: str) -> Snapshot | None:
    """The snapshot in a bridge ``.inst`` file, or None if the file holds none (or is being written)."""
    try:
        with open(path, encoding="utf-8-sig") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return None
    comment = doc.get("Comments") or ""
    if not comment.startswith("EWTB2;"):
        return None
    return parse(comment)


def inst_path(cmo_dir: str = DEFAULT_CMO, name: str = "ewtb_live.inst") -> str:
    return os.path.join(cmo_dir, "ImportExport", name)


def watch(path: str, poll_s: float = 0.25, stop=None, sleep=time.sleep):
    """Yield each new snapshot as the file changes (by its time stamp and scenario time)."""
    seen_mtime, seen_t = None, None
    while not (stop and stop()):
        try:
            mtime = os.stat(path).st_mtime_ns
        except OSError:
            mtime = None
        if mtime is not None and mtime != seen_mtime:
            snap = read_inst(path)
            if snap is not None:
                seen_mtime = mtime
                if snap.time != seen_t:
                    seen_t = snap.time
                    yield snap
        sleep(poll_s)


def install(lua_dir: str) -> list:
    """Copy the bridge scripts into CMO's Lua folder. Returns the paths written."""
    import shutil

    out = []
    for name in LUA_FILES:
        dst = os.path.join(lua_dir, name)
        shutil.copyfile(os.path.join(LUA_DIR, name), dst)
        out.append(dst)
    return out
