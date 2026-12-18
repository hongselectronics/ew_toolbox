"""Tacview flight recordings in the ACMI 2.2 text format.

The format is public (Tacview technical documentation, "ACMI Telemetry File Format"). A file is

* two header lines, ``FileType=text/acmi/tacview`` and ``FileVersion=2.2``
* global properties on object 0, such as ``0,ReferenceTime=2026-01-01T12:00:00Z``
* frames: a line ``#seconds`` followed by one line per object that changed,
  ``id,T=longitude|latitude|altitude,Property=value``

Object ids are hexadecimal. Longitude and latitude are degrees east and north, written as offsets
from ``ReferenceLongitude`` and ``ReferenceLatitude``; altitude is metres above mean sea level.
An object with an attitude uses the six-field form ``longitude|latitude|altitude|roll|pitch|yaw``
and keeps that form for its whole life. A field left empty keeps its last value. Commas inside
text are escaped with a backslash. A line ``-id`` removes an object, and
``0,Event=Message|id|text`` puts a message on the timeline.

:class:`Recording` builds one in memory, frame by frame; :func:`read_acmi` parses one back, which is
how the tests check what was written.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

HEADER = ("FileType=text/acmi/tacview", "FileVersion=2.2")
ID_PROPERTIES = frozenset(["FocusedTarget", "Parent", "Next", "LockedTarget"] + [f"LockedTarget{i}" for i in range(2, 10)])
COLORS = ("Red", "Orange", "Yellow", "Green", "Cyan", "Blue", "Violet")


def _source() -> str:
    try:
        from importlib.metadata import version

        return "ew_toolbox " + version("ew-toolbox")
    except Exception:                                   # not installed as a package
        return "ew_toolbox"


def _num(value: float, places: int = 7) -> str:
    text = f"{float(value):.{places}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def escape(text) -> str:
    """Text as the format wants it: backslashes and commas escaped, line breaks turned into spaces."""
    return re.sub(r"\s*[\r\n]+\s*", " ", str(text)).replace("\\", "\\\\").replace(",", "\\,")


def _value(key: str, value) -> str:
    if key in ID_PROPERTIES and isinstance(value, (int, np.integer)):
        return f"{int(value):x}"
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return _num(value, 4)
    return escape(value)


class Recording:
    """An ACMI recording built in memory.

    ``ref_lat`` and ``ref_lon`` are the reference point that coordinates are written against, which keeps
    the numbers short; pick somewhere near the scene. Times are seconds after ``reference_time`` and
    must not go backwards.

        rec = Recording("Two aircraft", ref_lat=35, ref_lon=-107)
        ac = rec.put(rec.new_id(), 35.2, -106.9, 9000.0, heading=90.0, Type="Air+FixedWing", Name="Receiver")
        rec.at(1.0)
        rec.put(ac, 35.2, -106.898, 9000.0, heading=90.0)
        rec.save("flight.acmi")
    """

    def __init__(self, title: str = "", ref_lat: float = 0.0, ref_lon: float = 0.0,
                 reference_time: str = "2026-01-01T12:00:00Z", **info):
        self.ref_lat, self.ref_lon = float(ref_lat), float(ref_lon)
        self.info = {"ReferenceTime": reference_time, "ReferenceLongitude": _num(self.ref_lon),
                     "ReferenceLatitude": _num(self.ref_lat), "DataSource": _source(), "DataRecorder": "ew_toolbox",
                     "Title": title, **info}
        self.frames: list[tuple[float, list[str]]] = []
        self._fields: dict[int, int] = {}
        self._next_id = 0x100

    # -- building --------------------------------------------------------------------------------------------
    def new_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def at(self, t_s: float) -> "Recording":
        """Start (or stay in) the frame at ``t_s`` seconds."""
        t = round(float(t_s), 3)
        if self.frames and t < self.frames[-1][0]:
            raise ValueError(f"time goes backwards: {t} after {self.frames[-1][0]}")
        if not self.frames or t != self.frames[-1][0]:
            self.frames.append((t, []))
        return self

    def _lines(self) -> list[str]:
        if not self.frames:
            self.at(0.0)
        return self.frames[-1][1]

    def put(self, obj: int, lat: float, lon: float, alt_m: float, heading: float | None = None,
            roll: float | None = None, pitch: float | None = None, **props) -> int:
        """Place or move an object. Give ``heading`` (degrees from true north) for anything that points somewhere."""
        obj = int(obj)
        new = obj not in self._fields
        if new:
            self._fields[obj] = 3 if heading is None else 6
        coords = [_num(lon - self.ref_lon), _num(lat - self.ref_lat), _num(alt_m, 2)]
        if self._fields[obj] == 6:
            first = (0.0 if new else None)
            coords += ["" if v is None else _num(v, 2) for v in (first if roll is None else roll,
                                                                first if pitch is None else pitch, heading)]
        elif heading is not None:
            raise ValueError(f"object {obj:x} was first written without a heading and must stay that way")
        self._lines().append(f"{obj:x},T=" + "|".join(coords) + self._props(props))
        return obj

    def set(self, obj: int, **props) -> None:
        """Change properties of an object without moving it."""
        if int(obj) not in self._fields:
            raise ValueError(f"object {int(obj):x} has not been placed yet")
        if props:
            self._lines().append(f"{int(obj):x}" + self._props(props))

    @staticmethod
    def _props(props: dict) -> str:
        return "".join(f",{k}={_value(k, v)}" for k, v in props.items() if v is not None)

    def remove(self, obj: int) -> None:
        if self._fields.pop(int(obj), None) is not None:
            self._lines().append(f"-{int(obj):x}")

    def event(self, kind: str, text: str = "", *objs: int) -> None:
        self._lines().append("0,Event=" + "|".join([kind, *(f"{int(o):x}" for o in objs), escape(text)]))

    def message(self, text: str, *objs: int) -> None:
        """A message on Tacview's timeline, attached to the given objects."""
        self.event("Message", text, *objs)

    def bookmark(self, text: str) -> None:
        self.event("Bookmark", text)

    def outline(self, lat, lon, alt_m: float, ids=None, **props) -> list[int]:
        """A closed line through the given points, drawn as waypoints chained by their ``Next`` property.

        Pass the returned ids back in to move an outline that already exists.
        """
        lat, lon = np.atleast_1d(lat).astype(float), np.atleast_1d(lon).astype(float)
        fresh = ids is None
        ids = [self.new_id() for _ in lat] if fresh else list(ids)
        if len(ids) != len(lat):
            raise ValueError("an outline keeps the number of points it was made with")
        for k, obj in enumerate(ids):
            extra = dict(Type="Navaid+Static+Waypoint", Next=ids[(k + 1) % len(ids)], **props) if fresh else {}
            self.put(obj, lat[k], lon[k], alt_m, **extra)
        return ids

    # -- output ----------------------------------------------------------------------------------------------
    @property
    def duration_s(self) -> float:
        return self.frames[-1][0] - self.frames[0][0] if self.frames else 0.0

    def preamble(self) -> list[str]:
        """The header and the global properties, the lines that come before the first frame."""
        return [*HEADER, *(f"0,{k}={escape(v)}" for k, v in self.info.items() if v not in (None, ""))]

    def text(self) -> str:
        lines = self.preamble()
        for t, body in self.frames:
            lines.append("#" + _num(t, 3))
            lines.extend(body)
        return "\n".join(lines) + "\n"

    def save(self, path) -> int:
        """Write the file (UTF-8 with a byte-order mark, LF line ends). Returns the number of frames."""
        with open(path, "w", encoding="utf-8-sig", newline="\n") as f:
            f.write(self.text())
        return len(self.frames)


# ---------------------------------------------------------------------------------------------------- reading
@dataclass
class ObjectTrack:
    """One object as read back: its latest properties and where it was at each frame that moved it."""

    props: dict = field(default_factory=dict)
    samples: list = field(default_factory=list)         # (t, lat, lon, alt, roll, pitch, yaw), None where not given
    removed_at: float | None = None

    def position(self) -> np.ndarray:
        """Samples as an array: time, latitude, longitude, altitude."""
        return np.array([s[:4] for s in self.samples], float)


@dataclass
class Parsed:
    info: dict
    objects: dict
    events: list                                        # (t, kind, [ids], text)
    times: list

    def named(self, name: str) -> ObjectTrack:
        for o in self.objects.values():
            if name in (o.props.get("Name"), o.props.get("CallSign")):
                return o
        raise KeyError(name)


def _split(line: str, sep: str = ",") -> list[str]:
    parts = re.split(r"(?<!\\)" + re.escape(sep), line)
    return parts


def _unescape(text: str) -> str:
    return text.replace("\\,", ",").replace("\\\\", "\\")


def split_frames(text: str) -> tuple[list[str], list[tuple[float, list[str]]]]:
    """An ACMI text as (lines before the first frame, [(time, lines)]). Comment lines are dropped."""
    lines = [ln for ln in text.lstrip("\ufeff").replace("\r\n", "\n").split("\n") if ln and not ln.startswith("//")]
    if tuple(lines[:2]) != HEADER:
        raise ValueError("not an ACMI 2.2 text file: the first two lines must be " + " and ".join(HEADER))
    pre, frames = [], []
    for ln in lines:
        if ln.startswith("#"):
            frames.append((float(ln[1:]), []))
        elif frames:
            frames[-1][1].append(ln)
        else:
            pre.append(ln)
    return pre, frames


def read_acmi(source) -> Parsed:
    """Parse ACMI text (or the file at a path) back into objects, events and frame times."""
    text = str(source)
    if "\n" not in text:
        with open(source, encoding="utf-8-sig") as f:
            text = f.read()
    pre, frames = split_frames(text)
    info = {}
    for ln in pre[2:]:
        key, value = _split(ln)[1].split("=", 1)
        info[key] = _unescape(value)
    ref_lon, ref_lat = float(info.get("ReferenceLongitude", 0.0)), float(info.get("ReferenceLatitude", 0.0))
    objects: dict[int, ObjectTrack] = {}
    events = []
    for t, body in frames:
        for ln in body:
            if ln.startswith("-"):
                objects[int(ln[1:], 16)].removed_at = t
                continue
            parts = _split(ln)
            oid = int(parts[0], 16)
            for item in parts[1:]:
                key, value = item.split("=", 1)
                if oid == 0:
                    if key == "Event":
                        bits = _split(value, "|")
                        events.append((t, bits[0], [int(b, 16) for b in bits[1:-1]], _unescape(bits[-1])))
                    else:
                        info[key] = _unescape(value)
                    continue
                obj = objects.setdefault(oid, ObjectTrack())
                if key != "T":
                    obj.props[key] = _unescape(value)
                    continue
                raw = [None if v == "" else float(v) for v in value.split("|")]
                last = obj.samples[-1][1:] if obj.samples else (None,) * 6
                now = [raw[1] + ref_lat if raw[1] is not None else last[0], raw[0] + ref_lon if raw[0] is not None else last[1],
                       raw[2] if raw[2] is not None else last[2]]
                att = raw[3:6] if len(raw) >= 6 else [None] * 3
                now += [a if a is not None else b for a, b in zip(att, last[3:])]
                obj.props.setdefault("_fields", len(raw))
                if obj.props["_fields"] != len(raw):
                    raise ValueError(f"object {oid:x} changes its coordinate form")
                obj.samples.append((t, *now))
    return Parsed(info, objects, events, [t for t, _ in frames])
