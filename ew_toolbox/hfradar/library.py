"""The radar list and the matcher: which known radar a measured signal looks like.

The list that ships with the toolbox (``data/radars.json``) is built from open sources, each entry naming its own;
the idea of naming radars this way comes from uhf_satcom's HF Radar Analyser (https://x.com/uhf_satcom). A list
of your own, in the same format, is read from ``EW_TOOLBOX_RADARS`` (a file or a folder of ``.json`` files) or from
``~/.ew_toolbox/radars.json``, and its entries come first, so they win where both describe one radar.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).parent / "data" / "radars.json"
SAME_WAVEFORM = {"fmop": {"fmop"}, "fmcw": {"fmcw"}, "pulse": {"pulse", "amop"}, "coded": {"coded", "amop"}}


@dataclass
class Radar:
    name: str
    country: str
    kind: str
    mhz: tuple
    modes: list
    sites: list = field(default_factory=list)
    aliases: list = field(default_factory=list)
    notes: str = ""
    sources: list = field(default_factory=list)
    bands_mhz: list = field(default_factory=list)
    origin: str = ""                    # the file it came from


@dataclass
class Match:
    label: str                          # "29B6 Contayner", "like 29B6 Contayner?" or "not in the list"
    radar: Radar | None
    score: float                        # 0 to 1
    why: str


def _user_files() -> list:
    env = os.environ.get("EW_TOOLBOX_RADARS", "")
    out = []
    for part in [p for p in env.split(os.pathsep) if p]:
        p = Path(part).expanduser()
        out += sorted(p.glob("*.json")) if p.is_dir() else [p]
    home = Path("~/.ew_toolbox/radars.json").expanduser()
    if not env and home.exists():
        out.append(home)
    return out


def load(*paths, user: bool = True) -> list:
    """Radars from the given files (or the shipped list), plus your own list unless ``user`` is False."""
    files = [Path(p) for p in paths] or [HERE]
    if user:
        files = _user_files() + files
    seen, out = set(), []
    for f in files:
        data = json.loads(Path(f).read_text(encoding="utf-8"))
        for r in data.get("radars", []):
            if r["name"] in seen:
                continue
            seen.add(r["name"])
            out.append(Radar(name=r["name"], country=r.get("country", ""), kind=r.get("kind", ""),
                             mhz=tuple(r.get("mhz", (0, 1e9))), modes=r.get("modes", []), sites=r.get("sites", []),
                             aliases=r.get("aliases", []), notes=r.get("notes", ""), sources=r.get("sources", []),
                             bands_mhz=r.get("bands_mhz", []), origin=str(f)))
    return out


def _rate_fit(rate: float, rates: list) -> float:
    """1 when the measured rate is within a part in a thousand of a listed one, falling to 0 at 3 %."""
    if not rates:
        return 0.4                       # "varies widely": a rate tells nothing either way
    err = min(abs(rate - r) / r for r in rates)
    return float(max(0.0, 1 - max(0.0, err - 1e-3) / 0.03))


def _width_fit(width_khz: float, widths: list) -> float:
    """1 within 25 % of a listed width, falling to 0 at a factor of two."""
    if not widths:
        return 0.5
    err = min(abs(math.log(width_khz / w)) for w in widths)
    return float(max(0.0, 1 - max(0.0, err - math.log(1.25)) / (math.log(2) - math.log(1.25))))


def score(m, radar: Radar) -> tuple:
    """How well measurement ``m`` (a :class:`.measure.Measurement`) fits ``radar``: (0 to 1, the best mode, why)."""
    mhz = m.centre_hz / 1e6
    in_range = radar.mhz[0] - 0.05 <= mhz <= radar.mhz[1] + 0.05 if m.centre_hz > 0 else True
    best = (0.0, None, "")
    width_khz = (m.bandwidth_hz if m.kind in ("fmop", "fmcw") else m.width_hz) / 1e3
    for mode in radar.modes:
        if mode.get("waveform") not in SAME_WAVEFORM.get(m.kind, {m.kind}):
            continue
        sweep = mode.get("sweep")
        if m.kind in ("fmop", "fmcw") and sweep in ("up", "down") and (m.sweep_rate > 0) != (sweep == "up"):
            continue
        rf, wf = _rate_fit(m.rate_hz, mode.get("rates", [])), _width_fit(width_khz, mode.get("bandwidth_khz", []))
        s = 0.6 * rf + 0.4 * wf
        if mode.get("switched") and m.gate_hz:
            s = min(1.0, s + 0.1)
        if not in_range:
            s *= 0.6
        if s > best[0]:
            why = (f"rate {'fits' if rf > 0.8 else 'off'}, width {'fits' if wf > 0.8 else 'off'}"
                   + ("" if in_range else f", outside its {radar.mhz[0]:g}-{radar.mhz[1]:g} MHz"))
            best = (s, mode, why)
    return best


def match(m, radars: list | None = None) -> Match:
    """The radar in the list that ``m`` fits best: named if it fits well, "like ...?" if partly, else not listed."""
    radars = load() if radars is None else radars
    scored = sorted(((score(m, r), r) for r in radars), key=lambda t: -t[0][0])
    if not scored or scored[0][0][0] < 0.45:
        return Match("not in the list", None, scored[0][0][0] if scored else 0.0, "no listed radar fits")
    (s, mode, why), r = scored[0]
    if s >= 0.85:
        return Match(r.name, r, s, why)
    return Match(f"like {r.name}?", r, s, why)
