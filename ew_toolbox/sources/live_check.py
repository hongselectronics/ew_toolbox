"""A check of the internet-receiver tools on real signals, to run on a computer that can reach the receivers.

    ew-toolbox live-check --near 39.8,-84.1

It does four things and writes one report (``live_check/report.md``, with figures and the recordings beside it),
carrying on past any step that fails so the report says what worked:

1. **Directories.** Reads Airspy's SpyServer directory and KiwiSDR's public list: how many receivers, how many free,
   how many with GNSS time.
2. **SpyServer into the band buffer.** Records up to 60 s from a free server (nearest ``--near`` first, trying the
   next if one refuses), saves it as SigMF, streams it through :class:`~ew_toolbox.search.retro.BandBuffer`, boxes
   every signal and names it with the signal identifier, and draws the waterfall with the boxes.
3. **Signal identifier on the strongest box**, with its evidence, as a second figure.
4. **KiwiSDR TDOA on a transmitter whose place is known**: WWV at Fort Collins (10 MHz by default), recorded at once
   from up to six free KiwiSDRs with GNSS time through KiwiSDR's own ``kiwirecorder.py``, located by both methods,
   and the miss distance from the real site. Needs ``kiwirecorder.py`` (github.com/jks-prv/kiwiclient) with
   ``EW_TOOLBOX_KIWICLIENT`` pointing at its folder; without it the step says how to get it and is skipped.

Public receivers are shared, so recordings are short (60 s at most) and the client names itself ``ew_toolbox``.
"""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WWV = ("WWV, Fort Collins", 40.6807, -105.0408)


@dataclass
class Report:
    outdir: Path
    sections: list = field(default_factory=list)
    data: dict = field(default_factory=dict)

    def add(self, title: str, lines: list, ok: bool, figure: str | None = None) -> None:
        self.sections.append({"title": title, "ok": ok, "lines": list(lines), "figure": figure})
        mark = "ok" if ok else "FAILED"
        print(f"\n[{mark}] {title}")
        for ln in lines:
            print(f"  {ln}")

    def write(self) -> Path:
        out = [f"# ew_toolbox live check, {time.strftime('%Y-%m-%d %H:%M:%S %Z')}", ""]
        n_ok = sum(s["ok"] for s in self.sections)
        out += [f"{n_ok} of {len(self.sections)} steps worked.", ""]
        for s in self.sections:
            out += [f"## {'OK' if s['ok'] else 'FAILED'}: {s['title']}", ""]
            out += [f"    {ln}" for ln in s["lines"]] + [""]
            if s["figure"]:
                out += [f"![{s['title']}]({s['figure']})", ""]
        path = self.outdir / "report.md"
        path.write_text("\n".join(out), encoding="utf-8")
        (self.outdir / "report.json").write_text(json.dumps(self.data, indent=1, default=str), encoding="utf-8")
        return path


def _failed(e: BaseException) -> list:
    tb = traceback.format_exception_only(type(e), e)[-1].strip()
    return [tb]


# ------------------------------------------------------------------ 1. directories

def check_directories(rep: Report, spy_fetch=None, kiwi_fetch=None):
    from . import kiwi, spyserver
    spy = kiwi_rx = None
    try:
        spy = (spy_fetch or spyserver.fetch_directory)()
        free = [r for r in spy if r.free]
        tunable = [r for r in spy if r.extra.get("tunable")]
        lines = [f"SpyServer directory: {len(spy)} servers online, {len(free)} with a free slot, {len(tunable)} that "
                 "guests may tune"]
        rep.data["spyserver_directory"] = {"servers": len(spy), "free": len(free), "tunable": len(tunable)}
        rep.add("SpyServer directory", lines, ok=len(spy) > 0)
    except Exception as e:                                        # noqa: BLE001 - a report, not a crash
        rep.add("SpyServer directory", _failed(e), ok=False)
    try:
        kiwi_rx = (kiwi_fetch or kiwi.fetch_public_list)()
        free = [r for r in kiwi_rx if r.free]
        gps = [r for r in free if r.gps]
        lines = [f"KiwiSDR public list: {len(kiwi_rx)} receivers, {len(free)} with a free slot, {len(gps)} of those "
                 "with GNSS time"]
        rep.data["kiwi_list"] = {"receivers": len(kiwi_rx), "free": len(free), "gps": len(gps)}
        rep.add("KiwiSDR public list", lines, ok=len(kiwi_rx) > 0)
    except Exception as e:                                        # noqa: BLE001
        rep.add("KiwiSDR public list", _failed(e), ok=False)
    return spy, kiwi_rx


# ------------------------------------------------------------------ 2 and 3. SpyServer, band buffer, identifier

def check_spyserver(rep: Report, servers: list, near=None, freq_hz: float | None = None, seconds: float = 30.0,
                    rate_hz: float = 250e3, tries: int = 3, client_factory=None):
    """Record from the first of ``servers`` (nearest ``near`` first) that answers, then box and name its signals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..search import retro
    from . import spyserver
    from .kiwi import distance_km

    seconds = min(seconds, 60.0)
    cands = [r for r in servers if r.free and (freq_hz is None or spyserver.can_hear(r, freq_hz))]
    if near is not None:
        cands.sort(key=lambda r: distance_km(near[0], near[1], r.lat, r.lon) if np.isfinite(r.lat) else 1e9)
    if not cands:
        rep.add("SpyServer recording", ["no free server" + (f" can give {freq_hz / 1e6:g} MHz" if freq_hz else "")],
                ok=False)
        return None
    make = client_factory or (lambda r: spyserver.SpyServerClient(r.host, r.port))
    errors, cap, used = [], None, None
    for r in cands[:tries]:
        try:
            with make(r) as cl:
                info = (f"{r.address} ({r.name or 'no name'}): {cl.device.device}, "
                        f"{cl.device.min_frequency / 1e6:.1f}-{cl.device.max_frequency / 1e6:.1f} MHz, guests "
                        f"{'may' if cl.can_tune else 'may not'} tune")
                cap = cl.capture(seconds, freq_hz, rate_hz)
            used = (r, info)
            break
        except Exception as e:                                    # noqa: BLE001
            errors.append(f"{r.address}: {_failed(e)[0]}")
    if cap is None:
        rep.add("SpyServer recording", ["every server tried refused or failed:", *errors], ok=False)
        return None
    r, info = used
    files = cap.write_sigmf(str(rep.outdir / "spyserver"))
    lost = int(np.sum(np.abs(cap.x) == 0))
    lines = [*([f"tried first, failed: {e}" for e in errors]), info,
             f"recorded {len(cap.x) / cap.fs:.1f} s at {cap.fs / 1e3:.1f} kS/s, centred on {cap.tuned_hz / 1e6:.4f} MHz; "
             f"{lost} samples are zero (dropped on the way, or a quiet band)", f"saved {', '.join(Path(f).name for f in files)}"]
    rep.data["spyserver"] = {"server": r.address, "name": r.name, "fs": cap.fs, "tuned_hz": cap.tuned_hz,
                             "seconds": len(cap.x) / cap.fs, "zero_samples": lost}
    rep.add("SpyServer recording", lines, ok=True)

    try:
        buf = retro.BandBuffer(cap.fs, len(cap.x) / cap.fs + 1.0, cap.tuned_hz)
        buf.push(cap.x)
        boxes = retro.auto_boxes(buf)
        rows = []
        for b in boxes:
            retro.identify_box(buf, b, others=boxes)
            rows.append({"t0": b.t0, "t1": b.t1, "centre_hz": b.centre_hz, "width_hz": b.width_hz, "label": b.label,
                         "confidence": b.confidence})
        lines = [f"{len(boxes)} signals boxed in {buf.now_s:.1f} s of band:"]
        lines += [f"{r_['t0']:5.1f}-{r_['t1']:5.1f} s  {(cap.tuned_hz + r_['centre_hz']) / 1e6:10.4f} MHz  "
                  f"{r_['width_hz'] / 1e3:7.2f} kHz wide  {r_['label']:8s} {r_['confidence']:.0%}" for r_ in rows[:40]]
        if len(rows) > 40:
            lines.append(f"... and {len(rows) - 40} more (all of them in report.json)")
        fig = retro.figure(buf, boxes)
        fig.savefig(rep.outdir / "band_buffer.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        rep.data["boxes"] = rows
        rep.add("Band buffer and signal identifier", lines, ok=True, figure="band_buffer.png")
    except Exception as e:                                        # noqa: BLE001
        rep.add("Band buffer and signal identifier", _failed(e), ok=False)
        return cap
    try:
        if not boxes:
            rep.add("Strongest signal, with its evidence", ["nothing was boxed"], ok=False)
            return cap
        best = max(boxes, key=lambda b: (b.t1 - b.t0) * b.width_hz)
        res = retro.identify_box(buf, best, others=boxes)
        lines = [f"{(cap.tuned_hz + best.centre_hz) / 1e6:.4f} MHz, {best.width_hz / 1e3:.2f} kHz wide, "
                 f"{best.t0:.1f}-{best.t1:.1f} s:", *res.summary().splitlines()]
        rep.add("Strongest signal, with its evidence", lines, ok=True)
    except Exception as e:                                        # noqa: BLE001
        rep.add("Strongest signal, with its evidence", _failed(e), ok=False)
    return cap


# ------------------------------------------------------------------ 4. KiwiSDR TDOA on WWV

def check_kiwi_tdoa(rep: Report, receivers: list, freq_hz: float = 10e6, seconds: float = 30.0, near=None,
                    kiwiclient=None, n: int = 6, record=None):
    from ..geoloc import hf_tdoa
    from . import kiwi

    name, lat0, lon0 = WWV
    title = f"KiwiSDR TDOA on {name} at {freq_hz / 1e6:g} MHz"
    if record is None and kiwi.find_kiwirecorder(kiwiclient) is None:
        rep.add(title, ["skipped: kiwirecorder.py not found. To run this step:",
                        "  git clone https://github.com/jks-prv/kiwiclient",
                        "  set EW_TOOLBOX_KIWICLIENT to that folder (or pass --kiwiclient), then run again"], ok=False)
        return None
    pick = kiwi.choose(receivers or [], freq_hz, n=n, near=near or (lat0, lon0), gps=True, min_spacing_km=400.0)
    pick = [r for r in pick if kiwi.distance_km(lat0, lon0, r.lat, r.lon) > 300.0]   # beyond the ground wave
    if len(pick) < 4:
        rep.add(title, [f"only {len(pick)} free KiwiSDRs with GNSS time cover {freq_hz / 1e6:g} MHz; need 4"], ok=False)
        return None
    lines = ["receivers: " + "; ".join(f"{r.name[:28]} ({r.lat:.1f}, {r.lon:.1f}), "
                                       f"{kiwi.distance_km(lat0, lon0, r.lat, r.lon):.0f} km" for r in pick)]
    try:
        caps = (record or kiwi.record)(pick, freq_hz, seconds, outdir=rep.outdir / "kiwi", kiwiclient=kiwiclient)
    except Exception as e:                                        # noqa: BLE001
        rep.add(title, [*lines, *_failed(e)], ok=False)
        return None
    good = [c for c in caps if c.timestamped and c.receiver is not None]
    lines.append(f"{len(caps)} recordings back, {len(good)} with GNSS time stamps and a known receiver")
    fixes = {}
    for method in ("single", "searched"):
        try:
            fx = hf_tdoa.locate_captures(good, method)
            miss = kiwi.distance_km(lat0, lon0, fx.lat, fx.lon)
            fixes[method] = {"lat": fx.lat, "lon": fx.lon, "miss_km": miss, "cep50_km": fx.cep50_km,
                             "cep90_km": fx.cep90_km, "dropped": [fx.used[k].name if k < len(fx.used) else k
                                                                  for k in fx.dropped_rx] if fx.dropped_rx else []}
            lines.append(f"{method:9s} fix {fx.lat:.2f}, {fx.lon:.2f}: {miss:.0f} km from {name}; CEP50 "
                         f"{fx.cep50_km:.0f} km, CEP90 {fx.cep90_km:.0f} km")
        except Exception as e:                                    # noqa: BLE001
            lines.append(f"{method}: {_failed(e)[0]}")
    rep.data["kiwi_tdoa"] = {"freq_hz": freq_hz, "receivers": [r.name for r in pick], "fixes": fixes}
    rep.add(title, lines, ok=bool(fixes))
    return fixes


# ------------------------------------------------------------------ the command

def command(args) -> int:
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    rep = Report(outdir)
    near = tuple(float(v) for v in args.near.split(",")) if args.near else None
    print(f"ew_toolbox live check: writing to {outdir.resolve()}")
    spy, kiwi_rx = check_directories(rep)
    if not args.skip_spyserver and spy:
        check_spyserver(rep, spy, near=near, freq_hz=args.freq_mhz * 1e6 if args.freq_mhz else None,
                        seconds=args.seconds)
    if not args.skip_kiwi and kiwi_rx:
        check_kiwi_tdoa(rep, kiwi_rx, freq_hz=args.kiwi_mhz * 1e6, seconds=min(args.seconds, 60.0), near=near,
                        kiwiclient=args.kiwiclient)
    path = rep.write()
    ok = sum(s["ok"] for s in rep.sections)
    print(f"\n{ok} of {len(rep.sections)} steps worked. Report: {path.resolve()}")
    return 0 if ok == len(rep.sections) else 1

