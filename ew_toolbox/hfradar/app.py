"""``hf-radar-analyser``: find, measure and name the HF radar signals in recordings.

    hf-radar-analyser --demo                         a synthetic band with four radars, to see what it does
    hf-radar-analyser capture.sigmf-meta              every radar in a recording, and the strongest one's analysis
    hf-radar-analyser band.wav --tuned-mhz 6.5 --select 3 --out radar3.png
    hf-radar-analyser --list                          the radar list, with each entry's sources
    hf-radar-analyser --where-demo                    locating a radar from simulated arrivals at nine receivers
    hf-radar-analyser --kiwi-list --freq-khz 6337 --near 53,10   public KiwiSDRs free on that frequency
    hf-radar-analyser --kiwi HOST:PORT --kiwi HOST:PORT --kiwi HOST:PORT --freq-khz 6337 --seconds 30 --where
    hf-radar-analyser a.wav b.wav c.wav --receiver A=45.2,5.7 --where      KiwiSDR files you recorded yourself

A recording is SigMF, two-channel WAV, KiwiSDR IQ WAV with GNSS time stamps, or raw samples (see
``ew_toolbox.recordings``); SigMF and KiwiSDR files carry their own tuning and rate. Several recordings are treated
as stretches of one listening and merged; with ``--where`` they are taken as one signal heard at several receivers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import band, library, plots, synth
from . import locate as loc

CREDIT = "Inspired by uhf_satcom's HF Radar Analyser (https://x.com/uhf_satcom); radar list from open sources."


def demo_band(seconds: float = 10.0, fs: float = 500e3, seed: int = 4) -> tuple:
    """A synthetic 500 kHz band near 6.5 MHz: two swept-pulse signals with 29B6-like numbers on two frequencies (one
    radar), plain pulses, and an FMCW signal with PLUTO-like numbers. (samples, rate, tuning)"""
    scenes = [synth.Scene(synth.preset("fmop40"), [synth.Path(), synth.Path(0.52e-3, 0, 0.2), synth.Path(1.2e-3, -3, -0.5)],
                          offset_hz=-150e3, snr_db=6),
              synth.Scene(synth.preset("fmop40"), [synth.Path(), synth.Path(0.83e-3, -2, 0.1)], offset_hz=60e3,
                          snr_db=10, start_s=0.004),
              synth.Scene(synth.preset("pulse122"), [synth.Path()], offset_hz=-80e3, snr_db=8),
              synth.Scene(synth.preset("fmcw50"), [synth.Path(), synth.Path(2.44e-3, -3)], offset_hz=170e3, snr_db=6)]
    return synth.band(scenes, fs, seconds, seed=seed), fs, 6.5e6


def radar_list_text(radars: list) -> str:
    out = []
    for r in radars:
        modes = "; ".join(f"{md.get('waveform', '?').upper()} "
                          + (", ".join(f"{v:g}" for v in md.get("rates", [])) or "various") + " /s, "
                          + ", ".join(f"{v:g}" for v in md.get("bandwidth_khz", [])) + " kHz" for md in r.modes)
        out.append(f"{r.name} ({r.country or '-'}, {r.kind}, {r.mhz[0]:g}-{r.mhz[1]:g} MHz): {modes}")
        for s in r.sites:
            out.append(f"    site: {s['name']}  {s['lat']:.4f}, {s['lon']:.4f}" + ("  (approx)" if s.get("approx") else ""))
        for src in r.sources:
            out.append(f"    source: {src['title']}  {src['url']}")
    return "\n".join(out)


def to_json(signals: list) -> list:
    out = []
    for s in signals:
        m = s.m
        out.append({"number": s.number, "system": s.system, "centre_hz": m.centre_hz, "width_hz": m.width_hz,
                    "rate_hz": m.rate_hz, "rate_sigma_hz": m.rate_sigma_hz, "period_s": m.period_s, "pulse_s": m.pulse_s,
                    "waveform": m.kind, "sweep_hz_per_s": m.sweep_rate, "snr_db": m.snr_db, "gate_hz": m.gate_hz,
                    "timing_rms_s": m.timing_rms_s, "heard": s.heard, "first_s": s.first_s, "last_s": s.last_s,
                    "match": s.match.label, "match_score": s.match.score,
                    "paths": [{"delay_s": p.delay_s, "gain_db": p.gain_db, "doppler_hz": p.doppler_hz} for p in m.paths]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hf-radar-analyser", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=CREDIT)
    ap.add_argument("recordings", nargs="*", help="SigMF, WAV or raw IQ recordings (several: stretches of one listening)")
    ap.add_argument("--demo", action="store_true", help="a synthetic band with four radars instead of a recording")
    ap.add_argument("--list", action="store_true", help="print the radar list with its sources, then stop")
    ap.add_argument("--radars", action="append", default=[], help="a radar list of your own (JSON, the same format); "
                    "also read from EW_TOOLBOX_RADARS or ~/.ew_toolbox/radars.json")
    ap.add_argument("--tuned-mhz", type=float, help="the recording's centre frequency, if the file doesn't say")
    ap.add_argument("--rate", type=float, help="sample rate in Hz, for raw files")
    ap.add_argument("--fmt", help="raw sample format (a SigMF datatype such as ci16_le), for raw files")
    ap.add_argument("--seconds", type=float, default=20.0, help="read at most this much of each recording (default 20)")
    ap.add_argument("--select", type=int, help="which signal to analyse in the figure (default: the strongest)")
    ap.add_argument("--min-width-khz", type=float, default=1.5, help="ignore anything narrower (default 1.5 kHz)")
    ap.add_argument("--out", default="hf_radar.png", help="figure of the selected signal (default hf_radar.png)")
    ap.add_argument("--overview", help="also save the list of signals as a figure")
    ap.add_argument("--json", help="write every signal's numbers to this JSON file")
    g = ap.add_argument_group("where is it (receivers with GNSS time)")
    g.add_argument("--where", action="store_true", help="locate the radar from the recordings' arrival times")
    g.add_argument("--where-out", default="hf_radar_where.png", help="map (default hf_radar_where.png)")
    g.add_argument("--where-demo", action="store_true", help="locate a radar from simulated arrivals at nine receivers")
    g.add_argument("--receiver", action="append", default=[], metavar="NAME=LAT,LON",
                   help="a receiver's position, for files that don't carry it")
    g = ap.add_argument_group("KiwiSDR receivers (needs the internet, and KiwiSDR's kiwirecorder.py for recording)")
    g.add_argument("--kiwi-list", action="store_true", help="list public KiwiSDRs free on --freq-khz")
    g.add_argument("--near", help="LAT,LON: nearest first")
    g.add_argument("--kiwi", action="append", default=[], metavar="HOST:PORT[,LAT,LON,NAME]",
                   help="record from this KiwiSDR (repeat for several, recorded together)")
    g.add_argument("--freq-khz", type=float, help="frequency to record or list")
    g.add_argument("--kiwiclient", help="folder with kiwirecorder.py (else EW_TOOLBOX_KIWICLIENT)")
    g.add_argument("--rec-seconds", type=float, default=30.0, help="how long to record (default 30, at most 120)")
    g.add_argument("--dry-run", action="store_true", help="print the kiwirecorder command instead of running it")
    a = ap.parse_args(argv)

    radars = library.load(*a.radars) if a.radars else library.load()
    if a.list:
        print(radar_list_text(radars))
        print("\n" + CREDIT)
        return 0
    if a.where_demo:
        return _where_demo(radars, a.where_out)
    if a.kiwi_list:
        return _kiwi_list(a)
    captures = []
    if a.kiwi:
        from ..sources import kiwi
        if not a.freq_khz:
            ap.error("--kiwi needs --freq-khz")
        rx = [kiwi.receiver_from(k) for k in a.kiwi]
        got = kiwi.record(rx, a.freq_khz * 1e3, a.rec_seconds, outdir=".", kiwiclient=a.kiwiclient, dry_run=a.dry_run)
        if a.dry_run:
            print(" ".join(f'"{c}"' if " " in c else c for c in got))
            return 0
        for c in got:
            print(f"{Path(c.source).name}: {len(c.x) / c.fs:.1f} s, rate {c.fs_measured:.3f} by its GNSS stamps")
        captures += got
    positions = {}
    for spec in a.receiver:
        name, _, ll = spec.partition("=")
        la, lo = (float(v) for v in ll.split(","))
        positions[name.strip()] = (la, lo)
    stretches = []
    if a.demo:
        x, fs, tuned = demo_band()
        stretches.append(band.analyse(x, fs, tuned, radars, min_width_hz=a.min_width_khz * 1e3))
        print(f"demo: synthetic 500 kHz band at {tuned / 1e6:.1f} MHz, 10 s; every radar in it is made up")
    else:
        from .. import recordings
        if not a.recordings:
            ap.error("give one or more recordings, or --demo")
        from ..sources import kiwi
        t0 = 0.0
        for path in a.recordings:
            if kiwi.is_kiwi_wav(path):
                cap = kiwi.read_kiwi_wav(path, tuned_hz=a.tuned_mhz * 1e6 if a.tuned_mhz is not None else None)
                cap.receiver = _receiver_for(Path(path), positions)
                captures.append(cap)
                continue
            rec = recordings.read(path, sample_rate=a.rate, fmt=a.fmt)
            fs = rec.sample_rate
            tuned = a.tuned_mhz * 1e6 if a.tuned_mhz is not None else (rec.center_freq or 0.0)
            if not fs:
                ap.error(f"{path}: the file doesn't give its sample rate; give --rate")
            x = np.asarray(rec.x[0])[: int(a.seconds * fs)]
            sigs = band.analyse(x, fs, tuned, radars, min_width_hz=a.min_width_khz * 1e3, t0=t0)
            print(f"{Path(path).name}: {len(x) / fs:.1f} s at {fs / 1e3:.1f} kHz around {tuned / 1e6:.4f} MHz, "
                  f"{len(sigs)} signal{'s' if len(sigs) != 1 else ''}")
            stretches.append(sigs)
            t0 += len(x) / fs
            if not tuned:
                print("  (no tuning in the file: frequencies are from the centre; give --tuned-mhz)")
    for cap in captures:                                # KiwiSDR captures: one narrow channel each
        x = np.asarray(cap.x)[: int(a.seconds * cap.fs)]
        sigs = band.analyse(x, cap.fs_measured if np.isfinite(cap.fs_measured) else cap.fs, cap.tuned_hz, radars,
                            min_width_hz=a.min_width_khz * 1e3)
        who = cap.receiver.name if cap.receiver else Path(cap.source).name
        print(f"{who}: {len(x) / cap.fs:.1f} s around {cap.tuned_hz / 1e6:.4f} MHz, {len(sigs)} signal(s)")
        if not a.where:
            stretches.append(sigs)
    if a.where:
        return _where(captures, radars, a.where_out)
    signals = band.merge(stretches)
    print()
    print(band.headline(signals))
    if not signals:
        return 0
    print(plots.table_text(signals))
    pick = next((s for s in signals if s.number == a.select), None) if a.select else max(signals, key=lambda s: s.m.snr_db)
    if pick is None:
        print(f"no signal #{a.select}", file=sys.stderr)
        return 1
    print(f"\nRadar           #{pick.number}  {pick.match.label}")
    print("\n".join(pick.m.lines()))
    same = [s.number for s in signals if s.system == pick.system and s is not pick]
    if same:
        print(f"\nSame rate, pulse and sweep as {', '.join('#' + str(n) for n in same)}: probably one system on "
              "several frequencies.")
    import matplotlib
    if matplotlib.get_backend().lower() == "agg" or not sys.stdout.isatty():
        matplotlib.use("Agg")
    fig = plots.plot_signal(pick)
    fig.savefig(a.out, dpi=110)
    print(f"\nSaved {a.out}")
    if a.overview:
        plots.plot_overview(signals, band.headline(signals)).savefig(a.overview, dpi=110)
        print(f"Saved {a.overview}")
    if a.json:
        Path(a.json).write_text(json.dumps(to_json(signals), indent=1))
        print(f"Saved {a.json}")
    return 0


def _receiver_for(path: Path, positions: dict):
    """The receiver of a KiwiSDR file: its position from --receiver, or from kiwirecorder's gnss_pos/NAME.txt."""
    from ..sources.base import Receiver
    for name, (la, lo) in positions.items():
        if name.lower() in path.name.lower():
            return Receiver(name=name, lat=la, lon=lo, gps=True)
    for d in (path.parent / "gnss_pos", Path("gnss_pos")):
        for f in sorted(d.glob("*.txt")) if d.is_dir() else []:
            if f.stem.lower() in path.name.lower():
                nums = [float(v) for v in __import__("re").findall(r"[-+]?\d+\.\d+", f.read_text())[:2]]
                if len(nums) == 2:
                    return Receiver(name=f.stem, lat=nums[0], lon=nums[1], gps=True)
    return Receiver(name=path.stem)


def _print_where(fix, arr, period_s: float, ref) -> None:
    first = min(arr, key=lambda q: q.phase_s)
    print(f"{ref.centre_hz / 1e3:.3f} kHz: {fix.summary()}; 95 % area about {fix.area_deg2:.0f} square degrees")
    print(f"Radar with {ref.rate_hz:.3f} pulses or sweeps a second" +
          (f", {ref.sweep_rate / 1e3:+.0f} kHz/s" if ref.kind in ("fmop", "fmcw") else ""))
    print("\nReceiver                      arrives    agrees")
    for q in arr:
        d = (q.phase_s - first.phase_s) % period_s
        print(f"  {q.name[:26]:26s} {'first' if q is first else f'+{d * 1e3:.2f} ms':>10s}    "
              f"{'yes' if q.name in fix.agree else 'no'}")
    print("\nKnown transmitters                                    km   fits")
    for name, radar, dist, inside in fix.fits[:8]:
        print(f"  {(radar + ', ' + name)[:50]:50s} {dist:6.0f}   {'yes' if inside else ('hardly' if dist < 500 else 'no')}")


def _where(captures: list, radars: list, out: str) -> int:
    arr, ref = loc.arrivals(captures)
    fix = loc.locate(arr, ref.period_s, sites=loc.known_sites(radars))
    _print_where(fix, arr, ref.period_s, ref)
    _save_map(fix, arr, out)
    return 0


def _where_demo(radars: list, out: str) -> int:
    rx = [("Isere, France", 45.2, 5.7), ("Assen, Netherlands", 53.0, 6.6), ("Sweden", 59.3, 18.0),
          ("North Uist, Scotland", 57.6, -7.4), ("Augusta, W Australia", -34.3, 115.2),
          ("Strathbogie, Victoria", -36.8, 145.7), ("Carterton, NZ", -41.0, 175.5), ("Montana, USA", 47.5, -111.3),
          ("Chiba, Japan", 35.6, 140.1)]
    print("demo: arrivals simulated from a 40-a-second radar at the Kovylkino site in the radar list, at nine "
          "receivers, with a layer 280 km up (the locator assumes 300) and 0.15 ms of skywave model error\n")
    T = 0.025
    arr = loc.simulate(53.98, 43.84, rx, T, layer_km=280, seed=1)
    fix = loc.locate(arr, T, sites=loc.known_sites(radars))
    ref = type("R", (), {"centre_hz": 6.337e6, "rate_hz": 40.0, "sweep_rate": 3.5e6, "kind": "fmop"})()
    _print_where(fix, arr, T, ref)
    _save_map(fix, arr, out)
    return 0


def _save_map(fix, arr, out: str) -> None:
    import matplotlib
    if not sys.stdout.isatty():
        matplotlib.use("Agg")
    loc.plot_fix(fix, arr).savefig(out, dpi=110, bbox_inches="tight")
    print(f"\nSaved {out}")


def _kiwi_list(a) -> int:
    from ..sources import kiwi
    rx = kiwi.fetch_public_list()
    near = tuple(float(v) for v in a.near.split(",")) if a.near else None
    pick = kiwi.choose(rx, (a.freq_khz or 10000) * 1e3, n=12, near=near, gps=True)
    print(f"{len(rx)} public KiwiSDRs listed; {len(pick)} free, with GNSS time, spread out"
          + (f", on {a.freq_khz:g} kHz" if a.freq_khz else ""))
    for r in pick:
        print(f"  {r.name[:40]:40s} {r.host}:{r.port:<5d} {r.lat:7.2f} {r.lon:8.2f}  users {r.users}/{r.users_max}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
