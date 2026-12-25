"""``hf-radar-analyser``: find, measure and name the HF radar signals in recordings.

    hf-radar-analyser --demo                         a synthetic band with four radars, to see what it does
    hf-radar-analyser capture.sigmf-meta              every radar in a recording, and the strongest one's analysis
    hf-radar-analyser band.wav --tuned-mhz 6.5 --select 3 --out radar3.png
    hf-radar-analyser --list                          the radar list, with each entry's sources

A recording is SigMF, two-channel WAV, or raw samples (see ``ew_toolbox.recordings``); SigMF carries its own tuning
and rate. Several recordings are treated as stretches of one listening and merged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import band, library, plots, synth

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
    a = ap.parse_args(argv)

    radars = library.load(*a.radars) if a.radars else library.load()
    if a.list:
        print(radar_list_text(radars))
        print("\n" + CREDIT)
        return 0
    stretches = []
    if a.demo:
        x, fs, tuned = demo_band()
        stretches.append(band.analyse(x, fs, tuned, radars, min_width_hz=a.min_width_khz * 1e3))
        print(f"demo: synthetic 500 kHz band at {tuned / 1e6:.1f} MHz, 10 s; every radar in it is made up")
    else:
        from .. import recordings
        if not a.recordings:
            ap.error("give one or more recordings, or --demo")
        t0 = 0.0
        for path in a.recordings:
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


if __name__ == "__main__":
    sys.exit(main())
