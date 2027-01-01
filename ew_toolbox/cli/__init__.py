"""The ``ew-toolbox`` command: the parser and the dispatch to each command.

The commands of each area are defined and run in their own module: ``_hf`` (HF propagation and radar), ``_geoloc``
(geolocation), ``_scenes`` (scenarios, sea and terrain, direction finding, SAR at sea), ``_iq`` (IQ, radios and the
receiver models) and ``_deinterleave`` (pulse descriptor words). The calculators and the smaller commands are run
here.
"""

from __future__ import annotations

import argparse

from ..calculators import (
    burn_through_range,
    hop_overlap_fraction,
    jammer_to_signal_ratio_db,
    radar_horizon_m,
    unambiguous_range_m,
)
from ._deinterleave import (
    _add_deinterleave_commands,
    _run_deinterleave_command,
)
from ._geoloc import (
    _add_geoloc_commands,
    _run_geoloc_command,
)

# kept for scripts and tests that call them as cli._noise_site and cli._file_backend
from ._hf import (
    _add_hf_commands,
    _noise_site,  # noqa: F401
    _run_hf_command,
    _run_maps_command,
)
from ._iq import (
    _add_iq_commands,
    _file_backend,  # noqa: F401
    _run_iq_command,
    _run_monobit_demo,
)
from ._scenes import (
    _add_scene_commands,
    _run_df_command,
    _run_sar_sea,
    _run_scene_command,
    _run_sea_command,
)
from ._shared import _save_acmi


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ew-toolbox")
    sub = parser.add_subparsers(dest="cmd", required=True)

    js = sub.add_parser("js", help="Compute J/S at a range")
    _common(js)
    js.add_argument("--target-range-m", type=float, required=True)

    bt = sub.add_parser("burnthrough", help="Compute burn-through range")
    _common(bt)

    p = sub.add_parser("plot-js", help="Plot J/S vs range")
    _common(p)
    p.add_argument("--range-min-m", type=float, default=1_000)
    p.add_argument("--range-max-m", type=float, default=220_000)
    p.add_argument("--out", default="js_sweep.png")

    rgpo = sub.add_parser("plot-rgpo", help="Plot RGPO delay profile")
    rgpo.add_argument("--initial-delay-us", type=float, default=0.5)
    rgpo.add_argument("--pull-rate-us-per-s", type=float, default=2.0)
    rgpo.add_argument("--hold-after-s", type=float, default=4.0)
    rgpo.add_argument("--duration-s", type=float, default=8.0)
    rgpo.add_argument("--out", default="rgpo.png")

    ua = sub.add_parser("unambig-range", help="Compute unambiguous range from PRF")
    ua.add_argument("--prf-hz", type=float, required=True)

    rh = sub.add_parser("horizon", help="Compute geometric radar horizon")
    rh.add_argument("--radar-height-m", type=float, required=True)
    rh.add_argument("--target-height-m", type=float, default=0.0)

    hop = sub.add_parser("hop-overlap", help="Estimate hop overlap fraction")
    hop.add_argument("--jammer-bw-hz", type=float, required=True)
    hop.add_argument("--hop-set-bw-hz", type=float, required=True)

    _add_deinterleave_commands(sub)
    _add_iq_commands(sub)
    _add_hf_commands(sub)
    _add_geoloc_commands(sub)
    _add_scene_commands(sub)

    sr = sub.add_parser("search-demo", help="Wideband search receiver: detect signals in wideband IQ, lease "
                                            "channels, FM-demodulate, find CTCSS tones")
    sr.add_argument("--in", dest="inp", help="Raw IQ recording; omit for the built-in four-signal scene")
    sr.add_argument("--fmt", choices=["cf32", "sc16", "cu8"], default="cf32")
    sr.add_argument("--fs", type=float, default=1.0e6, help="Sample rate of the recording, Hz")
    sr.add_argument("--seconds", type=float, default=6.0, help="How much of the recording to read")
    sr.add_argument("--start", type=float, default=0.0, help="Where in the recording to start, s")
    sr.add_argument("--max-samples", type=float, default=30e6,
                    help="Upper limit on samples read; the whole spectrum is held in memory (about 40 bytes a sample)")
    sr.add_argument("--threshold-db", type=float, default=6.0)
    sr.add_argument("--channels", type=int, default=2, help="Size of the narrowband channel pool")
    sr.add_argument("--lockout", action="append", default=[], metavar="F1:F2[:MODE]",
                    help="Frequency range to ignore, in kHz offset from the centre; write it with an equals sign, "
                         "e.g. --lockout=-2:2 for a DC spike. MODE is discard (default) or deprioritize. Repeatable")
    sr.add_argument("--write-iq", help="Also save the built-in scene as a cf32 file (to replay with --in)")
    sr.add_argument("--seed", type=int, default=7)
    sr.add_argument("--out", default="search.png")
    sr.add_argument("--gif", default=None, help="Also write an animation of the signals being found as they come up")

    ss = sub.add_parser("search-sensitivity", help="Measure the search receiver's detection probability and "
                                                   "false-alarm rate (several minutes)")
    ss.add_argument("--trials", type=int, default=20, help="Key-ups per signal level")
    ss.add_argument("--noise-s", type=float, default=30.0, help="Seconds of noise for the false-alarm count")
    ss.add_argument("--seed", type=int, default=1)
    ss.add_argument("--out", default="search_sensitivity.png")

    ec = sub.add_parser("esm-chain", help="Deinterleave pulses at four receivers, then geolocate each emitter "
                                          "from pulse TDOAs")
    ec.add_argument("--seed", type=int, default=7)
    ec.add_argument("--duration-s", type=float, default=0.1)
    ec.add_argument("--sigma-toa-ns", type=float, default=30.0, help="TOA error per pulse")
    ec.add_argument("--sigma-clock-ns", type=float, default=10.0, help="Clock offset per receiver")
    ec.add_argument("--method", default="sdif", choices=["cdif", "sdif", "pri_transform"])
    ec.add_argument("--calibrate", action="store_true",
                    help="Add a beacon at a known position, measure the receivers' clock offsets with it, and show "
                         "every fix before and after")
    ec.add_argument("--survey-m", type=float, default=0.0, help="How well the beacon's position is known (1 sigma, m)")
    ec.add_argument("--out", default="esm_chain.png")

    sl = sub.add_parser("scan-locate", help="Locate rotating radars from the moment their beams sweep past two or "
                                            "three receivers (scan timing, with or without pulse TDOA)")
    sl.add_argument("--receivers", type=int, choices=[2, 3], default=2)
    sl.add_argument("--seed", type=int, default=1)
    sl.add_argument("--duration-s", type=float, default=20.0)
    sl.add_argument("--sigma-clock-ns", type=float, default=10.0, help="Clock offset per receiver")
    sl.add_argument("--no-tdoa", action="store_true", help="Use scan timing alone (needs three receivers)")
    sl.add_argument("--ripple", type=float, default=0.0,
                    help="Once-per-turn variation of every antenna's rotation rate, as a fraction (0.003 = 0.3 %%)")
    sl.add_argument("--assume-ripple", type=float, default=0.0, help="Ripple the solver allows for in its error ellipse")
    sl.add_argument("--level-db", type=float, default=0.0, help="Raise or lower every emitter (weak ones lose their "
                                                                "sidelobe pulses, and with them the TDOA)")
    sl.add_argument("--sense", choices=["cw", "ccw", "unknown"], default="cw",
                    help="Sense of rotation the solver assumes (the simulated antennas turn clockwise)")
    sl.add_argument("--moving", action="store_true", help="Give the third radar a speed of 8 m/s")
    sl.add_argument("--out", default="scan_locate.png")
    sl.add_argument("--gif", default=None, help="Also write an animation of the method for the first radar")
    sl.add_argument("--acmi", default=None, help="Also write a Tacview recording (.acmi): the beams turn past the "
                                                 "receivers")
    return parser


def _common(p: argparse.ArgumentParser):
    p.add_argument("--jammer-eirp-dbw", type=float, required=True)
    p.add_argument("--radar-eirp-dbw", type=float, required=True)
    p.add_argument("--target-rcs-m2", type=float, required=True)
    p.add_argument("--frequency-hz", type=float, required=True)
    p.add_argument("--jr-range-m", type=float, required=True)


def main() -> None:
    args = build_parser().parse_args()
    _file_backend()
    if args.cmd == "js":
        val = jammer_to_signal_ratio_db(
            args.jammer_eirp_dbw,
            args.radar_eirp_dbw,
            args.target_rcs_m2,
            args.frequency_hz,
            args.target_range_m,
            args.jr_range_m,
        )
        print(f"J/S: {val:.2f} dB")

    elif args.cmd == "burnthrough":
        bt = burn_through_range(
            args.jammer_eirp_dbw,
            args.radar_eirp_dbw,
            args.target_rcs_m2,
            args.frequency_hz,
            args.jr_range_m,
        )
        print(f"Burn-through: {bt:.1f} m ({bt/1000:.2f} km)")

    elif args.cmd == "plot-js":
        from ..plots import plot_js_sweep, sweep_js_vs_range

        sweep = sweep_js_vs_range(
            args.jammer_eirp_dbw,
            args.radar_eirp_dbw,
            args.target_rcs_m2,
            args.frequency_hz,
            args.jr_range_m,
            args.range_min_m,
            args.range_max_m,
        )
        fig = plot_js_sweep(sweep)
        fig.savefig(args.out, dpi=140)
        print(f"Saved {args.out}")

    elif args.cmd == "plot-rgpo":
        import numpy as np

        from ..plots import plot_range_gate_pull_off

        t = np.linspace(0, args.duration_s, 400)
        fig = plot_range_gate_pull_off(
            t,
            args.initial_delay_us * 1e-6,
            args.pull_rate_us_per_s * 1e-6,
            args.hold_after_s,
        )
        fig.savefig(args.out, dpi=140)
        print(f"Saved {args.out}")

    elif args.cmd == "unambig-range":
        r = unambiguous_range_m(args.prf_hz)
        print(f"Unambiguous range: {r:.1f} m ({r/1000:.2f} km)")

    elif args.cmd == "horizon":
        r = radar_horizon_m(args.radar_height_m, args.target_height_m)
        print(f"Radar horizon: {r:.1f} m ({r/1000:.2f} km)")

    elif args.cmd == "hop-overlap":
        frac = hop_overlap_fraction(args.jammer_bw_hz, args.hop_set_bw_hz)
        print(f"Hop overlap fraction: {frac:.4f} ({frac*100:.2f}%)")

    elif args.cmd in ("pdw-sim", "deinterleave", "stream-deinterleave", "elint-report", "benchmark", "plot-pdw"):
        _run_deinterleave_command(args)

    elif args.cmd in ("iq-sim", "iq-loopback", "iq-process", "iq-waveform", "hw-check", "iq-capture"):
        _run_iq_command(args)
    elif args.cmd == "iq-channelize-demo":
        import numpy as np

        from ..iq import random_iq_scenario, run_pipeline, simulate_channel, synthesize
        from ..iq.plots import find_overlap, plot_channelized

        summary, shown = {}, None
        print(f"{'emitters':>8} {'overlapped':>10} | {'wideband: Pd':>12} {'false':>6} {'ARI':>6} | "
              f"{'channelized: Pd':>15} {'false':>6} {'ARI':>6}")
        for n_em in (4, 8, 11):
            rows = []
            for seed in range(1, args.seeds + 1):
                wave = synthesize(random_iq_scenario(n_em, fs=args.fs, seed=seed), args.fs)
                rx = simulate_channel(wave.iq, args.fs, wave.iq.size, snr_db=args.snr_db, seed=seed)
                tr = wave.truth
                end = tr.toa + tr.pw
                over = np.zeros(len(tr), bool)
                over[1:] |= tr.toa[1:] < np.maximum.accumulate(end)[:-1]
                over[:-1] |= end[:-1] > tr.toa[1:]
                r = [run_pipeline(wave, rx, args.fs, channels=c) for c in (0, args.channels)]
                rows.append([over.mean()] + [v for q in r for v in (q.alignment.pd, q.alignment.false_frac, q.score.ari)])
                if shown is None and n_em == 8 and find_overlap(tr) is not None:
                    shown = (rx, find_overlap(tr), tr)
            m = np.mean(rows, axis=0)
            summary[f"{n_em} emitters"] = (m[1], m[4])
            print(f"{n_em:8d} {m[0] * 100:9.1f}% | {m[1] * 100:11.1f}% {m[2] * 100:5.1f}% {m[3]:6.3f} | "
                  f"{m[4] * 100:14.1f}% {m[5] * 100:5.1f}% {m[6]:6.3f}")
        if shown is not None:
            from ..iq.channelized import ChannelizerConfig

            fig = plot_channelized(shown[0], args.fs, shown[1], shown[2], 0.0, summary,
                                   ChannelizerConfig(n_channels=args.channels))
            fig.savefig(args.out, dpi=130)
            print(f"Saved {args.out}")

    elif args.cmd == "iq-monobit-demo":
        _run_monobit_demo(args)

    elif args.cmd in ("hf-maps", "iono-link", "hf-link", "hf-path", "hf-fit", "hf-area", "hf-noise"):
        _run_maps_command(args)

    elif args.cmd.startswith("hf-"):
        _run_hf_command(args)

    elif args.cmd.startswith("geo-"):
        _run_geoloc_command(args)

    elif args.cmd.startswith("sea-"):
        _run_sea_command(args)

    elif args.cmd == "sar-sea":
        _run_sar_sea(args)

    elif args.cmd.startswith("df-"):
        _run_df_command(args)

    elif args.cmd == "cyclic-spectrum":
        from ..modclass import cyclo
        cyclo.command(args)
    elif args.cmd == "vdsl-check":
        from ..modclass import vdsl
        vdsl.command(args)
    elif args.cmd == "mode-id":
        from ..modclass import modes as mode_id
        mode_id.command(args)
    elif args.cmd == "bit-reader":
        from ..modclass import bits as bit_reader
        bit_reader.command(args)
    elif args.cmd == "live-check":
        from ..sources import live_check
        raise SystemExit(live_check.command(args))
    elif args.cmd == "antenna-rcs":
        from ..array import rcs as antenna_rcs
        antenna_rcs.command(args)
    elif args.cmd == "array":
        import matplotlib.pyplot as plt

        from ..array import demos as array_demos

        lines, figs, _ = getattr(array_demos, f"run_{args.part}")()
        out = args.out or f"array_{args.part}.png"
        print("\n".join(lines))
        figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
        plt.close(figs[args.part])
        print(f"Saved {out}")

    elif args.cmd == "isar":
        import matplotlib.pyplot as plt

        from ..isar import demos as isar_demos

        if args.part == "windows":
            lines, figs, _ = isar_demos.run_windows(window_s=args.window_s)
        else:
            lines, figs, _ = isar_demos.run_rotor(rpm=args.rpm)
        out = args.out or f"isar_{args.part}.png"
        print("\n".join(lines))
        figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
        plt.close(figs[args.part])
        print(f"Saved {out}")

    elif args.cmd == "a2g":
        import matplotlib.pyplot as plt

        from ..a2g import demos as a2g_demos

        lines, figs, _ = getattr(a2g_demos, f"run_{args.part}")()
        out = args.out or f"a2g_{args.part}.png"
        print("\n".join(lines))
        figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
        plt.close(figs[args.part])
        print(f"Saved {out}")

    elif args.cmd == "cfar":
        import matplotlib.pyplot as plt

        from ..cfar import demos as cfar_demos

        lines, figs, _ = getattr(cfar_demos, f"run_{args.part}")()
        out = args.out or f"cfar_{args.part}.png"
        print("\n".join(lines))
        figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
        plt.close(figs[args.part])
        print(f"Saved {out}")

    elif args.cmd == "modclass":
        import matplotlib.pyplot as plt

        from ..modclass import demos as mc_demos

        lines, figs, _ = mc_demos.run_classify(args.symbols, args.snr_db)
        print("\n".join(lines))
        figs["modclass"].savefig(args.out, dpi=130, bbox_inches="tight")
        plt.close(figs["modclass"])
        print(f"Saved {args.out}")

    elif args.cmd == "stap":
        import matplotlib.pyplot as plt

        from ..stap import demos as stap_demos

        lines, figs, _ = getattr(stap_demos, f"run_{args.part}")()
        out = args.out or f"stap_{args.part}.png"
        print("\n".join(lines))
        figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
        plt.close(figs[args.part])
        print(f"Saved {out}")

    elif args.cmd == "sar-waves":
        import matplotlib.pyplot as plt

        from ..sar import demos as sar_demos

        lines, figs, _ = getattr(sar_demos, f"run_waves_{args.part}")()
        out = args.out or f"sar_waves_{args.part}.png"
        print("\n".join(lines))
        figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
        plt.close(figs[args.part])
        print(f"Saved {out}")

    elif args.cmd == "sar-rfi-detect":
        import tempfile

        import numpy as np

        from ..sar import products as sp

        paths = list(args.products)
        if args.demo:
            work = tempfile.mkdtemp(prefix="sar-rfi-demo-")
            paths = [str(p) for p in sp.synthetic_safe(work)]
            print(f"demo: two synthetic products in {work}, emitter at 50.0000, -100.0000")
            args.decimate = min(args.decimate, 2)
        if not paths:
            raise SystemExit("give one or more products (or --demo)")
        prods = [sp.read_product(pth, args.pol, args.decimate) for pth in paths]
        found = [sp.find_stripes(p, threshold_db=args.threshold_db) for p in prods]
        print("\n".join(sp.lines(prods, found)))
        located, picks = None, None
        usable = [(p, f[0]) for p, f in zip(prods, found) if f[0]]
        if len(usable) >= 2:
            sel = args.pick or [0] * len(usable)
            if len(sel) != len(usable):
                raise SystemExit(f"--pick needs one stripe number for each of the {len(usable)} products with stripes")
            picks = [st[k] for (_, st), k in zip(usable, sel)]
            located = sp.cross(picks)
            lat, lon, cov, ang = located
            ax = np.sqrt(np.linalg.eigvalsh(cov))
            print(f"stripes cross at {ang:.0f} deg: {lat:.4f}, {lon:.4f}; 1-sigma ellipse {ax[1] / 1e3:.1f} x "
                  f"{ax[0] / 1e3:.1f} km (from the stripes' widths)")
            if ang < 10:
                print("  the lines are nearly parallel: use products from opposite pass directions")
        sp.plot([p for p, _ in usable] if located else prods, [(st, None) for _, st in usable] if located else found,
                located, picks).savefig(args.out, dpi=120, bbox_inches="tight")
        print(f"Saved {args.out}")

    elif args.cmd == "pd-radar":
        from ..pdradar import app as pd_app

        pd_app.command(args)

    elif args.cmd == "sar-rfi-scan":
        from ..sar import scan

        scan.command(args)

    elif args.cmd == "sar-rfi":
        from ..sar import rfi

        kw = dict(rfi.RADAR) if args.kind == "radar" else {}
        if args.erp_w is not None:
            kw["erp_w"] = args.erp_w
        sc = rfi.run(emitter=rfi.Emitter(**kw), lat_deg=args.lat, passes_each=args.passes_each, seed=args.seed)
        print("\n".join(rfi.summary_lines(sc)))
        rfi.plot(sc).savefig(args.out, dpi=130, bbox_inches="tight")
        print(f"Saved {args.out}")

    elif args.cmd == "sar-hrws":
        import numpy as np

        from ..sar import hrws

        radar = hrws.Hrws(channels=args.channels, sub_m=args.sub_m, tx_m=args.sub_m)
        err = None
        if args.phase_err_deg > 0:
            err = np.radians(args.phase_err_deg) * np.random.default_rng(args.seed).standard_normal(args.channels)
        lk = hrws.look(radar, args.prf, phase_err_rad=err)
        print("\n".join(hrws.summary_lines(radar, args.prf)))
        print(f"  a target's first ghosts: {lk.ghost_single_db:.1f} dB with one channel; after reconstruction the "
              f"worst left at those places is {lk.ghost_multi_db:.1f} dB, and the next ghosts out "
              f"({radar.channels * radar.ghost_offset_m(args.prf) / 1e3:.1f} km) are {lk.ghost_far_db:.1f} dB")
        hrws.plot(radar, lk).savefig(args.out, dpi=130, bbox_inches="tight")
        print(f"Saved {args.out}")

    elif args.cmd == "iq-info":
        from .. import recordings

        rec = recordings.read(args.file, fmt=args.fmt, channels=args.channels, sample_rate=args.fs)
        if args.fs and not rec.sample_rate:
            rec.sample_rate = args.fs
        print(rec.describe())
        for a in rec.annotations[:10]:
            print("  annotation:", {k: v for k, v in a.items() if k.startswith("core:")})

    elif args.cmd == "iq-make":
        import numpy as np

        from .. import recordings

        if args.kind == "signal":
            from ..modclass import blind

            x = blind.waveform(args.signal, args.symbols, 8, 0.35, args.esn0_db, 0.0, rng=1)
            x = blind._resample(x, args.sps / 8)
            x = x * np.exp(2j * np.pi * args.offset * np.arange(len(x)))
            x = 0.25 * x / np.sqrt(np.mean(np.abs(x) ** 2))
            desc = (f"ew_toolbox test: {args.signal}, {args.sps} samples a symbol, Es/N0 {args.esn0_db} dB, "
                    f"carrier offset {args.offset} cycles a sample")
        else:
            from ..df import arrays, simulate

            f = args.freq_mhz * 1e6
            arr = arrays.uca(args.elements, arrays.uca_radius_for(f, args.elements))
            x = simulate.snapshots(arr, f, [simulate.Source(a, 15.0) for a in args.az_deg], int(args.symbols), seed=1)
            x = 0.05 * x
            desc = f"ew_toolbox test: {arr.name}, sources at {args.az_deg} deg, 15 dB per element"
        d, m = recordings.write_sigmf(args.out, x, args.fs, args.freq_mhz * 1e6, args.datatype, desc)
        print(f"wrote {d} and {m}: {desc}")

    elif args.cmd == "spyserver":
        from ..sources import spyserver

        spyserver.command(args)

    elif args.cmd == "band-buffer":
        from ..search import retro

        retro.command(args)

    elif args.cmd == "signal-id":
        from ..modclass import identify

        identify.command(args)

    elif args.cmd == "modclass-file":
        import matplotlib.pyplot as plt
        import numpy as np

        from .. import recordings
        from ..modclass import blind

        rec = recordings.read(args.file, fmt=args.fmt, samples=args.samples, offset=args.start)
        fs = rec.sample_rate or args.fs
        a = blind.analyse(rec.x[args.channel], rolloff=args.rolloff)
        print(rec.describe())
        rate = f"{a.symbol_rate * fs / 1e3:.3f} kBd" if fs else f"{a.symbol_rate:.5f} symbols a sample"
        off = f"{a.carrier_offset * fs / 1e3:+.3f} kHz" if fs else f"{a.carrier_offset:+.5f} cycles a sample"
        print(f"  carrier offset {off}, symbol rate {rate} ({1 / a.symbol_rate:.3f} samples a symbol)")
        print(f"  Es/N0 about {a.esn0_db:.1f} dB; residual offset {a.residual_offset:+.5f} cycles a symbol removed")
        print(f"  |C40| {abs(a.cumulants['c40']):.3f}, C42 {a.cumulants['c42']:.3f}: {a.label}")
        fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
        s = a.symbols / np.sqrt(np.mean(np.abs(a.symbols) ** 2))
        ax.plot(s.real, s.imag, ".", ms=2, alpha=0.5)
        ax.set_aspect("equal")
        ax.set_title(f"Recovered symbols: {a.label}", fontsize=10)
        fig.savefig(args.out, dpi=130)
        plt.close(fig)
        print(f"Saved {args.out}")

    elif args.cmd == "frft-detect":
        from ..lpi import frft

        frft.command(args)

    elif args.cmd == "radar-usage":
        from ..esm import usage

        usage.command(args)

    elif args.cmd == "lpi":
        import matplotlib.pyplot as plt

        from ..lpi import demos as lpi_demos

        lines, figs, _ = lpi_demos.run_intercept(args.snr_db)
        lines += lpi_demos.run_budget(plots=False)[0]
        print("\n".join(lines))
        figs["lpi"].savefig(args.out, dpi=130, bbox_inches="tight")
        plt.close(figs["lpi"])
        print(f"Saved {args.out}")

    elif args.cmd == "kiwi-tdoa":
        from ..geoloc import hf_tdoa

        hf_tdoa.command(args)

    elif args.cmd == "stagger-dsr":
        from ..deinterleave import sparse as dsr

        dsr.command(args)

    elif args.cmd == "isrj-windows":
        import matplotlib.pyplot as plt

        from ..drfm import demos as drfm_demos

        lines, figs, _ = drfm_demos.run_isrj_windows(args.period_us, args.width_us, args.js_db,
                                                     kinds=tuple(args.windows.split(",")))
        print("\n".join(lines))
        figs["isrj_windows"].savefig(args.out, dpi=120, bbox_inches="tight")
        plt.close(figs["isrj_windows"])
        print(f"Saved {args.out}")

    elif args.cmd in ("drfm-spurs", "isrj"):
        import matplotlib.pyplot as plt

        from ..drfm import demos as drfm_demos

        if args.cmd == "drfm-spurs":
            lines, figs, _ = drfm_demos.run_spurs()
        else:
            lines, figs, _ = drfm_demos.run_isrj(args.period_us, args.width_us, args.repeats, js_db=args.js_db,
                                                 window=args.window)
        print("\n".join(lines))
        fig = next(iter(figs.values()))
        fig.savefig(args.out, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {args.out}")

    elif args.cmd in ("terrain-los", "satcom-link", "satcom-locate", "engage-demo", "tacview-stream", "web-data", "ops-mission", "specan-data", "cmo-install", "cmo-live"):
        _run_scene_command(args)

    elif args.cmd == "search-demo":
        from .. import search as ws
        from ..search.plots import plot_search

        truth, lockouts = None, []
        for spec in args.lockout:
            parts = spec.split(":")
            if len(parts) not in (2, 3) or (len(parts) == 3 and parts[2] not in ("discard", "deprioritize")):
                raise SystemExit(f"--lockout {spec!r}: expected F1:F2 or F1:F2:discard|deprioritize, in kHz")
            f1, f2 = sorted((float(parts[0]) * 1e3, float(parts[1]) * 1e3))
            lockouts.append(ws.Lockout(f1, f2, parts[2] if len(parts) == 3 else "discard", "--lockout"))
        if args.inp:
            fs, seconds = args.fs, args.seconds
            if seconds * fs > args.max_samples:
                seconds = args.max_samples / fs
                print(f"Reading {seconds:.2f} s, not {args.seconds:g} s: --max-samples is {args.max_samples:.3g}")
            x = ws.load_iq(args.inp, args.fmt, fs, seconds, args.start)
        else:
            x, fs, truth = ws.demo_scene(args.seed)
            if not lockouts:
                lockouts = [ws.Lockout(-222e3, -218e3, "discard", "known CW beacon"),
                            ws.Lockout(-90e3, -10e3, "deprioritize", "data bursts, low interest")]
            if args.write_iq:
                x.astype("complex64").tofile(args.write_iq)
                print(f"Saved {args.write_iq} ({fs / 1e6:g} MS/s, cf32)")
        cfg = ws.SearchConfig(threshold_db=args.threshold_db, n_channels=args.channels)
        try:
            res = ws.run_search(x, fs, cfg, lockouts)
        except ValueError as exc:                                # e.g. a recording shorter than 40 FFT frames
            raise SystemExit(f"search-demo: {exc}") from exc
        print(f"{len(x) / fs:.2f} s at {fs / 1e6:g} MS/s")
        print("\n".join(ws.report_lines(res, truth)))
        span = len(x) / fs
        if args.inp and any(e.f1 <= 0 <= e.f2 and e.t2 - e.t1 > 0.9 * span for e in res.events):
            print("Note: an event sits at the centre frequency for the whole recording. That is usually the "
                  "receiver's own DC spike; add --lockout=-2:2 to ignore it.")
        plot_search(res, truth, lockouts, threshold_db=args.threshold_db).savefig(args.out, dpi=130)
        print(f"Saved {args.out}")
        if args.gif:
            from ..search.plots import animate_search

            n = animate_search(res, args.gif, truth, args.threshold_db, frame_s=span / 80.0)
            print(f"Saved {args.gif} ({n} frames)")

    elif args.cmd == "search-sensitivity":
        from .. import search as ws
        from ..search.pipeline import detection_curve, noise_only_check
        from ..search.plots import plot_sensitivity

        snr = list(range(0, 15))
        thr = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        curves = {}
        for label, mb in (("3 bins or more (default)", 3), ("1 bin or more", 1)):
            curves[label] = detection_curve(snr, args.trials, config=ws.SearchConfig(min_bins=mb), seed=args.seed)
            print(f"{label:<26}" + " ".join(f"{100 * v:4.0f}" for v in curves[label]))
        print(f"{'C/N in one RBW, dB':<26}" + " ".join(f"{v:4d}" for v in snr))
        runs = [noise_only_check(6.0, seed=k, thresholds_db=thr) for k in range(max(1, round(args.noise_s / 6)))]
        pfa = [float(sum(r["exceedance"][i] for r in runs) / len(runs)) for i in range(len(thr))]
        looks = sum(r["bins_tested"] for r in runs)
        print("false alarms per bin: " + ", ".join(f"{t:g} dB {p:.2e}" for t, p in zip(thr, pfa)))
        print(f"false events in {6 * len(runs)} s of noise: {sum(r['false_events'] for r in runs)} ({looks:.3g} bin-looks)")
        plot_sensitivity(snr, curves, thr, pfa, bins_tested=looks).savefig(args.out, dpi=130)
        print(f"Saved {args.out}")

    elif args.cmd == "esm-chain":
        from ..esm import demo_scene, report_lines, run_chain
        from ..esm.plots import plot_chain

        if args.calibrate:
            from ..esm import calibration_scene
            from ..esm.plots import plot_calibration

            sc = calibration_scene(args.seed, args.duration_s, args.sigma_toa_ns, args.sigma_clock_ns,
                                   survey_sigma_m=args.survey_m)
            streams = sc.generate()
            before = run_chain(sc, args.method, streams=streams)
            after = run_chain(sc, args.method, streams=streams, calibrate=True)
            print("Clock offsets unknown:")
            print("\n".join(report_lines(before)))
            print("\nAfter calibration:")
            print("\n".join(report_lines(after)[2:]))
            plot_calibration(before, after).savefig(args.out, dpi=130)
            print(f"Saved {args.out}")
            return
        res = run_chain(demo_scene(args.seed, args.duration_s, args.sigma_toa_ns, args.sigma_clock_ns), args.method)
        print("\n".join(report_lines(res)))
        plot_chain(res).savefig(args.out, dpi=130)
        print(f"Saved {args.out}")

    elif args.cmd == "scan-locate":
        from ..esm.plots import plot_scanloc
        from ..esm.scanloc import demo_scene, report_lines, run_scanloc

        if args.no_tdoa and args.receivers < 3:
            raise SystemExit("scan timing alone needs three receivers: add --receivers 3")
        sc = demo_scene(args.seed, args.receivers, args.duration_s, args.sigma_clock_ns, args.ripple, args.level_db,
                        args.moving)
        res = run_scanloc(sc, clockwise={"cw": True, "ccw": False, "unknown": None}[args.sense],
                          use_tdoa=not args.no_tdoa, assumed_ripple=args.assume_ripple)
        print("\n".join(report_lines(res)))
        if res.fixes:
            plot_scanloc(res).savefig(args.out, dpi=130)
            print(f"Saved {args.out}")
            if args.gif:
                from ..esm.plots import animate_scanloc

                n = animate_scanloc(res, args.gif)
                print(f"Saved {args.gif} ({n} frames)")
            if args.acmi:
                from ..tacview.scenes import record_scan

                _save_acmi(record_scan(sc, res.fixes), args.acmi)
