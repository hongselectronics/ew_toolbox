"""IQ: synthesis, SDR capture and loopback, the hardware check and the receiver models."""

from __future__ import annotations

from ._shared import _CHANNELS_HELP


def _add_iq_scenario_args(p) -> None:
    p.add_argument("--scenario", help="Scenario JSON with IF offsets (overrides the random options)")
    p.add_argument("--n-emitters", type=int, default=6)
    p.add_argument("--modes", default="constant,jitter,stagger")
    p.add_argument("--duration-s", type=float, default=0.1, help="Waveform period (played cyclically)")
    p.add_argument("--fs", type=float, default=20e6, help="Sample rate (Hz)")
    p.add_argument("--seed", type=int, default=0)


def _add_iq_commands(sub) -> None:
    from ..deinterleave.algorithms import METHODS
    from ..iq.sdr import DEVICE_KINDS

    sim = sub.add_parser("iq-sim", help="Synthesize IQ, pass it through a simulated radio link, detect, deinterleave, score")
    _add_iq_scenario_args(sim)
    sim.add_argument("--snr-db", type=float, default=45.0, help="Noise relative to a full-scale tone")
    sim.add_argument("--cfo-hz", type=float, default=2.5e3)
    sim.add_argument("--method", choices=METHODS, default="sdif")
    sim.add_argument("--channels", type=int, default=0, help=_CHANNELS_HELP)
    sim.add_argument("--out-prefix", help="Save capture (.cf32), metadata (.json), PDWs (.csv) and a plot (.png)")

    hc = sub.add_parser("hw-check", help="What radio drivers and devices are installed and plugged in, and what to fix")
    hc.add_argument("--probe", action="store_true",
                    help="Open each radio found and listen for 10 ms (receive only)")
    hc.add_argument("--fc", type=float, default=915e6, help="Frequency to listen at with --probe, Hz")
    hc.add_argument("--dry-run", action="store_true",
                    help="Use stand-in drivers (a B210 and a Pluto) to rehearse with no radio attached")

    cap = sub.add_parser("iq-capture", help="Receive-only capture from a USRP (B205mini-i, B206mini-i, B210) or Pluto "
                                            "to SigMF, with its level, spectrum and (two channels) coherence")
    cap.add_argument("--device", choices=DEVICE_KINDS, required=True)
    cap.add_argument("--uhd-args", help='UHD device args, e.g. "serial=3456ABC"')
    cap.add_argument("--pluto-uri", default="ip:192.168.2.1")
    cap.add_argument("--fc", type=float, default=915e6, help="Centre frequency, Hz (default 915 MHz)")
    cap.add_argument("--fs", type=float, default=2e6, help="Sample rate, Hz (default 2 MHz)")
    cap.add_argument("--gain", type=float, help="Receive gain, dB (default 30)")
    cap.add_argument("--seconds", type=float, default=0.5)
    cap.add_argument("--channels", type=int, choices=[1, 2], default=1, help="2 on a B210: both receivers, coherent")
    cap.add_argument("--antenna", default="RX2", help="UHD receive port (default RX2)")
    cap.add_argument("--datatype", default="ci16_le", choices=["ci16_le", "cf32_le"])
    cap.add_argument("--out", default="capture", help="Base name: writes <out>.sigmf-data, .sigmf-meta and .png")
    cap.add_argument("--dry-run", action="store_true", help="Use a stand-in driver: rehearse with no radio attached")

    lb = sub.add_parser("iq-loopback", help="Cabled SDR loopback: play a generic scenario and capture it (30+ dB attenuator!)")
    _add_iq_scenario_args(lb)
    lb.add_argument("--tx-device", choices=DEVICE_KINDS, required=True)
    lb.add_argument("--rx-device", choices=DEVICE_KINDS, help="Default: same radio as --tx-device")
    lb.add_argument("--tx-uhd-args", help='UHD device args for the TX radio, e.g. "serial=3456ABC"')
    lb.add_argument("--rx-uhd-args", help="UHD device args for the RX radio")
    lb.add_argument("--tx-pluto-uri", default="ip:192.168.2.1")
    lb.add_argument("--rx-pluto-uri", help="Default: same as --tx-pluto-uri")
    lb.add_argument("--fc", type=float, default=2.45e9, help="Centre frequency (Hz); default 2.45 GHz")
    lb.add_argument("--tx-gain", type=float, help="UHD: gain dB (default 50). Pluto: attenuation <= 0 dB (default -30)")
    lb.add_argument("--rx-gain", type=float, help="Receive gain dB (default 30)")
    lb.add_argument("--rx-antenna", default="RX2", help="UHD receive port (default RX2)")
    lb.add_argument("--tx-antenna", default="TX/RX", help="UHD transmit port (default TX/RX)")
    lb.add_argument("--method", choices=METHODS, default="sdif")
    lb.add_argument("--channels", type=int, default=0, help=_CHANNELS_HELP)
    lb.add_argument("--out-prefix", default="loopback")
    lb.add_argument("--i-have-an-attenuator", action="store_true",
                    help="Confirm TX is cabled to RX through >= 30 dB of attenuation with no antenna attached")

    pr = sub.add_parser("iq-process", help="Re-run detection/deinterleaving on a saved capture (.sigmf-meta, or "
                                           ".cf32 with its .json)")
    pr.add_argument("--capture", required=True)
    pr.add_argument("--meta", help="The .json beside a .cf32 capture (a SigMF capture carries its own)")
    pr.add_argument("--method", choices=METHODS, default="sdif")
    pr.add_argument("--threshold-db", type=float, default=10.0)
    pr.add_argument("--channels", type=int, default=0, help=_CHANNELS_HELP)

    cz = sub.add_parser("iq-channelize-demo", help="Compare the wideband and the channelized pulse detector on dense "
                                                   "scenes (about 2 minutes)")
    cz.add_argument("--channels", type=int, default=8)
    cz.add_argument("--seeds", type=int, default=10, help="Random scenes per emitter count")
    cz.add_argument("--snr-db", type=float, default=45.0)
    cz.add_argument("--fs", type=float, default=20e6)
    cz.add_argument("--out", default="channelized.png")

    mb = sub.add_parser("iq-monobit-demo", help="Monobit receiver model: spurs, two-signal dynamic range, and its "
                                                "PDWs on dense scenes next to the other detectors (about 2 minutes)")
    mb.add_argument("--nfft", type=int, default=64, help="Frame length in samples")
    mb.add_argument("--snr-db", type=float, default=15.0, help="Noise below the stronger signal in the two-signal test")
    mb.add_argument("--seeds", type=int, default=5, help="Random scenes per emitter count (0 skips the scenes)")
    mb.add_argument("--frames", type=int, default=2000, help="Test frames per point in the two-signal and capacity tests")
    mb.add_argument("--fs", type=float, default=20e6)
    mb.add_argument("--out", default="monobit.png")

    wf = sub.add_parser("iq-waveform", help="Write a scenario's baseband waveform (.cf32) + truth for other tools")
    _add_iq_scenario_args(wf)
    wf.add_argument("--out-prefix", default="waveform")


def _file_backend() -> None:
    """Draw to files only: the commands save figures and never open a window.

    Without this, matplotlib picks a window backend on a desktop (Tk on Windows), which fails on a Python
    installed without Tcl/Tk. A backend chosen with the MPLBACKEND environment variable is kept, and so
    is the backend of an IPython console (Spyder, Jupyter), where ``main()`` may be called by hand and
    switching would stop the console's own plots.
    """
    import os
    import sys

    ipython = sys.modules.get("IPython")
    if ipython is not None and getattr(ipython, "get_ipython", lambda: None)() is not None:
        return
    if not os.environ.get("MPLBACKEND"):
        import matplotlib

        matplotlib.use("Agg")


def _iq_wave(args):
    from ..deinterleave import Scenario
    from ..iq import random_iq_scenario, synthesize

    if args.scenario:
        sc = Scenario.from_json(args.scenario)
    else:
        sc = random_iq_scenario(args.n_emitters, fs=args.fs, duration_s=args.duration_s,
                                seed=args.seed, modes=tuple(args.modes.split(",")))
    return synthesize(sc, args.fs)


def _save_run(prefix: str, wave, rx, meta: dict, result=None) -> None:
    import json

    from ..iq import save_cf32
    from ..recordings import write_sigmf

    save_cf32(f"{prefix}.cf32", rx)
    meta = {**meta, "fs": wave.fs, "period_s": wave.period_s, "n_samples": int(rx.size),
            "format": "cf32_le (interleaved float32 I/Q)", "scenario": wave.scenario.to_dict()}
    with open(f"{prefix}.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    write_sigmf(prefix, rx, wave.fs, meta.get("fc_hz"), "cf32_le", description=str(meta.get("source", "")),
                hw=str(meta.get("source", "")), extra={"ew_toolbox:scenario": wave.scenario.to_dict(),
                                                       "ew_toolbox:period_s": wave.period_s})
    saved = [f"{prefix}.cf32", f"{prefix}.json", f"{prefix}.sigmf-data", f"{prefix}.sigmf-meta"]
    if result is not None:
        from ..deinterleave import PDWs
        from ..deinterleave.plots import plot_pdws

        p = result.pdws
        PDWs(p.toa, p.freq, p.pw, p.amp, result.deinterleave.labels).to_csv(f"{prefix}_pdws.csv")
        fig = plot_pdws(p, result.deinterleave.labels, f"{meta.get('source', 'capture')} — {result.method} + presort",
                        freq_scale=1e6, freq_label="IF offset (MHz)")
        fig.savefig(f"{prefix}.png", dpi=140)
        saved += [f"{prefix}_pdws.csv", f"{prefix}.png"]
    print("Saved " + ", ".join(saved))


def _print_scenario(wave) -> None:
    print(f"Waveform: {len(wave.scenario.emitters)} emitters, {len(wave.truth)} pulses, "
          f"{wave.period_s * 1e3:.0f} ms at {wave.fs / 1e6:g} MS/s ({wave.iq.size:,} samples)")
    for e in wave.scenario.emitters:
        pri = ", ".join(f"{p * 1e6:.1f}" for p in e.pri_s)
        print(f"  {e.name}: {e.pri_mode:<9} PRI [{pri}] us  IF {e.freq_hz / 1e6:+6.2f} MHz  PW {e.pw_s * 1e6:.2f} us")


def _run_iq_command(args) -> None:
    import json
    from pathlib import Path

    from ..iq import format_report, load_cf32, run_pipeline, synthesize
    from ..iq.detect import DetectorConfig

    if args.cmd == "iq-sim":
        from ..iq import simulate_channel

        wave = _iq_wave(args)
        _print_scenario(wave)
        rx = simulate_channel(wave.iq, wave.fs, int(1.3 * wave.iq.size), snr_db=args.snr_db,
                              delay_s=0.0137, cfo_hz=args.cfo_hz, gain_db=-6, seed=args.seed)
        r = run_pipeline(wave, rx, wave.fs, args.method, channels=args.channels)
        print(format_report(r))
        if args.out_prefix:
            _save_run(args.out_prefix, wave, rx, {"source": "simulated link", "snr_db": args.snr_db}, r)

    elif args.cmd == "iq-waveform":
        from ..iq import save_cf32

        wave = _iq_wave(args)
        _print_scenario(wave)
        save_cf32(f"{args.out_prefix}.cf32", wave.iq)
        wave.truth.to_csv(f"{args.out_prefix}_truth.csv")
        wave.scenario.to_json(f"{args.out_prefix}_scenario.json")
        print(f"Saved {args.out_prefix}.cf32, {args.out_prefix}_truth.csv, {args.out_prefix}_scenario.json "
              f"(peak 0.7 full scale; truth freq = IF offset in Hz)")

    elif args.cmd == "hw-check":
        import contextlib

        from .. import hw
        from ..iq import fakes

        with fakes.installed("B210") if args.dry_run else contextlib.nullcontext():
            print(hw.report(hw.check(probe=args.probe or args.dry_run, fc=args.fc)))
        if args.dry_run:
            print("(dry run: stand-in drivers, no radio was used)")

    elif args.cmd == "iq-capture":
        import contextlib

        from ..iq import capture as capmod
        from ..iq import fakes

        product = "B210" if args.channels == 2 or args.device == "b210" else "B205mini"
        with fakes.installed(product) if args.dry_run else contextlib.nullcontext():
            res = capmod.capture(args.device, fc=args.fc, fs=args.fs, gain_db=args.gain, seconds=args.seconds,
                                 channels=args.channels, uhd_args=args.uhd_args, pluto_uri=args.pluto_uri,
                                 antenna=args.antenna, datatype=args.datatype, out=args.out)
        print("\n".join(res.lines()))
        if args.dry_run:
            print("(dry run: a stand-in driver, no radio was used)")

    elif args.cmd == "iq-loopback":
        from ..iq.sdr import RadioSettings, loopback, open_radio

        if not args.i_have_an_attenuator and "sim" not in (args.tx_device, args.rx_device or args.tx_device):
            raise SystemExit(
                "Refusing to transmit. Cable TX to RX through at least 30 dB of attenuation with no antenna "
                "attached, then re-run with --i-have-an-attenuator.")
        wave = _iq_wave(args)
        _print_scenario(wave)
        rx_kind = args.rx_device or args.tx_device
        same = rx_kind == args.tx_device and (args.rx_uhd_args or args.tx_uhd_args) == args.tx_uhd_args \
            and (args.rx_pluto_uri or args.tx_pluto_uri) == args.tx_pluto_uri
        tx = open_radio(args.tx_device, args.tx_uhd_args, args.tx_pluto_uri, args.tx_antenna, args.rx_antenna)
        rxr = tx if same else open_radio(rx_kind, args.rx_uhd_args, args.rx_pluto_uri or args.tx_pluto_uri,
                                         args.tx_antenna, args.rx_antenna)
        print(f"TX: {tx.describe()}   RX: {rxr.describe()}   fc {args.fc / 1e9:.4f} GHz")
        settings = RadioSettings(fs=args.fs, fc=args.fc, tx_gain_db=args.tx_gain, rx_gain_db=args.rx_gain)
        try:
            rx = loopback(tx, rxr, wave.iq, settings)
        finally:
            tx.close()
            if rxr is not tx:
                rxr.close()
        if getattr(rxr, "rx_overflows", 0):
            print(f"WARNING: {rxr.rx_overflows} receive overflows (samples dropped) - lower --fs or use USB 3.")
        r = run_pipeline(wave, rx, wave.fs, args.method, channels=args.channels)
        print(format_report(r))
        _save_run(args.out_prefix, wave, rx, {
            "source": f"loopback {tx.describe()} -> {rxr.describe()}", "fc_hz": args.fc,
            "tx_gain_db": args.tx_gain, "rx_gain_db": args.rx_gain}, r)

    elif args.cmd == "iq-process":
        from ..deinterleave import Scenario

        if str(args.capture).endswith((".sigmf-meta", ".sigmf-data")):
            from ..recordings import read_sigmf

            rec = read_sigmf(args.capture)
            glob = json.loads(Path(str(args.capture)).with_suffix(".sigmf-meta").read_text())["global"]
            if "ew_toolbox:scenario" not in glob:
                raise SystemExit(f"{args.capture} has no ew_toolbox:scenario: it was not made by iq-loopback")
            meta = {"scenario": glob["ew_toolbox:scenario"], "fs": rec.sample_rate}
            rx = rec.x[0]
        else:
            if not args.meta:
                raise SystemExit("a .cf32 capture needs --meta (its .json)")
            with open(args.meta) as fh:
                meta = json.load(fh)
            rx = load_cf32(args.capture)
        wave = synthesize(Scenario.from_dict(meta["scenario"]), meta["fs"])
        r = run_pipeline(wave, rx, wave.fs, args.method, detector=DetectorConfig(threshold_db=args.threshold_db),
                         channels=args.channels)
        print(format_report(r))


def _run_monobit_demo(args) -> None:
    import numpy as np

    from ..iq import random_iq_scenario, run_pipeline, simulate_channel, synthesize
    from ..iq.align import overlapped, truth_hits
    from ..iq.monobit import PRESETS, MonobitConfig, capacity_test, tone_spurs, two_signal_test
    from ..iq.plots import PRESET_STYLE, plot_monobit

    n = args.nfft
    print(f"One tone, no noise, {n}-point frames: strongest other responses (dB below the tone); theory 9.54 and 13.98")
    for label, cfg in (("1-bit converter, exact transform", MonobitConfig(nfft=n, adc_bits=1, kernel="exact")),
                       ("no quantization, 4-point kernel", MonobitConfig(nfft=n, adc_bits=0, kernel="monobit")),
                       ("1-bit converter, 4-point kernel", MonobitConfig(nfft=n, adc_bits=1, kernel="monobit")),
                       ("2-bit converter, 4-point kernel", MonobitConfig(nfft=n, adc_bits=2, kernel="monobit")),
                       ("2-bit converter, 8-point kernel", MonobitConfig(nfft=n, adc_bits=2, kernel="tribit"))):
        _, lev = tone_spurs(cfg, 3)
        print(f"  {label:<34} " + "  ".join(f"{-v:5.2f}" for v in lev[1:4]))
    ratios = np.arange(0.0, 21.0, 2.0)
    print(f"\nTwo signals, noise {args.snr_db:g} dB below the stronger: both are the two strongest bins (%), by how much "
          "weaker the second is (dB)")
    print(f"  {'':<42}" + "".join(f"{r:5.0f}" for r in ratios))
    for name in PRESETS:
        p = two_signal_test(MonobitConfig.preset(name, nfft=n), ratios, args.snr_db, args.frames)
        print(f"  {PRESET_STYLE[name][2]:<42}" + "".join(f"{100 * v:5.0f}" for v in p))
    counts = (1, 2, 3, 4, 6, 8)
    print("\nEqual signals: all of them among the strongest bins (%), by how many are present")
    print(f"  {'':<42}" + "".join(f"{c:5d}" for c in counts))
    for name in PRESETS:
        p = capacity_test(MonobitConfig.preset(name, nfft=n), counts, args.snr_db, args.frames)
        print(f"  {PRESET_STYLE[name][2]:<42}" + "".join(f"{100 * v:5.0f}" for v in p))
    if args.seeds > 0:
        scene = dict(pw_range_s=(8e-6, 40e-6), pri_range_s=(300e-6, 3e-3))
        print(f"\nPulses of 8 to 40 us at {args.fs / 1e6:g} MS/s ({n / args.fs * 1e6:.1f} us frames), {args.seeds} scenes per row: "
              "share of true pulses found, of those that stand alone, of those that overlap another; share of PDWs that "
              "match no true pulse")
        print(f"  {'emitters':>8} {'overlap':>8}  {'receiver':<42} {'found':>6} {'alone':>6} {'overlap':>8} {'unmatched':>10} {'TOA ns':>7}")
        for n_em in (4, 8, 11):
            rows: dict = {}
            share = []
            for seed in range(1, args.seeds + 1):
                wave = synthesize(random_iq_scenario(n_em, fs=args.fs, seed=seed, **scene), args.fs)
                rx = simulate_channel(wave.iq, args.fs, wave.iq.size, snr_db=45.0, seed=seed)
                over = overlapped(wave.truth)
                share.append(over.mean())
                runs = [("wideband energy detector", dict()), ("channelized, 8 channels", dict(channels=8))]
                runs += [(PRESET_STYLE[k][2], dict(monobit=MonobitConfig.preset(k, nfft=n))) for k in PRESETS]
                for label, kw in runs:
                    r = run_pipeline(wave, rx, args.fs, **kw)
                    a = r.alignment
                    hit = truth_hits(r.pdws, wave.truth, wave.period_s, a.offset_s)
                    rows.setdefault(label, []).append([a.pd, hit[~over].mean(), hit[over].mean() if over.any() else np.nan,
                                                       a.false_frac, a.toa_err_ns_median])
            for label, v in rows.items():
                m = np.nanmean(v, axis=0)
                print(f"  {n_em:8d} {100 * np.mean(share):7.0f}%  {label:<42} {100 * m[0]:5.1f}% {100 * m[1]:5.1f}% {100 * m[2]:7.1f}% "
                      f"{100 * m[3]:9.1f}% {m[4]:7.0f}")
    fig, dr = plot_monobit(n, args.snr_db, args.frames, args.fs)
    print("\nInstantaneous dynamic range (second signal still found 90 % of the time): "
          + ", ".join(f"{k} {v:.1f} dB" for k, v in dr.items()))
    fig.savefig(args.out, dpi=130)
    print(f"Saved {args.out}")
