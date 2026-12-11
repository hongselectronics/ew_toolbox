"""CLI entrypoint for EW toolbox calculators and plots."""

from __future__ import annotations

import argparse

from .calculators import (
    burn_through_range,
    hop_overlap_fraction,
    jammer_to_signal_ratio_db,
    radar_horizon_m,
    unambiguous_range_m,
)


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
    return parser


def _add_deinterleave_commands(sub) -> None:
    from .deinterleave.algorithms import METHODS
    from .deinterleave.benchmark import SWEEPS
    from .deinterleave.scenario import PRI_MODES

    sim = sub.add_parser("pdw-sim", help="Generate a synthetic PDW stream with ground-truth labels")
    sim.add_argument("--scenario", help="Scenario JSON (overrides the random-scenario options)")
    sim.add_argument("--n-emitters", type=int, default=4)
    sim.add_argument("--modes", default="constant,jitter,stagger", help=f"comma list from {','.join(PRI_MODES)}")
    sim.add_argument("--jitter-frac", type=float, default=0.05)
    sim.add_argument("--duration-s", type=float, default=0.2)
    sim.add_argument("--miss-prob", type=float, default=0.0)
    sim.add_argument("--spurious-rate-hz", type=float, default=0.0)
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--out", default="pdws.csv")
    sim.add_argument("--save-scenario", help="Also write the scenario JSON here")

    de = sub.add_parser("deinterleave", help="Deinterleave a PDW CSV and optionally score it")
    de.add_argument("--in", dest="inp", required=True, help="PDW CSV (toa_s,freq_hz,pw_s,amp_db[,label])")
    de.add_argument("--method", choices=METHODS, default="sdif")
    de.add_argument("--presort", action="store_true", help="Cluster by frequency/PW first")
    de.add_argument("--scenario", help="Scenario JSON; with labels in the CSV, prints a score")
    de.add_argument("--out", help="Write the PDWs with predicted labels to this CSV")
    de.add_argument("--plot", help="Write a PDW plot coloured by predicted cluster")

    bm = sub.add_parser("benchmark", help="Run the reproducible deinterleaving benchmark")
    bm.add_argument("--sweep", choices=[*SWEEPS, "all"], default="all")
    bm.add_argument("--trials", type=int, default=10)
    bm.add_argument("--methods", default=",".join(METHODS))
    bm.add_argument("--out-dir", default="benchmark_results")

    pp = sub.add_parser("plot-pdw", help="Plot a PDW CSV plus difference histograms and PRI transform")
    pp.add_argument("--in", dest="inp", required=True)
    pp.add_argument("--out-prefix", default="pdw")
    pp.add_argument("--levels", type=int, default=4)


def _common(p: argparse.ArgumentParser):
    p.add_argument("--jammer-eirp-dbw", type=float, required=True)
    p.add_argument("--radar-eirp-dbw", type=float, required=True)
    p.add_argument("--target-rcs-m2", type=float, required=True)
    p.add_argument("--frequency-hz", type=float, required=True)
    p.add_argument("--jr-range-m", type=float, required=True)


def main() -> None:
    args = build_parser().parse_args()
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
        from .plots import plot_js_sweep, sweep_js_vs_range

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
        from .plots import plot_range_gate_pull_off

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

    elif args.cmd in ("pdw-sim", "deinterleave", "benchmark", "plot-pdw"):
        _run_deinterleave_command(args)


def _run_deinterleave_command(args) -> None:
    from pathlib import Path

    from .deinterleave import PDWs, Receiver, Scenario, deinterleave, random_scenario, score
    from .deinterleave.algorithms import DeinterleaveConfig

    if args.cmd == "pdw-sim":
        if args.scenario:
            sc = Scenario.from_json(args.scenario)
        else:
            sc = random_scenario(
                args.n_emitters, seed=args.seed, modes=tuple(args.modes.split(",")),
                duration_s=args.duration_s, jitter_frac=args.jitter_frac,
                receiver=Receiver(miss_prob=args.miss_prob, spurious_rate_hz=args.spurious_rate_hz),
            )
        pdws = sc.generate()
        pdws.to_csv(args.out)
        if args.save_scenario:
            sc.to_json(args.save_scenario)
        print(f"{len(pdws)} pulses from {len(sc.emitters)} emitters -> {args.out}")
        for e in sc.emitters:
            pri = ", ".join(f"{p * 1e6:.1f}" for p in e.pri_s)
            print(f"  {e.name}: {e.pri_mode:<12} PRI [{pri}] us  f={e.freq_hz / 1e9:.3f} GHz  PW={e.pw_s * 1e6:.2f} us")

    elif args.cmd == "deinterleave":
        pdws = PDWs.from_csv(args.inp)
        res = deinterleave(pdws, args.method, DeinterleaveConfig(presort=args.presort))
        print(f"{len(pdws)} pulses -> {res.n_emitters} emitters "
              f"({(res.labels >= 0).mean() * 100:.1f}% of pulses assigned)")
        for i, tr in enumerate(res.trains):
            kind = f"stagger x{tr.n_positions}" if tr.kind == "stagger" else tr.kind
            print(f"  #{i}: PRI {tr.pri_s * 1e6:9.2f} us  {kind:<12} {tr.indices.size:5d} pulses  "
                  f"f~{float(pdws.freq[tr.indices].mean()) / 1e9:.3f} GHz")
        if args.scenario and (pdws.label >= 0).any():
            s = score(Scenario.from_json(args.scenario), pdws.label, res)
            print(f"Score: recovery {s.recovery:.2f}  pulse accuracy {s.pulse_accuracy:.3f}  "
                  f"ARI {s.ari:.3f}  false clusters {s.n_false}  PRI error {s.pri_rel_err:.2e}")
        if args.out:
            PDWs(pdws.toa, pdws.freq, pdws.pw, pdws.amp, res.labels).to_csv(args.out)
            print(f"Saved {args.out}")
        if args.plot:
            from .deinterleave.plots import plot_pdws

            plot_pdws(pdws, res.labels, f"{args.method}{' + presort' if args.presort else ''}").savefig(args.plot, dpi=140)
            print(f"Saved {args.plot}")

    elif args.cmd == "benchmark":
        from .deinterleave.benchmark import SWEEPS, run_sweep, write_csv
        from .deinterleave.plots import plot_benchmark

        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sweeps = list(SWEEPS) if args.sweep == "all" else [args.sweep]
        methods = tuple(args.methods.split(","))
        for sw in sweeps:
            rows = run_sweep(sw, trials=args.trials, methods=methods, progress=lambda m: print("  " + m, flush=True))
            write_csv(rows, out / f"{sw}.csv")
            plot_benchmark(rows, sw).savefig(out / f"{sw}.png", dpi=140)
            print(f"Saved {out / (sw + '.csv')} and {out / (sw + '.png')}")

    elif args.cmd == "plot-pdw":
        from .deinterleave.plots import plot_difference_histograms, plot_pdws, plot_pri_transform

        pdws = PDWs.from_csv(args.inp)
        for name, fig in (("stream", plot_pdws(pdws)),
                          ("hist", plot_difference_histograms(pdws, args.levels)),
                          ("prit", plot_pri_transform(pdws))):
            path = f"{args.out_prefix}_{name}.png"
            fig.savefig(path, dpi=140)
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
