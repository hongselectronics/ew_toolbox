"""Pulse descriptor words: deinterleaving, ELINT reports and the benchmark."""

from __future__ import annotations


def _add_deinterleave_commands(sub) -> None:
    from ..deinterleave.algorithms import METHODS
    from ..deinterleave.benchmark import SWEEPS
    from ..deinterleave.scenario import PRI_MODES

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

    st = sub.add_parser("stream-deinterleave", help="Streaming deinterleaver with bearing tracking "
                                                    "(demo scene unless --in is given)")
    st.add_argument("--in", dest="inp", help="PDW CSV, ideally with an aoa_deg column; omit for the built-in scene")
    st.add_argument("--aoa-mode", choices=["kalman", "circular", "naive", "none"], default="kalman")
    st.add_argument("--split", choices=["pri", "gmm", "none"], default="pri",
                    help="Check for merged emitters after streaming: by PRI, by Gaussian mixture + BIC, or not at all")
    st.add_argument("--compare", action="store_true", help="Print the ablation table (needs truth labels)")
    st.add_argument("--seed", type=int, default=21, help="Seed of the built-in scene")
    st.add_argument("--out", help="Write the PDWs with predicted labels to this CSV")
    st.add_argument("--plot", help="Write the bearing/frequency plot coloured by intercept")
    st.add_argument("--trackers-plot", help="Built-in scene only: write the bearing-tracker comparison figure")
    st.add_argument("--gif", help="Write an animation of the pulses being sorted as they arrive")

    er = sub.add_parser("elint-report", help="Emitter report: PRI type, scan and parameters per emitter "
                                             "(demo scene unless --in is given)")
    er.add_argument("--in", dest="inp", help="PDW CSV; omit for the built-in scene with every PRI type")
    er.add_argument("--seed", type=int, default=5, help="Seed of the built-in scene")
    er.add_argument("--plot", help="Write the PRI-signature figure")

    bm = sub.add_parser("benchmark", help="Run the reproducible deinterleaving benchmark")
    bm.add_argument("--sweep", choices=[*SWEEPS, "all"], default="all")
    bm.add_argument("--trials", type=int, default=10)
    bm.add_argument("--methods", default=",".join(METHODS))
    bm.add_argument("--out-dir", default="benchmark_results")

    pp = sub.add_parser("plot-pdw", help="Plot a PDW CSV plus difference histograms and PRI transform")
    pp.add_argument("--in", dest="inp", required=True)
    pp.add_argument("--out-prefix", default="pdw")
    pp.add_argument("--levels", type=int, default=4)


def _run_deinterleave_command(args) -> None:
    from pathlib import Path

    from ..deinterleave import PDWs, Receiver, Scenario, deinterleave, random_scenario, score
    from ..deinterleave.algorithms import DeinterleaveConfig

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
            pdws.with_labels(res.labels).to_csv(args.out)
            print(f"Saved {args.out}")
        if args.plot:
            from ..deinterleave.plots import plot_pdws

            plot_pdws(pdws, res.labels, f"{args.method}{' + presort' if args.presort else ''}").savefig(args.plot, dpi=140)
            print(f"Saved {args.plot}")

    elif args.cmd == "stream-deinterleave":
        from ..deinterleave import streaming as sm

        sc = None
        if args.inp:
            pdws = PDWs.from_csv(args.inp)
        else:
            sc = sm.demo_scenario(args.seed)
            pdws = sc.generate()
        cfg = sm.StreamConfig(aoa_mode=args.aoa_mode)
        res = sm.stream_deinterleave(pdws, cfg)
        n_raw = res.n_emitters
        if args.split == "pri":
            res = sm.split_by_pri(pdws, res)
        elif args.split == "gmm":
            res = sm.split_merged(pdws, res, cfg)
        truth = pdws.label if (pdws.label >= 0).any() else None
        print(f"{len(pdws)} pulses -> {res.n_emitters} intercepts ({n_raw} before the {args.split} split check); "
              f"{(res.labels < 0).mean() * 100:.1f}% of pulses unassigned")
        print(f"{'id':>4} {'pulses':>6} {'first s':>8} {'last s':>7} {'declared':>9} {'f GHz':>7} {'PW us':>6} "
              f"{'AOA':>6} {'deg/s':>6} {'PRI us':>8} {'spread':>7}" + ("  truth" if truth is not None else ""))
        for it in res.intercepts:
            line = (f"{it.id:4d} {it.n_pulses:6d} {it.t_first:8.3f} {it.t_last:7.3f} "
                    f"{(it.declared_at - it.t_first) * 1e3:6.0f} ms {it.freq_hz / 1e9:7.3f} {it.pw_s * 1e6:6.2f} "
                    f"{it.aoa_deg:6.1f} {it.aoa_rate_dps:6.1f} {it.pri_s * 1e6:8.1f} {it.pri_spread * 100:6.1f}%")
            if truth is not None:
                import numpy as np

                v, c = np.unique(truth[it.indices], return_counts=True)
                k = int(v[np.argmax(c)])
                name = "false alarms" if k < 0 else (sc.emitters[k].name if sc else f"emitter {k}")
                line += f"  {name} ({c.max() / it.n_pulses * 100:.0f}% pure)"
            print(line)
        if truth is not None:
            from ..deinterleave import adjusted_rand_index

            real = truth >= 0
            print(f"ARI on true-emitter pulses: {adjusted_rand_index(truth[real], res.labels[real]):.3f}")
        if args.compare and truth is not None:
            print(f"{'method':<44} {'ARI':>6} {'n':>3} {'+GMM':>7} {'n':>3} {'+PRI':>7} {'n':>3}")
            for row in sm.compare_modes(pdws, config=cfg):
                extra = (f" {row['ari_gmm']:7.3f} {row['n_gmm']:3d} {row['ari_pri']:7.3f} {row['n_pri']:3d}"
                         if "ari_gmm" in row else "")
                print(f"{row['method']:<44} {row['ari']:6.3f} {row['n']:3d}{extra}")
        if args.out:
            pdws.with_labels(res.labels).to_csv(args.out)
            print(f"Saved {args.out}")
        if args.plot:
            from ..deinterleave.plots import plot_stream

            names = None
            if sc is not None:  # built-in scene: label each intercept with the emitter it mostly holds
                import numpy as np

                names = {}
                for it in res.intercepts:
                    v, c = np.unique(pdws.label[it.indices], return_counts=True)
                    k = int(v[np.argmax(c)])
                    names[it.id] = sc.emitters[k].name if k >= 0 else "false alarms"
            plot_stream(pdws, res, names=names).savefig(args.plot, dpi=130)
            print(f"Saved {args.plot}")
        if args.trackers_plot and sc is not None:
            from ..deinterleave.plots import plot_bearing_trackers

            fig, _ = plot_bearing_trackers(*sm.moving_emitter_track(seed=args.seed))
            fig.savefig(args.trackers_plot, dpi=130)
            print(f"Saved {args.trackers_plot}")
        if args.gif:
            from ..deinterleave.plots import animate_stream

            n = animate_stream(pdws, args.gif, cfg, emitter_names=[e.name for e in sc.emitters] if sc else None)
            print(f"Saved {args.gif} ({n} frames)")

    elif args.cmd == "elint-report":
        from ..deinterleave import analysis as an

        sc = None
        if args.inp:
            pdws = PDWs.from_csv(args.inp)
        else:
            sc = an.demo_scenario(args.seed)
            pdws = sc.generate()
        reports = an.emitter_report(pdws)
        print(f"{len(pdws)} pulses -> {len(reports)} emitters")
        print("\n".join(an.report_lines(reports)))
        if sc is not None:
            print("truth:")
            for e in sc.emitters:
                pri = "/".join(f"{p * 1e6:.0f}" for p in e.pri_s)
                extra = f", scan {e.scan_period_s * 1e3:.0f} ms, beam {e.beamwidth_deg:g} deg" if e.scan_period_s else ""
                print(f"{e.freq_hz / 1e9:7.3f} {e.pw_s * 1e6:6.2f}  {e.pri_mode} {pri} us{extra}")
        if args.plot:
            from ..deinterleave.plots import plot_emitter_report

            plot_emitter_report(pdws, reports).savefig(args.plot, dpi=130)
            print(f"Saved {args.plot}")

    elif args.cmd == "benchmark":
        from ..deinterleave.benchmark import SWEEPS, run_sweep, write_csv
        from ..deinterleave.plots import plot_benchmark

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
        from ..deinterleave.plots import plot_difference_histograms, plot_pdws, plot_pri_transform

        pdws = PDWs.from_csv(args.inp)
        for name, fig in (("stream", plot_pdws(pdws)),
                          ("hist", plot_difference_histograms(pdws, args.levels)),
                          ("prit", plot_pri_transform(pdws))):
            path = f"{args.out_prefix}_{name}.png"
            fig.savefig(path, dpi=140)
            print(f"Saved {path}")
