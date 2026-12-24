"""Emitter geolocation: TDOA, FDOA, AOA, received power and the bound."""

from __future__ import annotations

from ._shared import _pair, _save_acmi


def _add_geoloc_commands(sub) -> None:
    gt = sub.add_parser("geo-tdoa", help="TDOA geolocation: 4 ground receivers, isochrons, GDOP map, "
                                         "Monte Carlo ellipse check")
    gt.add_argument("--emitter-km", type=_pair, default=(9.0, 9.0), help="Emitter east,north in km")
    gt.add_argument("--sigma-ns", type=float, default=30.0, help="TOA error per receiver, ns")
    gt.add_argument("--trials", type=int, default=400, help="Monte Carlo trials (0 to skip)")
    gt.add_argument("--seed", type=int, default=3)
    gt.add_argument("--out", default="geo_tdoa.png")
    gt.add_argument("--gif", default=None, help="Also write an animation: a pulse reaches the receivers, each "
                                                "time difference draws a hyperbola, and they cross at the fix")
    gt.add_argument("--acmi", default=None, help="Also write a Tacview recording (.acmi) of the scene")

    gf = sub.add_parser("geo-fdoa", help="TDOA+FDOA from two moving aircraft, snapshots, cross-ambiguity function")
    gf.add_argument("--emitter-km", type=_pair, default=(5.0, 20.0), help="Emitter east,north in km")
    gf.add_argument("--snapshots", default="1,3,10", help="Comma-separated snapshot counts to compare")
    gf.add_argument("--spacing-s", type=float, default=6.0)
    gf.add_argument("--sigma-tdoa-ns", type=float, default=100.0)
    gf.add_argument("--sigma-fdoa-hz", type=float, default=0.1)
    gf.add_argument("--seed", type=int, default=3)
    gf.add_argument("--out", default="geo_fdoa.png")
    gf.add_argument("--caf-out", default="geo_caf.png")
    gf.add_argument("--acmi", default=None, help="Also write a Tacview recording (.acmi): the two aircraft fly and "
                                                 "the fix tightens with every snapshot")

    ga = sub.add_parser("geo-aoa", help="AOA geolocation: lines of bearing from DF sites, Monte Carlo ellipse check")
    ga.add_argument("--emitter-km", type=_pair, default=(15.0, 12.0), help="Emitter east,north in km")
    ga.add_argument("--sigma-deg", type=float, default=2.0)
    ga.add_argument("--trials", type=int, default=400)
    ga.add_argument("--seed", type=int, default=3)
    ga.add_argument("--out", default="geo_aoa.png")
    ga.add_argument("--acmi", default=None, help="Also write a Tacview recording (.acmi), bearings drawn as beams")

    gw = sub.add_parser("geo-power", help="Received power as range: one site with a bearing, then three sites "
                                          "with and without bearings")
    gw.add_argument("--emitter-km", type=_pair, default=(15.0, 12.0), help="Emitter east,north in km")
    gw.add_argument("--sigma-db", type=float, default=6.0, help="Shadowing, dB (what the path-loss model leaves out)")
    gw.add_argument("--exponent", type=float, default=3.0, help="Path-loss exponent: 2 in free space, 3 to 4 over ground")
    gw.add_argument("--sigma-deg", type=float, default=2.0, help="Bearing error")
    gw.add_argument("--eirp-w", type=float, default=5.0, help="The emitter's radiated power")
    gw.add_argument("--eirp-bounds-w", type=_pair, default=(1.0, 20.0), help="Bounds assumed for it at one site: low,high")
    gw.add_argument("--freq-mhz", type=float, default=150.0)
    gw.add_argument("--trials", type=int, default=400)
    gw.add_argument("--seed", type=int, default=1)
    gw.add_argument("--out", default="geo_power.png")

    gc = sub.add_parser("geo-crlb", help="TDOA by cross-correlation vs SNR, against the Cramer-Rao bound")
    gc.add_argument("--trials", type=int, default=100)
    gc.add_argument("--seed", type=int, default=3)
    gc.add_argument("--out", default="geo_crlb.png")

    sub.add_parser("geo-crosscheck", help="Compare coordinates, TDOA/FDOA models and error ellipses with the "
                                          "independent ewgeo library (needs: pip install ewgeo, Python 3.12+)")


def _run_geoloc_command(args) -> None:
    from ..geoloc import demos

    if args.cmd == "geo-crosscheck":
        from ..geoloc import crosscheck

        if not crosscheck.available():
            raise SystemExit("ewgeo is not installed. It needs Python 3.12 or newer: pip install ewgeo")
        checks = crosscheck.run_crosscheck()
        print("\n".join(crosscheck.report_lines(checks)))
        if not all(c.ok for c in checks):
            raise SystemExit(1)
        return
    acmi = None
    if args.cmd == "geo-tdoa":
        lines, figs, run = demos.run_tdoa(args.emitter_km, args.sigma_ns, args.trials, args.seed)
        outs = {"tdoa": args.out}
        if args.gif:
            from ..geoloc.plots import animate_tdoa

            n = animate_tdoa(run["scene"], run["z"], run["fix"], args.gif)
            lines.append(f"Saved {args.gif} ({n} frames)")
        if args.acmi:
            from ..tacview.scenes import record_geolocation

            acmi = record_geolocation(run["scene"], [(0.0, run["fix"], "")], "TDOA fix from four ground receivers")
    elif args.cmd == "geo-fdoa":
        snaps = tuple(int(x) for x in args.snapshots.split(","))
        lines, figs, _ = demos.run_fdoa(args.emitter_km, snaps, args.spacing_s, args.sigma_tdoa_ns,
                                        args.sigma_fdoa_hz, seed=args.seed)
        outs = {"fdoa": args.out, "caf": args.caf_out}
        if args.acmi:
            from ..tacview.scenes import fdoa_progress, record_geolocation

            full, fixes = fdoa_progress(args.emitter_km, max(snaps), args.spacing_s, args.sigma_tdoa_ns,
                                        args.sigma_fdoa_hz, args.seed)
            acmi = record_geolocation(full, fixes, "TDOA+FDOA fix from two aircraft")
    elif args.cmd == "geo-aoa":
        lines, figs, run = demos.run_aoa(args.emitter_km, args.sigma_deg, args.trials, args.seed)
        outs = {"aoa": args.out}
        if args.acmi:
            from ..tacview.scenes import record_geolocation

            acmi = record_geolocation(run["scene"], [(0.0, run["fix"], "")], "Fix from three lines of bearing",
                                      bearings_rad=run["z"])
    elif args.cmd == "geo-power":
        lines, figs, _ = demos.run_power(args.emitter_km, args.sigma_db, args.exponent, args.sigma_deg, args.eirp_w,
                                         args.eirp_bounds_w, args.freq_mhz, args.trials, args.seed)
        outs = {"power": args.out}
    else:
        lines, figs, _ = demos.run_crlb(args.trials, args.seed)
        outs = {"crlb": args.out}
    print("\n".join(lines))
    import matplotlib.pyplot as plt

    for key, path in outs.items():
        if key in figs:
            figs[key].savefig(path, dpi=130, bbox_inches="tight")
            print(f"Saved {path}")
    for fig in figs.values():
        plt.close(fig)
    if acmi is not None:
        _save_acmi(acmi, args.acmi)
