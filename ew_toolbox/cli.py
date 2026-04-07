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

    return parser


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


if __name__ == "__main__":
    main()
