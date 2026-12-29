"""``ew-toolbox pd-radar``: a PRF set's blind zones, detection chart, clutter map, a simulated dwell and its pulse
train as ESM sees it, in one figure and a short report."""

from __future__ import annotations

import json

import numpy as np

from . import core as P
from . import sim as S

DEMO_TARGETS = ((35.0, 600.0, 5.0), (22.0, 120.0, 3.0), (48.0, -150.0, 10.0))


def parse_targets(text: str | None):
    if not text:
        return [S.Target(r * 1e3, v, s) for r, v, s in DEMO_TARGETS]
    out = []
    for part in text.split(";"):
        v = [float(x) for x in part.split(",")]
        out.append(S.Target(v[0] * 1e3, v[1], v[2] if len(v) > 2 else 5.0))
    return out


def setup(args):
    r, prfs, m = P.preset(args.preset)
    kw = {k: v for k, v in dict(freq_hz=args.freq_ghz * 1e9 if args.freq_ghz else None, speed_ms=args.speed,
                                 alt_m=args.alt, look_az_deg=args.look_az, look_el_deg=args.look_el,
                                 gamma_db=args.gamma_db,
                                 max_range_m=args.max_range_km * 1e3 if args.max_range_km else None).items()
          if v is not None}
    r = r.but(**kw)
    if args.prfs:
        prfs = [float(x) * 1e3 for x in args.prfs.split(",")]
    if args.m:
        m = args.m
    return r, prfs, m


def summary(r, prfs, m, det, vis, R, V, rcs) -> list:
    f_mlc, half = P.mainlobe_clutter(r)
    out = [f"{r.freq_hz / 1e9:.2f} GHz, {r.speed_ms:.0f} m/s at {r.alt_m / 1e3:.1f} km, beam {r.look_az_deg:+.0f} az "
           f"{r.look_el_deg:+.0f} el; range cell {r.gate_m:.0f} m, {r.pulses} pulses per CPI",
           f"main-lobe clutter at {f_mlc / 1e3:.2f} kHz ({f_mlc * r.wavelength / 2:.0f} m/s closing), notch "
           f"+/-{half:.0f} Hz",
           "", "   PRF kHz  class   unamb. range km  blind speed m/s  duty %"]
    for p in prfs:
        out.append(f"   {p / 1e3:7.2f}  {P.prf_class(r, p):6s}  {float(P.unambiguous_range(p)) / 1e3:14.1f}  "
                   f"{float(P.blind_speed(r, p)):15.1f}  {100 * r.pw_s * p:6.1f}")
    out.append("")
    out.append(f"Seen by at least {m} of {len(prfs)} PRFs (eclipsing and the main-lobe notch only): "
               f"{100 * (vis >= m).mean():.1f} % of {R[0] / 1e3:.0f}-{R[-1] / 1e3:.0f} km x {V[0]:.0f} to "
               f"{V[-1]:+.0f} m/s")
    out.append(f"Farthest range with Pd >= 0.5 ({m} of {len(prfs)}, {rcs:g} m2, Pfa 1e-6):")
    for v, name in ((600, "nose-on, fast closing"), (150, "slow closing (in sidelobe clutter)"),
                    (-150, "opening (tail chase)")):
        j = int(np.argmin(np.abs(V - v)))
        ok = det.pd[:, j] >= 0.5
        out.append(f"   {v:+5.0f} m/s  {name:36s} {R[ok].max() / 1e3:6.1f} km" if ok.any() else
                   f"   {v:+5.0f} m/s  {name:36s}   none")
    return out


def figure(r, prfs, m, det, vis, R, V, res, rcs):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    fig, ax = plt.subplots(2, 2, figsize=(13, 9.5))
    ext = [R[0] / 1e3, R[-1] / 1e3, V[0], V[-1]]
    n = len(prfs)
    cmap = ListedColormap(plt.cm.cividis(np.linspace(0.0, 1.0, n + 1)))
    a = ax[0, 0]
    im = a.imshow(vis.T, origin="lower", aspect="auto", extent=ext, cmap=cmap,
                  norm=BoundaryNorm(np.arange(-0.5, n + 1.5), n + 1))
    a.contour(R / 1e3, V, (vis >= m).T.astype(float), levels=[0.5], colors="#c62828", linewidths=0.9)
    fig.colorbar(im, ax=a, label="PRFs that see it", ticks=range(n + 1))
    a.set_title(f"Blind zones: PRFs clear of eclipsing and the main-lobe notch (red: {m} of {n})", fontsize=10,
                loc="left")
    a.set_xlabel("range (km)")
    a.set_ylabel("closing speed (m/s)")

    a = ax[0, 1]
    im = a.imshow(det.pd.T, origin="lower", aspect="auto", extent=ext, cmap="viridis", vmin=0, vmax=1)
    a.contour(R / 1e3, V, det.pd.T, levels=[0.5], colors=["w"], linewidths=0.7)
    fig.colorbar(im, ax=a, label="probability of detection")
    a.set_title(f"Detection, {m} of {n}, {rcs:g} m2 Swerling 1, Pfa 1e-6, over the ground (white: Pd 0.5)",
                fontsize=10, loc="left")
    a.set_xlabel("range (km)")
    a.set_ylabel("closing speed (m/s)")

    a = ax[1, 0]
    fm = det.maps[0]
    cnr = 10 * np.log10(np.maximum(fm.cnr, 1e-3))
    im = a.imshow(cnr, origin="lower", aspect="auto", cmap="magma", vmin=-10, vmax=max(30, np.percentile(cnr, 99.9)),
                  extent=[0, fm.prf / 1e3, 0, fm.cnr.shape[0] * fm.gate_m / 1e3])
    for g in np.flatnonzero(fm.eclipsed):
        a.axhspan(g * fm.gate_m / 1e3, (g + 1) * fm.gate_m / 1e3, color="#4fc3f7", alpha=0.6, lw=0)
    fig.colorbar(im, ax=a, label="clutter-to-noise per cell (dB)")
    a.set_title(f"Ground clutter folded into {fm.prf / 1e3:.2f} kHz (blue: eclipsed gates)", fontsize=10, loc="left")
    a.set_xlabel("Doppler (kHz, folded)")
    a.set_ylabel("range (km, folded)")

    a = ax[1, 1]
    a.imshow(det.pd.T, origin="lower", aspect="auto", extent=ext, cmap="Greys", vmin=0, vmax=3, alpha=0.9)
    for k, (dets, prf) in enumerate(zip(res.detections, prfs)):
        ru, vb = float(P.unambiguous_range(prf)), float(P.blind_speed(r, prf))
        for ra, va in dets:
            rr = ra + ru * np.arange(0, int(R[-1] / ru) + 1)
            vv = (va - V[0]) % vb + V[0] + vb * np.arange(0, int((V[-1] - V[0]) / vb) + 1)
            RR, VV = np.meshgrid(rr / 1e3, vv)
            a.plot(RR.ravel(), VV.ravel(), ".", ms=1.2, color=plt.cm.tab10(k % 10), alpha=0.6)
    for t, f in zip(res.targets, res.found):
        a.plot(t.range_m / 1e3, t.closing_ms, "o", ms=12, mfc="none", mec="#2e7d32", mew=1.8)
    for f in res.found:
        if f:
            a.plot(f.range_m / 1e3, f.closing_ms, "+", ms=12, color="#2e7d32", mew=2)
    for g in res.ghosts:
        a.plot(g.range_m / 1e3, g.closing_ms, "x", ms=9, color="#c62828", mew=2)
    a.plot([], [], "o", mfc="none", mec="#2e7d32", label="target")
    a.plot([], [], "+", color="#2e7d32", label="resolved")
    a.plot([], [], "x", color="#c62828", label="ghost")
    a.plot([], [], ".", color="0.4", label="detections unfolded (one colour per PRF)")
    a.set_xlim(ext[0], ext[1])
    a.set_ylim(ext[2], ext[3])
    a.legend(fontsize=7, loc="upper right")
    a.set_title(f"One dwell: {sum(len(d) for d in res.detections)} detections, resolved {m} of {n}", fontsize=10,
                loc="left")
    a.set_xlabel("range (km)")
    a.set_ylabel("closing speed (m/s)")
    fig.tight_layout()
    return fig


def command(args) -> int:
    r, prfs, m = setup(args)
    if args.design:
        band = tuple(float(x) * 1e3 for x in args.band.split(","))
        prfs, frac = P.design_prfs(r, n=args.n_prfs, m=m, band=band)
        print(f"Designed {args.n_prfs} PRFs in {band[0] / 1e3:g}-{band[1] / 1e3:g} kHz: "
              f"{', '.join(f'{p / 1e3:.2f}' for p in prfs)} kHz ({100 * frac:.1f} % seen by {m} or more)")
    R = np.linspace(2e3, r.max_range_m, 300)
    V = np.linspace(-400.0, 1000.0, 281)
    vis = P.visibility(r, prfs, R, V)
    patches = P.clutter_patches(r)
    det = P.detection(r, prfs, R, V, args.rcs, m, patches=patches)
    print("\n".join(summary(r, prfs, m, det, vis, R, V, args.rcs)))
    targets = parse_targets(args.targets)
    res = S.run(r, prfs, targets, m, seed=args.seed)
    print(f"\nOne dwell (seed {args.seed}):")
    print("\n".join(res.lines()))
    kinds = {P.prf_class(r, p) for p in prfs}
    if kinds == {"low"}:
        print("  (low PRF: range is plain but speed folds every "
              f"{min(float(P.blind_speed(r, p)) for p in prfs):.0f} m/s, so the points at one range are its folds)")
    elif kinds == {"high"}:
        print("  (high PRF: speed is plain but range folds every "
              f"{min(float(P.unambiguous_range(p)) for p in prfs):.0f} m; real radars range with FM, not PRFs)")
    pd = S.pulse_train(r, prfs, dwells=2, seed=args.seed)
    from ..deinterleave.analysis import classify_pri
    a = classify_pri(pd.toa, toa_noise_s=10e-9)
    print(f"\nIts pulse train as ESM hears it ({len(pd)} pulses): {a.describe()}")
    if args.pdw_out:
        pd.to_csv(args.pdw_out)
        print(f"Saved {args.pdw_out}")
    figure(r, prfs, m, det, vis, R, V, res, args.rcs).savefig(args.out, dpi=110, bbox_inches="tight")
    print(f"Saved {args.out}")
    if args.json:
        rec = {"prfs_hz": prfs, "m": m, "mainlobe_clutter_hz": P.mainlobe_clutter(r),
               "visible_fraction": float((vis >= m).mean()),
               "targets": [{"range_m": t.range_m, "closing_ms": t.closing_ms, "rcs_m2": t.rcs_m2,
                            "found": None if f is None else [f.range_m, f.closing_ms, f.support]}
                           for t, f in zip(res.targets, res.found)],
               "ghosts": [[g.range_m, g.closing_ms, g.support] for g in res.ghosts], "pri_analysis": a.describe()}
        with open(args.json, "w") as fh:
            json.dump(rec, fh, indent=1)
        print(f"Saved {args.json}")
    return 0
