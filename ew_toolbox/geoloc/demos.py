"""End-to-end runs behind the ``geo-*`` CLI commands and the docs figures.

Each function returns (report lines, {name: matplotlib figure}).
"""

from __future__ import annotations

import numpy as np

from .dsp import caf_peak, cross_ambiguity, tdoa_accuracy_vs_snr
from .scenarios import aoa_scene, fdoa_scene, simulate_caf_recordings, tdoa_scene
from .solver import locate, monte_carlo_coverage


def _fix_line(name, scene, fix):
    d = fix.offset_en(scene.x_true)
    maj, mnr, az = fix.summary()
    return (f"{name}: error {np.hypot(*d):8.1f} m   95% ellipse {maj:8.1f} x {mnr:7.1f} m "
            f"(major axis {az:3.0f} deg from north)   chi2 {fix.chi2:5.2f} on {fix.dof} dof")


def run_tdoa(emitter_km=(9.0, 9.0), sigma_ns: float = 30.0, trials: int = 400, seed: int = 3, plots: bool = True):
    import matplotlib.pyplot as plt

    from . import plots as gp
    rng = np.random.default_rng(seed)
    sc = tdoa_scene(emitter_km, sigma_ns)
    z = sc.problem.measure(sc.x_true, rng)
    fix = locate(sc.problem, z, sc.frame, half_km=80, n_grid=161)
    lines = [f"TDOA, {sc.note}, emitter at {emitter_km} km", _fix_line("fix", sc, fix)]
    figs = {}
    if trials:
        ok, errs = monte_carlo_coverage(sc.problem, sc.x_true, sc.frame, trials=trials, rng=rng)
        bad, _ = monte_carlo_coverage(sc.problem, sc.x_true, sc.frame, trials=trials, rng=rng,
                                      assumed=tdoa_scene(emitter_km, sigma_ns, correlated=False).problem)
        lines += [(f"95% ellipse coverage over {trials} trials: {ok * 100:.1f}% with the correct correlated covariance, "
                   f"{bad * 100:.1f}% if the TDOAs are wrongly treated as independent")]
    if plots:
        fig, ax = plt.subplots(1, 3, figsize=(19, 6), facecolor="white")
        gp.plot_tdoa(sc, z, fix, ax=ax[0])
        gp.plot_gdop(sc, ax=ax[1])
        if trials:
            gp.plot_fix_zoom(sc, fix, errs, ok, ax=ax[2], title="Is the ellipse honest? Monte Carlo vs predicted")
        else:
            gp.plot_fix_zoom(sc, fix, ax=ax[2])
        fig.tight_layout()
        figs["tdoa"] = fig
    return lines, figs, dict(scene=sc, z=z, fix=fix)


def run_fdoa(emitter_km=(5.0, 20.0), snapshots=(1, 3, 10), spacing_s: float = 6.0, sigma_tdoa_ns: float = 100.0,
             sigma_fdoa_hz: float = 0.1, caf: bool = True, seed: int = 3, plots: bool = True):
    import matplotlib.pyplot as plt

    from . import plots as gp
    rng = np.random.default_rng(seed)
    lines = [(f"TDOA+FDOA from two aircraft, emitter at {emitter_km} km, {sigma_tdoa_ns:g} ns / {sigma_fdoa_hz:g} Hz "
              f"per snapshot")]
    results = []
    for ns in snapshots:
        sc = fdoa_scene(emitter_km, np.arange(ns) * spacing_s, sigma_tdoa_ns=sigma_tdoa_ns, sigma_fdoa_hz=sigma_fdoa_hz)
        z = sc.problem.measure(sc.x_true, rng)
        fix = locate(sc.problem, z, sc.frame)
        results.append((ns, -fix.offset_en(sc.x_true), fix))
        lines.append(_fix_line(f"{ns:2d} snapshot(s) over {spacing_s * (ns - 1):4.0f} s", sc, fix))
    sc1 = fdoa_scene(emitter_km, [0.0], sigma_tdoa_ns=sigma_tdoa_ns, sigma_fdoa_hz=sigma_fdoa_hz)
    z1 = sc1.problem.measure(sc1.x_true, rng)
    figs = {}
    cafres = None
    if caf:
        fs = 200e3
        r0, r1, tau, nu = simulate_caf_recordings(sc1, fs_hz=fs, rng=rng)
        L, D, P = cross_ambiguity(r0, r1, fs, max_lag=60, max_doppler_hz=1500.0)
        th, nh = caf_peak(L, D, P, fs)
        zc = np.array([th, nh])
        fixc = locate(sc1.problem, zc, sc1.frame)
        lines += [(f"CAF (0.5 s at 200 kS/s, 40 kHz signal, 0 dB): TDOA error {abs(th - tau) * 1e9:.0f} ns "
                   f"(sample = {1e9 / fs:.0f} ns), FDOA error {abs(nh - nu) * 1e3:.1f} mHz"),
                  _fix_line("fix from the CAF measurements", sc1, fixc)]
        cafres = (L, D, P, fs, tau, nu)
    if plots:
        fig, ax = plt.subplots(1, 3, figsize=(19, 6), facecolor="white")
        gp.plot_fdoa_snapshot(sc1, z1, axes=ax[:2])
        gp.plot_fdoa_snapshots(results, ax=ax[2])
        fig.tight_layout()
        figs["fdoa"] = fig
        if cafres:
            fig2, ax2 = plt.subplots(1, 2, figsize=(13, 4.2), facecolor="white")
            gp.plot_caf(*cafres, axes=ax2)
            fig2.tight_layout()
            figs["caf"] = fig2
    return lines, figs, dict(results=results)


def run_aoa(emitter_km=(15.0, 12.0), sigma_deg: float = 2.0, trials: int = 400, seed: int = 3, plots: bool = True):
    import matplotlib.pyplot as plt

    from . import plots as gp
    rng = np.random.default_rng(seed)
    sc = aoa_scene(emitter_km, sigma_deg)
    z = sc.problem.measure(sc.x_true, rng)
    centre = sc.sensors_en_km.mean(0)
    fix = locate(sc.problem, z, sc.frame, x0=sc.frame.ground(*centre))
    lines = [f"AOA, {sc.note}, emitter at {emitter_km} km", _fix_line("fix", sc, fix)]
    figs, ok, errs = {}, None, None
    if trials:
        ok, errs = monte_carlo_coverage(sc.problem, sc.x_true, sc.frame, trials=trials, rng=rng)
        lines.append(f"95% ellipse coverage over {trials} trials: {ok * 100:.1f}% "
                     f"(bearings are nonlinear in position, so the linearized ellipse is approximate)")
    if plots:
        fig, ax = plt.subplots(1, 2, figsize=(13, 6), facecolor="white")
        gp.plot_aoa(sc, z, fix, ax=ax[0])
        if trials:
            gp.plot_fix_zoom(sc, fix, errs, ok, ax=ax[1], title="AOA Monte Carlo vs predicted ellipse")
        else:
            gp.plot_fix_zoom(sc, fix, ax=ax[1])
        fig.tight_layout()
        figs["aoa"] = fig
    return lines, figs, dict(scene=sc, z=z, fix=fix)


def run_power(emitter_km=(15.0, 12.0), sigma_db: float = 6.0, exponent: float = 3.0, sigma_deg: float = 2.0,
              eirp_w: float = 5.0, eirp_bounds_w=(1.0, 20.0), f_mhz: float = 150.0, trials: int = 400, seed: int = 1,
              plots: bool = True):
    """Received power as a measurement: one site with a bearing, then three sites with and without bearings."""
    import matplotlib.pyplot as plt

    from . import plots as gp
    from .rss import range_band_km, range_sigma_fraction, watts_to_dbm
    from .scenarios import aoa_scene, power_scene

    rng = np.random.default_rng(seed)
    kw = dict(sigma_db=sigma_db, exponent=exponent, f_hz=f_mhz * 1e6)
    one = power_scene(emitter_km, sigma_deg=sigma_deg, eirp_w=eirp_w, sites_km=((0, 0),), **kw)
    z1 = one.problem.measure(one.x_true, rng)
    lo, hi = (float(watts_to_dbm(w)) for w in eirp_bounds_w)
    band = range_band_km(z1[1], f_mhz * 1e6, lo, hi, exponent)
    wide = range_band_km(z1[1], f_mhz * 1e6, lo, hi, exponent, sigma_db=sigma_db)
    d_true = float(np.hypot(*emitter_km))
    lines = [f"Received power as range: {f_mhz:g} MHz, path-loss exponent {exponent:g}, {sigma_db:g} dB shadowing, "
             f"{sigma_deg:g} deg bearings, emitter {eirp_w:g} W at {emitter_km} km",
             f"one power reading gives range to {range_sigma_fraction(sigma_db, exponent) * 100:.0f} % (1 sigma), at any range",
             f"one site, {z1[1]:.1f} dBm on a bearing of {np.degrees(z1[0]) % 360:.1f} deg, transmitter between "
             f"{eirp_bounds_w[0]:g} and {eirp_bounds_w[1]:g} W:",
             f"  range {band[0]:.1f} to {band[2]:.1f} km, most likely {band[1]:.1f} km (truth {d_true:.1f} km); "
             f"{wide[0]:.1f} to {wide[2]:.1f} km with 2 sigma of shadowing"]
    x0 = one.frame.ground(*np.asarray(((0, 0), (25, 4), (8, 28)), float).mean(0))
    entries = []
    cases = (("bearings only", aoa_scene(emitter_km, sigma_deg)),
             ("power differences only", power_scene(emitter_km, sigma_deg=None, **kw)),
             ("bearings + power differences", power_scene(emitter_km, sigma_deg=sigma_deg, **kw)),
             ("bearings + power, transmitter known", power_scene(emitter_km, sigma_deg=sigma_deg, eirp_w=eirp_w, **kw)))
    lines.append("three sites:")
    for name, sc in cases:
        z = sc.problem.measure(sc.x_true, rng)
        fix = locate(sc.problem, z, sc.frame, x0=x0)
        entries.append((name, fix))
        lines.append(_fix_line(f"  {name:36s}", sc, fix))
    both = cases[2][1]
    ok = errs = None
    if trials:
        ok, errs = monte_carlo_coverage(both.problem, both.x_true, both.frame, trials=trials, rng=rng)
        lines.append(f"95% ellipse coverage over {trials} trials, bearings + power differences: {ok * 100:.1f}%")
    figs = {}
    if plots:
        fig, ax = plt.subplots(1, 3, figsize=(19, 6), facecolor="white")
        gp.plot_range_band((0.0, 0.0), z1[0], np.radians(sigma_deg), band, emitter_km, ax=ax[0], wide_band_km=wide)
        gp.plot_fix_compare(both.x_true, entries, ax=ax[1], title="Three sites: what power adds to bearings")
        if trials:
            gp.plot_fix_zoom(both, entries[2][1], errs, ok, ax=ax[2], title="Bearings + power differences: Monte Carlo")
        else:
            gp.plot_fix_zoom(both, entries[2][1], ax=ax[2])
        fig.tight_layout()
        figs["power"] = fig
    return lines, figs, dict(one=one, z1=z1, band=band, wide=wide, entries=entries, scene=both, coverage=ok)


def run_crlb(trials: int = 100, seed: int = 3, plots: bool = True):
    import matplotlib.pyplot as plt

    from . import plots as gp
    res = tdoa_accuracy_vs_snr(trials=trials, rng=np.random.default_rng(seed))
    lines = [(f"TDOA by cross-correlation, 8192 samples at 10 MS/s, B_rms {res['b_rms_hz'] / 1e3:.0f} kHz"),
             f"{'SNR dB':>7} {'RMS ns':>10} {'CRLB ns':>9}"]
    lines += [f"{s:7.0f} {r * 1e9:10.2f} {c * 1e9:9.2f}" for s, r, c in zip(res["snr_db"], res["rms_s"], res["crlb_s"])]
    figs = {}
    if plots:
        fig, ax = plt.subplots(figsize=(8, 4.8), facecolor="white")
        gp.plot_tdoa_crlb(res, ax=ax)
        fig.tight_layout()
        figs["crlb"] = fig
    return lines, figs, res


def run_overview(seed: int = 3):
    """The four-panel README figure."""
    from . import plots as gp
    _, _, t = run_tdoa(trials=0, seed=seed, plots=False)
    _, _, f = run_fdoa(caf=False, seed=seed, plots=False)
    _, _, a = run_aoa(trials=0, seed=seed, plots=False)
    return gp.plot_overview((t["scene"], t["z"], t["fix"]), f["results"], (a["scene"], a["z"], a["fix"]), t["scene"])
