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
