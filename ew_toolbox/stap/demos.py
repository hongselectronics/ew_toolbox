"""Worked scenes for STAP. Each ``run_*`` returns ``(lines, figs, data)``."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import core as S

PROC = {"optimum": "#1f2a44", "post-Doppler, 3 bins": "#1f5fa8", "factored, 1 bin": "#2a9d6f", "DPCA": "#e08a1e",
        "no adaptation": "#d2287a"}


def _spectrum(r: S.Radar, cov, k: int = 121):
    """Capon (MVDR) space-time spectrum ``1 / (s^H R^-1 s)`` on a grid of sin(azimuth) and Doppler (dB, noise 0 dB).
    Sharper than the Fourier spectrum, whose sidelobes smear the ridge."""
    u = np.linspace(-1, 1, k)
    f = np.linspace(-r.prf_hz / 2, r.prf_hz / 2, k)
    a = S.spatial(r, np.arcsin(u))                 # (n, k)
    b = S.temporal(r, f)                           # (m, k)
    v = np.einsum("mi,nj->mnij", b, a).reshape(r.n * r.m, k * k)
    p = (r.n * r.m) / np.real(np.einsum("ij,ik,kj->j", v.conj(), np.linalg.inv(cov), v))
    return u, f, 10 * np.log10(p.reshape(k, k))


def run_clutter(plots: bool = True):
    """The clutter ridge and its eigenvalues: Brennan's rule against the computed rank, with and without the ground
    itself moving (intrinsic clutter motion)."""
    base = S.Radar()
    cases = {"beta 1": base, "beta 2 (half the PRF)": replace(base, prf_hz=base.prf_hz / 2),
             "beta 1, ground moving 0.5 m/s": replace(base, icm_sigma_v=0.5)}
    rows = []
    for name, r in cases.items():
        ev = np.sort(np.linalg.eigvalsh(S.clutter_covariance(r)))[::-1]
        rows.append(dict(name=name, beta=r.beta, brennan=S.brennan_rank(r), rank10=int(np.sum(ev > 10)),
                         rank0=int(np.sum(ev > 1)), ev=ev))
    lines = [f"Clutter of a side-looking radar: {base.n} channels, {base.m} pulses, {base.freq_hz / 1e6:.0f} MHz, "
             f"{base.speed_ms:.0f} m/s, clutter {base.cnr_db:.0f} dB over noise per element and pulse"]
    for r in rows:
        lines.append(f"  {r['name']:30s} Brennan's rule N + (M - 1) beta = {r['brennan']:5.1f}; eigenvalues over the noise: "
                     f"{r['rank0']} (10 dB over: {r['rank10']}) of {base.n * base.m}")
    lines.append("  the ground's own motion widens the ridge in Doppler and spreads the clutter over more eigenvalues")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained")
        for a, (name, r) in zip(ax[:2], list(cases.items())[:2]):
            u, f, p = _spectrum(r, S.covariance(r))
            im = a.pcolormesh(u, f, p, vmin=0, vmax=max(45.0, float(p.max())), cmap="magma", shading="auto")
            a.set_xlabel("sin(azimuth)")
            a.set_ylabel("Doppler (Hz)")
            a.set_title(f"Clutter ridge, {name}", fontsize=10)
        fig.colorbar(im, ax=ax[:2], shrink=0.8, label="Capon spectrum, dB over noise")
        for r, col in zip(rows, ("#1f5fa8", "#d2287a", "#2a9d6f")):
            ax[2].plot(np.arange(1, len(r["ev"]) + 1), 10 * np.log10(r["ev"] + 1), "o-", ms=2.5, lw=1, color=col,
                       label=f"{r['name']} (rule: {r['brennan']:.0f})")
            ax[2].axvline(r["brennan"], color=col, ls=":", lw=0.8)
        ax[2].set_xlabel("eigenvalue number")
        ax[2].set_ylabel("eigenvalue over noise (dB)")
        ax[2].set_title("Clutter eigenvalues; dotted: Brennan's rule", fontsize=10)
        ax[2].legend(fontsize=7)
        ax[2].grid(alpha=0.3)
        figs["clutter"] = fig
    return lines, figs, dict(rows=rows)


def processors(r: S.Radar, cov=None) -> dict:
    """The five processors compared, as weight functions."""
    return {"optimum": None, "post-Doppler, 3 bins": S.post_doppler_weights(r, 3, cov=cov),
            "factored, 1 bin": S.factored_weights(r, cov), "DPCA": S.dpca_weights(r),
            "no adaptation": S.conventional_weights(r)}


def run_loss(limit_db: float = -5.0, plots: bool = True, seed: int = 0):
    """SINR loss against Doppler for five processors, at beta 1, at beta 1.25 and with a barrage jammer; minimum
    detectable velocities; and sample-matrix inversion against Reed, Mallett and Brennan."""
    base = S.Radar()
    cases = {"beta 1": base, "beta 1.25": replace(base, prf_hz=base.prf_hz / 1.25),
             "beta 1, jammer at 40 deg, 30 dB": replace(base, jammers_deg=(40.0,), jnr_db=30.0)}
    curves, mdvs = {}, {}
    for name, r in cases.items():
        dop = S.dopplers(r, 241)
        cov = S.covariance(r)
        curves[name] = {"dop": dop}
        for pname, fn in processors(r, cov).items():
            loss = 10 * np.log10(np.maximum(S.sinr_loss(r, fn, dop=dop, cov=cov), 1e-12))
            curves[name][pname] = loss
            mdvs[(name, pname)] = S.mdv(r, loss, dop, limit_db)
    rng = np.random.default_rng(seed)
    nm = base.n * base.m
    cov = S.covariance(base)
    smi = []
    for k in (nm + 20, 2 * nm, 5 * nm):
        vals = []
        for _ in range(40):
            z = S.draw(base, k, cov, rng)
            for f in (60.0, 100.0):
                s = S.steering(base, 0.0, f)
                w = S.smi_weights(z, s)
                vals.append(abs(w.conj() @ s) ** 2 / np.real(w.conj() @ cov @ w) / np.real(s.conj() @ np.linalg.solve(cov, s)))
        smi.append((k, float(np.mean(vals)), (k + 2 - nm) / (k + 1)))
    lines = [f"SINR loss at broadside for five processors ({base.n} channels x {base.m} pulses = {nm} degrees of freedom); "
             f"minimum detectable velocity where the loss first beats {limit_db:.0f} dB"]
    for name in cases:
        lines.append(f"  {name}:")
        for pname in PROC:
            v = mdvs[(name, pname)]
            mean = float(np.mean(curves[name][pname]))
            lines.append(f"    {pname:22s} MDV {'never' if not np.isfinite(v) else f'{v:4.1f} m/s':>9s}, mean loss {mean:6.1f} dB")
    lines.append("  sample-matrix inversion, average SINR against optimum (Reed-Mallett-Brennan in brackets): " +
                 ", ".join(f"K {k}: {m:.3f} ({t:.3f})" for k, m, t in smi))
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), sharey=True, layout="constrained")
        for a, name in zip(ax, cases):
            cv = curves[name]
            for pname, col in PROC.items():
                a.plot(cv["dop"], cv[pname], color=col, lw=1.6 if pname == "optimum" else 1.1, label=pname)
            a.axhline(limit_db, color="0.5", ls=":", lw=0.8)
            a.set_ylim(-60, 2)
            a.set_xlabel("Doppler (Hz)")
            a.set_title(name, fontsize=10)
            a.grid(alpha=0.3)
        ax[0].set_ylabel("SINR loss (dB)")
        ax[0].legend(fontsize=7, loc="lower left")
        fig.suptitle("SINR loss against Doppler at the look direction", fontsize=11)
        figs["loss"] = fig
    return lines, figs, dict(curves=curves, mdv=mdvs, smi=smi)


def run_map(targets=((40, 0.0, 8.0, 0.0), (80, 0.0, 25.0, 0.0)), ranges: int = 120, seed: int = 1, plots: bool = True):
    """A GMTI range-Doppler map of clutter, noise and two movers (8 and 25 m/s), three ways."""
    r = S.Radar()
    x = S.cube(r, ranges, targets, rng=seed)
    maps, rows = {}, []
    for mode, label in (("conventional", "no adaptation"), ("post-doppler", "post-Doppler, 3 bins"), ("stap", "full STAP")):
        p, dop = S.range_doppler(r, x, mode)
        db = 10 * np.log10(p)
        maps[label] = db
        for cell, _, v, _ in targets:
            j = int(np.argmin(np.abs(dop - S.radial_speed_to_doppler(r, v))))
            col = db[:, j]
            others = np.delete(col, [cell - 1, cell, cell + 1])
            rows.append(dict(proc=label, speed=v, over=float(col[cell] - np.median(others)),
                             margin=float(col[cell] - others.max())))
    lines = [f"Range-Doppler map, {ranges} range cells, covariance trained on up to {2 * r.n * r.m} cells round each; "
             f"movers at {', '.join(f'{t[2]:.0f} m/s' for t in targets)}, {targets[0][3]:.0f} dB per element and pulse"]
    for row in rows:
        lines.append(f"  {row['proc']:22s} {row['speed']:4.0f} m/s: {row['over']:+5.1f} dB over its Doppler column's median, "
                     f"{row['margin']:+5.1f} dB over the next strongest cell")
    k = ranges - 1 - 4
    lines.append(f"  with about {k} training cells, estimation costs the full {r.n * r.m}-weight processor "
                 f"{-10 * np.log10((k + 2 - r.n * r.m) / (k + 1)):.1f} dB and the {3 * r.n}-weight post-Doppler one "
                 f"{-10 * np.log10((k + 2 - 3 * r.n) / (k + 1)):.1f} dB (Reed-Mallett-Brennan), which is why the smaller one "
                 "can come out ahead")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True, layout="constrained")
        for a, (label, db) in zip(ax, maps.items()):
            im = a.pcolormesh(dop, np.arange(ranges), db, vmin=0, vmax=22, cmap="viridis", shading="auto")
            for cell, _, v, _ in targets:
                a.plot(S.radial_speed_to_doppler(r, v), cell, "o", mfc="none", mec="#d2287a", ms=12, mew=1.4)
            a.set_xlabel("Doppler (Hz)")
            a.set_title(label, fontsize=10)
        ax[0].set_ylabel("range cell")
        fig.colorbar(im, ax=ax, shrink=0.8, label="output over noise (dB)")
        fig.suptitle("Two movers among clutter; circles mark them", fontsize=11)
        figs["map"] = fig
    return lines, figs, dict(maps=maps, rows=rows, dop=dop)
