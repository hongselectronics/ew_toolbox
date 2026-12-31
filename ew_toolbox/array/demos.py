"""Worked scenes for phased arrays and adaptive nulling. Each ``run_*`` returns ``(lines, figs, data)``."""

from __future__ import annotations

import numpy as np

from . import core as A


def run_patterns(n: int = 32, plots: bool = True):
    """Tapers, scanning and grating lobes, and beam squint against true time delay."""
    pos = A.positions_linear(n)
    th = np.radians(np.linspace(-90, 90, 7201))
    tapers = {"uniform": np.ones(n), "Taylor 30 dB": A.taylor(n, 30, 5), "Chebyshev 30 dB": A.chebyshev(n, 30),
              "Taylor 40 dB": A.taylor(n, 40, 6)}
    rows = [dict(name=k, psl=A.peak_sidelobe_db(w, pos), bw=A.beamwidth_deg(w, pos), eta=A.taper_efficiency(w)) for k, w in tapers.items()]
    scan = np.radians(40.0)
    gl = A.grating_lobes_deg(0.8, scan)
    sq = {r: A.squint_deg(np.radians(45), r) for r in (0.95, 1.05)}
    lines = [f"{n}-element line, half-wavelength spacing (uniform beamwidth 0.886 / (N d) = {np.degrees(0.886 / (n * 0.5)):.2f} deg)"]
    for r in rows:
        lines.append(f"  {r['name']:16s} peak sidelobe {r['psl']:6.1f} dB, beamwidth {r['bw']:.2f} deg, taper efficiency {r['eta']:.3f}")
    lines += [f"  spaced 0.8 wavelengths and scanned to 40 deg, a grating lobe stands at {gl[0]:.1f} deg "
              f"(grating-lobe-free spacing at that scan: {A.grating_lobe_free_spacing(scan):.3f})",
              f"  phase-steered to 45 deg, the beam points at {sq[0.95]:.1f} deg 5 % below the design frequency and {sq[1.05]:.1f} deg 5 % above;"
              " with true time delay it stays at 45"]
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")
        for (name, w), col in zip(tapers.items(), ("0.55", "#1f5fa8", "#e0a100", "#d2287a")):
            ax[0].plot(np.degrees(th), A.db(A.pattern(w, pos, th)), color=col, lw=1, label=name)
        ax[0].set_xlim(-90, 90)
        ax[0].set_ylim(-60, 2)
        ax[0].set_title("Tapers trade beamwidth for sidelobes", fontsize=10)
        pos8 = A.positions_linear(n, 0.8)
        ax[1].plot(np.degrees(th), A.db(A.pattern(A.weights(pos8, scan), pos8, th)), color="#d2287a", lw=1, label="0.8 wavelengths")
        ax[1].plot(np.degrees(th), A.db(A.pattern(A.weights(pos, scan), pos, th)), color="#1f5fa8", lw=1, label="0.5 wavelengths")
        ax[1].set_xlim(-90, 90)
        ax[1].set_ylim(-50, 2)
        ax[1].set_title("Scanned to 40 deg: too wide a spacing makes a second main beam", fontsize=10)
        for fr, col in ((0.95, "#1f5fa8"), (1.0, "0.3"), (1.05, "#d2287a")):
            ax[2].plot(np.degrees(th), A.db(A.pattern(A.weights(pos, np.radians(45)), pos, th, fr)), color=col, lw=1.2, label=f"phase shifters, f / f0 = {fr:g}")
        ax[2].plot(np.degrees(th), A.db(A.pattern(A.weights(pos, np.radians(45), delay=True, freq_ratio=1.05), pos, th, 1.05)), color="#e0a100",
                   lw=1.2, ls="--", label="true time delay, f / f0 = 1.05")
        ax[2].set_xlim(30, 60)
        ax[2].set_ylim(-30, 2)
        ax[2].set_title("Phase steering squints across the band; delay does not", fontsize=10)
        for a in ax:
            a.set_xlabel("angle off broadside (deg)")
            a.legend(fontsize=7.5, loc="lower center" if a is not ax[2] else "lower left")
            a.grid(alpha=0.3)
        ax[0].set_ylabel("dB re peak")
        figs["patterns"] = fig
    return lines, figs, dict(rows=rows, grating=gl, squint=sq)


def run_errors(n: int = 64, trials: int = 200, plots: bool = True):
    """Random excitation errors and phase-shifter bits: what they do to a low-sidelobe design."""
    pos = A.positions_linear(n)
    th = np.radians(np.linspace(-90, 90, 4001))
    far = np.abs(np.degrees(th)) > 20
    tap = A.taylor(n, 40, 6)
    cases = [(0.5, 3.0), (1.0, 6.0), (2.0, 11.5)]
    rows = []
    for amp, ph in cases:
        ideal = np.abs(A.pattern(tap, pos, th[far])) ** 2
        acc = [np.mean(np.abs(A.pattern(A.with_errors(tap, amp, ph, seed=s), pos, th[far])) ** 2 - ideal) for s in range(trials)]
        peak = float(np.abs(A.pattern(tap, pos, np.array([0.0]))[0]) ** 2)
        rows.append(dict(amp=amp, phase=ph, measured=10 * np.log10(np.mean(acc) / peak), formula=A.error_floor_db(n, tap, amp, ph)))
    w0 = A.weights(pos, np.radians(10.3), tap)
    bits = [dict(bits=b, plain=A.peak_sidelobe_db(A.quantise_phase(w0, b), pos), dithered=A.peak_sidelobe_db(A.quantise_phase(w0, b, True, 1), pos))
            for b in (3, 4, 5, 6)]
    lines = [f"{n}-element line, Taylor 40 dB taper (efficiency {A.taper_efficiency(tap):.3f}); errors averaged over {trials} draws"]
    for r in rows:
        lines.append(f"  {r['amp']:g} dB and {r['phase']:g} deg rms: sidelobe floor {r['measured']:.1f} dB measured, "
                     f"{r['formula']:.1f} from (sigma_a^2 + sigma_phi^2) / (N eta)")
    lines.append("  phase shifters, beam at 10.3 deg (peak sidelobe; the design is -40 dB):")
    for b in bits:
        lines.append(f"    {b['bits']} bits: {b['plain']:.1f} dB rounded plainly (about -6 per bit: {-6.02 * b['bits']:.0f}), "
                     f"{b['dithered']:.1f} dB with a random offset per element")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
        ax[0].plot(np.degrees(th), A.db(A.pattern(tap, pos, th)), color="0.3", lw=1, label="designed: -40 dB")
        for (amp, ph), col in zip(cases, ("#1f5fa8", "#e0a100", "#d2287a")):
            ax[0].plot(np.degrees(th), A.db(A.pattern(A.with_errors(tap, amp, ph, seed=3), pos, th)), color=col, lw=0.8,
                       label=f"{amp:g} dB, {ph:g} deg rms")
            ax[0].axhline(A.error_floor_db(n, tap, amp, ph), color=col, ls=":", lw=1)
        ax[0].set_ylim(-70, 2)
        ax[0].set_title("Random errors raise a floor; dotted: the textbook prediction", fontsize=10)
        for b, col in zip((3, 4, 5), ("#d2287a", "#e0a100", "#1f5fa8")):
            ax[1].plot(np.degrees(th), A.db(A.pattern(A.quantise_phase(w0, b), pos, th)), color=col, lw=0.9, label=f"{b}-bit phase shifters")
        ax[1].plot(np.degrees(th), A.db(A.pattern(w0, pos, th)), color="0.3", lw=1, label="exact phases")
        ax[1].set_ylim(-70, 2)
        ax[1].set_title("Rounded phases make quantisation lobes, about 6 dB lower per bit", fontsize=10)
        for a in ax:
            a.set_xlim(-90, 90)
            a.set_xlabel("angle off broadside (deg)")
            a.legend(fontsize=7.5, loc="upper left")
            a.grid(alpha=0.3)
        ax[0].set_ylabel("dB re peak")
        figs["errors"] = fig
    return lines, figs, dict(rows=rows, bits=bits)


def run_adaptive(n: int = 16, plots: bool = True, seed: int = 3):
    """Two noise jammers in the sidelobes: the conventional beam, adaptive nulls, how many snapshots they need,
    and a sidelobe canceller with too few and enough auxiliary channels."""
    pos = A.positions_linear(n)
    v = A.steering(pos, 0.0)
    jams = [(np.radians(-33.0), 40.0), (np.radians(21.0), 35.0)]
    R = A.covariance(pos, jams)
    th = np.radians(np.linspace(-90, 90, 7201))
    w_conv, w_opt = v / n, A.mvdr(R, v)
    s_conv, s_opt = A.sinr(w_conv, v, R), A.sinr(w_opt, v, R)
    nulls = [float(A.db(A.pattern(w_opt.conj() * n, pos, np.array([t])), ref=n ** 2 / n ** 2)[0]) for t, _ in jams]
    ks = [n, int(1.5 * n), 2 * n, 4 * n, 10 * n]
    conv = []
    for k in ks:
        vals = []
        for s in range(200):
            x = A.snapshots(pos, jams, k, seed=seed * 1000 + s)
            vals.append(A.sinr(A.mvdr(x @ x.conj().T / k, v), v, R) / s_opt)
        conv.append(dict(k=k, measured=float(np.mean(vals)), rmb=A.rmb_loss(n, k)))
    x = A.snapshots(pos, jams, 8000, seed=seed)
    main = (np.ones(n) / n) @ x
    slc = []
    for naux in (1, 2):
        out, _ = A.sidelobe_canceller(main, x[[0, n - 1][:naux], :])
        slc.append(dict(aux=naux, before=10 * np.log10(np.mean(np.abs(main) ** 2)), after=10 * np.log10(np.mean(np.abs(out) ** 2))))
    lines = [f"{n}-element line looking at broadside; noise jammers at -33 deg (40 dB per element) and +21 deg (35 dB)",
             f"  conventional beam: SINR {10 * np.log10(s_conv):.1f} dB for a unit signal; adaptive (MVDR): {10 * np.log10(s_opt):.1f} dB, "
             f"all the array gain back ({10 * np.log10(n):.1f} dB); nulls {nulls[0]:.0f} and {nulls[1]:.0f} dB deep",
             "  sample-matrix inversion from K snapshots, mean SINR over the optimum (Reed, Mallett and Brennan in brackets):"]
    lines += [f"    K = {c['k']:4d}: {c['measured']:.3f} ({c['rmb']:.3f})" for c in conv]
    lines += [f"  sidelobe canceller, {c['aux']} auxiliary channel{'s' if c['aux'] > 1 else ''}: jamming in the main channel "
              f"{c['before']:.1f} -> {c['after']:.1f} dB over element noise (its own noise floor {10 * np.log10(1 / n):.1f})" for c in slc]
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
        ax[0].plot(np.degrees(th), A.db(A.pattern(w_conv.conj() * n, pos, th)), color="0.5", lw=1, label="conventional")
        ax[0].plot(np.degrees(th), A.db(A.pattern(w_opt.conj() * n, pos, th)), color="#1f5fa8", lw=1.2, label="adaptive (MVDR)")
        x24 = A.snapshots(pos, jams, 2 * n, seed=seed)
        ax[0].plot(np.degrees(th), A.db(A.pattern(A.mvdr(x24 @ x24.conj().T / (2 * n), v).conj() * n, pos, th)), color="#e0a100", lw=0.9,
                   label=f"from {2 * n} snapshots")
        for t, _ in jams:
            ax[0].axvline(np.degrees(t), color="#d2287a", ls="--", lw=1)
        ax[0].set_xlim(-90, 90)
        ax[0].set_ylim(-80, 2)
        ax[0].set_xlabel("angle off broadside (deg)")
        ax[0].set_ylabel("dB re peak")
        ax[0].set_title("Nulls on the two jammers (dashed)", fontsize=10)
        ax[0].legend(fontsize=8, loc="lower left")
        ax[0].grid(alpha=0.3)
        kk = np.arange(n, 12 * n)
        ax[1].plot(kk / n, 10 * np.log10(A.rmb_loss(n, kk)), color="0.3", label="Reed, Mallett and Brennan")
        ax[1].plot([c["k"] / n for c in conv], [10 * np.log10(c["measured"]) for c in conv], "o", color="#1f5fa8", label="measured")
        ax[1].axhline(-3, color="#d2287a", ls=":", lw=1)
        ax[1].set_xlabel("snapshots / elements")
        ax[1].set_ylabel("SINR loss against the optimum (dB)")
        ax[1].set_title("Adaptive weights need about 2N snapshots to come within 3 dB", fontsize=10)
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
        figs["adaptive"] = fig
    return lines, figs, dict(sinr_conv=s_conv, sinr_opt=s_opt, nulls=nulls, convergence=conv, slc=slc)


from .nearfield import run_focus, run_planar  # noqa: E402,F401  (ew-toolbox array --part focus | planar)
from .shaped import run_conformal, run_thinned  # noqa: E402,F401  (ew-toolbox array --part conformal | thinned)
