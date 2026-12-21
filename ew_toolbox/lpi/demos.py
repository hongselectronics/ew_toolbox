"""Worked scenes for LPI radar interception. Each ``run_*`` returns ``(lines, figs, data)``."""

from __future__ import annotations

import numpy as np

from . import core as L

FS = 100e6


def run_intercept(snr_db: float = 0.0, plots: bool = True, seed: int = 2):
    """An FMCW sweep and two polyphase codes in noise: what the pseudo-Wigner-Ville distribution and the cyclic
    features reveal, against the truth."""
    sweep = dict(bandwidth_hz=20e6, period_s=20e-6)
    x_fm = L.awgn(L.fmcw(FS, sweep["bandwidth_hz"], sweep["period_s"], 3), snr_db, seed)
    fm = L.estimate_fmcw(x_fm, FS)
    codes = {"Frank, 64 chips": L.frank_phases(8), "P4, 100 chips": L.p4_phases(100)}
    chip_s, reps = 0.2e-6, 24
    rows, sigs = [], {}
    for k, (name, ph) in enumerate(codes.items()):
        x = L.awgn(L.phase_code(ph, FS, chip_s, reps, 3e6), snr_db, seed + 1 + k)
        e = L.estimate_code(x, FS)
        rows.append(dict(name=name, chips=len(ph), est=e))
        sigs[name] = x
    lines = [f"Signals {snr_db:g} dB over the noise per sample, sampled at {FS / 1e6:g} MHz",
             f"  FMCW triangle, {sweep['bandwidth_hz'] / 1e6:g} MHz every {sweep['period_s'] * 1e6:g} us: the Wigner-Ville ridge gives "
             f"{fm.bandwidth_hz / 1e6:.2f} MHz, {fm.period_s * 1e6:.2f} us, {fm.rate_hz_s / 1e12:.2f} MHz/us "
             f"(true rate {2 * sweep['bandwidth_hz'] / sweep['period_s'] / 1e12:g})"]
    for r in rows:
        e = r["est"]
        lines.append(f"  {r['name']}, {chip_s * 1e6:g} us chips, sent {reps} times: cycle lines give a chip rate of "
                     f"{e.chip_rate_hz / 1e6:.3f} MHz (true {1 / chip_s / 1e6:g}) and {e.chips} chips")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
        t, f, p = L.pwvd(x_fm[:6000], FS, 255, 8)
        ax[0, 0].pcolormesh(t * 1e6, f / 1e6, 10 * np.log10(p / p.max() + 1e-6), vmin=-25, vmax=0, cmap="magma", shading="auto")
        ax[0, 0].set_ylim(-20, 20)
        ax[0, 0].set_title(f"FMCW in noise ({snr_db:g} dB): pseudo-Wigner-Ville", fontsize=10)
        ax[0, 0].set_xlabel("time (us)")
        ax[0, 0].set_ylabel("frequency (MHz)")
        xp = sigs["P4, 100 chips"]
        t, f, p = L.pwvd(xp[:6000], FS, 127, 8)
        ax[0, 1].pcolormesh(t * 1e6, f / 1e6, 10 * np.log10(p / p.max() + 1e-6), vmin=-25, vmax=0, cmap="magma", shading="auto")
        ax[0, 1].set_ylim(-20, 20)
        ax[0, 1].set_title("P4 code: a stepped chirp, repeated every 20 us", fontsize=10)
        ax[0, 1].set_xlabel("time (us)")
        for (name, x), col in zip(sigs.items(), ("#1f5fa8", "#d2287a")):
            a, prof = L.cyclic_profile(x, FS)
            ax[1, 0].plot(a / 1e6, prof, color=col, lw=0.8, label=name)
        ax[1, 0].set_xlim(0, 12)
        ax[1, 0].set_xlabel("cycle frequency (MHz)")
        ax[1, 0].set_ylabel("cyclic correlation")
        ax[1, 0].set_title("Cycle lines: the chip rate (5 MHz), its harmonic, and the code's repetition comb", fontsize=10)
        ax[1, 0].legend(fontsize=8)
        ax[1, 0].grid(alpha=0.3)
        _, figs_b, budget = run_budget(plots=False)
        b = budget
        ax[1, 1].loglog(b["power_w"], np.array(b["fmcw_detect"]) / 1e3, color="0.2", lw=2, label="radar detects 1 m^2")
        ax[1, 1].loglog(b["power_w"], np.array(b["wide"]) / 1e3, color="#d2287a", label="wideband intercept receiver")
        ax[1, 1].loglog(b["power_w"], np.array(b["narrow"]) / 1e3, color="#e0a100", label="narrowband, matched to the sweep")
        ax[1, 1].set_xlabel("FMCW radar power (W)")
        ax[1, 1].set_ylabel("range (km)")
        ax[1, 1].set_title("Who sees whom first: below the black line, the radar wins", fontsize=10)
        ax[1, 1].legend(fontsize=8)
        ax[1, 1].grid(alpha=0.3, which="both")
        figs["lpi"] = fig
    return lines, figs, dict(fmcw=fm, codes=rows, sweep=sweep)


def run_budget(freq_hz: float = 9.4e9, gain_db: float = 30.0, sweep_hz: float = 50e6, sweep_s: float = 1e-3,
               rcs_m2: float = 1.0, plots: bool = True):
    """Schleher's intercept factor for an FMCW radar and a pulsed radar that detect the same target at the same range."""
    # FMCW: a range FFT over one sweep has a noise bandwidth of 1 / T; detection needs 13 dB in that bin
    det = L.detection_range_m(1.0, gain_db, freq_hz, rcs_m2, 1 / sweep_s, 5.0, 13.0)
    wide = dict(rx_gain_db=0.0, rx_bandwidth_hz=2e9, rx_noise_figure_db=10.0, rx_snr_db=15.0)
    narrow = dict(rx_gain_db=10.0, rx_bandwidth_hz=sweep_hz, rx_noise_figure_db=6.0, rx_snr_db=13.0)
    r_wide = L.intercept_range_m(1.0, gain_db, freq_hz, **wide)
    r_narrow = L.intercept_range_m(1.0, gain_db, freq_hz, **narrow)
    # a pulsed radar of the same range: 1 us pulses, 1 MHz bandwidth, no integration
    pulse_bw = 1e6
    peak = 1.0 * (pulse_bw * sweep_s)                                      # same energy per look on target: P_peak / B = P_cw T
    r_pulse = L.intercept_range_m(peak, gain_db, freq_hz, **wide)
    det_pulse = L.detection_range_m(peak, gain_db, freq_hz, rcs_m2, pulse_bw, 5.0, 13.0)
    powers = np.logspace(-3, 2, 30)
    lines = [f"FMCW radar at {freq_hz / 1e9:g} GHz, {gain_db:g} dBi, sweeping {sweep_hz / 1e6:g} MHz in {sweep_s * 1e3:g} ms, 1 W:",
             f"  detects a {rcs_m2:g} m^2 target at {det / 1e3:.1f} km (13 dB in one range bin, 1/T = {1 / sweep_s:g} Hz wide)",
             f"  a wideband intercept receiver ({wide['rx_bandwidth_hz'] / 1e9:g} GHz, 0 dBi, 15 dB needed) hears it at {r_wide / 1e3:.1f} km: "
             f"intercept factor {L.intercept_factor(r_wide, det):.2f}",
             f"  one matched to its {sweep_hz / 1e6:g} MHz sweep (10 dBi) hears it at {r_narrow / 1e3:.1f} km: "
             f"intercept factor {L.intercept_factor(r_narrow, det):.2f}",
             f"  a pulsed radar of the same reach ({det_pulse / 1e3:.1f} km) needs {peak / 1e3:g} kW peak; the wideband receiver hears it at "
             f"{r_pulse / 1e3:.0f} km: intercept factor {L.intercept_factor(r_pulse, det_pulse):.1f}",
             "  the radar's range grows as the fourth root of its power, the intercept range as the square root: turning the power down favours the radar"]
    data = dict(power_w=powers, fmcw_detect=[L.detection_range_m(p, gain_db, freq_hz, rcs_m2, 1 / sweep_s, 5.0, 13.0) for p in powers],
                wide=[L.intercept_range_m(p, gain_db, freq_hz, **wide) for p in powers],
                narrow=[L.intercept_range_m(p, gain_db, freq_hz, **narrow) for p in powers],
                detect_m=det, wide_m=r_wide, narrow_m=r_narrow, pulse_m=r_pulse, pulse_detect_m=det_pulse, peak_w=peak)
    return lines, {}, data
