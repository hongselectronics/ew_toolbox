"""Worked direction-finding scenes. Each ``run_*`` returns ``(lines, figs, data)``."""

from __future__ import annotations

import numpy as np

from . import arrays as A
from . import estimate as E
from . import simulate as S

FREQ_HZ = 446e6           # UHF, inside a KrakenSDR's 24 MHz to 1.766 GHz


def _kraken(freq_hz: float = FREQ_HZ):
    return A.uca(5, A.uca_radius_for(freq_hz))


def run_spectra(freq_hz: float = FREQ_HZ, plots: bool = True, seed: int = 2):
    """Two transmitters 20 degrees apart on a five-element circle; then the same with uncalibrated channels."""
    arr = _kraken(freq_hz)
    srcs = [S.Source(95.0, 10.0), S.Source(115.0, 4.0)]
    x = S.snapshots(arr, freq_hz, srcs, 1024, seed=seed)
    az = np.radians(np.arange(0.0, 360.0, 0.25))
    r = E.covariance(x)
    spectra = {"Bartlett": E.bartlett(r, arr, freq_hz, az), "Capon": E.capon(r, arr, freq_hz, az),
               "MUSIC": E.music(r, arr, freq_hz, az, 2)}
    found = {k: np.degrees(E.peaks(v, az, 2)) for k, v in spectra.items()}
    count = E.count_sources(r, x.shape[1])

    gains = S.random_gains(arr.size, 1.0, 40.0, seed=3)
    beacon = S.snapshots(arr, freq_hz, [S.Source(0.0, 20.0)], 2048, gains=gains, seed=seed + 1)
    target = S.snapshots(arr, freq_hz, [S.Source(240.0, 10.0)], 1024, gains=gains, seed=seed + 2)
    cal = E.calibrate(beacon, arr, freq_hz, 0.0)
    raw_b, b_az, raw_s = E.bearing(target, arr, freq_hz)
    cal_b, _, cal_s = E.bearing(E.apply_calibration(target, cal), arr, freq_hz)

    lines = [f"Five-element circle at {freq_hz / 1e6:g} MHz: radius {arr.positions[0, 1]:.3f} m "
             f"(neighbours half a wavelength apart), aperture {arr.aperture_m():.2f} m",
             f"  two transmitters at 95 and 115 deg (10 and 4 dB per element); MDL counts {count}"]
    for k, v in found.items():
        lines.append(f"  {k:8s} peaks at " + ", ".join(f"{b:.1f}" for b in sorted(v)) + " deg")
    floor_raw = float(np.median(10 * np.log10(raw_s / raw_s.max())))
    floor_cal = float(np.median(10 * np.log10(cal_s / cal_s.max())))
    lines += [f"  channels with up to +-40 deg phase and 1 dB gain error: a transmitter at 240 deg is read as "
              f"{np.degrees(raw_b[0]):.1f} deg, but the spectrum's floor is only {-floor_raw:.0f} dB below its peak",
              f"  calibrated on a beacon at 0 deg: {np.degrees(cal_b[0]):.2f} deg, floor {-floor_cal:.0f} dB down; "
              f"worst gain error left {np.max(np.abs(cal / gains - 1)) * 100:.2f} %"]
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), facecolor="white", layout="constrained")
        deg = np.degrees(az)
        for (k, v), col in zip(spectra.items(), ("#8a8f98", "#e0a100", "#1f5fa8")):
            ax[0].plot(deg, 10 * np.log10(v / v.max()), color=col, lw=1.6, label=k)
        for b in (95, 115):
            ax[0].axvline(b, color="#d2287a", lw=1, ls="--")
        ax[0].set_xlim(40, 170)
        ax[0].set_ylim(-35, 2)
        ax[0].set_xlabel("bearing (deg from north)")
        ax[0].set_ylabel("spectrum (dB re peak)")
        ax[0].set_title("Two transmitters 20 deg apart (dashed): only MUSIC splits them", fontsize=10)
        ax[0].legend(fontsize=8, loc="lower right")
        ax[0].grid(alpha=0.3)
        ax[1].plot(np.degrees(b_az), 10 * np.log10(raw_s / raw_s.max()), color="#8a8f98", lw=1.4, label="uncalibrated")
        ax[1].plot(np.degrees(b_az), 10 * np.log10(cal_s / cal_s.max()), color="#1f5fa8", lw=1.6, label="calibrated on a beacon at 0 deg")
        ax[1].axvline(240, color="#d2287a", lw=1, ls="--", label="true bearing")
        ax[1].set_xlim(0, 360)
        ax[1].set_ylim(-40, 2)
        ax[1].set_xlabel("bearing (deg from north)")
        ax[1].set_title("Mismatched channels fill in MUSIC's floor; a beacon at a known bearing clears it", fontsize=10)
        ax[1].legend(fontsize=8, loc="lower left")
        ax[1].grid(alpha=0.3)
        figs["spectra"] = fig
    return lines, figs, dict(array=arr, spectra=spectra, az=az, found=found, count=count, raw=raw_b, cal=cal_b,
                             gains=gains, cal_gains=cal)


def run_accuracy(freq_hz: float = FREQ_HZ, trials: int = 200, samples: int = 256, plots: bool = True, seed: int = 0):
    """Bearing error against SNR for MUSIC on the circle and Watson-Watt on an Adcock, with each array's bound."""
    lam = A.C / freq_hz
    arr = _kraken(freq_hz)
    adc = A.adcock(0.15 * lam)
    snrs = np.arange(-10.0, 31.0, 5.0)
    true = 73.37
    rmse_m, rmse_w, crb_m, crb_w = [], [], [], []
    for snr in snrs:
        em, ew = [], []
        for t in range(trials):
            x = S.snapshots(arr, freq_hz, [S.Source(true, snr)], samples, seed=seed + t)
            em.append(np.angle(np.exp(1j * (E.bearing(x, arr, freq_hz, grid_deg=1.0)[0][0] - np.radians(true)))))
            y = S.snapshots(adc, freq_hz, [S.Source(true, snr)], samples, seed=seed + 10_000 + t)
            ew.append(np.angle(np.exp(1j * (E.watson_watt(y) - np.radians(true)))))
        rmse_m.append(np.degrees(np.sqrt(np.mean(np.square(em)))))
        rmse_w.append(np.degrees(np.sqrt(np.mean(np.square(ew)))))
        crb_m.append(np.degrees(E.crb_rad(arr, freq_hz, np.radians(true), snr, samples)))
        crb_w.append(np.degrees(E.crb_rad(adc, freq_hz, np.radians(true), snr, samples)))
    rmse_m, rmse_w, crb_m, crb_w = map(np.array, (rmse_m, rmse_w, crb_m, crb_w))
    oct_az = np.radians(np.arange(0, 90.01, 0.5))
    octantal = {s: np.degrees(E.octantal_error_rad(oct_az, s)) for s in (0.15, 0.3, 0.45)}
    lines = [f"Bearing error, {samples} samples, {trials} trials per point, source at {true} deg, {freq_hz / 1e6:g} MHz",
             f"  {'SNR dB':>7s} {'MUSIC':>8s} {'bound':>8s} {'W-W':>8s} {'bound':>8s}   (deg rms; W-W on an Adcock with "
             f"{0.15:g} wavelength baselines)"]
    for k, snr in enumerate(snrs):
        lines.append(f"  {snr:7.0f} {rmse_m[k]:8.3f} {crb_m[k]:8.3f} {rmse_w[k]:8.3f} {crb_w[k]:8.3f}")
    lines.append("  Adcock octantal error (Jenkins eq. 5.47), largest: " + ", ".join(
        f"d/lambda {s:g}: {np.abs(v).max():.2f} deg" for s, v in octantal.items()))
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), facecolor="white", layout="constrained")
        ax[0].semilogy(snrs, rmse_m, "o-", color="#1f5fa8", label="MUSIC, five-element circle")
        ax[0].semilogy(snrs, crb_m, "--", color="#1f5fa8", lw=1, label="bound for the circle")
        ax[0].semilogy(snrs, rmse_w, "s-", color="#d2287a", label="Watson-Watt, Adcock 0.15 wavelengths")
        ax[0].semilogy(snrs, crb_w, "--", color="#d2287a", lw=1, label="bound for the Adcock")
        ax[0].set_xlabel("SNR per element per sample (dB)")
        ax[0].set_ylabel("bearing error (deg rms)")
        ax[0].set_title(f"{samples} samples: MUSIC meets the circle's bound; Watson-Watt levels off at its octantal error",
                        fontsize=10)
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3, which="both")
        for (s, v), col in zip(octantal.items(), ("#1f5fa8", "#e0a100", "#d2287a")):
            ax[1].plot(np.degrees(oct_az), v, color=col, lw=1.6, label=f"baseline {s:g} wavelengths")
        ax[1].axhline(0, color="0.5", lw=0.8)
        ax[1].set_xticks(np.arange(0, 91, 22.5))
        ax[1].set_xlabel("true bearing (deg)")
        ax[1].set_ylabel("indicated minus true (deg)")
        ax[1].set_title("Adcock octantal error: zero on and between the baselines", fontsize=10)
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
        figs["accuracy"] = fig
    return lines, figs, dict(snr=snrs, music=rmse_m, ww=rmse_w, crb_music=crb_m, crb_ww=crb_w, octantal=octantal)


def run_multipath(freq_hz: float = FREQ_HZ, plots: bool = True, seed: int = 4):
    """A direct path and its reflection off a building: coherent, so MUSIC needs spatial smoothing."""
    lam = A.C / freq_hz
    arr = A.ula(8, lam / 2)
    direct, bounce = 20.0, 55.0
    srcs = [S.Source(direct, 15.0), S.Source(bounce, 13.0, echo_of=0, phase_deg=140.0)]
    x = S.snapshots(arr, freq_hz, srcs, 1024, seed=seed)
    az = np.radians(np.arange(-90.0, 90.0, 0.25))          # an east-west line cannot tell az from 180 - az
    plain = E.music(E.covariance(x), arr, freq_hz, az, 2)
    sub = A.ula(5, lam / 2)
    smooth = E.music(E.smoothed_covariance(x, 5), sub, freq_hz, az, 2)
    fp, fs = np.degrees(E.peaks(plain, az, 2)), np.degrees(E.peaks(smooth, az, 2))
    eig = np.sort(np.linalg.eigvalsh(E.covariance(x)))[::-1]
    lines = [f"Direct path at {direct:g} deg and a reflection at {bounce:g} deg (2 dB weaker, same signal), "
             f"8-element line at half-wavelength spacing",
             f"  covariance eigenvalues {', '.join(f'{v:.0f}' for v in eig[:3])}: one signal, not two",
             "  MUSIC alone finds " + ", ".join(f"{b:.1f}" for b in sorted(fp)) + " deg",
             "  with spatial smoothing over 5-element subarrays: " + ", ".join(f"{b:.1f}" for b in sorted(fs)) + " deg"]
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4.2), facecolor="white", layout="constrained")
        ax.plot(np.degrees(az), 10 * np.log10(plain / plain.max()), color="#8a8f98", lw=1.5, label="MUSIC")
        ax.plot(np.degrees(az), 10 * np.log10(smooth / smooth.max()), color="#1f5fa8", lw=1.7, label="MUSIC, spatially smoothed")
        for b, lab in ((direct, "direct"), (bounce, "reflection")):
            ax.axvline(b, color="#d2287a", lw=1, ls="--")
            ax.text(b + 1, -3, lab, color="#d2287a", fontsize=8)
        ax.set_xlim(-90, 90)
        ax.set_ylim(-40, 2)
        ax.set_xlabel("bearing (deg from north; the line runs east-west, so south mirrors north)")
        ax.set_ylabel("spectrum (dB re peak)")
        ax.set_title("A coherent reflection leaves MUSIC one shifted peak and a bump; smoothing restores both", fontsize=10)
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.3)
        figs["multipath"] = fig
    return lines, figs, dict(plain=fp, smooth=fs, eig=eig)


def run_fix(freq_hz: float = FREQ_HZ, emitter_km=(2.6, 3.1), road_km: float = 5.0, every_m: float = 250.0,
            snr_at_1km_db: float = 12.0, heading_deg: float = 2.0, plots: bool = True, seed: int = 5):
    """A car with the circle on its roof drives a straight road taking bearings, then fixes the transmitter."""
    from ..geoloc.geodesy import LocalFrame
    from ..geoloc.observables import AOA
    from ..geoloc.scenarios import DEFAULT_FRAME
    from ..geoloc.solver import locate

    rng = np.random.default_rng(seed)
    arr = _kraken(freq_hz)
    fr = LocalFrame(*DEFAULT_FRAME)
    east = np.arange(0.0, road_km * 1000 + 1, every_m)
    north = 150.0 * np.sin(east / 900.0)                  # a gently winding road
    track = np.c_[east, north]
    tx = np.asarray(emitter_km, float) * 1000
    bearings, sigmas = [], []
    for k, (e, n) in enumerate(track):
        d = np.hypot(*(tx - (e, n)))
        true_az = np.arctan2(tx[0] - e, tx[1] - n)
        heading = np.arctan2(*(np.gradient(track, axis=0)[k]))      # car's heading from north
        snr = snr_at_1km_db - 30 * np.log10(d / 1000)                # a log-distance loss
        x = S.snapshots(arr, freq_hz, [S.Source(np.degrees(true_az - heading), snr)], 256, seed=seed * 1000 + k)
        rel = E.bearing(x, arr, freq_hz, grid_deg=1.0)[0][0]
        compass_err = np.radians(heading_deg) * rng.standard_normal()
        bearings.append((rel + heading + compass_err) % (2 * np.pi))
        sigmas.append(np.hypot(E.crb_rad(arr, freq_hz, true_az - heading, snr, 256), np.radians(heading_deg)))
    sigma = float(np.sqrt(np.mean(np.square(sigmas))))
    sites = fr.ground(track[:, 0] / 1000, track[:, 1] / 1000, fr.h + 2.0)          # antenna 2 m up
    problem = AOA(sites, sigma)
    fix = locate(problem, np.array(bearings), fr, fr.h, half_km=8.0)
    fe, fn, _ = fr.ecef2enu(fix.ecef)
    miss = float(np.hypot(fe - tx[0], fn - tx[1]))
    major, minor, orient = fix.summary(0.95)
    truth_ecef = fr.ground(tx[0] / 1000, tx[1] / 1000)
    inside = fix.contains(truth_ecef)
    lines = [f"Mobile DF: five-element circle on a car, {len(track)} bearings over {road_km:g} km of road, "
             f"transmitter at ({emitter_km[0]:g}, {emitter_km[1]:g}) km",
             f"  SNR {snr_at_1km_db:g} dB at 1 km, falling 30 dB per decade; compass error {heading_deg:g} deg; "
             f"bearing sigma used {np.degrees(sigma):.2f} deg",
             f"  fix {miss:.0f} m from the transmitter; 95 % ellipse {major:.0f} by {minor:.0f} m, "
             f"{'containing' if inside else 'missing'} the transmitter"]
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 6), facecolor="white", layout="constrained")
        ax.plot(track[:, 0] / 1000, track[:, 1] / 1000, color="0.35", lw=3, alpha=0.5, label="road")
        for (e, n), b in zip(track, bearings):
            ax.plot([e / 1000, (e + 6000 * np.sin(b)) / 1000], [n / 1000, (n + 6000 * np.cos(b)) / 1000],
                    color="#1f5fa8", lw=0.7, alpha=0.45)
        ax.plot(track[:, 0] / 1000, track[:, 1] / 1000, "o", color="#1f5fa8", ms=3.5, label="bearing taken")
        ell = fix.ellipse(0.95)
        ax.plot((fe + ell[0]) / 1000, (fn + ell[1]) / 1000, color="#d2287a", lw=1.6, label="95 % ellipse")
        ax.plot(fe / 1000, fn / 1000, "+", color="#d2287a", ms=12, mew=2, label="fix")
        ax.plot(*np.asarray(emitter_km), "*", color="#e0a100", ms=14, mec="k", mew=0.6, label="transmitter")
        ax.set_xlim(-0.5, road_km + 0.5)
        ax.set_ylim(-1.0, max(emitter_km[1] + 1.2, 4.0))
        ax.set_aspect("equal")
        ax.set_xlabel("east (km)")
        ax.set_ylabel("north (km)")
        ax.set_title(f"Bearings from a moving car: fix {miss:.0f} m off, ellipse {major:.0f} x {minor:.0f} m", fontsize=10)
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3)
        figs["fix"] = fig
    return lines, figs, dict(fix=fix, miss_m=miss, inside=inside, bearings=np.array(bearings), track=track, sigma=sigma)
