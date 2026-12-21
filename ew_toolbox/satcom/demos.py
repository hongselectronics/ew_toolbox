"""Worked scenes for the satellite tools: a Ku-band link under jamming, and finding the jammer."""

from __future__ import annotations

import numpy as np

from ..geoloc.solver import monte_carlo_coverage
from .geometry import geo_ecef, look_angles
from .link import BentPipe, Jammer, dish_gain_dbi, fspl_db, g_over_t_dbk
from .locate import believed, calibrated, ephemeris_bias_km, jammer_scene, locate_jammer
from .rain import rain_attenuation_db


def _iono_lines(site, sat_lon: float, f_up_hz: float, when, ssn: float) -> list[str]:
    """The ionosphere on the uplink path, at the link's frequency and at UHF (IRI's maps, IGRF-14)."""
    from datetime import datetime

    from ..hf import transiono

    when = datetime(2026, 12, 21, 15) if when is None else when
    out = [f"ionosphere on this path at {when:%Y-%m-%d %H:%M} UT (IRI maps, sunspot number {ssn:g}):"]
    from datetime import timedelta

    day = datetime(when.year, when.month, when.day)
    for f in (f_up_hz, 300e6):
        e = transiono.to_target(site[0], site[1], geo_ecef(sat_lon), f, when, ssn)
        rot = [np.degrees(transiono.to_target(site[0], site[1], geo_ecef(sat_lon), f, day + timedelta(hours=h),
                                              ssn).faraday_rad) for h in range(0, 24, 3)]
        out.append(f"  {f / 1e6:8.0f} MHz: {e.stec_tecu:.0f} TECU along the path, delay {e.delay_s * 1e9:7.2f} ns, "
                   f"Faraday rotation {np.degrees(e.faraday_rad):6.1f} deg, {min(rot):.1f} to {max(rot):.1f} through "
                   "the day")
    out.append("  (a fixed linear polarisation fades whenever the rotation passes an odd multiple of 90 deg; "
               "circular polarisation does not)")
    return out


def run_link(dish_m: float = 2.4, power_w: float = 10.0, bit_rate_mbps: float = 2.0, noise_temp_k: float = 150.0,
             required_ebn0_db: float = 4.5, site=(40.0, -35.0), sat_lon: float = -30.0, r001_mm_h: float = 40.0,
             availability_pct: float = 99.9, jammer_dbw: float = 70.0, plots: bool = True, when=None, ssn: float = 70.0):
    """A generic Ku-band link through a transparent transponder: clear sky, rain, then a jammer on the uplink,
    and what the ionosphere does to the same path at Ku band and at UHF (``when``, UTC; default 2026-12-21 15:00)."""
    bp = BentPipe()
    az, el, slant = look_angles(site[0], site[1], 0.0, geo_ecef(sat_lon))
    eirp = dish_gain_dbi(dish_m, bp.f_up_hz) + 10 * np.log10(power_w)
    gt = g_over_t_dbk(dish_gain_dbi(dish_m, bp.f_down_hz), noise_temp_k)
    link = dict(eirp_dbw=eirp, bit_rate_hz=bit_rate_mbps * 1e6, es_g_over_t_dbk=gt, slant_up_m=slant, slant_down_m=slant,
                required_ebn0_db=required_ebn0_db)
    clear = bp.run(**link)
    p = 100.0 - availability_pct
    a_up = float(rain_attenuation_db(bp.f_up_hz / 1e9, el, r001_mm_h, site[0], p))
    a_dn = float(rain_attenuation_db(bp.f_down_hz / 1e9, el, r001_mm_h, site[0], p))
    wet = bp.run(**{**link, "loss_up_db": a_up, "loss_down_db": a_dn})
    lines = [f"Ku-band link through a transparent transponder: {dish_m:g} m dishes, {power_w:g} W, {bit_rate_mbps:g} Mbit/s",
             f"satellite at {sat_lon:g} deg seen from {site[0]:g} N {abs(site[1]):g} W: azimuth {az:.1f}, elevation {el:.1f} deg, "
             f"{slant / 1e3:.0f} km",
             f"uplink {bp.f_up_hz / 1e9:g} GHz: EIRP {eirp:.1f} dBW, path loss {float(fspl_db(slant, bp.f_up_hz)):.1f} dB, "
             f"satellite G/T {bp.sat_g_over_t_dbk:g} dB/K -> C/N0 {clear.cn0_up_dbhz:.1f} dB-Hz",
             f"downlink {bp.f_down_hz / 1e9:g} GHz: the carrier's share of {bp.sat_eirp_dbw:g} dBW is {clear.carrier_share_db:.1f} dB, "
             f"path loss {float(fspl_db(slant, bp.f_down_hz)):.1f} dB, terminal G/T {gt:.1f} dB/K -> C/N0 {clear.cn0_down_dbhz:.1f} dB-Hz",
             f"clear sky: C/N0 {clear.cn0_total_dbhz:.1f} dB-Hz, Eb/N0 {clear.ebn0_db:.1f} dB, margin {clear.margin_db:.1f} dB "
             f"over the {required_ebn0_db:g} dB needed",
             f"rain exceeded {p:g} % of the year ({r001_mm_h:g} mm/h at 0.01 %): {a_up:.1f} dB up, {a_dn:.1f} dB down "
             f"-> margin {wet.margin_db:.1f} dB",
             *_iono_lines(site, sat_lon, bp.f_up_hz, when, ssn),
             "jammer on the uplink, in the satellite's beam:",
             "  bandwidth      EIRP to break the link    at %g dBW: Eb/N0   J/S    power robbed" % jammer_dbw]
    for bw, name in ((bp.bandwidth_hz, "barrage"), (1.2 * link["bit_rate_hz"], "spot")):
        r = bp.run(jammer=Jammer(jammer_dbw, bw, slant), **link)
        brk = bp.jammer_eirp_to_break_dbw(bw, jammer=Jammer(0.0, bw, slant), **link)
        lines.append(f"  {name:8s} {bw / 1e6:5.1f} MHz   {brk:6.1f} dBW             {r.ebn0_db:14.1f} dB {r.js_db:5.1f} dB "
                     f"{r.robbing_db:6.1f} dB")
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        from . import plots as sp
        fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), facecolor="white")
        sp.plot_link_jamming(bp, link, np.arange(40.0, 95.1, 0.5),
                             ((bp.bandwidth_hz, "barrage, the whole transponder"),
                              (1.2 * link["bit_rate_hz"], "spot, on the carrier")), ax=ax[0])
        sp.plot_rain(elevation_deg=el, r001_mm_h=r001_mm_h, lat_deg=site[0], ax=ax[1], margin_db=clear.margin_db)
        fig.tight_layout()
        figs["link"] = fig
    return lines, figs, dict(pipe=bp, link=link, clear=clear, wet=wet, elevation_deg=el, rain_db=(a_up, a_dn))


def run_locate(emitter_km=(120.0, 80.0), sigma_tdoa_us: float = 0.5, sigma_fdoa_mhz: float = 10.0, hours=(0.0,),
               trials: int = 300, seed: int = 1, plots: bool = True, iono: bool = True):
    """Find a transmitter from the TDOA and FDOA between two satellites, then see what orbit errors do, and
    what the ionosphere does (``iono``)."""
    rng = np.random.default_rng(seed)
    sc = jammer_scene(emitter_km, times_s=[h * 3600.0 for h in hours], sigma_tdoa_us=sigma_tdoa_us,
                      sigma_fdoa_mhz=sigma_fdoa_mhz)
    z = sc.problem.measure(sc.x_true, rng)
    fix = locate_jammer(sc, z)
    major, minor, az = fix.summary()
    m = sc.problem.model(sc.x_true)
    lines = [f"Transmitter located through two satellites: {sc.note}",
             f"at the transmitter: TDOA {m[0] * 1e3:.4f} ms, FDOA {m[1]:.3f} Hz at {sc.problem.f0 / 1e9:g} GHz",
             f"fix {np.hypot(*fix.offset_en(sc.x_true)) / 1e3:.1f} km from the truth; 95 % ellipse {2 * major / 1e3:.1f} x "
             f"{2 * minor / 1e3:.1f} km, long axis {az:.0f} deg from north"]
    ok = errs = None
    if trials:
        ok, errs = monte_carlo_coverage(sc.problem, sc.x_true, sc.frame, sc.h_m, trials=trials, rng=rng,
                                        start_jitter_m=3000.0)
        lines.append(f"95% ellipse coverage over {trials} trials: {ok * 100:.1f}%")
    radial = tuple(1000.0 * np.asarray(sc.problem.platforms[1].state(0.0)[0]) / np.linalg.norm(sc.problem.platforms[1].state(0.0)[0]))
    wrong = believed(sc, dpos_m=(0.0, 1000.0, 0.0), dvel_ms=(0.0, 0.0, 0.01))
    clean = sc.problem.model(sc.x_true)
    rows = [("1 km along the orbit", ephemeris_bias_km(sc, dpos_m=(0.0, 1000.0, 0.0))),
            ("1 km in height", ephemeris_bias_km(sc, dpos_m=radial)),
            ("1 cm/s northward", ephemeris_bias_km(sc, dvel_ms=(0.0, 0.0, 0.01))),
            ("1 km along the orbit and 1 cm/s", float(np.hypot(*locate_jammer(sc, clean, wrong).offset_en(sc.x_true))) / 1e3)]
    for ref in ((1500.0, -1000.0), (500.0, -300.0), (200.0, 0.0)):
        cal = calibrated(sc, clean, wrong, ref, sc.problem.model(sc.frame.ground(*ref)))
        away = float(np.hypot(ref[0] - emitter_km[0], ref[1] - emitter_km[1]))
        rows.append((f"  the same, with a reference {away:.0f} km away", float(np.hypot(*cal.offset_en(sc.x_true))) / 1e3))
    if iono:
        from datetime import datetime

        from .locate import ionosphere_bias
        lines.append("the ionosphere on the two uplinks (IRI maps, 2026-12-21 15 UT, noise left out):")
        for f in (None, 300e6):
            b = ionosphere_bias(sc, datetime(2026, 12, 21, 15), 70.0, f)
            lines.append(f"  at {b.f_hz / 1e6:7.0f} MHz: TDOA bias {b.tdoa_bias_s * 1e9:7.3f} ns, FDOA bias "
                         f"{b.fdoa_bias_hz * 1e3:8.4f} mHz, fix moves {b.fix_shift_km:6.3f} km")
    lines.append("one satellite's orbit wrong by (noise left out):")
    lines += [f"  {name:44s} fix moves {km:6.1f} km" for name, km in rows]
    figs = {}
    if plots:
        import matplotlib.pyplot as plt

        from ..geoloc import plots as gp
        from . import plots as sp
        fig = plt.figure(figsize=(19, 6), facecolor="white")
        ax = [fig.add_subplot(1, 3, k + 1) for k in range(3)]
        sp.plot_jammer_lines(sc, z, fix, ax=ax[0])
        if trials:
            gp.plot_fix_zoom(sc, fix, errs, ok, ax=ax[1], title="Measurement noise alone: Monte Carlo vs predicted")
        else:
            gp.plot_fix_zoom(sc, fix, ax=ax[1])
        sp.plot_bias_table(rows, ax=ax[2])
        fig.tight_layout()
        figs["locate"] = fig
    return lines, figs, dict(scene=sc, z=z, fix=fix, coverage=ok, rows=rows)
