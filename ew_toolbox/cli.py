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

    _add_deinterleave_commands(sub)
    _add_iq_commands(sub)
    _add_hf_commands(sub)
    _add_geoloc_commands(sub)
    _add_scene_commands(sub)

    sr = sub.add_parser("search-demo", help="Wideband search receiver: detect signals in wideband IQ, lease "
                                            "channels, FM-demodulate, find CTCSS tones")
    sr.add_argument("--in", dest="inp", help="Raw IQ recording; omit for the built-in four-signal scene")
    sr.add_argument("--fmt", choices=["cf32", "sc16", "cu8"], default="cf32")
    sr.add_argument("--fs", type=float, default=1.0e6, help="Sample rate of the recording, Hz")
    sr.add_argument("--seconds", type=float, default=6.0, help="How much of the recording to read")
    sr.add_argument("--start", type=float, default=0.0, help="Where in the recording to start, s")
    sr.add_argument("--max-samples", type=float, default=30e6,
                    help="Upper limit on samples read; the whole spectrum is held in memory (about 40 bytes a sample)")
    sr.add_argument("--threshold-db", type=float, default=6.0)
    sr.add_argument("--channels", type=int, default=2, help="Size of the narrowband channel pool")
    sr.add_argument("--lockout", action="append", default=[], metavar="F1:F2[:MODE]",
                    help="Frequency range to ignore, in kHz offset from the centre; write it with an equals sign, "
                         "e.g. --lockout=-2:2 for a DC spike. MODE is discard (default) or deprioritize. Repeatable")
    sr.add_argument("--write-iq", help="Also save the built-in scene as a cf32 file (to replay with --in)")
    sr.add_argument("--seed", type=int, default=7)
    sr.add_argument("--out", default="search.png")
    sr.add_argument("--gif", default=None, help="Also write an animation of the signals being found as they come up")

    ss = sub.add_parser("search-sensitivity", help="Measure the search receiver's detection probability and "
                                                   "false-alarm rate (several minutes)")
    ss.add_argument("--trials", type=int, default=20, help="Key-ups per signal level")
    ss.add_argument("--noise-s", type=float, default=30.0, help="Seconds of noise for the false-alarm count")
    ss.add_argument("--seed", type=int, default=1)
    ss.add_argument("--out", default="search_sensitivity.png")

    ec = sub.add_parser("esm-chain", help="Deinterleave pulses at four receivers, then geolocate each emitter "
                                          "from pulse TDOAs")
    ec.add_argument("--seed", type=int, default=7)
    ec.add_argument("--duration-s", type=float, default=0.1)
    ec.add_argument("--sigma-toa-ns", type=float, default=30.0, help="TOA error per pulse")
    ec.add_argument("--sigma-clock-ns", type=float, default=10.0, help="Clock offset per receiver")
    ec.add_argument("--method", default="sdif", choices=["cdif", "sdif", "pri_transform"])
    ec.add_argument("--calibrate", action="store_true",
                    help="Add a beacon at a known position, measure the receivers' clock offsets with it, and show "
                         "every fix before and after")
    ec.add_argument("--survey-m", type=float, default=0.0, help="How well the beacon's position is known (1 sigma, m)")
    ec.add_argument("--out", default="esm_chain.png")

    sl = sub.add_parser("scan-locate", help="Locate rotating radars from the moment their beams sweep past two or "
                                            "three receivers (scan timing, with or without pulse TDOA)")
    sl.add_argument("--receivers", type=int, choices=[2, 3], default=2)
    sl.add_argument("--seed", type=int, default=1)
    sl.add_argument("--duration-s", type=float, default=20.0)
    sl.add_argument("--sigma-clock-ns", type=float, default=10.0, help="Clock offset per receiver")
    sl.add_argument("--no-tdoa", action="store_true", help="Use scan timing alone (needs three receivers)")
    sl.add_argument("--ripple", type=float, default=0.0,
                    help="Once-per-turn variation of every antenna's rotation rate, as a fraction (0.003 = 0.3 %%)")
    sl.add_argument("--assume-ripple", type=float, default=0.0, help="Ripple the solver allows for in its error ellipse")
    sl.add_argument("--level-db", type=float, default=0.0, help="Raise or lower every emitter (weak ones lose their "
                                                                "sidelobe pulses, and with them the TDOA)")
    sl.add_argument("--sense", choices=["cw", "ccw", "unknown"], default="cw",
                    help="Sense of rotation the solver assumes (the simulated antennas turn clockwise)")
    sl.add_argument("--moving", action="store_true", help="Give the third radar a speed of 8 m/s")
    sl.add_argument("--out", default="scan_locate.png")
    sl.add_argument("--gif", default=None, help="Also write an animation of the method for the first radar")
    sl.add_argument("--acmi", default=None, help="Also write a Tacview recording (.acmi): the beams turn past the "
                                                 "receivers")
    return parser


def _add_iono_args(p) -> None:
    g = p.add_argument_group("ionosphere (generic quasi-parabolic layers)")
    g.add_argument("--foF2", type=float, default=8.0, help="F2 critical frequency, MHz")
    g.add_argument("--hmF2", type=float, default=300.0, help="F2 peak height, km")
    g.add_argument("--ymF2", type=float, default=100.0, help="F2 semi-thickness, km")
    g.add_argument("--foF1", type=float, default=0.0, help="F1 critical frequency, MHz (0 = no F1)")
    g.add_argument("--foE", type=float, default=3.0, help="E critical frequency, MHz (0 = no E)")
    g.add_argument("--profile", help="CSV with columns height_km,plasma_freq_mhz (e.g. from IRI or an ionosonde); overrides the layers")
    g.add_argument("--maps-at", metavar="LAT,LON", default=None,
                   help="Build the ionosphere over this point (path midpoint) from IRI's CCIR/URSI F2 maps instead "
                        "of the layers")
    g.add_argument("--maps-time", default=None, help="UTC time for --maps-at, e.g. 2026-12-21T15:00 (default now)")
    g.add_argument("--maps-ssn", type=float, default=70.0,
                   help="12-month sunspot number for --maps-at, on IRI's scale (0.7 x today's SILSO number)")


def _add_skywave_args(p) -> None:
    """Ionosphere, radar and conditions shared by the skywave detection commands."""
    _add_iono_args(p)
    p.add_argument("--tx", default="lpda-array", help="Transmit antenna kit (see hf-antenna)")
    p.add_argument("--rx", default="rx-long", help="Receive antenna kit")
    p.add_argument("--tx-ground", default="wet", help="Ground at the transmit site: perfect, sea, wet, dry, very dry")
    p.add_argument("--rx-ground", default="wet")
    p.add_argument("--design-mhz", type=float, default=15.0, help="Frequency the antennas' lengths are cut for")
    p.add_argument("--power-kw", type=float, default=200.0, help="Average transmit power")
    p.add_argument("--cit-s", type=float, default=4.0, help="Coherent integration time")
    p.add_argument("--bandwidth-khz", type=float, default=10.0, help="Waveform bandwidth (range cell, clutter)")
    p.add_argument("--wingspan-m", type=float, default=15.0, help="Aircraft target size for the resonance RCS model")
    p.add_argument("--rcs-m2", type=float, default=None, help="Fixed target RCS instead of the aircraft model")
    p.add_argument("--hour", type=float, default=12.0, help="Local time: sets noise and, with --lat and --day, absorption")
    p.add_argument("--lat", type=float, default=40.0, help="Latitude of the path midpoint, deg")
    p.add_argument("--day", type=int, default=172, help="Day of the year")
    p.add_argument("--ssn", type=float, default=100.0, help="Sunspot number")
    p.add_argument("--noise-env", default="quiet rural", choices=["quiet rural", "rural", "residential", "business"])
    p.add_argument("--noise-at", metavar="LAT,LON", default=None,
                   help="Receive site: take the external noise from ITU-R P.372's maps for this place and the month "
                        "(of --day, or of --maps-time) instead of the one-site curves")
    p.add_argument("--need-db", type=float, default=15.0, help="Signal-to-noise ratio that counts as detection")
    p.add_argument("--loss-db", type=float, default=13.0, help="Polarization mismatch (3 dB) plus system losses "
                                                                "(10 dB): windows, receive chain, straddling")
    p.add_argument("--fmin", type=float, default=6.0)
    p.add_argument("--fmax", type=float, default=28.0)
    p.add_argument("--fstep", type=float, default=0.1, help="Frequency step, MHz. A coarser step runs faster but "
                    "under-counts the ranges that only just reach the needed signal-to-noise ratio")


def _add_hf_commands(sub) -> None:
    mp = sub.add_parser("hf-maps", help="foF2, hmF2, foE and MUF(3000) anywhere from IRI's CCIR/URSI F2 maps: a day "
                                        "at a place, its profile and a world map (table + PNG)")
    mp.add_argument("--lat", type=float, default=39.78, help="Latitude, deg")
    mp.add_argument("--lon", type=float, default=-84.08, help="Longitude, deg east")
    mp.add_argument("--time", default=None, help="UTC, e.g. 2026-12-21T15:00 (default now)")
    mp.add_argument("--ssn", type=float, default=70.0,
                    help="12-month sunspot number on IRI's scale (0.7 x today's SILSO number)")
    mp.add_argument("--maps", choices=["ursi", "ccir"], default="ursi", help="foF2 map set (IRI default URSI)")
    mp.add_argument("--mid-to", metavar="LAT,LON", default=None,
                    help="Also give the F2 peak at the midpoint of a path to this point")
    mp.add_argument("--out", default="hf_maps.png", help="Day and profile figure ('' for none)")
    mp.add_argument("--world", default=None, help="Also draw world maps of foF2 and hmF2 at this UT to this PNG")
    hl = sub.add_parser("hf-link", help="Point-to-point HF circuit through a day: MUF, FOT, LUF and SNR by frequency "
                                         "and hour, from IRI's maps at the control points (table + PNG)")
    hl.add_argument("--tx", default="39.78,-84.08", metavar="LAT,LON", help="Transmitter (default Dayton)")
    hl.add_argument("--rx", default="51.5,-0.1", metavar="LAT,LON", help="Receiver (default London)")
    hl.add_argument("--date", default=None, help="UTC day, e.g. 2026-12-21 (default today)")
    hl.add_argument("--ssn", type=float, default=70.0, help="12-month sunspot number on IRI's scale")
    hl.add_argument("--power-w", type=float, default=100.0)
    hl.add_argument("--tx-ant", default="dipole", help="Antenna kit at the transmitter (see hf-antenna)")
    hl.add_argument("--rx-ant", default="dipole", help="Antenna kit at the receiver")
    hl.add_argument("--design-mhz", type=float, default=None,
                    help="Cut the antennas for this frequency (default: scaled to every frequency)")
    hl.add_argument("--ground", default="wet", help="Ground under both antennas: perfect, sea, wet, dry, very dry")
    hl.add_argument("--bounce-ground", default="wet", help="Ground at the reflections between hops (sea for an ocean)")
    hl.add_argument("--bandwidth-hz", type=float, default=3000.0)
    hl.add_argument("--snr-db", type=float, default=10.0, help="SNR the service needs in that bandwidth")
    hl.add_argument("--excess-db", type=float, default=None,
                    help="Lumped losses the model leaves out (default: VOACAP's excess system loss by geomagnetic "
                         "latitude and local time)")
    hl.add_argument("--noise-env", default="rural", choices=["quiet rural", "rural", "residential", "business"])
    hl.add_argument("--maps", choices=["ursi", "ccir"], default="ursi")
    hl.add_argument("--budget", default=None, metavar="UT,MHZ", help="Also print the link budget at this hour and "
                                                                     "frequency")
    hl.add_argument("--long-path", action="store_true", help="The long way round the great circle (give a "
                                                             "negative latitude as --rx=-31.95,115.86)")
    hl.add_argument("--view", choices=["snr", "rel"], default="snr",
                    help="Chart the SNR, or the reliability (share of days the SNR reaches --snr-db)")
    hl.add_argument("--out", default="hf_link.png")
    hp = sub.add_parser("hf-path", help="Rays along a real path through an ionosphere that changes along it (IRI's "
                                         "maps every 200 km): the modes that reach the receiver and the MUF by hops")
    hp.add_argument("--tx", default="39.78,-84.08", metavar="LAT,LON")
    hp.add_argument("--rx", default="51.5,-0.1", metavar="LAT,LON")
    hp.add_argument("--time", default=None, help="UTC, e.g. 2026-12-21T12:00 (default now)")
    hp.add_argument("--ssn", type=float, default=70.0, help="12-month sunspot number on IRI's scale")
    hp.add_argument("--freq", type=float, default=14.0, help="MHz")
    hp.add_argument("--max-hops", type=int, default=4)
    hp.add_argument("--muf", action="store_true", help="Also find the MUF for each number of hops (tens of seconds)")
    hp.add_argument("--out", default="hf_path.png")
    hf_ = sub.add_parser("hf-fit", help="Fit the F2 maps to ionosonde foF2 at one place: an effective sunspot number "
                                         "for the day (table + PNG)")
    hf_.add_argument("--file", default=None, help="CSV with columns time (ISO UTC) and foF2 (MHz)")
    hf_.add_argument("--lat", type=float, required=True, help="Ionosonde latitude, deg")
    hf_.add_argument("--lon", type=float, required=True, help="Ionosonde longitude, deg east")
    hf_.add_argument("--ssn", type=float, default=70.0, help="Sunspot number to compare with (IRI's scale)")
    hf_.add_argument("--maps", choices=["ursi", "ccir"], default="ursi")
    hf_.add_argument("--make-example", default=None, metavar="CSV",
                     help="Write a made-up day of soundings (the maps at IG12 95 plus 5 %% noise) to try it on, and fit it")
    hf_.add_argument("--date", default="2026-12-21", help="Day for --make-example")
    hf_.add_argument("--out", default="hf_fit.png")
    ha = sub.add_parser("hf-area", help="Where one HF transmitter is heard: SNR over a map at one frequency and time, "
                                         "from IRI's maps at every path's control points (table + PNG)")
    ha.add_argument("--tx", default="39.78,-84.08", metavar="LAT,LON")
    ha.add_argument("--time", default=None, help="UTC, e.g. 2026-12-21T15:00 (default now)")
    ha.add_argument("--freq", type=float, default=14.0, help="MHz")
    ha.add_argument("--ssn", type=float, default=70.0, help="12-month sunspot number on IRI's scale")
    ha.add_argument("--region", default="-10,80,-160,60", metavar="LAT0,LAT1,LON0,LON1")
    ha.add_argument("--step", type=float, default=2.0, help="Grid step, deg")
    ha.add_argument("--power-w", type=float, default=100.0)
    ha.add_argument("--antenna", default="dipole", help="Antenna kit at both ends (cut for --freq)")
    ha.add_argument("--bandwidth-hz", type=float, default=3000.0)
    ha.add_argument("--snr-db", type=float, default=10.0)
    ha.add_argument("--bounce-ground", default="wet")
    ha.add_argument("--out", default="hf_area.png")
    hn = sub.add_parser("hf-noise", help="HF radio noise for a place, month and local time (ITU-R P.372 as VOACAP "
                                          "computes it), and a world map of atmospheric noise")
    hn.add_argument("--lat", type=float, default=39.78)
    hn.add_argument("--lon", type=float, default=-84.08)
    hn.add_argument("--month", type=int, default=12)
    hn.add_argument("--hour", type=float, default=22.0, help="Local time at the place, hours")
    hn.add_argument("--freqs", default="2,3.5,5,7,10,14,21,28", help="MHz, comma-separated")
    hn.add_argument("--environment", default="rural",
                    help="Man-made noise: business, residential, rural, quiet rural, or dBW/Hz at 3 MHz (e.g. 145)")
    hn.add_argument("--fo-mhz", type=float, default=0.0, help="foF2 overhead: galactic noise is dropped at or below it")
    hn.add_argument("--world", default=None, metavar="PNG", help="Also draw atmospheric noise over the world")
    hn.add_argument("--world-freq", type=float, default=7.0)
    il = sub.add_parser("iono-link", help="Ionospheric delay, dispersion and Faraday rotation on a ground-to-space "
                                          "path (satellite links, space radar, GNSS)")
    il.add_argument("--lat", type=float, default=39.78)
    il.add_argument("--lon", type=float, default=-84.08)
    il.add_argument("--az", type=float, default=180.0, help="Azimuth of the path, deg from north")
    il.add_argument("--el", type=float, default=30.0, help="Elevation, deg")
    il.add_argument("--freq-mhz", type=float, default=300.0)
    il.add_argument("--bandwidth-mhz", type=float, default=None, help="Also give the delay spread across this band")
    il.add_argument("--time", default=None, help="UTC (default now)")
    il.add_argument("--ssn", type=float, default=70.0, help="12-month sunspot number on IRI's scale")
    r = sub.add_parser("hf-rays", help="Ray fan over a curved Earth at one frequency (PNG)")
    _add_iono_args(r)
    r.add_argument("--freq", type=float, default=14.0, help="MHz")
    r.add_argument("--max-range-km", type=float, default=3500.0)
    r.add_argument("--target-range-km", type=float, help="Draw an aircraft at this ground range and show if it is illuminated")
    r.add_argument("--target-alt-km", type=float, default=10.0)
    r.add_argument("--target-window-km", type=float, default=50.0, help="Range cell half-width for illumination")
    r.add_argument("--coast-km", type=float, help="Land up to this ground range, ocean beyond")
    r.add_argument("--out", default="hf_rays.png")

    sw = sub.add_parser("hf-sweep", help="Animated GIF: ray fan as frequency sweeps up")
    _add_iono_args(sw)
    sw.add_argument("--fmin", type=float, default=3.0)
    sw.add_argument("--fmax", type=float, default=30.0)
    sw.add_argument("--fstep", type=float, default=0.75)
    sw.add_argument("--target-range-km", type=float, help="Add an aircraft target at this ground range")
    sw.add_argument("--target-alt-km", type=float, default=10.0)
    sw.add_argument("--target-window-km", type=float, default=50.0, help="Range cell half-width for illumination")
    sw.add_argument("--coast-km", type=float, help="Land up to this ground range, ocean beyond")
    sw.add_argument("--out", default="hf_sweep.gif")

    sv = sub.add_parser("hf-sounding-video",
                        help="MP4 of the swept ray fan with a target, plus the sound of an oblique chirp sounding")
    _add_iono_args(sv)
    sv.add_argument("--target-range-km", type=float, default=1500.0)
    sv.add_argument("--target-alt-km", type=float, default=10.0)
    sv.add_argument("--target-window-km", type=float, default=50.0)
    sv.add_argument("--fmin", type=float, default=3.0)
    sv.add_argument("--fmax", type=float, default=30.0)
    sv.add_argument("--fstep", type=float, default=0.2)
    sv.add_argument("--fps", type=int, default=8)
    sv.add_argument("--chirp-rate-khz-s", type=float, default=150.0,
                    help="Sets pitch: beat tone = chirp rate x group delay (150 kHz/s: 1500 km -> 750 Hz)")
    sv.add_argument("--coast-km", type=float, help="Land up to this ground range, ocean beyond")
    sv.add_argument("--out", default="hf_sounding.mp4", help="Video with sound: .mp4, .mkv or .mov")
    sv.add_argument("--wav", help="Also save the soundtrack as WAV")
    sv.add_argument("--spectrogram", help="Also save a spectrogram of the soundtrack (PNG)")

    rd = sub.add_parser("hf-range-doppler",
                        help="Illustrative OTH range-Doppler maps (aircraft vs ship mode) with land/sea clutter")
    _add_iono_args(rd)
    rd.add_argument("--freq", type=float, default=12.0, help="Radar frequency, MHz")
    rd.add_argument("--coast-km", type=float, default=1200.0, help="Land up to this ground range, ocean beyond")
    rd.add_argument("--aircraft-range-km", type=float, default=1500.0)
    rd.add_argument("--aircraft-alt-km", type=float, default=10.0)
    rd.add_argument("--aircraft-speed", type=float, default=250.0, help="Radial speed m/s, + toward the radar")
    rd.add_argument("--ship-range-km", type=float, default=1300.0)
    rd.add_argument("--ship-speed", type=float, default=6.0, help="Radial speed m/s, + toward the radar")
    rd.add_argument("--out", default="hf_range_doppler.png")

    io = sub.add_parser("hf-ionogram", help="Synthetic vertical and/or oblique ionogram (PNG)")
    _add_iono_args(io)
    io.add_argument("--oblique-range-km", type=float, help="Also draw a one-hop oblique ionogram for this range")
    io.add_argument("--out-prefix", default="hf_ionogram")

    mu = sub.add_parser("hf-muf", help="MUF and skip distance for one-hop paths (table)")
    _add_iono_args(mu)
    mu.add_argument("--ranges-km", default="500,1000,1500,2000,2500,3000")

    cv = sub.add_parser("hf-coverage", help="Ray-landing density vs frequency and range (PNG)")
    _add_iono_args(cv)
    cv.add_argument("--max-range-km", type=float, default=4000.0)
    cv.add_argument("--out", default="hf_coverage.png")

    db = sub.add_parser("hf-dashboard", help="One-page HF summary figure (PNG)")
    _add_iono_args(db)
    db.add_argument("--freq", type=float, default=14.0)
    db.add_argument("--oblique-range-km", type=float, default=1500.0)
    db.add_argument("--out", default="hf_dashboard.png")

    gw = sub.add_parser("hf-groundwave", help="Surface-wave field vs distance, sea vs land (table + PNG)")
    gw.add_argument("--freqs", default="3,5,13,25", help="MHz, comma separated")
    gw.add_argument("--distances-km", default="10,50,100,200,400")
    gw.add_argument("--flat-earth", action="store_true", help="Plane-Earth Norton fit, as before the spherical "
                                                             "Earth was added (good to about 80/f^(1/3) km)")
    gw.add_argument("--out", default="hf_groundwave.png")

    sw = sub.add_parser("hf-swr", help="HF surface-wave radar: calibrated sea clutter, range-Doppler environment, "
                                       "frequency trade-off and noise (PNGs + table)")
    _add_iono_args(sw)
    sw.add_argument("--freq", type=float, default=4.5, help="Radar frequency, MHz")
    sw.add_argument("--hour", type=float, default=12.0, help="Local time, sets the external noise")
    sw.add_argument("--noise-env", default="quiet rural", choices=["quiet rural", "rural", "residential", "business"])
    sw.add_argument("--noise-at", metavar="LAT,LON", default=None,
                    help="Radar site: ITU-R P.372 noise for this place and --month instead of the one-site curves")
    sw.add_argument("--month", type=int, default=6, help="Month for --noise-at")
    sw.add_argument("--bandwidth-khz", type=float, default=25.0)
    sw.add_argument("--max-range-km", type=float, default=400.0)
    sw.add_argument("--out-prefix", default="hf_swr")

    bg = sub.add_parser("hf-bragg", help="HF surface-wave radar sea echo: Bragg lines and current shift")
    bg.add_argument("--freq", type=float, default=13.4, help="Radar frequency, MHz")
    bg.add_argument("--current", type=float, default=0.4, help="Radial surface current, m/s (toward radar +)")
    bg.add_argument("--out", default="hf_bragg.png")

    an = sub.add_parser("hf-antenna", help="HF antennas over real ground: gain against elevation, take-off angle, "
                                           "ground loss (table + PNG)")
    an.add_argument("--antennas", default="monopole,dipole,monopole-array,lpda-array,curtain",
                    help="Comma-separated kits: monopole, dipole, monopole-array, lpda-array, curtain, curtain-pair, "
                         "rx-short, rx-long")
    an.add_argument("--freq", type=float, default=15.0, help="Frequency, MHz")
    an.add_argument("--design-mhz", type=float, default=15.0, help="Frequency the antennas' lengths are cut for")
    an.add_argument("--grounds", default="dry,wet,sea", help="Comma-separated: perfect, sea, wet, dry, very dry")
    an.add_argument("--out", default="hf_antenna.png")
    an.add_argument("--gif", default=None, help="Also write an animation of the patterns as the ground changes "
                                                "from dry soil to sea water")

    dt = sub.add_parser("hf-detect", help="Skywave (over-the-horizon) radar detection range for a chosen transmit "
                                          "and receive antenna, compared with other antennas and grounds (table + PNG)")
    _add_skywave_args(dt)
    dt.add_argument("--freq", type=float, default=None, help="Frequency for the single-frequency panels and the "
                                                             "budget (default: the best one at --range-km)")
    dt.add_argument("--range-km", type=float, default=2000.0, help="Range for the term-by-term budget")
    dt.add_argument("--no-compare", action="store_true", help="Only the chosen antennas, no comparison set")
    dt.add_argument("--out", default="hf_detect.png")
    dt.add_argument("--gif", default=None, help="Also write an animation stepping up through the frequencies")

    tr = sub.add_parser("hf-track", help="Follow an aircraft flying towards a skywave radar, look by look "
                                         "(table + animated GIF)")
    _add_skywave_args(tr)
    tr.add_argument("--start-km", type=float, default=3400.0, help="Ground range where the aircraft starts")
    tr.add_argument("--end-km", type=float, default=700.0, help="Ground range where it ends")
    tr.add_argument("--speed-ms", type=float, default=250.0, help="Ground speed along the boresight")
    tr.add_argument("--revisit-s", type=float, default=150.0, help="Time between looks at the aircraft")
    tr.add_argument("--no-fading", action="store_true", help="Median cross-section on every look")
    tr.add_argument("--seed", type=int, default=1)
    tr.add_argument("--view", choices=["fan", "panels"], default="fan",
                    help="fan: the aircraft on the ray picture, with the looks and the display under it; "
                         "panels: signal-to-noise ratio against range in place of the ray picture")
    tr.add_argument("--alt-km", type=float, default=10.0, help="Aircraft altitude in the ray picture")
    tr.add_argument("--coast-km", type=float, default=None, help="Draw land out to this range and sea beyond "
                                                                 "(for orientation; clutter is not changed)")
    tr.add_argument("--out", default="hf_track.gif")
    tr.add_argument("--acmi", default=None, help="Also write a Tacview recording (.acmi) of the flight and the looks")

    dy = sub.add_parser("hf-day", help="Skywave radar coverage through a day: how the covered range and the "
                                       "frequency to use move from day to night (table + PNG, optional GIF)")
    _add_skywave_args(dy)
    dy.set_defaults(foF2=9.0, fstep=0.2, fmin=5.0)
    dy.add_argument("--foF2-night", type=float, default=5.0, help="Lowest foF2 of the day, before sunrise, MHz "
                                                                  "(--foF2 is the highest, after noon)")
    dy.add_argument("--hmF2-night", type=float, default=350.0, help="F2 peak height at night, km (--hmF2 by day)")
    dy.add_argument("--ymF2-night", type=float, default=110.0, help="F2 semi-thickness at night, km (--ymF2 by day)")
    dy.add_argument("--loss-hours", type=float, default=4.0, help="Time constant of the F2 layer's decay")
    dy.add_argument("--hour-step", type=float, default=0.5, help="Step in local time, h")
    dy.add_argument("--workers", type=int, default=0, help="Threads for the scan (0: one per core, up to 8)")
    dy.add_argument("--out", default="hf_day.png")
    dy.add_argument("--gif", default=None, help="Also write an animation of the day")


def _pair(txt):
    v = [float(x) for x in txt.split(",")]
    if len(v) != 2:
        raise argparse.ArgumentTypeError("expected two comma-separated numbers, e.g. 9,9")
    return tuple(v)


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


def _add_scene_commands(sub) -> None:
    tl = sub.add_parser("terrain-los", help="Line of sight over terrain: path profile, Fresnel clearance, knife-edge "
                                            "loss, and a map of what the site can see")
    tl.add_argument("--hgt", default=None, help="An SRTM .hgt tile (named like N35W107.hgt); omit for synthetic hills")
    tl.add_argument("--seed", type=int, default=4, help="Seed of the synthetic hills")
    tl.add_argument("--site", type=_pair, default=None, help="Site latitude,longitude (default: the highest ground "
                                                             "near the middle of the terrain)")
    tl.add_argument("--to", type=_pair, default=None, help="Other end latitude,longitude (default: a point that a "
                                                           "ridge hides from the site)")
    tl.add_argument("--h1-m", type=float, default=10.0, help="Site antenna height above ground")
    tl.add_argument("--h2-m", type=float, default=2.0, help="Other antenna height above ground")
    tl.add_argument("--freq-mhz", type=float, default=300.0)
    tl.add_argument("--radius-km", type=float, default=40.0, help="Radius of the map of what the site can see")
    tl.add_argument("--out", default="terrain_los.png")

    se = sub.add_parser("sea-link", help="Loss over the sea along a range: two rays over a rough, curved sea, "
                                         "diffraction past the horizon, an optional evaporation duct, and the "
                                         "parabolic equation")
    se.add_argument("--freq-mhz", type=float, default=5800.0)
    se.add_argument("--h1-m", type=float, default=25.0, help="Height of one antenna above the sea")
    se.add_argument("--h2-m", type=float, default=4.0, help="Height of the other")
    se.add_argument("--max-km", type=float, default=40.0)
    se.add_argument("--wind", type=float, default=7.7, help="Wind speed (m/s); sets the waves' height")
    se.add_argument("--pol", choices=["H", "V"], default="H")
    se.add_argument("--duct-m", type=float, default=0.0, help="Height of an evaporation duct (0 for none)")
    se.add_argument("--no-pe", action="store_true", help="Leave out the parabolic equation")
    se.add_argument("--out", default="sea_link.png")
    sc = sub.add_parser("sea-coverage", help="Coverage diagram over the sea from the parabolic equation: standard "
                                             "air against evaporation ducts")
    sc.add_argument("--freq-mhz", type=float, default=10000.0)
    sc.add_argument("--antenna-m", type=float, default=10.0)
    sc.add_argument("--max-km", type=float, default=80.0)
    sc.add_argument("--max-height-m", type=float, default=120.0)
    sc.add_argument("--ducts", default="0,15", help="Comma-separated evaporation-duct heights in m (0: standard air)")
    sc.add_argument("--out", default="sea_coverage.png")
    sf = sub.add_parser("sea-fading", help="Small-scale fading over the sea at 1.39 and 4.5 GHz: jittered two rays "
                                           "against measurement")
    sf.add_argument("--jitter-cm", type=float, default=0.39, help="Standard deviation of the path-difference jitter")
    sf.add_argument("--hours", type=float, default=4.0)
    sf.add_argument("--seed", type=int, default=3)
    sf.add_argument("--out", default="sea_fading.png")

    ar = sub.add_parser("array", help="Phased arrays: tapers, grating lobes and squint (patterns); errors and phase-shifter "
                                      "bits (errors); adaptive nulling of jammers (adaptive)")
    ar.add_argument("--part", choices=["patterns", "errors", "adaptive"], default="adaptive")
    ar.add_argument("--out", default=None, help="PNG (default array_<part>.png)")

    isr = sub.add_parser("isar", help="Inverse SAR of a rolling, pitching ship: choosing the imaging window (windows); "
                                      "a rotating antenna's flashes and rate (rotor)")
    isr.add_argument("--part", choices=["windows", "rotor"], default="windows")
    isr.add_argument("--window-s", type=float, default=2.0, help="Imaging window (windows)")
    isr.add_argument("--rpm", type=float, default=24.0, help="Antenna rotation (rotor)")
    isr.add_argument("--out", default=None, help="PNG (default isar_<part>.png)")

    ag = sub.add_parser("a2g", help="Air-to-ground and UAV links: line of sight and coverage over built-up ground (uav); "
                                    "aircraft to a coastal station over the sea (sea); jamming a UAV's control link (jam)")
    ag.add_argument("--part", choices=["uav", "sea", "jam"], default="uav")
    ag.add_argument("--out", default=None, help="PNG (default a2g_<part>.png)")

    cf = sub.add_parser("cfar", help="Ships in sea clutter: CFAR false alarms in K clutter (clutter); a weak ship trace "
                                     "found by the extended double threshold (edt)")
    cf.add_argument("--part", choices=["clutter", "edt"], default="clutter")
    cf.add_argument("--out", default=None, help="PNG (default cfar_<part>.png)")

    mc = sub.add_parser("modclass", help="Digital modulation classification from fourth-order cumulants: the cumulant "
                                          "plane, accuracy against SNR and length, a confusion matrix, carrier offset")
    mc.add_argument("--symbols", type=int, default=1024)
    mc.add_argument("--snr-db", type=float, default=10.0)
    mc.add_argument("--out", default="modclass.png")

    st = sub.add_parser("stap", help="Space-time adaptive processing for airborne GMTI: the clutter ridge and Brennan's rule "
                                     "(clutter); SINR loss and minimum detectable velocity (loss); a range-Doppler map (map)")
    st.add_argument("--part", choices=["clutter", "loss", "map"], default="loss")
    st.add_argument("--out", default=None, help="PNG (default stap_<part>.png)")

    sw = sub.add_parser("sar-waves", help="Ocean waves in SAR images: velocity bunching of one azimuth wave (bunching); "
                                          "a random sea at growing R/V (cutoff); wave direction from two looks (direction)")
    sw.add_argument("--part", choices=["bunching", "cutoff", "direction"], default="cutoff")
    sw.add_argument("--out", default=None, help="PNG (default sar_waves_<part>.png)")

    rd = sub.add_parser("sar-rfi-detect", help="Find interference stripes in radar satellite products (Sentinel-1 "
                                               ".SAFE or .zip, or an image with a .geo.json) and locate the emitter "
                                               "where two products' stripes cross")
    rd.add_argument("products", nargs="*", help="Products: .SAFE folders, .zip files, or images with .geo.json")
    rd.add_argument("--pol", default="vv", help="Polarisation to read (default vv)")
    rd.add_argument("--decimate", type=int, default=10, help="Average the image down by this much (default 10)")
    rd.add_argument("--threshold-db", type=float, default=4.0, help="How far a row must stand out (default 4 dB)")
    rd.add_argument("--pick", type=int, nargs="*", help="Which stripe of each product to cross (default the "
                                                       "strongest of each)")
    rd.add_argument("--demo", action="store_true", help="Make two synthetic products from the sar-rfi model "
                                                        "(an invented site at 50 N, 100 W) and run on those")
    rd.add_argument("--out", default="sar_rfi_detect.png")

    ri = sub.add_parser("sar-rfi", help="Interference stripes in a radar satellite's images: a noise jammer or a "
                                        "scanning radar, the power it takes, and the emitter located from passes "
                                        "both ways")
    ri.add_argument("--kind", choices=["noise", "radar"], default="noise")
    ri.add_argument("--erp-w", type=float, default=None,
                    help="ERP toward the satellite, W (default 1e4 for a jammer, 1e7 for a radar as its beam passes)")
    ri.add_argument("--passes-each", type=int, default=1, help="Ascending and descending passes, this many of each")
    ri.add_argument("--lat", type=float, default=58.0, help="Latitude, for the two tracks' headings")
    ri.add_argument("--seed", type=int, default=0)
    ri.add_argument("--out", default="sar_rfi.png")

    hw = sub.add_parser("sar-hrws", help="Multichannel high-resolution wide-swath SAR: one channel at a low PRF "
                                         "against several reconstructed, the swath gained and the noise cost")
    hw.add_argument("--prf", type=float, default=1700.0, help="Pulse repetition frequency, Hz")
    hw.add_argument("--channels", type=int, default=5, help="Receive subapertures along the track")
    hw.add_argument("--sub-m", type=float, default=2.0, help="Length of each receive subaperture (and the transmit "
                                                              "aperture), m")
    hw.add_argument("--phase-err-deg", type=float, default=0.0,
                    help="RMS phase mismatch between channels that the reconstruction does not know about")
    hw.add_argument("--seed", type=int, default=0)
    hw.add_argument("--out", default="sar_hrws.png")

    lp = sub.add_parser("lpi", help="LPI radar interception: FMCW and polyphase codes in noise, read by Wigner-Ville "
                                    "and cyclic features; Schleher's intercept factor")
    lp.add_argument("--snr-db", type=float, default=0.0, help="Signal over noise per sample")
    lp.add_argument("--out", default="lpi.png")

    dr = sub.add_parser("drfm-spurs", help="Spurs of a phase-quantised DRFM, 1 to 4 bits, against Pace's prediction")
    dr.add_argument("--out", default="drfm_spurs.png")
    ij = sub.add_parser("isrj", help="Interrupted-sampling repeater jamming of a linear-FM radar: the false-target "
                                     "comb, and blanking the slices")
    ij.add_argument("--period-us", type=float, default=5.0, help="Sampling period of the repeater")
    ij.add_argument("--width-us", type=float, default=1.0, help="Length of each stored slice")
    ij.add_argument("--repeats", type=int, default=1, help="Times each slice is sent back")
    ij.add_argument("--js-db", type=float, default=20.0, help="Jamming over the echo, per sample")
    ij.add_argument("--out", default="isrj.png")

    dfs = sub.add_parser("df-spectra", help="Direction finding on a five-element circle (KrakenSDR-style): "
                                            "Bartlett, Capon and MUSIC on two close transmitters; calibration")
    dfs.add_argument("--freq-mhz", type=float, default=446.0)
    dfs.add_argument("--out", default="df_spectra.png")
    dfa = sub.add_parser("df-accuracy", help="Bearing error against SNR for MUSIC and Watson-Watt, with the "
                                             "Cramer-Rao bound, and the Adcock's octantal error")
    dfa.add_argument("--freq-mhz", type=float, default=446.0)
    dfa.add_argument("--trials", type=int, default=200)
    dfa.add_argument("--samples", type=int, default=256)
    dfa.add_argument("--out", default="df_accuracy.png")
    dfm = sub.add_parser("df-multipath", help="A direct path and its coherent reflection: MUSIC with and without "
                                              "spatial smoothing")
    dfm.add_argument("--freq-mhz", type=float, default=446.0)
    dfm.add_argument("--out", default="df_multipath.png")
    dff = sub.add_parser("df-fix", help="Bearings from a car driving past a transmitter, fixed by least squares")
    dff.add_argument("--freq-mhz", type=float, default=446.0)
    dff.add_argument("--compass-deg", type=float, default=2.0, help="Heading error of the car (deg rms)")
    dff.add_argument("--snr-1km-db", type=float, default=12.0)
    dff.add_argument("--out", default="df_fix.png")
    dfi = sub.add_parser("df-file", help="Bearings from recorded multichannel IQ (SigMF, a .npy array or raw RTL-SDR "
                                         "files, one per channel)")
    dfi.add_argument("--npy", default=None, help="Complex array, (channels, samples)")
    dfi.add_argument("--rtl", nargs="+", default=None, help="Raw 8-bit RTL-SDR files, one per channel, in order")
    dfi.add_argument("--file", default=None, help="A SigMF recording (channels interleaved) or a raw file with --channels")
    dfi.add_argument("--channels", type=int, default=None, help="Channels interleaved in a raw --file")
    dfi.add_argument("--fmt", default=None, help="Raw --file format (SigMF datatype name, e.g. ci16_le); default from the extension")
    dfi.add_argument("--freq-mhz", type=float, default=None, help="Carrier (default: the SigMF file's centre frequency)")
    dfi.add_argument("--array", choices=["circle", "line", "adcock"], default="circle")
    dfi.add_argument("--elements", type=int, default=5)
    dfi.add_argument("--radius-m", type=float, default=None, help="Circle radius (default: neighbours half a wavelength apart)")
    dfi.add_argument("--spacing-m", type=float, default=None, help="Line spacing or Adcock baseline")
    dfi.add_argument("--first-az-deg", type=float, default=0.0, help="Azimuth of channel 0 on the circle")
    dfi.add_argument("--counterclockwise", action="store_true", help="Channels run counterclockwise round the circle")
    dfi.add_argument("--method", choices=["music", "capon", "bartlett", "watson-watt"], default="music")
    dfi.add_argument("--sources", type=int, default=1)
    dfi.add_argument("--cal-file", help="Recording (SigMF, or raw with --channels) of a source at a known bearing, "
                                        "for channel calibration")
    dfi.add_argument("--cal-npy", default=None, help="Recording of a source at a known bearing, for channel calibration")
    dfi.add_argument("--cal-az-deg", type=float, default=None)
    dfi.add_argument("--out", default="df_file.png")

    ii = sub.add_parser("iq-info", help="Describe an IQ recording: SigMF, raw (.cfile .cs16 .cs8 .cu8) or IQ WAV")
    ii.add_argument("file")
    ii.add_argument("--fmt", default=None)
    ii.add_argument("--channels", type=int, default=1)
    ii.add_argument("--fs", type=float, default=None, help="Sample rate (Hz) for files that do not say it")

    im = sub.add_parser("iq-make", help="Write a test recording as SigMF: a pulse-shaped digital signal (for "
                                        "modclass-file) or a multichannel DF capture (for df-file)")
    im.add_argument("--kind", choices=["signal", "df"], default="signal")
    im.add_argument("--signal", choices=["BPSK", "4PAM", "QPSK", "8PSK", "16QAM", "64QAM"], default="QPSK")
    im.add_argument("--symbols", type=int, default=4000)
    im.add_argument("--sps", type=float, default=5.3, help="Samples a symbol (need not be whole)")
    im.add_argument("--esn0-db", type=float, default=15.0)
    im.add_argument("--offset", type=float, default=0.01, help="Carrier offset, cycles a sample")
    im.add_argument("--fs", type=float, default=1.0e6)
    im.add_argument("--freq-mhz", type=float, default=446.0)
    im.add_argument("--elements", type=int, default=5, help="DF capture: channels on a circle")
    im.add_argument("--az-deg", type=float, nargs="+", default=[95.0], help="DF capture: transmitter bearings")
    im.add_argument("--datatype", default="ci16_le")
    im.add_argument("--out", default="test_recording", help="Base name; writes <out>.sigmf-data and .sigmf-meta")

    mf = sub.add_parser("modclass-file", help="Name a recorded signal's modulation: carrier, symbol rate, matched "
                                              "filter and timing found blind, then the cumulant classifier")
    mf.add_argument("file")
    mf.add_argument("--fmt", default=None)
    mf.add_argument("--fs", type=float, default=None, help="Sample rate (Hz) if the file does not say it")
    mf.add_argument("--channel", type=int, default=0)
    mf.add_argument("--start", type=int, default=0, help="First sample")
    mf.add_argument("--samples", type=int, default=None)
    mf.add_argument("--rolloff", type=float, default=0.35)
    mf.add_argument("--out", default="modclass_file.png")

    ss = sub.add_parser("sar-sea", help="Ships in SAR images: along-track interferometry puts a moving ship back on "
                                        "its wake, azimuth ghosts told from ships, and a smeared ship refocused")
    ss.add_argument("--part", choices=["ati", "ghosts", "refocus"], default="ati")
    ss.add_argument("--speed-kn", type=float, default=None, help="Ship speed (default 15 kn for ati, 14 kn for refocus)")
    ss.add_argument("--heading-deg", type=float, default=None, help="Heading from the track (default 60 for ati, 15 for refocus)")
    ss.add_argument("--baseline-m", type=float, default=5.0, help="ATI receive baseline")
    ss.add_argument("--no-clutter", action="store_true", help="Ghosts without sea clutter")
    ss.add_argument("--out", default=None, help="PNG (default sar_<part>.png)")

    sk = sub.add_parser("satcom-link", help="Satellite link through a transparent transponder: clear sky, rain "
                                            "(ITU-R P.618), and a jammer on the uplink")
    sk.add_argument("--dish-m", type=float, default=2.4)
    sk.add_argument("--power-w", type=float, default=10.0)
    sk.add_argument("--rate-mbps", type=float, default=2.0)
    sk.add_argument("--noise-temp-k", type=float, default=150.0, help="Ground terminal's system noise temperature")
    sk.add_argument("--need-db", type=float, default=4.5, help="Eb/N0 the modem needs")
    sk.add_argument("--rain-mm-h", type=float, default=40.0, help="Rain rate exceeded for 0.01 %% of the year")
    sk.add_argument("--availability", type=float, default=99.9, help="Percentage of the year the link must work in rain")
    sk.add_argument("--jammer-dbw", type=float, default=70.0, help="Jammer EIRP for the table")
    sk.add_argument("--out", default="satcom_link.png")

    so = sub.add_parser("satcom-locate", help="Find an uplink transmitter from the TDOA and FDOA between two "
                                              "satellites, and see what orbit errors do to the fix")
    so.add_argument("--emitter-km", type=_pair, default=(120.0, 80.0), help="Transmitter east,north of the area's centre")
    so.add_argument("--sigma-tdoa-us", type=float, default=0.5)
    so.add_argument("--sigma-fdoa-mhz", type=float, default=10.0, help="FDOA error in millihertz")
    so.add_argument("--hours", default="0", help="Comma-separated times of the measurements, hours")
    so.add_argument("--trials", type=int, default=300)
    so.add_argument("--seed", type=int, default=1)
    so.add_argument("--out", default="satcom_locate.png")

    en = sub.add_parser("engage-demo", help="An aircraft with a jammer against three search-and-track radars: "
                                            "fixed jamming policies against one learned by Q-learning")
    en.add_argument("--episodes", type=int, default=300, help="Training flights")
    en.add_argument("--seed", type=int, default=1)
    en.add_argument("--out", default="engage.png")
    en.add_argument("--acmi", default=None, help="Also write a Tacview recording (.acmi) of the learned policy's flight")

    ts = sub.add_parser("tacview-stream", help="Play an .acmi recording to Tacview live (Tacview: Recording > "
                                               "Real-Time Telemetry; needs Tacview Advanced or higher)")
    ts.add_argument("file", help="An .acmi text recording, such as the ones --acmi writes")
    ts.add_argument("--host", default="127.0.0.1", help="Address to listen on (0.0.0.0 for other computers; the "
                                                        "host does not check a password)")
    ts.add_argument("--port", type=int, default=42674)
    ts.add_argument("--speed", type=float, default=1.0, help="Playback speed (10 = ten times faster than real time)")
    ts.add_argument("--repeat", type=int, default=1, help="Serve this many connections, one after another")

    om = sub.add_parser("ops-mission", help="Run the mission on the invented coast six ways and print what each added thing bought")
    om.add_argument("--run", default=None, choices=["alone", "masked", "jammed", "cut", "sead", "protected"], help="Also print this run's log")
    om.add_argument("--seed", type=int, default=5)
    om.add_argument("--plays", type=int, default=0, metavar="N", help="Also play every run N times with different draws and print the mean and "
                                                                       "the range of how it ends (20 takes about two minutes)")
    om.add_argument("--acmi", default=None, help="Also write a Tacview recording (.acmi) of one run: the one --run names, or the protected one")

    wd = sub.add_parser("web-data", help="Rebuild the data files the live 3D demo loads (docs/demo/data): the scenes, "
                                         "and the chart's relief when given an elevation file")
    wd.add_argument("--out", default="docs/demo/data")
    wd.add_argument("--terrain", default=None, help="Elevation mosaic (.npz, as --fetch-terrain writes) to bake the relief "
                                                    "from. Without it only the scenes are rebuilt")
    wd.add_argument("--fetch-terrain", default=None, metavar="NPZ", help="First download the chart's elevation tiles into "
                                                                         "this file (about 15 MB, public, no account)")
    wd.add_argument("--detail", type=float, default=1.0, help="Pixel detail of the radar close-ups; below 1 is coarser and quicker (default 1)")
    wd.add_argument("--wide-topo", default=None, metavar="FILE", help="Also bake the wide sheet of the over-the-horizon scene from this global grid of "
                                                                      "heights (.npz with lat, lon, topo; or the NetCDF of Fatiando's earth-topography-10arcmin)")
    wd.add_argument("--wide-land", default=None, nargs="+", metavar="GEOJSON", help="Land polygons that keep the wide sheet's shores sharp (Natural Earth's ne_10m_land.geojson)")
    wd.add_argument("--plays", type=int, default=20, help="How many times each run of the mission is played for its averages; fewer is quicker, 0 leaves them out (default 20)")


def _save_acmi(rec, path) -> None:
    n = rec.save(path)
    print(f"Saved {path} ({n} frames over {rec.duration_s:.0f} s). Open it in Tacview, or play it live: "
          f"ew-toolbox tacview-stream {path}")


def _run_scene_command(args) -> None:
    if args.cmd == "ops-mission":
        from .ops import mission

        d = mission(seed=args.seed)
        print("One mission on an invented coast, run six ways (notional parameters). Four strikers and two escorts go in;")
        print("the batteries fire at what they lock, and the escorts fire at the batteries' radars.")
        print(f"  {'run':<30}{'warning':>10}{'over target':>13}{'come home':>11}{'batteries fired':>17}{'escorts fired':>15}  radars destroyed")
        for key in d["order"]:
            v = d["variants"][key]
            s = v["summary"]
            lost = ", ".join(u["name"] for u in d["units"] if u["id"] in s["kills"] and u["role"] == "battery") or "none"
            warning = "none" if s["warning_s"] is None else f"{s['warning_s'] / 60:.1f} min"
            print(f"  {v['label']:<30}{warning:>10}{s['arrived']:>8} of 4{s['home']:>6} of 6{s['sams']:>17}{s['missiles']:>15}  {lost}")
        if args.plays:
            from .ops import spread

            print(f"\nEach run played {args.plays} times with different draws: the mean, and the least and the most")
            print(f"  {'run':<30}{'over target':>20}{'come home':>20}{'batteries fired':>20}  plays losing a battery")
            cell = lambda x: f"{x['mean']:.1f} ({x['min']:.0f} to {x['max']:.0f})"                # noqa: E731
            for v in spread(seeds=args.plays).values():
                losses, plays = v["plays_with_battery_loss"], v["plays"]
                print(f"  {v['label']:<30}{cell(v['arrived']):>20}{cell(v['home']):>20}{cell(v['sams']):>20}"
                      f"  {losses}/{plays} ({losses / plays:.0%})")
        if args.run:
            print(f"\nLog of the run '{args.run}':")
            for e in d["variants"][args.run]["events"]:
                if e["kind"] not in ("link", "formation"):
                    print(f"  {int(e['t'] // 60):02d}:{int(e['t'] % 60):02d}  {e['text']}")
        if args.acmi:
            from .ops import play
            from .tacview.scenes import record_mission

            _save_acmi(record_mission(*play(run=args.run or "protected", seed=args.seed)), args.acmi)
        return
    if args.cmd == "web-data":
        from .web import STRAIT, fetch_terrain, write_scenes

        if args.fetch_terrain:
            print(f"Downloading elevation tiles into {args.fetch_terrain}...", flush=True)
            w, h = fetch_terrain(STRAIT, args.fetch_terrain, log=print)
            print(f"Saved {args.fetch_terrain} ({w} x {h} pixels)")
        terrain = args.terrain or args.fetch_terrain
        if terrain:
            meta = STRAIT.bake(terrain, args.out)
            print(f"Baked the relief: {meta['window']['w']} x {meta['window']['h']} cells, highest {meta['highest_m']} m, "
                  f"deepest {meta['deepest_m']} m")
        if args.wide_topo:
            from .web.wide import PACIFIC, read_land, read_topography

            meta = PACIFIC.bake(args.out, *read_topography(args.wide_topo), read_land(*args.wide_land) if args.wide_land else None)
            print(f"Baked the wide sheet: {meta['window']['w']} x {meta['window']['h']} cells, highest {meta['highest_m']} m, deepest {meta['deepest_m']} m")
        print("Running the scenes (about two and a half minutes; most of it is the mission's averages, which --plays shortens)...", flush=True)
        write_scenes(args.out, STRAIT, log=print, detail=args.detail, plays=args.plays)
        print(f"Saved the demo's data to {args.out}")
        return
    if args.cmd == "tacview-stream":
        from .tacview import serve

        with open(args.file, encoding="utf-8-sig") as f:
            text = f.read()
        try:
            sent = serve(text, args.host, args.port, args.speed, args.repeat)
        except KeyboardInterrupt:
            raise SystemExit("Stopped.") from None
        print(f"Sent {sent} frames.")
        return
    if args.cmd == "terrain-los":
        _run_terrain_los(args)
        return
    if args.cmd == "satcom-link":
        from .satcom import demos

        lines, figs, _ = demos.run_link(args.dish_m, args.power_w, args.rate_mbps, args.noise_temp_k, args.need_db,
                                        r001_mm_h=args.rain_mm_h, availability_pct=args.availability,
                                        jammer_dbw=args.jammer_dbw)
        key = "link"
    elif args.cmd == "satcom-locate":
        from .satcom import demos

        lines, figs, _ = demos.run_locate(args.emitter_km, args.sigma_tdoa_us, args.sigma_fdoa_mhz,
                                          tuple(float(x) for x in args.hours.split(",")), args.trials, args.seed)
        key = "locate"
    else:
        from .engage import demos

        lines, figs, run = demos.run_engage(args.episodes, args.seed, log=lambda m: print(m, flush=True))
        key = "engage"
        if args.acmi:
            from .tacview.scenes import record_engagement

            print("\n".join(lines))
            lines = []
            _save_acmi(record_engagement(run["engagement"], run["flights"]["learned"]), args.acmi)
    import matplotlib.pyplot as plt

    if lines:
        print("\n".join(lines))
    figs[key].savefig(args.out, dpi=130, bbox_inches="tight")
    plt.close(figs[key])
    print(f"Saved {args.out}")


def _run_sea_command(args) -> None:
    import matplotlib.pyplot as plt

    from .sea import demos

    if args.cmd == "sea-link":
        lines, figs, _ = demos.run_link(args.freq_mhz, args.h1_m, args.h2_m, args.max_km, args.wind, args.pol,
                                        args.duct_m, with_pe=not args.no_pe)
        key = "link"
    elif args.cmd == "sea-coverage":
        ducts = tuple(float(x) for x in args.ducts.split(",") if x.strip())
        lines, figs, _ = demos.run_coverage(args.freq_mhz, args.antenna_m, args.max_km, args.max_height_m, ducts)
        key = "coverage"
    else:
        lines, figs, _ = demos.run_fading(jitter_cm=args.jitter_cm, hours=args.hours, seed=args.seed)
        key = "fading"
    print("\n".join(lines))
    figs[key].savefig(args.out, dpi=130, bbox_inches="tight")
    plt.close(figs[key])
    print(f"Saved {args.out}")


def _run_df_command(args) -> None:
    import matplotlib.pyplot as plt

    from .df import demos

    f = args.freq_mhz * 1e6 if args.freq_mhz is not None else None
    if args.cmd == "df-file":
        lines, figs, _ = _df_file(args)
        key = "file"
    elif args.cmd == "df-spectra":
        lines, figs, _ = demos.run_spectra(f)
        key = "spectra"
    elif args.cmd == "df-accuracy":
        lines, figs, _ = demos.run_accuracy(f, trials=args.trials, samples=args.samples)
        key = "accuracy"
    elif args.cmd == "df-multipath":
        lines, figs, _ = demos.run_multipath(f)
        key = "multipath"
    else:
        lines, figs, _ = demos.run_fix(f, snr_at_1km_db=args.snr_1km_db, heading_deg=args.compass_deg)
        key = "fix"
    print("\n".join(lines))
    if key in figs:
        figs[key].savefig(args.out, dpi=130, bbox_inches="tight")
        plt.close(figs[key])
        print(f"Saved {args.out}")


def _df_file(args):
    import matplotlib.pyplot as plt
    import numpy as np

    from . import recordings
    from .df import arrays, estimate, files

    rec = None
    if sum(a is not None for a in (args.npy, args.rtl, args.file)) != 1:
        raise SystemExit("give exactly one of --npy, --rtl or --file")
    if args.file:
        rec = recordings.read(args.file, channels=args.channels or args.elements, fmt=args.fmt)
    if args.freq_mhz is None:
        if rec is None or not rec.center_freq:
            raise SystemExit("--freq-mhz is needed: the recording does not say its centre frequency")
        args.freq_mhz = rec.center_freq / 1e6
    f = args.freq_mhz * 1e6
    lam = arrays.C / f
    if args.array == "circle":
        radius = args.radius_m or arrays.uca_radius_for(f, args.elements)
        arr = arrays.uca(args.elements, radius, args.first_az_deg, clockwise=not args.counterclockwise)
    elif args.array == "line":
        arr = arrays.ula(args.elements, args.spacing_m or lam / 2)
    else:
        arr = arrays.adcock(args.spacing_m or 0.15 * lam)
    if rec is not None:
        x = rec.x
    else:
        x = files.load_npy(args.npy, arr.size) if args.npy else files.load_rtl_u8(args.rtl)
    if len(x) != arr.size:
        raise SystemExit(f"the recording has {len(x)} channels; the {arr.name} has {arr.size}")
    lines = [f"{arr.name} at {args.freq_mhz:g} MHz, {x.shape[1]} samples per channel"]
    if args.cal_npy or getattr(args, "cal_file", None):
        if args.cal_az_deg is None:
            raise SystemExit("calibration needs --cal-az-deg, the calibration source's bearing")
        cal = (files.load_npy(args.cal_npy, arr.size) if args.cal_npy else
               recordings.read(args.cal_file, channels=args.channels or args.elements, fmt=args.fmt).x)
        g = estimate.calibrate(cal, arr, f, np.radians(args.cal_az_deg))
        x = estimate.apply_calibration(x, g)
        lines.append("  calibrated: channel phases " + ", ".join(f"{np.degrees(np.angle(v)):+.1f}" for v in g) + " deg")
    figs = {}
    if args.method == "watson-watt":
        if args.array != "adcock":
            raise SystemExit("Watson-Watt needs --array adcock (channels N, E, S, W, sense)")
        lines.append(f"  Watson-Watt bearing {np.degrees(estimate.watson_watt(x)):.1f} deg")
        return lines, figs, None
    r = estimate.covariance(x)
    lines.append(f"  arrivals by MDL: {estimate.count_sources(r, x.shape[1])}")
    found, az, spec = estimate.bearing(x, arr, f, args.method, args.sources)
    lines.append(f"  {args.method} bearings: " + ", ".join(f"{np.degrees(b):.1f}" for b in found) + " deg")
    fig, ax = plt.subplots(figsize=(8, 4), facecolor="white", layout="constrained")
    ax.plot(np.degrees(az), 10 * np.log10(spec / spec.max()), color="#1f5fa8")
    for b in found:
        ax.axvline(np.degrees(b), color="#d2287a", ls="--", lw=1)
    ax.set_xlabel("bearing (deg from north)")
    ax.set_ylabel("spectrum (dB re peak)")
    ax.set_title(f"{args.method} spectrum", fontsize=10)
    ax.grid(alpha=0.3)
    figs["file"] = fig
    return lines, figs, None


def _run_sar_sea(args) -> None:
    import matplotlib.pyplot as plt

    from .sar import demos

    kw = {k: v for k, v in (("speed_kn", args.speed_kn), ("heading_deg", args.heading_deg)) if v is not None}
    if args.part == "ati":
        lines, figs, _ = demos.run_ati(baseline_m=args.baseline_m, **kw)
    elif args.part == "ghosts":
        lines, figs, _ = demos.run_ghosts(clutter=not args.no_clutter)
    else:
        lines, figs, _ = demos.run_refocus(**kw)
    out = args.out or f"sar_{args.part}.png"
    print("\n".join(lines))
    figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
    plt.close(figs[args.part])
    print(f"Saved {out}")


def _run_terrain_los(args) -> None:
    import matplotlib.pyplot as plt

    from . import terrain as tr
    from .satcom.link import fspl_db
    from .terrain.plots import plot_profile, plot_viewshed

    ter = tr.load_hgt(args.hgt) if args.hgt else tr.synthetic(seed=args.seed)
    site = args.site or ter.summit()
    vs = tr.viewshed(ter, site[0], site[1], args.h1_m, args.h2_m, args.freq_mhz, args.radius_km)
    to = args.to
    if to is None:                                  # a point 0.7 of the radius away that a ridge hides by 10 to 25 dB
        j = int(0.7 * len(vs.r_km))
        hidden = [k for k in range(len(vs.az_deg)) if not vs.visible[k, j] and 10.0 <= vs.loss_db[k, j] <= 25.0]
        k = hidden[len(hidden) // 2] if hidden else 55
        to = (float(vs.lat[k, j]), float(vs.lon[k, j]))
    los = tr.line_of_sight(ter, site[0], site[1], args.h1_m, float(to[0]), float(to[1]), args.h2_m, args.freq_mhz)
    d, brg = tr.distance_bearing(site[0], site[1], float(to[0]), float(to[1]))
    free = float(fspl_db(d * 1e3, args.freq_mhz * 1e6))
    print(f"Terrain: {ter.name}, heights {ter.z.min():.0f} to {ter.z.max():.0f} m")
    print(f"path {d:.1f} km on a bearing of {brg:.0f} deg, antennas {args.h1_m:g} m and {args.h2_m:g} m above ground, "
          f"{args.freq_mhz:g} MHz")
    print(f"line of sight: {'yes' if los.visible else 'no'}; the ray passes {abs(los.clearance_m):.0f} m "
          f"{'above' if los.clearance_m >= 0 else 'below'} the dominant ridge at {los.d_km[los.index]:.1f} km "
          f"({los.fresnel_fraction:+.2f} of the first Fresnel zone's radius, {los.fresnel_m[los.index]:.0f} m)")
    print(f"knife-edge loss {los.loss_db:.1f} dB (nu = {los.nu:.2f}) on top of {free:.1f} dB of free-space loss: "
          f"{free + los.loss_db:.1f} dB")
    print(f"over smooth ground these antennas would see each other out to {tr.radio_horizon_km(args.h1_m, args.h2_m):.1f} km")
    print(f"from the site, {vs.visible_fraction * 100:.0f} % of the ground within {args.radius_km:g} km is in view")
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), facecolor="white", gridspec_kw=dict(width_ratios=[1, 1.25]))
    plot_viewshed(ter, vs, ax=ax[0], path=(site, (float(to[0]), float(to[1]))))
    plot_profile(los, ax=ax[1])
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out}")


def _add_iq_scenario_args(p) -> None:
    p.add_argument("--scenario", help="Scenario JSON with IF offsets (overrides the random options)")
    p.add_argument("--n-emitters", type=int, default=6)
    p.add_argument("--modes", default="constant,jitter,stagger")
    p.add_argument("--duration-s", type=float, default=0.1, help="Waveform period (played cyclically)")
    p.add_argument("--fs", type=float, default=20e6, help="Sample rate (Hz)")
    p.add_argument("--seed", type=int, default=0)


_CHANNELS_HELP = ("Split the band into this many channels before detecting (a power of two, e.g. 8), so pulses "
                  "that overlap in time on different carriers are separated. 0 = one wideband channel")


def _add_iq_commands(sub) -> None:
    from .deinterleave.algorithms import METHODS
    from .iq.sdr import DEVICE_KINDS

    sim = sub.add_parser("iq-sim", help="Synthesize IQ, pass it through a simulated radio link, detect, deinterleave, score")
    _add_iq_scenario_args(sim)
    sim.add_argument("--snr-db", type=float, default=45.0, help="Noise relative to a full-scale tone")
    sim.add_argument("--cfo-hz", type=float, default=2.5e3)
    sim.add_argument("--method", choices=METHODS, default="sdif")
    sim.add_argument("--channels", type=int, default=0, help=_CHANNELS_HELP)
    sim.add_argument("--out-prefix", help="Save capture (.cf32), metadata (.json), PDWs (.csv) and a plot (.png)")

    hc = sub.add_parser("hw-check", help="What radio drivers and devices are installed and plugged in, and what to fix")
    hc.add_argument("--probe", action="store_true",
                    help="Open each radio found and listen for 10 ms (receive only)")
    hc.add_argument("--fc", type=float, default=915e6, help="Frequency to listen at with --probe, Hz")
    hc.add_argument("--dry-run", action="store_true",
                    help="Use stand-in drivers (a B210 and a Pluto) to rehearse with no radio attached")

    cap = sub.add_parser("iq-capture", help="Receive-only capture from a USRP (B205mini-i, B206mini-i, B210) or Pluto "
                                            "to SigMF, with its level, spectrum and (two channels) coherence")
    cap.add_argument("--device", choices=DEVICE_KINDS, required=True)
    cap.add_argument("--uhd-args", help='UHD device args, e.g. "serial=3456ABC"')
    cap.add_argument("--pluto-uri", default="ip:192.168.2.1")
    cap.add_argument("--fc", type=float, default=915e6, help="Centre frequency, Hz (default 915 MHz)")
    cap.add_argument("--fs", type=float, default=2e6, help="Sample rate, Hz (default 2 MHz)")
    cap.add_argument("--gain", type=float, help="Receive gain, dB (default 30)")
    cap.add_argument("--seconds", type=float, default=0.5)
    cap.add_argument("--channels", type=int, choices=[1, 2], default=1, help="2 on a B210: both receivers, coherent")
    cap.add_argument("--antenna", default="RX2", help="UHD receive port (default RX2)")
    cap.add_argument("--datatype", default="ci16_le", choices=["ci16_le", "cf32_le"])
    cap.add_argument("--out", default="capture", help="Base name: writes <out>.sigmf-data, .sigmf-meta and .png")
    cap.add_argument("--dry-run", action="store_true", help="Use a stand-in driver: rehearse with no radio attached")

    lb = sub.add_parser("iq-loopback", help="Cabled SDR loopback: play a generic scenario and capture it (30+ dB attenuator!)")
    _add_iq_scenario_args(lb)
    lb.add_argument("--tx-device", choices=DEVICE_KINDS, required=True)
    lb.add_argument("--rx-device", choices=DEVICE_KINDS, help="Default: same radio as --tx-device")
    lb.add_argument("--tx-uhd-args", help='UHD device args for the TX radio, e.g. "serial=3456ABC"')
    lb.add_argument("--rx-uhd-args", help="UHD device args for the RX radio")
    lb.add_argument("--tx-pluto-uri", default="ip:192.168.2.1")
    lb.add_argument("--rx-pluto-uri", help="Default: same as --tx-pluto-uri")
    lb.add_argument("--fc", type=float, default=2.45e9, help="Centre frequency (Hz); default 2.45 GHz")
    lb.add_argument("--tx-gain", type=float, help="UHD: gain dB (default 50). Pluto: attenuation <= 0 dB (default -30)")
    lb.add_argument("--rx-gain", type=float, help="Receive gain dB (default 30)")
    lb.add_argument("--rx-antenna", default="RX2", help="UHD receive port (default RX2)")
    lb.add_argument("--tx-antenna", default="TX/RX", help="UHD transmit port (default TX/RX)")
    lb.add_argument("--method", choices=METHODS, default="sdif")
    lb.add_argument("--channels", type=int, default=0, help=_CHANNELS_HELP)
    lb.add_argument("--out-prefix", default="loopback")
    lb.add_argument("--i-have-an-attenuator", action="store_true",
                    help="Confirm TX is cabled to RX through >= 30 dB of attenuation with no antenna attached")

    pr = sub.add_parser("iq-process", help="Re-run detection/deinterleaving on a saved capture (.sigmf-meta, or "
                                           ".cf32 with its .json)")
    pr.add_argument("--capture", required=True)
    pr.add_argument("--meta", help="The .json beside a .cf32 capture (a SigMF capture carries its own)")
    pr.add_argument("--method", choices=METHODS, default="sdif")
    pr.add_argument("--threshold-db", type=float, default=10.0)
    pr.add_argument("--channels", type=int, default=0, help=_CHANNELS_HELP)

    cz = sub.add_parser("iq-channelize-demo", help="Compare the wideband and the channelized pulse detector on dense "
                                                   "scenes (about 2 minutes)")
    cz.add_argument("--channels", type=int, default=8)
    cz.add_argument("--seeds", type=int, default=10, help="Random scenes per emitter count")
    cz.add_argument("--snr-db", type=float, default=45.0)
    cz.add_argument("--fs", type=float, default=20e6)
    cz.add_argument("--out", default="channelized.png")

    mb = sub.add_parser("iq-monobit-demo", help="Monobit receiver model: spurs, two-signal dynamic range, and its "
                                                "PDWs on dense scenes next to the other detectors (about 2 minutes)")
    mb.add_argument("--nfft", type=int, default=64, help="Frame length in samples")
    mb.add_argument("--snr-db", type=float, default=15.0, help="Noise below the stronger signal in the two-signal test")
    mb.add_argument("--seeds", type=int, default=5, help="Random scenes per emitter count (0 skips the scenes)")
    mb.add_argument("--frames", type=int, default=2000, help="Test frames per point in the two-signal and capacity tests")
    mb.add_argument("--fs", type=float, default=20e6)
    mb.add_argument("--out", default="monobit.png")

    wf = sub.add_parser("iq-waveform", help="Write a scenario's baseband waveform (.cf32) + truth for other tools")
    _add_iq_scenario_args(wf)
    wf.add_argument("--out-prefix", default="waveform")


def _add_deinterleave_commands(sub) -> None:
    from .deinterleave.algorithms import METHODS
    from .deinterleave.benchmark import SWEEPS
    from .deinterleave.scenario import PRI_MODES

    sim = sub.add_parser("pdw-sim", help="Generate a synthetic PDW stream with ground-truth labels")
    sim.add_argument("--scenario", help="Scenario JSON (overrides the random-scenario options)")
    sim.add_argument("--n-emitters", type=int, default=4)
    sim.add_argument("--modes", default="constant,jitter,stagger", help=f"comma list from {','.join(PRI_MODES)}")
    sim.add_argument("--jitter-frac", type=float, default=0.05)
    sim.add_argument("--duration-s", type=float, default=0.2)
    sim.add_argument("--miss-prob", type=float, default=0.0)
    sim.add_argument("--spurious-rate-hz", type=float, default=0.0)
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--out", default="pdws.csv")
    sim.add_argument("--save-scenario", help="Also write the scenario JSON here")

    de = sub.add_parser("deinterleave", help="Deinterleave a PDW CSV and optionally score it")
    de.add_argument("--in", dest="inp", required=True, help="PDW CSV (toa_s,freq_hz,pw_s,amp_db[,label])")
    de.add_argument("--method", choices=METHODS, default="sdif")
    de.add_argument("--presort", action="store_true", help="Cluster by frequency/PW first")
    de.add_argument("--scenario", help="Scenario JSON; with labels in the CSV, prints a score")
    de.add_argument("--out", help="Write the PDWs with predicted labels to this CSV")
    de.add_argument("--plot", help="Write a PDW plot coloured by predicted cluster")

    st = sub.add_parser("stream-deinterleave", help="Streaming deinterleaver with bearing tracking "
                                                    "(demo scene unless --in is given)")
    st.add_argument("--in", dest="inp", help="PDW CSV, ideally with an aoa_deg column; omit for the built-in scene")
    st.add_argument("--aoa-mode", choices=["kalman", "circular", "naive", "none"], default="kalman")
    st.add_argument("--split", choices=["pri", "gmm", "none"], default="pri",
                    help="Check for merged emitters after streaming: by PRI, by Gaussian mixture + BIC, or not at all")
    st.add_argument("--compare", action="store_true", help="Print the ablation table (needs truth labels)")
    st.add_argument("--seed", type=int, default=21, help="Seed of the built-in scene")
    st.add_argument("--out", help="Write the PDWs with predicted labels to this CSV")
    st.add_argument("--plot", help="Write the bearing/frequency plot coloured by intercept")
    st.add_argument("--trackers-plot", help="Built-in scene only: write the bearing-tracker comparison figure")
    st.add_argument("--gif", help="Write an animation of the pulses being sorted as they arrive")

    er = sub.add_parser("elint-report", help="Emitter report: PRI type, scan and parameters per emitter "
                                             "(demo scene unless --in is given)")
    er.add_argument("--in", dest="inp", help="PDW CSV; omit for the built-in scene with every PRI type")
    er.add_argument("--seed", type=int, default=5, help="Seed of the built-in scene")
    er.add_argument("--plot", help="Write the PRI-signature figure")

    bm = sub.add_parser("benchmark", help="Run the reproducible deinterleaving benchmark")
    bm.add_argument("--sweep", choices=[*SWEEPS, "all"], default="all")
    bm.add_argument("--trials", type=int, default=10)
    bm.add_argument("--methods", default=",".join(METHODS))
    bm.add_argument("--out-dir", default="benchmark_results")

    pp = sub.add_parser("plot-pdw", help="Plot a PDW CSV plus difference histograms and PRI transform")
    pp.add_argument("--in", dest="inp", required=True)
    pp.add_argument("--out-prefix", default="pdw")
    pp.add_argument("--levels", type=int, default=4)


def _common(p: argparse.ArgumentParser):
    p.add_argument("--jammer-eirp-dbw", type=float, required=True)
    p.add_argument("--radar-eirp-dbw", type=float, required=True)
    p.add_argument("--target-rcs-m2", type=float, required=True)
    p.add_argument("--frequency-hz", type=float, required=True)
    p.add_argument("--jr-range-m", type=float, required=True)


def _file_backend() -> None:
    """Draw to files only: the commands save figures and never open a window.

    Without this, matplotlib picks a window backend on a desktop (Tk on Windows), which fails on a Python
    installed without Tcl/Tk. A backend chosen with the MPLBACKEND environment variable is kept, and so
    is the backend of an IPython console (Spyder, Jupyter), where ``main()`` may be called by hand and
    switching would stop the console's own plots.
    """
    import os
    import sys

    ipython = sys.modules.get("IPython")
    if ipython is not None and getattr(ipython, "get_ipython", lambda: None)() is not None:
        return
    if not os.environ.get("MPLBACKEND"):
        import matplotlib

        matplotlib.use("Agg")


def main() -> None:
    args = build_parser().parse_args()
    _file_backend()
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

    elif args.cmd in ("pdw-sim", "deinterleave", "stream-deinterleave", "elint-report", "benchmark", "plot-pdw"):
        _run_deinterleave_command(args)

    elif args.cmd in ("iq-sim", "iq-loopback", "iq-process", "iq-waveform", "hw-check", "iq-capture"):
        _run_iq_command(args)
    elif args.cmd == "iq-channelize-demo":
        import numpy as np

        from .iq import random_iq_scenario, run_pipeline, simulate_channel, synthesize
        from .iq.plots import find_overlap, plot_channelized

        summary, shown = {}, None
        print(f"{'emitters':>8} {'overlapped':>10} | {'wideband: Pd':>12} {'false':>6} {'ARI':>6} | "
              f"{'channelized: Pd':>15} {'false':>6} {'ARI':>6}")
        for n_em in (4, 8, 11):
            rows = []
            for seed in range(1, args.seeds + 1):
                wave = synthesize(random_iq_scenario(n_em, fs=args.fs, seed=seed), args.fs)
                rx = simulate_channel(wave.iq, args.fs, wave.iq.size, snr_db=args.snr_db, seed=seed)
                tr = wave.truth
                end = tr.toa + tr.pw
                over = np.zeros(len(tr), bool)
                over[1:] |= tr.toa[1:] < np.maximum.accumulate(end)[:-1]
                over[:-1] |= end[:-1] > tr.toa[1:]
                r = [run_pipeline(wave, rx, args.fs, channels=c) for c in (0, args.channels)]
                rows.append([over.mean()] + [v for q in r for v in (q.alignment.pd, q.alignment.false_frac, q.score.ari)])
                if shown is None and n_em == 8 and find_overlap(tr) is not None:
                    shown = (rx, find_overlap(tr), tr)
            m = np.mean(rows, axis=0)
            summary[f"{n_em} emitters"] = (m[1], m[4])
            print(f"{n_em:8d} {m[0] * 100:9.1f}% | {m[1] * 100:11.1f}% {m[2] * 100:5.1f}% {m[3]:6.3f} | "
                  f"{m[4] * 100:14.1f}% {m[5] * 100:5.1f}% {m[6]:6.3f}")
        if shown is not None:
            from .iq.channelized import ChannelizerConfig

            fig = plot_channelized(shown[0], args.fs, shown[1], shown[2], 0.0, summary,
                                   ChannelizerConfig(n_channels=args.channels))
            fig.savefig(args.out, dpi=130)
            print(f"Saved {args.out}")

    elif args.cmd == "iq-monobit-demo":
        _run_monobit_demo(args)

    elif args.cmd in ("hf-maps", "iono-link", "hf-link", "hf-path", "hf-fit", "hf-area", "hf-noise"):
        _run_maps_command(args)

    elif args.cmd.startswith("hf-"):
        _run_hf_command(args)

    elif args.cmd.startswith("geo-"):
        _run_geoloc_command(args)

    elif args.cmd.startswith("sea-"):
        _run_sea_command(args)

    elif args.cmd == "sar-sea":
        _run_sar_sea(args)

    elif args.cmd.startswith("df-"):
        _run_df_command(args)

    elif args.cmd == "array":
        import matplotlib.pyplot as plt

        from .array import demos as array_demos

        lines, figs, _ = getattr(array_demos, f"run_{args.part}")()
        out = args.out or f"array_{args.part}.png"
        print("\n".join(lines))
        figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
        plt.close(figs[args.part])
        print(f"Saved {out}")

    elif args.cmd == "isar":
        import matplotlib.pyplot as plt

        from .isar import demos as isar_demos

        if args.part == "windows":
            lines, figs, _ = isar_demos.run_windows(window_s=args.window_s)
        else:
            lines, figs, _ = isar_demos.run_rotor(rpm=args.rpm)
        out = args.out or f"isar_{args.part}.png"
        print("\n".join(lines))
        figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
        plt.close(figs[args.part])
        print(f"Saved {out}")

    elif args.cmd == "a2g":
        import matplotlib.pyplot as plt

        from .a2g import demos as a2g_demos

        lines, figs, _ = getattr(a2g_demos, f"run_{args.part}")()
        out = args.out or f"a2g_{args.part}.png"
        print("\n".join(lines))
        figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
        plt.close(figs[args.part])
        print(f"Saved {out}")

    elif args.cmd == "cfar":
        import matplotlib.pyplot as plt

        from .cfar import demos as cfar_demos

        lines, figs, _ = getattr(cfar_demos, f"run_{args.part}")()
        out = args.out or f"cfar_{args.part}.png"
        print("\n".join(lines))
        figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
        plt.close(figs[args.part])
        print(f"Saved {out}")

    elif args.cmd == "modclass":
        import matplotlib.pyplot as plt

        from .modclass import demos as mc_demos

        lines, figs, _ = mc_demos.run_classify(args.symbols, args.snr_db)
        print("\n".join(lines))
        figs["modclass"].savefig(args.out, dpi=130, bbox_inches="tight")
        plt.close(figs["modclass"])
        print(f"Saved {args.out}")

    elif args.cmd == "stap":
        import matplotlib.pyplot as plt

        from .stap import demos as stap_demos

        lines, figs, _ = getattr(stap_demos, f"run_{args.part}")()
        out = args.out or f"stap_{args.part}.png"
        print("\n".join(lines))
        figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
        plt.close(figs[args.part])
        print(f"Saved {out}")

    elif args.cmd == "sar-waves":
        import matplotlib.pyplot as plt

        from .sar import demos as sar_demos

        lines, figs, _ = getattr(sar_demos, f"run_waves_{args.part}")()
        out = args.out or f"sar_waves_{args.part}.png"
        print("\n".join(lines))
        figs[args.part].savefig(out, dpi=130, bbox_inches="tight")
        plt.close(figs[args.part])
        print(f"Saved {out}")

    elif args.cmd == "sar-rfi-detect":
        import tempfile

        import numpy as np

        from .sar import products as sp

        paths = list(args.products)
        if args.demo:
            work = tempfile.mkdtemp(prefix="sar-rfi-demo-")
            paths = [str(p) for p in sp.synthetic_safe(work)]
            print(f"demo: two synthetic products in {work}, emitter at 50.0000, -100.0000")
            args.decimate = min(args.decimate, 2)
        if not paths:
            raise SystemExit("give one or more products (or --demo)")
        prods = [sp.read_product(pth, args.pol, args.decimate) for pth in paths]
        found = [sp.find_stripes(p, threshold_db=args.threshold_db) for p in prods]
        print("\n".join(sp.lines(prods, found)))
        located, picks = None, None
        usable = [(p, f[0]) for p, f in zip(prods, found) if f[0]]
        if len(usable) >= 2:
            sel = args.pick or [0] * len(usable)
            if len(sel) != len(usable):
                raise SystemExit(f"--pick needs one stripe number for each of the {len(usable)} products with stripes")
            picks = [st[k] for (_, st), k in zip(usable, sel)]
            located = sp.cross(picks)
            lat, lon, cov, ang = located
            ax = np.sqrt(np.linalg.eigvalsh(cov))
            print(f"stripes cross at {ang:.0f} deg: {lat:.4f}, {lon:.4f}; 1-sigma ellipse {ax[1] / 1e3:.1f} x "
                  f"{ax[0] / 1e3:.1f} km (from the stripes' widths)")
            if ang < 10:
                print("  the lines are nearly parallel: use products from opposite pass directions")
        sp.plot([p for p, _ in usable] if located else prods, [(st, None) for _, st in usable] if located else found,
                located, picks).savefig(args.out, dpi=120, bbox_inches="tight")
        print(f"Saved {args.out}")

    elif args.cmd == "sar-rfi":
        from .sar import rfi

        kw = dict(rfi.RADAR) if args.kind == "radar" else {}
        if args.erp_w is not None:
            kw["erp_w"] = args.erp_w
        sc = rfi.run(emitter=rfi.Emitter(**kw), lat_deg=args.lat, passes_each=args.passes_each, seed=args.seed)
        print("\n".join(rfi.summary_lines(sc)))
        rfi.plot(sc).savefig(args.out, dpi=130, bbox_inches="tight")
        print(f"Saved {args.out}")

    elif args.cmd == "sar-hrws":
        import numpy as np

        from .sar import hrws

        radar = hrws.Hrws(channels=args.channels, sub_m=args.sub_m, tx_m=args.sub_m)
        err = None
        if args.phase_err_deg > 0:
            err = np.radians(args.phase_err_deg) * np.random.default_rng(args.seed).standard_normal(args.channels)
        lk = hrws.look(radar, args.prf, phase_err_rad=err)
        print("\n".join(hrws.summary_lines(radar, args.prf)))
        print(f"  a target's first ghosts: {lk.ghost_single_db:.1f} dB with one channel; after reconstruction the "
              f"worst left at those places is {lk.ghost_multi_db:.1f} dB, and the next ghosts out "
              f"({radar.channels * radar.ghost_offset_m(args.prf) / 1e3:.1f} km) are {lk.ghost_far_db:.1f} dB")
        hrws.plot(radar, lk).savefig(args.out, dpi=130, bbox_inches="tight")
        print(f"Saved {args.out}")

    elif args.cmd == "iq-info":
        from . import recordings

        rec = recordings.read(args.file, fmt=args.fmt, channels=args.channels, sample_rate=args.fs)
        if args.fs and not rec.sample_rate:
            rec.sample_rate = args.fs
        print(rec.describe())
        for a in rec.annotations[:10]:
            print("  annotation:", {k: v for k, v in a.items() if k.startswith("core:")})

    elif args.cmd == "iq-make":
        import numpy as np

        from . import recordings

        if args.kind == "signal":
            from .modclass import blind

            x = blind.waveform(args.signal, args.symbols, 8, 0.35, args.esn0_db, 0.0, rng=1)
            x = blind._resample(x, args.sps / 8)
            x = x * np.exp(2j * np.pi * args.offset * np.arange(len(x)))
            x = 0.25 * x / np.sqrt(np.mean(np.abs(x) ** 2))
            desc = (f"ew_toolbox test: {args.signal}, {args.sps} samples a symbol, Es/N0 {args.esn0_db} dB, "
                    f"carrier offset {args.offset} cycles a sample")
        else:
            from .df import arrays, simulate

            f = args.freq_mhz * 1e6
            arr = arrays.uca(args.elements, arrays.uca_radius_for(f, args.elements))
            x = simulate.snapshots(arr, f, [simulate.Source(a, 15.0) for a in args.az_deg], int(args.symbols), seed=1)
            x = 0.05 * x
            desc = f"ew_toolbox test: {arr.name}, sources at {args.az_deg} deg, 15 dB per element"
        d, m = recordings.write_sigmf(args.out, x, args.fs, args.freq_mhz * 1e6, args.datatype, desc)
        print(f"wrote {d} and {m}: {desc}")

    elif args.cmd == "modclass-file":
        import matplotlib.pyplot as plt
        import numpy as np

        from . import recordings
        from .modclass import blind

        rec = recordings.read(args.file, fmt=args.fmt, samples=args.samples, offset=args.start)
        fs = rec.sample_rate or args.fs
        a = blind.analyse(rec.x[args.channel], rolloff=args.rolloff)
        print(rec.describe())
        rate = f"{a.symbol_rate * fs / 1e3:.3f} kBd" if fs else f"{a.symbol_rate:.5f} symbols a sample"
        off = f"{a.carrier_offset * fs / 1e3:+.3f} kHz" if fs else f"{a.carrier_offset:+.5f} cycles a sample"
        print(f"  carrier offset {off}, symbol rate {rate} ({1 / a.symbol_rate:.3f} samples a symbol)")
        print(f"  Es/N0 about {a.esn0_db:.1f} dB; residual offset {a.residual_offset:+.5f} cycles a symbol removed")
        print(f"  |C40| {abs(a.cumulants['c40']):.3f}, C42 {a.cumulants['c42']:.3f}: {a.label}")
        fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
        s = a.symbols / np.sqrt(np.mean(np.abs(a.symbols) ** 2))
        ax.plot(s.real, s.imag, ".", ms=2, alpha=0.5)
        ax.set_aspect("equal")
        ax.set_title(f"Recovered symbols: {a.label}", fontsize=10)
        fig.savefig(args.out, dpi=130)
        plt.close(fig)
        print(f"Saved {args.out}")

    elif args.cmd == "lpi":
        import matplotlib.pyplot as plt

        from .lpi import demos as lpi_demos

        lines, figs, _ = lpi_demos.run_intercept(args.snr_db)
        lines += lpi_demos.run_budget(plots=False)[0]
        print("\n".join(lines))
        figs["lpi"].savefig(args.out, dpi=130, bbox_inches="tight")
        plt.close(figs["lpi"])
        print(f"Saved {args.out}")

    elif args.cmd in ("drfm-spurs", "isrj"):
        import matplotlib.pyplot as plt

        from .drfm import demos as drfm_demos

        if args.cmd == "drfm-spurs":
            lines, figs, _ = drfm_demos.run_spurs()
        else:
            lines, figs, _ = drfm_demos.run_isrj(args.period_us, args.width_us, args.repeats, js_db=args.js_db)
        print("\n".join(lines))
        fig = next(iter(figs.values()))
        fig.savefig(args.out, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {args.out}")

    elif args.cmd in ("terrain-los", "satcom-link", "satcom-locate", "engage-demo", "tacview-stream", "web-data", "ops-mission"):
        _run_scene_command(args)

    elif args.cmd == "search-demo":
        from . import search as ws
        from .search.plots import plot_search

        truth, lockouts = None, []
        for spec in args.lockout:
            parts = spec.split(":")
            if len(parts) not in (2, 3) or (len(parts) == 3 and parts[2] not in ("discard", "deprioritize")):
                raise SystemExit(f"--lockout {spec!r}: expected F1:F2 or F1:F2:discard|deprioritize, in kHz")
            f1, f2 = sorted((float(parts[0]) * 1e3, float(parts[1]) * 1e3))
            lockouts.append(ws.Lockout(f1, f2, parts[2] if len(parts) == 3 else "discard", "--lockout"))
        if args.inp:
            fs, seconds = args.fs, args.seconds
            if seconds * fs > args.max_samples:
                seconds = args.max_samples / fs
                print(f"Reading {seconds:.2f} s, not {args.seconds:g} s: --max-samples is {args.max_samples:.3g}")
            x = ws.load_iq(args.inp, args.fmt, fs, seconds, args.start)
        else:
            x, fs, truth = ws.demo_scene(args.seed)
            if not lockouts:
                lockouts = [ws.Lockout(-222e3, -218e3, "discard", "known CW beacon"),
                            ws.Lockout(-90e3, -10e3, "deprioritize", "data bursts, low interest")]
            if args.write_iq:
                x.astype("complex64").tofile(args.write_iq)
                print(f"Saved {args.write_iq} ({fs / 1e6:g} MS/s, cf32)")
        cfg = ws.SearchConfig(threshold_db=args.threshold_db, n_channels=args.channels)
        try:
            res = ws.run_search(x, fs, cfg, lockouts)
        except ValueError as exc:                                # e.g. a recording shorter than 40 FFT frames
            raise SystemExit(f"search-demo: {exc}") from exc
        print(f"{len(x) / fs:.2f} s at {fs / 1e6:g} MS/s")
        print("\n".join(ws.report_lines(res, truth)))
        span = len(x) / fs
        if args.inp and any(e.f1 <= 0 <= e.f2 and e.t2 - e.t1 > 0.9 * span for e in res.events):
            print("Note: an event sits at the centre frequency for the whole recording. That is usually the "
                  "receiver's own DC spike; add --lockout=-2:2 to ignore it.")
        plot_search(res, truth, lockouts, threshold_db=args.threshold_db).savefig(args.out, dpi=130)
        print(f"Saved {args.out}")
        if args.gif:
            from .search.plots import animate_search

            n = animate_search(res, args.gif, truth, args.threshold_db, frame_s=span / 80.0)
            print(f"Saved {args.gif} ({n} frames)")

    elif args.cmd == "search-sensitivity":
        from . import search as ws
        from .search.pipeline import detection_curve, noise_only_check
        from .search.plots import plot_sensitivity

        snr = list(range(0, 15))
        thr = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        curves = {}
        for label, mb in (("3 bins or more (default)", 3), ("1 bin or more", 1)):
            curves[label] = detection_curve(snr, args.trials, config=ws.SearchConfig(min_bins=mb), seed=args.seed)
            print(f"{label:<26}" + " ".join(f"{100 * v:4.0f}" for v in curves[label]))
        print(f"{'C/N in one RBW, dB':<26}" + " ".join(f"{v:4d}" for v in snr))
        runs = [noise_only_check(6.0, seed=k, thresholds_db=thr) for k in range(max(1, round(args.noise_s / 6)))]
        pfa = [float(sum(r["exceedance"][i] for r in runs) / len(runs)) for i in range(len(thr))]
        looks = sum(r["bins_tested"] for r in runs)
        print("false alarms per bin: " + ", ".join(f"{t:g} dB {p:.2e}" for t, p in zip(thr, pfa)))
        print(f"false events in {6 * len(runs)} s of noise: {sum(r['false_events'] for r in runs)} ({looks:.3g} bin-looks)")
        plot_sensitivity(snr, curves, thr, pfa, bins_tested=looks).savefig(args.out, dpi=130)
        print(f"Saved {args.out}")

    elif args.cmd == "esm-chain":
        from .esm import demo_scene, report_lines, run_chain
        from .esm.plots import plot_chain

        if args.calibrate:
            from .esm import calibration_scene
            from .esm.plots import plot_calibration

            sc = calibration_scene(args.seed, args.duration_s, args.sigma_toa_ns, args.sigma_clock_ns,
                                   survey_sigma_m=args.survey_m)
            streams = sc.generate()
            before = run_chain(sc, args.method, streams=streams)
            after = run_chain(sc, args.method, streams=streams, calibrate=True)
            print("Clock offsets unknown:")
            print("\n".join(report_lines(before)))
            print("\nAfter calibration:")
            print("\n".join(report_lines(after)[2:]))
            plot_calibration(before, after).savefig(args.out, dpi=130)
            print(f"Saved {args.out}")
            return
        res = run_chain(demo_scene(args.seed, args.duration_s, args.sigma_toa_ns, args.sigma_clock_ns), args.method)
        print("\n".join(report_lines(res)))
        plot_chain(res).savefig(args.out, dpi=130)
        print(f"Saved {args.out}")

    elif args.cmd == "scan-locate":
        from .esm.plots import plot_scanloc
        from .esm.scanloc import demo_scene, report_lines, run_scanloc

        if args.no_tdoa and args.receivers < 3:
            raise SystemExit("scan timing alone needs three receivers: add --receivers 3")
        sc = demo_scene(args.seed, args.receivers, args.duration_s, args.sigma_clock_ns, args.ripple, args.level_db,
                        args.moving)
        res = run_scanloc(sc, clockwise={"cw": True, "ccw": False, "unknown": None}[args.sense],
                          use_tdoa=not args.no_tdoa, assumed_ripple=args.assume_ripple)
        print("\n".join(report_lines(res)))
        if res.fixes:
            plot_scanloc(res).savefig(args.out, dpi=130)
            print(f"Saved {args.out}")
            if args.gif:
                from .esm.plots import animate_scanloc

                n = animate_scanloc(res, args.gif)
                print(f"Saved {args.gif} ({n} frames)")
            if args.acmi:
                from .tacview.scenes import record_scan

                _save_acmi(record_scan(sc, res.fixes), args.acmi)


def _run_monobit_demo(args) -> None:
    import numpy as np

    from .iq import random_iq_scenario, run_pipeline, simulate_channel, synthesize
    from .iq.align import overlapped, truth_hits
    from .iq.monobit import PRESETS, MonobitConfig, capacity_test, tone_spurs, two_signal_test
    from .iq.plots import PRESET_STYLE, plot_monobit

    n = args.nfft
    print(f"One tone, no noise, {n}-point frames: strongest other responses (dB below the tone); theory 9.54 and 13.98")
    for label, cfg in (("1-bit converter, exact transform", MonobitConfig(nfft=n, adc_bits=1, kernel="exact")),
                       ("no quantization, 4-point kernel", MonobitConfig(nfft=n, adc_bits=0, kernel="monobit")),
                       ("1-bit converter, 4-point kernel", MonobitConfig(nfft=n, adc_bits=1, kernel="monobit")),
                       ("2-bit converter, 4-point kernel", MonobitConfig(nfft=n, adc_bits=2, kernel="monobit")),
                       ("2-bit converter, 8-point kernel", MonobitConfig(nfft=n, adc_bits=2, kernel="tribit"))):
        _, lev = tone_spurs(cfg, 3)
        print(f"  {label:<34} " + "  ".join(f"{-v:5.2f}" for v in lev[1:4]))
    ratios = np.arange(0.0, 21.0, 2.0)
    print(f"\nTwo signals, noise {args.snr_db:g} dB below the stronger: both are the two strongest bins (%), by how much "
          "weaker the second is (dB)")
    print(f"  {'':<42}" + "".join(f"{r:5.0f}" for r in ratios))
    for name in PRESETS:
        p = two_signal_test(MonobitConfig.preset(name, nfft=n), ratios, args.snr_db, args.frames)
        print(f"  {PRESET_STYLE[name][2]:<42}" + "".join(f"{100 * v:5.0f}" for v in p))
    counts = (1, 2, 3, 4, 6, 8)
    print("\nEqual signals: all of them among the strongest bins (%), by how many are present")
    print(f"  {'':<42}" + "".join(f"{c:5d}" for c in counts))
    for name in PRESETS:
        p = capacity_test(MonobitConfig.preset(name, nfft=n), counts, args.snr_db, args.frames)
        print(f"  {PRESET_STYLE[name][2]:<42}" + "".join(f"{100 * v:5.0f}" for v in p))
    if args.seeds > 0:
        scene = dict(pw_range_s=(8e-6, 40e-6), pri_range_s=(300e-6, 3e-3))
        print(f"\nPulses of 8 to 40 us at {args.fs / 1e6:g} MS/s ({n / args.fs * 1e6:.1f} us frames), {args.seeds} scenes per row: "
              "share of true pulses found, of those that stand alone, of those that overlap another; share of PDWs that "
              "match no true pulse")
        print(f"  {'emitters':>8} {'overlap':>8}  {'receiver':<42} {'found':>6} {'alone':>6} {'overlap':>8} {'unmatched':>10} {'TOA ns':>7}")
        for n_em in (4, 8, 11):
            rows: dict = {}
            share = []
            for seed in range(1, args.seeds + 1):
                wave = synthesize(random_iq_scenario(n_em, fs=args.fs, seed=seed, **scene), args.fs)
                rx = simulate_channel(wave.iq, args.fs, wave.iq.size, snr_db=45.0, seed=seed)
                over = overlapped(wave.truth)
                share.append(over.mean())
                runs = [("wideband energy detector", dict()), ("channelized, 8 channels", dict(channels=8))]
                runs += [(PRESET_STYLE[k][2], dict(monobit=MonobitConfig.preset(k, nfft=n))) for k in PRESETS]
                for label, kw in runs:
                    r = run_pipeline(wave, rx, args.fs, **kw)
                    a = r.alignment
                    hit = truth_hits(r.pdws, wave.truth, wave.period_s, a.offset_s)
                    rows.setdefault(label, []).append([a.pd, hit[~over].mean(), hit[over].mean() if over.any() else np.nan,
                                                       a.false_frac, a.toa_err_ns_median])
            for label, v in rows.items():
                m = np.nanmean(v, axis=0)
                print(f"  {n_em:8d} {100 * np.mean(share):7.0f}%  {label:<42} {100 * m[0]:5.1f}% {100 * m[1]:5.1f}% {100 * m[2]:7.1f}% "
                      f"{100 * m[3]:9.1f}% {m[4]:7.0f}")
    fig, dr = plot_monobit(n, args.snr_db, args.frames, args.fs)
    print("\nInstantaneous dynamic range (second signal still found 90 % of the time): "
          + ", ".join(f"{k} {v:.1f} dB" for k, v in dr.items()))
    fig.savefig(args.out, dpi=130)
    print(f"Saved {args.out}")


def _run_hf_antenna(args) -> None:
    from .hf.antennas import as_ground, azimuth_beamwidth_deg, kit, summarize
    from .hf.skywave import animate_patterns, plot_patterns

    names = [n.strip() for n in args.antennas.split(",") if n.strip()]
    grounds = [g.strip() for g in args.grounds.split(",") if g.strip()]
    ants = {n: kit(n, args.design_mhz) for n in names}
    print(f"{args.freq:g} MHz (lengths cut for {args.design_mhz:g} MHz)")
    print(f"{'antenna':<15} {'ground':<8} {'peak dBi':>8} {'at deg':>7} {'3 dB span deg':>14} {'at 5 deg':>9} "
          f"{'ground loss':>11} {'az beam deg':>11}")
    for n, ant in ants.items():
        for g in grounds:
            s = summarize(ant, args.freq, g)
            bw = azimuth_beamwidth_deg(ant, args.freq, g, max(s.takeoff_deg, 3.0))
            print(f"{n:<15} {g:<8} {round(s.peak_dbi, 1) + 0.0:8.1f} {s.takeoff_deg:7.1f} {s.low_deg:6.1f}-{s.high_deg:<7.1f} "
                  f"{round(s.gain_at_5_deg, 1) + 0.0:9.1f} {round(s.ground_loss_db, 1) + 0.0:11.1f} {bw:11.1f}")
    for g in grounds:
        gr = as_ground(g)
        if not gr.perfect:
            print(f"{g}: vertical polarization cancels below about {gr.brewster_deg(args.freq):.1f} deg elevation")
    plot_patterns(ants, args.freq, grounds).savefig(args.out, dpi=130)
    print(f"Saved {args.out}")
    if args.gif:
        n = animate_patterns(ants, args.freq, args.gif)
        print(f"Saved {args.gif} ({n} frames)")


def _noise_site(args, hour_lon=None):
    """(site, month, site_dt_h) for the skywave commands' --noise-at; hours are local at ``hour_lon`` if given."""
    from datetime import date, timedelta

    if not getattr(args, "noise_at", None):
        return None, None, 0.0
    site = tuple(float(v) for v in args.noise_at.split(","))
    if getattr(args, "maps_at", None):
        t = _utc_time(args.maps_time)
        month = t.month
        if hour_lon is None:                       # one moment: the receiver's local time at --maps-time
            return site, month, ((t.hour + t.minute / 60.0 + site[1] / 15.0) - args.hour) % 24.0
        return site, month, (site[1] - hour_lon) / 15.0
    month = (date(2001, 1, 1) + timedelta(days=int(args.day) - 1)).month
    return site, month, 0.0


def _run_hf_detect(args, iono) -> None:
    import numpy as np

    from .hf.antennas import kit
    from .hf.hfswr import aircraft_rcs_m2
    from .hf.skywave import Conditions, animate_detection, budget_lines, compare, detection_span, plot_detection

    site, month, dt = _noise_site(args)
    cond = Conditions.at(iono, args.hour, args.lat, args.day, ssn=args.ssn, noise_env=args.noise_env, site=site,
                         month=month, site_dt_h=dt)
    if args.rcs_m2 is not None:
        rcs, what = args.rcs_m2, f"{args.rcs_m2:g} m^2 target"
    else:
        def rcs(f):
            return aircraft_rcs_m2(f, args.wingspan_m)
        what = f"aircraft, {args.wingspan_m:g} m wingspan ({rcs(15.0):.0f} m^2 at 15 MHz)"
    rx = kit(args.rx, args.design_mhz)
    main_label = f"{args.tx} by the sea" if args.tx_ground == "sea" else f"{args.tx} on {args.tx_ground} ground"
    cases = [(main_label, kit(args.tx, args.design_mhz), args.tx_ground)]
    if not args.no_compare:
        for label, name, ground in (("dipole on wet ground", "dipole", "wet"),
                                    ("monopole-array on dry ground", "monopole-array", "dry"),
                                    ("monopole-array by the sea", "monopole-array", "sea"),
                                    ("lpda-array by the sea", "lpda-array", "sea"),
                                    ("curtain-pair on wet ground", "curtain-pair", "wet")):
            if (name, ground) != (args.tx, args.tx_ground):
                cases.append((label, kit(name, args.design_mhz), ground))
    freqs = np.arange(args.fmin, args.fmax + 1e-9, args.fstep)
    kw = dict(p_avg_w=args.power_kw * 1e3, cit_s=args.cit_s, bandwidth_hz=args.bandwidth_khz * 1e3,
              loss_db=args.loss_db)
    print(f"{args.hour:04.1f} h local, latitude {args.lat:g}, day {args.day}: sun {cond.chi_deg:.0f} deg from the zenith, "
          f"sunspot number {args.ssn:g}")
    print(f"{args.power_kw:g} kW average, {args.cit_s:g} s integration, {what}; receive: {args.rx} on {args.rx_ground} ground")
    print(f"Scanning {freqs.size} frequencies for {len(cases)} transmit antenna{'s' if len(cases) > 1 else ''} "
          "(about half a minute at the default step)...", flush=True)
    scans = compare(cases, rx, cond, rcs, freqs, args.rx_ground, **kw)
    scan = scans[0]
    top, fbest = scan.best()
    j = int(np.argmin(np.abs(scan.range_km - args.range_km)))
    f0 = args.freq if args.freq is not None else (float(fbest[j]) if np.isfinite(fbest[j]) else float(freqs[freqs.size // 2]))
    k0 = int(np.argmin(np.abs(freqs - f0)))
    print(f"\n{main_label}: best frequency and signal-to-noise ratio by range")
    print(f"{'range km':>9} {'best MHz':>9} {'SNR dB':>7} {'take-off deg':>13} {'one-hop share':>14} {'absorption dB':>14}")
    for r in (750, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 5000):
        k = int(np.argmin(np.abs(scan.range_km - r)))
        if not np.isfinite(top[k]):
            print(f"{r:9d} {'-':>9} {'none':>7}")
            continue
        res = scan.results[int(np.argmin(np.abs(freqs - fbest[k])))]
        print(f"{r:9d} {fbest[k]:9.1f} {top[k]:7.1f} {res.tx.elev_deg[k]:13.1f} {100 * res.tx.one_hop[k]:13.0f}% "
              f"{res.tx.loss_db[k]:14.1f}")
    span = scan.span(args.need_db)
    if span:
        print(f"{args.need_db:g} dB or better from {span.near_km:.0f} to {span.far_km:.0f} km "
              f"({span.covered_km:.0f} km of it covered)")
    else:
        print(f"nowhere reaches {args.need_db:g} dB")
    print()
    print("\n".join(budget_lines(scan.results[k0], args.range_km)))
    one = detection_span(scan.range_km, scan.results[k0].snr_db, args.need_db)
    if one:
        print(f"  at {freqs[k0]:g} MHz alone, {args.need_db:g} dB or better from {one.near_km:.0f} to {one.far_km:.0f} km "
              f"({one.covered_km:.0f} km)")
    if len(cases) > 1:
        marks = (1000, 2000, 3000, 4000)
        width = max(len(label) for label, _, _ in cases)
        print(f"\nBest-frequency signal-to-noise ratio (dB) at {', '.join(str(m) for m in marks)} km, and the range "
              f"covered at {args.need_db:g} dB or better:")
        for (label, _, _), sc in zip(cases, scans):
            best = sc.best()[0]
            cells = " ".join(f"{best[int(np.argmin(np.abs(sc.range_km - m)))]:6.1f}" for m in marks)
            sp = sc.span(args.need_db)
            print(f"  {label:<{width}} {cells}   {sp.covered_km:5.0f} km"
                  + (f" ({sp.near_km:.0f} to {sp.far_km:.0f} km)" if sp else ""))
    plot_detection(cases, scans, float(freqs[k0]), args.need_db).savefig(args.out, dpi=130)
    print(f"Saved {args.out}")
    if args.gif:
        n = animate_detection(cases, scans, args.gif, args.need_db)
        print(f"Saved {args.gif} ({n} frames)")


def _run_hf_track(args, iono) -> None:
    import numpy as np

    from .hf.antennas import kit
    from .hf.hfswr import aircraft_rcs_m2
    from .hf.skywave import Conditions, SkywaveRadar, animate_track, animate_track_fan, fly, track_lines

    site, month, dt = _noise_site(args)
    cond = Conditions.at(iono, args.hour, args.lat, args.day, ssn=args.ssn, noise_env=args.noise_env, site=site,
                         month=month, site_dt_h=dt)
    if args.rcs_m2 is not None:
        rcs, what = args.rcs_m2, f"{args.rcs_m2:g} m^2 target"
    else:
        def rcs(f):
            return aircraft_rcs_m2(f, args.wingspan_m)
        what = f"{args.wingspan_m:g} m wingspan aircraft"
    radar = SkywaveRadar(kit(args.tx, args.design_mhz), kit(args.rx, args.design_mhz), args.tx_ground, args.rx_ground,
                         p_avg_w=args.power_kw * 1e3, cit_s=args.cit_s, bandwidth_hz=args.bandwidth_khz * 1e3,
                         loss_db=args.loss_db)
    freqs = np.arange(args.fmin, args.fmax + 1e-9, args.fstep)
    label = f"{args.tx} by the sea" if args.tx_ground == "sea" else f"{args.tx} on {args.tx_ground} ground"
    print(f"{what} at {args.speed_ms:g} m/s from {args.start_km:g} to {args.end_km:g} km, a look every {args.revisit_s:g} s; "
          f"{label}, {args.power_kw:g} kW, {args.hour:04.1f} h local")
    print(f"Scanning {freqs.size} frequencies (about half a minute at the default step)...", flush=True)
    scan = radar.scan(cond, freqs, rcs)
    track = fly(scan, args.start_km, args.end_km, args.speed_ms, args.revisit_s, args.need_db, not args.no_fading,
                args.seed)
    print("\n".join(track_lines(track)))
    print(f"Drawing {track.time_s.size} looks...", flush=True)
    if args.view == "fan":
        n = animate_track_fan(scan, track, iono, args.out, label, args.alt_km, args.coast_km, seed=args.seed)
    else:
        n = animate_track(scan, track, args.out, label, seed=args.seed)
    print(f"Saved {args.out} ({n} frames)")
    if args.acmi:
        from .tacview.scenes import record_track

        _save_acmi(record_track(track, site_lat=args.lat, alt_m=args.alt_km * 1e3), args.acmi)


def _run_hf_day(args) -> None:
    import os

    import numpy as np

    from .hf.antennas import kit
    from .hf.hfswr import aircraft_rcs_m2
    from .hf.skywave import SkywaveRadar, animate_day, day_lines, plot_day, scan_day

    if args.profile:
        raise SystemExit("hf-day builds its own ionosphere for each hour, so --profile cannot be used with it")
    if args.rcs_m2 is not None:
        rcs, what = args.rcs_m2, f"{args.rcs_m2:g} m^2 target"
    else:
        def rcs(f):
            return aircraft_rcs_m2(f, args.wingspan_m)
        what = f"{args.wingspan_m:g} m wingspan aircraft"
    radar = SkywaveRadar(kit(args.tx, args.design_mhz), kit(args.rx, args.design_mhz), args.tx_ground, args.rx_ground,
                         p_avg_w=args.power_kw * 1e3, cit_s=args.cit_s, bandwidth_hz=args.bandwidth_khz * 1e3,
                         loss_db=args.loss_db)
    freqs = np.arange(args.fmin, args.fmax + 1e-9, args.fstep)
    hours = np.arange(0.0, 24.0 - 1e-9, args.hour_step)
    workers = args.workers if args.workers > 0 else min(8, os.cpu_count() or 1)
    label = f"{args.tx} by the sea" if args.tx_ground == "sea" else f"{args.tx} on {args.tx_ground} ground"
    peaks = {}
    if args.maps_at:
        from datetime import datetime, timedelta

        from .hf import ccir

        mlat, mlon = (float(v) for v in args.maps_at.split(","))
        t0 = _utc_time(args.maps_time)
        date = datetime(t0.year, t0.month, t0.day)
        args.lat, args.day, args.ssn = mlat, date.timetuple().tm_yday, args.maps_ssn

        def iono_at(hour):
            ut = (hour - mlon / 15.0) % 24.0
            p = ccir.peak(mlat, mlon, date + timedelta(hours=ut), args.maps_ssn)
            peaks[hour] = p
            return p.table()

        print(f"{what}; {label}, {args.power_kw:g} kW; ionosphere from IRI's maps over {mlat:g}, {mlon:g} on "
              f"{date:%Y-%m-%d} (hours are local time there), sunspot number {args.maps_ssn:g}")
    else:
        iono_at = None
        print(f"{what}; {label}, {args.power_kw:g} kW; latitude {args.lat:g}, day {args.day}, sunspot number "
              f"{args.ssn:g}")
        print(f"foF2 from {args.foF2_night:g} MHz before sunrise to {args.foF2:g} MHz after noon; the E layer follows "
              "the sun")
    print(f"Scanning {freqs.size} frequencies at {hours.size} times of day on {workers} thread"
          f"{'s' if workers > 1 else ''} (a few minutes at the default steps)...", flush=True)
    site, _, dt = _noise_site(args, mlon if args.maps_at else None)
    if site is not None:
        print(f"external noise from ITU-R P.372 at {site[0]:g}, {site[1]:g} ({args.noise_env} man-made noise)")
    day = scan_day(radar, rcs, freqs, hours, args.lat, args.day, args.ssn, args.noise_env, args.need_db,
                   iono_at=iono_at, workers=workers, site=site, site_dt_h=dt, foF2_day=args.foF2, foF2_night=args.foF2_night,
                   hmF2_day=args.hmF2, hmF2_night=args.hmF2_night, ymF2_day=args.ymF2, ymF2_night=args.ymF2_night,
                   loss_hours=args.loss_hours)
    if peaks:
        day.foE_mhz = np.array([peaks[float(h)].foE for h in day.hours])
    print("\n".join(day_lines(day)))
    plot_day(day, label).savefig(args.out, dpi=130)
    print(f"Saved {args.out}")
    if args.gif:
        n = animate_day(day, args.gif, label)
        print(f"Saved {args.gif} ({n} frames)")


def _utc_time(text):
    from datetime import datetime, timezone

    if not text:
        return datetime.now(timezone.utc).replace(tzinfo=None, second=0, microsecond=0)
    t = datetime.fromisoformat(text)
    return t.astimezone(timezone.utc).replace(tzinfo=None) if t.tzinfo else t


def _ionosphere_from_args(args):
    from .hf.ionosphere import Ionosphere, ProfileTable

    if getattr(args, "maps_at", None):
        from .hf import ccir

        if getattr(args, "profile", None):
            raise SystemExit("give either --profile or --maps-at, not both")
        lat, lon = (float(v) for v in args.maps_at.split(","))
        p = ccir.peak(lat, lon, _utc_time(args.maps_time), args.maps_ssn)
        print("\n".join(ccir.summary_lines(p)))
        return p.table()
    if getattr(args, "profile", None):
        import csv

        with open(args.profile, newline="") as fh:
            rows = list(csv.DictReader(fh))
        h = [float(r["height_km"]) for r in rows]
        fp = [float(r["plasma_freq_mhz"]) for r in rows]
        return ProfileTable.from_profile(h, fp)
    return Ionosphere.simple(foF2=args.foF2, hmF2=args.hmF2, ymF2=args.ymF2, foE=args.foE, foF1=args.foF1)


def _run_hf_command(args) -> None:
    import numpy as np

    if args.cmd == "hf-bragg":
        from .hf import plots as P
        from .hf.surface import bragg_frequency_hz, bragg_wavelength_m

        fb = bragg_frequency_hz(args.freq)
        shift = 2 * args.current * args.freq * 1e6 / 299_792_458.0
        print(f"Radar {args.freq:g} MHz: Bragg lines at +/-{fb:.4f} Hz; resonant ocean wavelength "
              f"{bragg_wavelength_m(args.freq):.2f} m; {args.current:+.2f} m/s radial current shifts both by "
              f"{shift * 1e3:+.1f} mHz")
        P.plot_sea_echo(args.freq, args.current).savefig(args.out, dpi=140)
        print(f"Saved {args.out}")
        return
    if args.cmd == "hf-groundwave":
        from .hf import plots as P
        from .hf.surface import DRY_GROUND, SEA, WET_GROUND, ground_wave_field_dbuv

        freqs = [float(x) for x in args.freqs.split(",")]
        d = np.array([float(x) for x in args.distances_km.split(",")])
        curved = not args.flat_earth
        print("Field strength, dBuV/m, 1 kW short monopole, "
              + ("spherical Earth of 4/3 radius (residue series):" if curved
                 else "plane Earth, Norton's fit (good to about 80/f^(1/3) km):"))
        print(f"{'MHz':>5} {'ground':>11} " + " ".join(f"{x:>8.0f}km" for x in d))
        for f in freqs:
            for name, g in (("sea", SEA), ("wet ground", WET_GROUND), ("dry ground", DRY_GROUND)):
                print(f"{f:5g} {name:>11} "
                      + " ".join(f"{v:10.1f}" for v in ground_wave_field_dbuv(d, f, **g, curved=curved)))
        if curved:
            from .hf.surface import ground_wave_attenuation, sommerfeld_attenuation

            print("Loss added by the Earth's curvature over the sea, dB one way (spherical against plane Earth):")
            for f in freqs:
                extra = 20 * np.log10(np.abs(sommerfeld_attenuation(d, f, **SEA))
                                      / np.abs(ground_wave_attenuation(d, f, **SEA)))
                print(f"{f:5g} {'sea':>11} " + " ".join(f"{v:10.1f}" for v in extra))
        P.plot_ground_wave(freqs, curved=curved).savefig(args.out, dpi=140)
        print(f"Saved {args.out}")
        return

    from .hf import plots as P
    from .hf.raytrace import muf_vs_range, skip_distances, trace_fan

    if args.cmd == "hf-antenna":
        _run_hf_antenna(args)
        return
    if args.cmd == "hf-day":
        _run_hf_day(args)
        return
    iono = _ionosphere_from_args(args)
    if args.cmd == "hf-detect":
        _run_hf_detect(args, iono)
        return
    if args.cmd == "hf-track":
        _run_hf_track(args, iono)
        return
    if args.cmd == "hf-rays":
        P.plot_ray_fan(iono, args.freq, max_range_km=args.max_range_km, target_range_km=args.target_range_km,
                       target_alt_km=args.target_alt_km, target_window_km=args.target_window_km,
                       coast_km=args.coast_km).savefig(args.out, dpi=140)
        sk = skip_distances(iono, [args.freq], step_km=0.5)[0]
        msg = "below the peak plasma frequency: no skip zone" if sk == 0 else (
            "all rays escape" if not np.isfinite(sk) else f"skip distance {sk:,.0f} km")
        print(f"{args.freq:g} MHz: {msg}. Saved {args.out}")
    elif args.cmd == "hf-sweep":
        freqs = np.arange(args.fmin, args.fmax + 1e-9, args.fstep)
        P.animate_frequency_sweep(iono, args.out, freqs, target_range_km=args.target_range_km,
                                  target_alt_km=args.target_alt_km, target_window_km=args.target_window_km,
                                  coast_km=args.coast_km)
        print(f"Saved {args.out} ({freqs.size} frames)")
        if args.target_range_km:
            from .hf.raytrace import target_hits as _th

            lit = []
            for f in freqs:
                ff = trace_fan(iono, float(f), np.arange(1.0, 70.0, 0.25), record_paths=True)
                if _th(ff, args.target_range_km, args.target_alt_km, args.target_window_km)[0].any():
                    lit.append(f)
            if lit:
                print(f"Target at {args.target_range_km:,.0f} km illuminated from {min(lit):g} to {max(lit):g} MHz "
                      f"({len(lit)} of {freqs.size} frequencies)")
            else:
                print("Target never illuminated in this sweep")
    elif args.cmd == "hf-range-doppler":
        from .hf.rangedoppler import Target, plot_oth_modes

        fig = plot_oth_modes(iono, args.freq, args.coast_km,
                             Target("aircraft", args.aircraft_range_km, args.aircraft_alt_km, args.aircraft_speed, 22.0),
                             Target("ship", args.ship_range_km, 0.0, args.ship_speed, 26.0))
        fig.savefig(args.out, dpi=130, bbox_inches="tight")
        c = 299_792_458.0
        for name, v in (("aircraft", args.aircraft_speed), ("ship", args.ship_speed)):
            print(f"{name}: {v:+g} m/s -> Doppler {2 * v * args.freq * 1e6 / c:+.2f} Hz at {args.freq:g} MHz")
        from .hf.surface import bragg_frequency_hz

        print(f"sea clutter Bragg lines: +/-{bragg_frequency_hz(args.freq):.3f} Hz")
        print(f"Saved {args.out}")
    elif args.cmd == "hf-swr":
        from .hf.hfswr import HFSWR, aircraft_rcs_m2, plot_swr_environment, plot_swr_frequency_tradeoff, ship_rcs_m2
        from .hf.noise import plot_noise

        site = tuple(float(v) for v in args.noise_at.split(",")) if args.noise_at else None
        radar = HFSWR(f_mhz=args.freq, hour=args.hour, noise_env=args.noise_env, bandwidth_khz=args.bandwidth_khz,
                      site=site, month=args.month)
        where = f" at {site[0]:g}, {site[1]:g} in month {args.month} (P.372)" if site else ""
        print(f"{args.freq:g} MHz, {args.hour:04.1f} h local, {args.noise_env}{where}: external noise F_a "
              f"{radar.fa_db:.1f} dB above kT0B")
        print(f"range cell {radar.range_cell_km:.1f} km, Bragg lines +/-{radar.bragg_hz:.3f} Hz, "
              f"Doppler extent +/-{radar.extent_hz('ship'):.2f} Hz (ship) / +/-{radar.extent_hz('air'):.2f} Hz (air)")
        print(f"{'range km':>9} {'sea CNR':>8} {'4.2 kt ship':>12} {'0.5 kt boat':>12} {'aircraft (20 s)':>16}")
        for r in (50, 100, 150, 200, 300, 400):
            print(f"{r:9d} {float(radar.sea_cnr_db(r)):8.1f} "
                  f"{float(radar.target_snr_db(ship_rcs_m2(args.freq, 4.2), r)):12.1f} "
                  f"{float(radar.target_snr_db(ship_rcs_m2(args.freq, 0.5), r)):12.1f} "
                  f"{float(radar.target_snr_db(aircraft_rcs_m2(args.freq), r, radar.cit_air_s)):16.1f}")
        print("(dB above noise per Doppler bin; ship columns use the 164 s CIT)")
        fig, _ = plot_swr_environment(radar, iono=iono, max_range_km=args.max_range_km)
        outs = [f"{args.out_prefix}_environment.png", f"{args.out_prefix}_frequency.png", f"{args.out_prefix}_noise.png"]
        fig.savefig(outs[0], dpi=130, bbox_inches="tight")
        plot_swr_frequency_tradeoff().savefig(outs[1], dpi=130, bbox_inches="tight")
        plot_noise(environment=args.noise_env).savefig(outs[2], dpi=130, bbox_inches="tight")
        print("Saved " + ", ".join(outs))
    elif args.cmd == "hf-sounding-video":
        from .hf.video import make_sounding_video

        if not str(args.out).lower().endswith((".mp4", ".mkv", ".mov")):
            raise SystemExit(f"--out {args.out}: the sounding video has a soundtrack, so it is written as .mp4, .mkv "
                             "or .mov (use hf-sweep for a silent GIF)")
        freqs = np.arange(args.fmin, args.fmax + 1e-9, args.fstep)
        print(f"Rendering {freqs.size} frames ({freqs.size / args.fps:.0f} s of video); this takes a few minutes...")

        shown = set()

        def prog(i, n):
            if (i % 20 == 0 or i == n - 1) and i not in shown:
                shown.add(i)
                print(f"  frame {i + 1}/{n}", flush=True)

        make_sounding_video(iono, args.out, args.target_range_km, args.target_alt_km, args.target_window_km,
                            freqs, args.fps, args.chirp_rate_khz_s * 1e3, wav_path=args.wav,
                            spectrogram_path=args.spectrogram, progress=prog, coast_km=args.coast_km)
        print("Saved " + ", ".join(x for x in (args.out, args.wav, args.spectrogram) if x))
    elif args.cmd == "hf-ionogram":
        P.plot_vertical_ionogram(iono).savefig(f"{args.out_prefix}_vertical.png", dpi=140)
        print(f"Saved {args.out_prefix}_vertical.png")
        if args.oblique_range_km:
            P.plot_oblique_ionogram(iono, args.oblique_range_km).savefig(f"{args.out_prefix}_oblique.png", dpi=140)
            print(f"Saved {args.out_prefix}_oblique.png")
    elif args.cmd == "hf-muf":
        ranges = np.array([float(x) for x in args.ranges_km.split(",")])
        mv = muf_vs_range(iono, ranges)
        print("One-hop MUF (no magnetic field, generic layer model):")
        for d, m in zip(ranges, mv):
            print(f"  {d:7.0f} km : {'n/a' if np.isnan(m) else f'{m:5.2f} MHz'}")
    elif args.cmd == "hf-coverage":
        P.plot_coverage(iono, max_range_km=args.max_range_km).savefig(args.out, dpi=140)
        print(f"Saved {args.out}")
    elif args.cmd == "hf-dashboard":
        P.hf_dashboard(iono, args.freq, args.oblique_range_km).savefig(args.out, dpi=120)
        print(f"Saved {args.out}")


def _run_maps_command(args) -> None:
    from .hf import ccir

    if args.cmd == "hf-noise":
        import numpy as np

        from .hf import p372

        env = args.environment
        try:
            env = float(env)
        except ValueError:
            pass
        f = np.array([float(v) for v in args.freqs.split(",")])
        n = p372.noise(f, args.lat, args.lon, args.month, args.hour, env, args.fo_mhz)
        print(f"{args.lat:g}, {args.lon:g}, month {args.month}, {args.hour:g} h local; man-made: {args.environment}")
        print("   MHz   atmos  galactic  man-made   total (median)  deciles   N dBW/Hz")
        for k in range(f.size):
            g = f"{n.galactic[k]:8.1f}" if np.isfinite(n.galactic[k]) else "       -"
            print(f"{f[k]:6.2f}  {n.atmospheric[k]:6.1f}  {g}  {n.man_made[k]:8.1f}   {n.total[k]:8.1f}        "
                  f"+{n.upper_decile_db[k]:.1f}/-{n.lower_decile_db[k]:.1f}   {n.total[k] - 204:8.1f}")
        if args.world:
            ut = (args.hour - args.lon / 15.0) % 24.0
            p372.plot_world(args.world_freq, args.month, round(ut, 2), mark=(args.lat, args.lon)).savefig(args.world, dpi=120)
            print(f"Saved {args.world}")
        return
    when = _utc_time(getattr(args, "time", None) or getattr(args, "date", None))
    if args.cmd == "hf-maps":
        p = ccir.peak(args.lat, args.lon, when, args.ssn, maps=args.maps)
        print("\n".join(ccir.summary_lines(p)))
        if args.mid_to:
            lat2, lon2 = (float(v) for v in args.mid_to.split(","))
            mlat, mlon = ccir.midpoint(args.lat, args.lon, lat2, lon2)
            print(f"Path midpoint {mlat:.2f}, {mlon:.2f}:")
            print("\n".join(ccir.summary_lines(ccir.peak(mlat, mlon, when, args.ssn, maps=args.maps))))
        if args.out:
            ccir.plot_place(args.lat, args.lon, when, args.ssn, maps=args.maps).savefig(args.out, dpi=130)
            print(f"Saved {args.out}")
        if args.world:
            ccir.plot_world(when, args.ssn, mark=(args.lat, args.lon), maps=args.maps).savefig(args.world, dpi=120)
            print(f"Saved {args.world}")
        return
    if args.cmd == "hf-area":
        from .hf import area as ha

        tx = tuple(float(v) for v in args.tx.split(","))
        la0, la1, lo0, lo1 = (float(v) for v in args.region.split(","))
        print("Working out every receiver on the grid (10 to 60 s)...", flush=True)
        a = ha.area(tx, when, args.freq, args.ssn, (la0, la1), (lo0, lo1), args.step, power_w=args.power_w,
                    tx_antenna=args.antenna, rx_antenna=args.antenna, bounce_ground=args.bounce_ground,
                    bandwidth_hz=args.bandwidth_hz, required_snr_db=args.snr_db)
        print("\n".join(a.lines()))
        if args.out:
            ha.plot(a).savefig(args.out, dpi=120)
            print(f"Saved {args.out}")
        return
    if args.cmd == "hf-fit":
        from .hf import ccir as cc

        path = args.file
        if args.make_example:
            times, fo = cc.synthetic_soundings(args.lat, args.lon, _utc_time(args.date), 95.0, maps=args.maps)
            with open(args.make_example, "w", newline="") as fh:
                fh.write("time,foF2\n")
                for t, f in zip(times, fo):
                    fh.write(f"{t:%Y-%m-%dT%H:%M:%S}Z,{f:.2f}\n")
            print(f"Wrote {args.make_example}: made-up soundings (the maps at IG12 95, 5 % noise)")
            path = path or args.make_example
        if not path:
            raise SystemExit("give --file (or --make-example)")
        times, fo = cc.read_ionosonde_csv(path)
        fit = cc.fit_index(args.lat, args.lon, times, fo, args.ssn, maps=args.maps)
        print("\n".join(fit.lines(args.ssn)))
        p = cc.peak(args.lat, args.lon, times[len(times) // 2], fit.ssn, ig12=fit.ig12, maps=args.maps)
        print("With the effective index, at the middle of the record:")
        print("\n".join(cc.summary_lines(p)))
        if args.out:
            cc.plot_fit(times, fit, args.ssn, args.lat, args.lon, maps=args.maps).savefig(args.out, dpi=130)
            print(f"Saved {args.out}")
        return
    if args.cmd == "hf-path":
        import numpy as np

        from .hf import link as hflink
        from .hf import raytrace2d as r2

        tx = tuple(float(v) for v in args.tx.split(","))
        rx = tuple(float(v) for v in args.rx.split(","))
        sl = r2.path_slice(tx, rx, when, args.ssn)
        d = hflink.great_circle_km(*tx, *rx)
        print(f"{d:.0f} km from {tx[0]:g}, {tx[1]:g} to {rx[0]:g}, {rx[1]:g} at {when:%Y-%m-%d %H:%M} UT; foF2 along the "
              f"path {', '.join(f'{p.foF2:.1f}' for p in sl.peaks[:: max(1, len(sl.peaks) // 6)])} MHz")
        found = r2.modes(sl, args.freq, max_hops=args.max_hops)
        if found:
            print(f"Modes at {args.freq:g} MHz that reach the receiver:")
            for m in found:
                print(f"  {m.label:4s} elevation {m.elevation_deg:5.2f} deg, group path {m.group_km:6.0f} km, "
                      f"reflection heights {', '.join(f'{a:.0f}' for a in m.apex_km)} km")
        else:
            print(f"No mode reaches the receiver at {args.freq:g} MHz with up to {args.max_hops} hops")
        if args.muf:
            pred = hflink.predict(tx, rx, when, args.ssn, hours=[when.hour + when.minute / 60.0])
            print("MUF by number of hops: through the changing ionosphere / control points with one profile each")
            for n in range(1, args.max_hops + 1):
                f2d = r2.muf(sl, n)
                cp = pred.muf_by_hops.get(n, [np.nan])[0]
                fmt = (lambda v: f"{v:5.1f} MHz" if np.isfinite(v) else "     none")
                print(f"  {n} hop{'s' if n > 1 else ' '}: {fmt(f2d)}   {fmt(cp)}")
        if args.out:
            fan = r2.trace(sl, args.freq, np.arange(2.0, 40.0, 1.0), max_hops=args.max_hops, record=True,
                           max_range_km=d + 700.0)
            r2.plot(sl, fan, found, f"{when:%Y-%m-%d %H:%M} UT, {args.freq:g} MHz, sunspot number {args.ssn:g}"
                    ).savefig(args.out, dpi=130)
            print(f"Saved {args.out}")
        return
    if args.cmd == "hf-link":
        import math

        from .hf import link

        tx = tuple(float(v) for v in args.tx.split(","))
        rx = tuple(float(v) for v in args.rx.split(","))
        d = link.great_circle_km(*tx, *rx)
        if args.long_path:
            d = 2 * math.pi * link.RE_KM - d
        how = "P.533's long-distance method, a few seconds" if d >= 9000 else "about 20 s"
        print(f"Predicting {d:.0f} km{' (long path)' if args.long_path else ''} through 24 hours ({how})...",
              flush=True)
        pred = link.predict(tx, rx, when, args.ssn, power_w=args.power_w, tx_antenna=args.tx_ant,
                            rx_antenna=args.rx_ant, design_mhz=args.design_mhz, tx_ground=args.ground,
                            rx_ground=args.ground, bounce_ground=args.bounce_ground, bandwidth_hz=args.bandwidth_hz,
                            required_snr_db=args.snr_db, excess_db=args.excess_db, noise_env=args.noise_env,
                            maps=args.maps, long_path=args.long_path)
        print("\n".join(pred.lines()))
        if args.budget:
            ut, f = (float(v) for v in args.budget.split(","))
            print("\n".join(pred.budget_lines(ut, f)))
        if args.out:
            link.plot(pred, view=args.view).savefig(args.out, dpi=130)
            print(f"Saved {args.out}")
        return
    from .hf import transiono

    eff = transiono.link(args.lat, args.lon, args.az, args.el, args.freq_mhz * 1e6, when, args.ssn)
    print("\n".join(eff.lines(args.bandwidth_mhz * 1e6 if args.bandwidth_mhz else None)))


def _run_geoloc_command(args) -> None:
    from .geoloc import demos

    if args.cmd == "geo-crosscheck":
        from .geoloc import crosscheck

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
            from .geoloc.plots import animate_tdoa

            n = animate_tdoa(run["scene"], run["z"], run["fix"], args.gif)
            lines.append(f"Saved {args.gif} ({n} frames)")
        if args.acmi:
            from .tacview.scenes import record_geolocation

            acmi = record_geolocation(run["scene"], [(0.0, run["fix"], "")], "TDOA fix from four ground receivers")
    elif args.cmd == "geo-fdoa":
        snaps = tuple(int(x) for x in args.snapshots.split(","))
        lines, figs, _ = demos.run_fdoa(args.emitter_km, snaps, args.spacing_s, args.sigma_tdoa_ns,
                                        args.sigma_fdoa_hz, seed=args.seed)
        outs = {"fdoa": args.out, "caf": args.caf_out}
        if args.acmi:
            from .tacview.scenes import fdoa_progress, record_geolocation

            full, fixes = fdoa_progress(args.emitter_km, max(snaps), args.spacing_s, args.sigma_tdoa_ns,
                                        args.sigma_fdoa_hz, args.seed)
            acmi = record_geolocation(full, fixes, "TDOA+FDOA fix from two aircraft")
    elif args.cmd == "geo-aoa":
        lines, figs, run = demos.run_aoa(args.emitter_km, args.sigma_deg, args.trials, args.seed)
        outs = {"aoa": args.out}
        if args.acmi:
            from .tacview.scenes import record_geolocation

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


def _iq_wave(args):
    from .deinterleave import Scenario
    from .iq import random_iq_scenario, synthesize

    if args.scenario:
        sc = Scenario.from_json(args.scenario)
    else:
        sc = random_iq_scenario(args.n_emitters, fs=args.fs, duration_s=args.duration_s,
                                seed=args.seed, modes=tuple(args.modes.split(",")))
    return synthesize(sc, args.fs)


def _save_run(prefix: str, wave, rx, meta: dict, result=None) -> None:
    import json

    from .iq import save_cf32
    from .recordings import write_sigmf

    save_cf32(f"{prefix}.cf32", rx)
    meta = {**meta, "fs": wave.fs, "period_s": wave.period_s, "n_samples": int(rx.size),
            "format": "cf32_le (interleaved float32 I/Q)", "scenario": wave.scenario.to_dict()}
    with open(f"{prefix}.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    write_sigmf(prefix, rx, wave.fs, meta.get("fc_hz"), "cf32_le", description=str(meta.get("source", "")),
                hw=str(meta.get("source", "")), extra={"ew_toolbox:scenario": wave.scenario.to_dict(),
                                                       "ew_toolbox:period_s": wave.period_s})
    saved = [f"{prefix}.cf32", f"{prefix}.json", f"{prefix}.sigmf-data", f"{prefix}.sigmf-meta"]
    if result is not None:
        from .deinterleave import PDWs
        from .deinterleave.plots import plot_pdws

        p = result.pdws
        PDWs(p.toa, p.freq, p.pw, p.amp, result.deinterleave.labels).to_csv(f"{prefix}_pdws.csv")
        fig = plot_pdws(p, result.deinterleave.labels, f"{meta.get('source', 'capture')} — {result.method} + presort",
                        freq_scale=1e6, freq_label="IF offset (MHz)")
        fig.savefig(f"{prefix}.png", dpi=140)
        saved += [f"{prefix}_pdws.csv", f"{prefix}.png"]
    print("Saved " + ", ".join(saved))


def _print_scenario(wave) -> None:
    print(f"Waveform: {len(wave.scenario.emitters)} emitters, {len(wave.truth)} pulses, "
          f"{wave.period_s * 1e3:.0f} ms at {wave.fs / 1e6:g} MS/s ({wave.iq.size:,} samples)")
    for e in wave.scenario.emitters:
        pri = ", ".join(f"{p * 1e6:.1f}" for p in e.pri_s)
        print(f"  {e.name}: {e.pri_mode:<9} PRI [{pri}] us  IF {e.freq_hz / 1e6:+6.2f} MHz  PW {e.pw_s * 1e6:.2f} us")


def _run_iq_command(args) -> None:
    import json
    from pathlib import Path

    from .iq import format_report, load_cf32, run_pipeline, synthesize
    from .iq.detect import DetectorConfig

    if args.cmd == "iq-sim":
        from .iq import simulate_channel

        wave = _iq_wave(args)
        _print_scenario(wave)
        rx = simulate_channel(wave.iq, wave.fs, int(1.3 * wave.iq.size), snr_db=args.snr_db,
                              delay_s=0.0137, cfo_hz=args.cfo_hz, gain_db=-6, seed=args.seed)
        r = run_pipeline(wave, rx, wave.fs, args.method, channels=args.channels)
        print(format_report(r))
        if args.out_prefix:
            _save_run(args.out_prefix, wave, rx, {"source": "simulated link", "snr_db": args.snr_db}, r)

    elif args.cmd == "iq-waveform":
        from .iq import save_cf32

        wave = _iq_wave(args)
        _print_scenario(wave)
        save_cf32(f"{args.out_prefix}.cf32", wave.iq)
        wave.truth.to_csv(f"{args.out_prefix}_truth.csv")
        wave.scenario.to_json(f"{args.out_prefix}_scenario.json")
        print(f"Saved {args.out_prefix}.cf32, {args.out_prefix}_truth.csv, {args.out_prefix}_scenario.json "
              f"(peak 0.7 full scale; truth freq = IF offset in Hz)")

    elif args.cmd == "hw-check":
        import contextlib

        from . import hw
        from .iq import fakes

        with fakes.installed("B210") if args.dry_run else contextlib.nullcontext():
            print(hw.report(hw.check(probe=args.probe or args.dry_run, fc=args.fc)))
        if args.dry_run:
            print("(dry run: stand-in drivers, no radio was used)")

    elif args.cmd == "iq-capture":
        import contextlib

        from .iq import capture as capmod
        from .iq import fakes

        product = "B210" if args.channels == 2 or args.device == "b210" else "B205mini"
        with fakes.installed(product) if args.dry_run else contextlib.nullcontext():
            res = capmod.capture(args.device, fc=args.fc, fs=args.fs, gain_db=args.gain, seconds=args.seconds,
                                 channels=args.channels, uhd_args=args.uhd_args, pluto_uri=args.pluto_uri,
                                 antenna=args.antenna, datatype=args.datatype, out=args.out)
        print("\n".join(res.lines()))
        if args.dry_run:
            print("(dry run: a stand-in driver, no radio was used)")

    elif args.cmd == "iq-loopback":
        from .iq.sdr import RadioSettings, loopback, open_radio

        if not args.i_have_an_attenuator and "sim" not in (args.tx_device, args.rx_device or args.tx_device):
            raise SystemExit(
                "Refusing to transmit. Cable TX to RX through at least 30 dB of attenuation with no antenna "
                "attached, then re-run with --i-have-an-attenuator.")
        wave = _iq_wave(args)
        _print_scenario(wave)
        rx_kind = args.rx_device or args.tx_device
        same = rx_kind == args.tx_device and (args.rx_uhd_args or args.tx_uhd_args) == args.tx_uhd_args \
            and (args.rx_pluto_uri or args.tx_pluto_uri) == args.tx_pluto_uri
        tx = open_radio(args.tx_device, args.tx_uhd_args, args.tx_pluto_uri, args.tx_antenna, args.rx_antenna)
        rxr = tx if same else open_radio(rx_kind, args.rx_uhd_args, args.rx_pluto_uri or args.tx_pluto_uri,
                                         args.tx_antenna, args.rx_antenna)
        print(f"TX: {tx.describe()}   RX: {rxr.describe()}   fc {args.fc / 1e9:.4f} GHz")
        settings = RadioSettings(fs=args.fs, fc=args.fc, tx_gain_db=args.tx_gain, rx_gain_db=args.rx_gain)
        try:
            rx = loopback(tx, rxr, wave.iq, settings)
        finally:
            tx.close()
            if rxr is not tx:
                rxr.close()
        if getattr(rxr, "rx_overflows", 0):
            print(f"WARNING: {rxr.rx_overflows} receive overflows (samples dropped) - lower --fs or use USB 3.")
        r = run_pipeline(wave, rx, wave.fs, args.method, channels=args.channels)
        print(format_report(r))
        _save_run(args.out_prefix, wave, rx, {
            "source": f"loopback {tx.describe()} -> {rxr.describe()}", "fc_hz": args.fc,
            "tx_gain_db": args.tx_gain, "rx_gain_db": args.rx_gain}, r)

    elif args.cmd == "iq-process":
        from .deinterleave import Scenario

        if str(args.capture).endswith((".sigmf-meta", ".sigmf-data")):
            from .recordings import read_sigmf

            rec = read_sigmf(args.capture)
            glob = json.loads(Path(str(args.capture)).with_suffix(".sigmf-meta").read_text())["global"]
            if "ew_toolbox:scenario" not in glob:
                raise SystemExit(f"{args.capture} has no ew_toolbox:scenario: it was not made by iq-loopback")
            meta = {"scenario": glob["ew_toolbox:scenario"], "fs": rec.sample_rate}
            rx = rec.x[0]
        else:
            if not args.meta:
                raise SystemExit("a .cf32 capture needs --meta (its .json)")
            with open(args.meta) as fh:
                meta = json.load(fh)
            rx = load_cf32(args.capture)
        wave = synthesize(Scenario.from_dict(meta["scenario"]), meta["fs"])
        r = run_pipeline(wave, rx, wave.fs, args.method, detector=DetectorConfig(threshold_db=args.threshold_db),
                         channels=args.channels)
        print(format_report(r))


def _run_deinterleave_command(args) -> None:
    from pathlib import Path

    from .deinterleave import PDWs, Receiver, Scenario, deinterleave, random_scenario, score
    from .deinterleave.algorithms import DeinterleaveConfig

    if args.cmd == "pdw-sim":
        if args.scenario:
            sc = Scenario.from_json(args.scenario)
        else:
            sc = random_scenario(
                args.n_emitters, seed=args.seed, modes=tuple(args.modes.split(",")),
                duration_s=args.duration_s, jitter_frac=args.jitter_frac,
                receiver=Receiver(miss_prob=args.miss_prob, spurious_rate_hz=args.spurious_rate_hz),
            )
        pdws = sc.generate()
        pdws.to_csv(args.out)
        if args.save_scenario:
            sc.to_json(args.save_scenario)
        print(f"{len(pdws)} pulses from {len(sc.emitters)} emitters -> {args.out}")
        for e in sc.emitters:
            pri = ", ".join(f"{p * 1e6:.1f}" for p in e.pri_s)
            print(f"  {e.name}: {e.pri_mode:<12} PRI [{pri}] us  f={e.freq_hz / 1e9:.3f} GHz  PW={e.pw_s * 1e6:.2f} us")

    elif args.cmd == "deinterleave":
        pdws = PDWs.from_csv(args.inp)
        res = deinterleave(pdws, args.method, DeinterleaveConfig(presort=args.presort))
        print(f"{len(pdws)} pulses -> {res.n_emitters} emitters "
              f"({(res.labels >= 0).mean() * 100:.1f}% of pulses assigned)")
        for i, tr in enumerate(res.trains):
            kind = f"stagger x{tr.n_positions}" if tr.kind == "stagger" else tr.kind
            print(f"  #{i}: PRI {tr.pri_s * 1e6:9.2f} us  {kind:<12} {tr.indices.size:5d} pulses  "
                  f"f~{float(pdws.freq[tr.indices].mean()) / 1e9:.3f} GHz")
        if args.scenario and (pdws.label >= 0).any():
            s = score(Scenario.from_json(args.scenario), pdws.label, res)
            print(f"Score: recovery {s.recovery:.2f}  pulse accuracy {s.pulse_accuracy:.3f}  "
                  f"ARI {s.ari:.3f}  false clusters {s.n_false}  PRI error {s.pri_rel_err:.2e}")
        if args.out:
            pdws.with_labels(res.labels).to_csv(args.out)
            print(f"Saved {args.out}")
        if args.plot:
            from .deinterleave.plots import plot_pdws

            plot_pdws(pdws, res.labels, f"{args.method}{' + presort' if args.presort else ''}").savefig(args.plot, dpi=140)
            print(f"Saved {args.plot}")

    elif args.cmd == "stream-deinterleave":
        from .deinterleave import streaming as sm

        sc = None
        if args.inp:
            pdws = PDWs.from_csv(args.inp)
        else:
            sc = sm.demo_scenario(args.seed)
            pdws = sc.generate()
        cfg = sm.StreamConfig(aoa_mode=args.aoa_mode)
        res = sm.stream_deinterleave(pdws, cfg)
        n_raw = res.n_emitters
        if args.split == "pri":
            res = sm.split_by_pri(pdws, res)
        elif args.split == "gmm":
            res = sm.split_merged(pdws, res, cfg)
        truth = pdws.label if (pdws.label >= 0).any() else None
        print(f"{len(pdws)} pulses -> {res.n_emitters} intercepts ({n_raw} before the {args.split} split check); "
              f"{(res.labels < 0).mean() * 100:.1f}% of pulses unassigned")
        print(f"{'id':>4} {'pulses':>6} {'first s':>8} {'last s':>7} {'declared':>9} {'f GHz':>7} {'PW us':>6} "
              f"{'AOA':>6} {'deg/s':>6} {'PRI us':>8} {'spread':>7}" + ("  truth" if truth is not None else ""))
        for it in res.intercepts:
            line = (f"{it.id:4d} {it.n_pulses:6d} {it.t_first:8.3f} {it.t_last:7.3f} "
                    f"{(it.declared_at - it.t_first) * 1e3:6.0f} ms {it.freq_hz / 1e9:7.3f} {it.pw_s * 1e6:6.2f} "
                    f"{it.aoa_deg:6.1f} {it.aoa_rate_dps:6.1f} {it.pri_s * 1e6:8.1f} {it.pri_spread * 100:6.1f}%")
            if truth is not None:
                import numpy as np

                v, c = np.unique(truth[it.indices], return_counts=True)
                k = int(v[np.argmax(c)])
                name = "false alarms" if k < 0 else (sc.emitters[k].name if sc else f"emitter {k}")
                line += f"  {name} ({c.max() / it.n_pulses * 100:.0f}% pure)"
            print(line)
        if truth is not None:
            from .deinterleave import adjusted_rand_index

            real = truth >= 0
            print(f"ARI on true-emitter pulses: {adjusted_rand_index(truth[real], res.labels[real]):.3f}")
        if args.compare and truth is not None:
            print(f"{'method':<44} {'ARI':>6} {'n':>3} {'+GMM':>7} {'n':>3} {'+PRI':>7} {'n':>3}")
            for row in sm.compare_modes(pdws, config=cfg):
                extra = (f" {row['ari_gmm']:7.3f} {row['n_gmm']:3d} {row['ari_pri']:7.3f} {row['n_pri']:3d}"
                         if "ari_gmm" in row else "")
                print(f"{row['method']:<44} {row['ari']:6.3f} {row['n']:3d}{extra}")
        if args.out:
            pdws.with_labels(res.labels).to_csv(args.out)
            print(f"Saved {args.out}")
        if args.plot:
            from .deinterleave.plots import plot_stream

            names = None
            if sc is not None:  # built-in scene: label each intercept with the emitter it mostly holds
                import numpy as np

                names = {}
                for it in res.intercepts:
                    v, c = np.unique(pdws.label[it.indices], return_counts=True)
                    k = int(v[np.argmax(c)])
                    names[it.id] = sc.emitters[k].name if k >= 0 else "false alarms"
            plot_stream(pdws, res, names=names).savefig(args.plot, dpi=130)
            print(f"Saved {args.plot}")
        if args.trackers_plot and sc is not None:
            from .deinterleave.plots import plot_bearing_trackers

            fig, _ = plot_bearing_trackers(*sm.moving_emitter_track(seed=args.seed))
            fig.savefig(args.trackers_plot, dpi=130)
            print(f"Saved {args.trackers_plot}")
        if args.gif:
            from .deinterleave.plots import animate_stream

            n = animate_stream(pdws, args.gif, cfg, emitter_names=[e.name for e in sc.emitters] if sc else None)
            print(f"Saved {args.gif} ({n} frames)")

    elif args.cmd == "elint-report":
        from .deinterleave import analysis as an

        sc = None
        if args.inp:
            pdws = PDWs.from_csv(args.inp)
        else:
            sc = an.demo_scenario(args.seed)
            pdws = sc.generate()
        reports = an.emitter_report(pdws)
        print(f"{len(pdws)} pulses -> {len(reports)} emitters")
        print("\n".join(an.report_lines(reports)))
        if sc is not None:
            print("truth:")
            for e in sc.emitters:
                pri = "/".join(f"{p * 1e6:.0f}" for p in e.pri_s)
                extra = f", scan {e.scan_period_s * 1e3:.0f} ms, beam {e.beamwidth_deg:g} deg" if e.scan_period_s else ""
                print(f"{e.freq_hz / 1e9:7.3f} {e.pw_s * 1e6:6.2f}  {e.pri_mode} {pri} us{extra}")
        if args.plot:
            from .deinterleave.plots import plot_emitter_report

            plot_emitter_report(pdws, reports).savefig(args.plot, dpi=130)
            print(f"Saved {args.plot}")

    elif args.cmd == "benchmark":
        from .deinterleave.benchmark import SWEEPS, run_sweep, write_csv
        from .deinterleave.plots import plot_benchmark

        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sweeps = list(SWEEPS) if args.sweep == "all" else [args.sweep]
        methods = tuple(args.methods.split(","))
        for sw in sweeps:
            rows = run_sweep(sw, trials=args.trials, methods=methods, progress=lambda m: print("  " + m, flush=True))
            write_csv(rows, out / f"{sw}.csv")
            plot_benchmark(rows, sw).savefig(out / f"{sw}.png", dpi=140)
            print(f"Saved {out / (sw + '.csv')} and {out / (sw + '.png')}")

    elif args.cmd == "plot-pdw":
        from .deinterleave.plots import plot_difference_histograms, plot_pdws, plot_pri_transform

        pdws = PDWs.from_csv(args.inp)
        for name, fig in (("stream", plot_pdws(pdws)),
                          ("hist", plot_difference_histograms(pdws, args.levels)),
                          ("prit", plot_pri_transform(pdws))):
            path = f"{args.out_prefix}_{name}.png"
            fig.savefig(path, dpi=140)
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
