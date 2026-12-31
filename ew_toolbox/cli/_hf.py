"""HF propagation, HF radar and the ionosphere maps."""

from __future__ import annotations

from ._shared import _save_acmi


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

    fd = sub.add_parser("hf-fading", help="HF fading channels (Watterson model, ITU-R F.1487): the presets, a check "
                                          "of the tap statistics, and the signal identifier's recognition in each")
    fd.add_argument("--trials", type=int, default=10, help="Trials a point for the recognition table")
    fd.add_argument("--no-curves", action="store_true", help="Skip the recognition table (seconds instead of minutes)")
    fd.add_argument("--seed", type=int, default=1)
    fd.add_argument("--out", default="hf_fading.png")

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


def _run_hf_antenna(args) -> None:
    from ..hf.antennas import as_ground, azimuth_beamwidth_deg, kit, summarize
    from ..hf.skywave import animate_patterns, plot_patterns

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

    from ..hf.antennas import kit
    from ..hf.hfswr import aircraft_rcs_m2
    from ..hf.skywave import Conditions, animate_detection, budget_lines, compare, detection_span, plot_detection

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

    from ..hf.antennas import kit
    from ..hf.hfswr import aircraft_rcs_m2
    from ..hf.skywave import Conditions, SkywaveRadar, animate_track, animate_track_fan, fly, track_lines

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
        from ..tacview.scenes import record_track

        _save_acmi(record_track(track, site_lat=args.lat, alt_m=args.alt_km * 1e3), args.acmi)


def _run_hf_day(args) -> None:
    import os

    import numpy as np

    from ..hf.antennas import kit
    from ..hf.hfswr import aircraft_rcs_m2
    from ..hf.skywave import SkywaveRadar, animate_day, day_lines, plot_day, scan_day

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

        from ..hf import ccir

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
    from ..hf.ionosphere import Ionosphere, ProfileTable

    if getattr(args, "maps_at", None):
        from ..hf import ccir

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
    if args.cmd == "hf-fading":
        from ..hf import fading
        fading.command(args)
        return
    import numpy as np

    if args.cmd == "hf-bragg":
        from ..hf import plots as P
        from ..hf.surface import bragg_frequency_hz, bragg_wavelength_m

        fb = bragg_frequency_hz(args.freq)
        shift = 2 * args.current * args.freq * 1e6 / 299_792_458.0
        print(f"Radar {args.freq:g} MHz: Bragg lines at +/-{fb:.4f} Hz; resonant ocean wavelength "
              f"{bragg_wavelength_m(args.freq):.2f} m; {args.current:+.2f} m/s radial current shifts both by "
              f"{shift * 1e3:+.1f} mHz")
        P.plot_sea_echo(args.freq, args.current).savefig(args.out, dpi=140)
        print(f"Saved {args.out}")
        return
    if args.cmd == "hf-groundwave":
        from ..hf import plots as P
        from ..hf.surface import DRY_GROUND, SEA, WET_GROUND, ground_wave_field_dbuv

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
            from ..hf.surface import ground_wave_attenuation, sommerfeld_attenuation

            print("Loss added by the Earth's curvature over the sea, dB one way (spherical against plane Earth):")
            for f in freqs:
                extra = 20 * np.log10(np.abs(sommerfeld_attenuation(d, f, **SEA))
                                      / np.abs(ground_wave_attenuation(d, f, **SEA)))
                print(f"{f:5g} {'sea':>11} " + " ".join(f"{v:10.1f}" for v in extra))
        P.plot_ground_wave(freqs, curved=curved).savefig(args.out, dpi=140)
        print(f"Saved {args.out}")
        return

    from ..hf import plots as P
    from ..hf.raytrace import muf_vs_range, skip_distances, trace_fan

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
            from ..hf.raytrace import target_hits as _th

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
        from ..hf.rangedoppler import Target, plot_oth_modes

        fig = plot_oth_modes(iono, args.freq, args.coast_km,
                             Target("aircraft", args.aircraft_range_km, args.aircraft_alt_km, args.aircraft_speed, 22.0),
                             Target("ship", args.ship_range_km, 0.0, args.ship_speed, 26.0))
        fig.savefig(args.out, dpi=130, bbox_inches="tight")
        c = 299_792_458.0
        for name, v in (("aircraft", args.aircraft_speed), ("ship", args.ship_speed)):
            print(f"{name}: {v:+g} m/s -> Doppler {2 * v * args.freq * 1e6 / c:+.2f} Hz at {args.freq:g} MHz")
        from ..hf.surface import bragg_frequency_hz

        print(f"sea clutter Bragg lines: +/-{bragg_frequency_hz(args.freq):.3f} Hz")
        print(f"Saved {args.out}")
    elif args.cmd == "hf-swr":
        from ..hf.hfswr import HFSWR, aircraft_rcs_m2, plot_swr_environment, plot_swr_frequency_tradeoff, ship_rcs_m2
        from ..hf.noise import plot_noise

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
        from ..hf.video import make_sounding_video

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
    from ..hf import ccir

    if args.cmd == "hf-noise":
        import numpy as np

        from ..hf import p372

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
        from ..hf import area as ha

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
        from ..hf import ccir as cc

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

        from ..hf import link as hflink
        from ..hf import raytrace2d as r2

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

        from ..hf import link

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
    from ..hf import transiono

    eff = transiono.link(args.lat, args.lon, args.az, args.el, args.freq_mhz * 1e6, when, args.ssn)
    print("\n".join(eff.lines(args.bandwidth_mhz * 1e6 if args.bandwidth_mhz else None)))
