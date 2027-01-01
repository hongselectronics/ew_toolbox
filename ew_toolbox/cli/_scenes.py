"""Scenarios, sea and terrain propagation, direction finding and SAR at sea."""

from __future__ import annotations

from ._shared import _pair, _save_acmi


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
                                      "bits (errors); adaptive nulling of jammers (adaptive); focusing in the near field "
                                      "(focus); planar arrays in two dimensions (planar); arrays on arcs and round a mast "
                                      "(conformal); thinned arrays (thinned)")
    ar.add_argument("--part", choices=["patterns", "errors", "adaptive", "focus", "planar", "conformal", "thinned"], default="adaptive")
    ar.add_argument("--out", default=None, help="PNG (default array_<part>.png)")

    arc = sub.add_parser("antenna-rcs", help="Radar cross section of antennas: one antenna's structural and antenna "
                                             "modes against its load (load); a phased array's echo, Bragg and "
                                             "quantization lobes, oblique installation (array); checkerboard "
                                             "cancellation with AMCs and polarization-rotating cells (checkerboard); how far away "
                                             "a radar detects the array (range)")
    arc.add_argument("--part", choices=["load", "array", "checkerboard", "range"], default="array")
    arc.add_argument("--out", default=None, help="PNG (default antenna_rcs_<part>.png)")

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

    pr = sub.add_parser("pd-radar", help="An airborne pulse-Doppler radar from its own side: a PRF set's blind zones, "
                                         "detection over the ground, the folded clutter map, one simulated dwell with "
                                         "ambiguity resolution, and its pulse train as ESM hears it")
    pr.add_argument("--preset", choices=["low", "medium", "high"], default="medium", help="PRF set (default medium)")
    pr.add_argument("--prfs", help="Your own PRFs in kHz, comma-separated")
    pr.add_argument("--m", type=int, help="Detections needed out of the PRFs (default from the preset)")
    pr.add_argument("--design", action="store_true", help="Design a PRF set for the fewest blind zones first")
    pr.add_argument("--n-prfs", type=int, default=8, help="PRFs to design (default 8)")
    pr.add_argument("--band", default="8,20", help="PRF band to design in, kHz (default 8,20)")
    pr.add_argument("--freq-ghz", type=float, help="Carrier (default 10 GHz)")
    pr.add_argument("--speed", type=float, help="Platform speed, m/s (default 250)")
    pr.add_argument("--alt", type=float, help="Platform altitude, m (default 6000)")
    pr.add_argument("--look-az", type=float, help="Beam azimuth from the velocity vector, degrees (default 0)")
    pr.add_argument("--look-el", type=float, help="Beam elevation, degrees, negative down (default -4)")
    pr.add_argument("--gamma-db", type=float, help="Ground backscatter gamma, dB (default -15, farmland)")
    pr.add_argument("--max-range-km", type=float, help="Farthest range (default 150 km)")
    pr.add_argument("--rcs", type=float, default=5.0, help="Target RCS for the detection chart, m2 (default 5)")
    pr.add_argument("--targets", help="Targets for the dwell: 'R_km,closing_ms[,rcs_m2];...' (default three)")
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("--pdw-out", help="Also write the pulse train as a pulse-word CSV (for the deinterleaver)")
    pr.add_argument("--json", help="Also write the results to this JSON file")
    pr.add_argument("--out", default="pd_radar.png")

    sc = sub.add_parser("sar-rfi-scan", help="Search a free Sentinel-1 archive (Planetary Computer, no account) for "
                                             "images of an area, find interference stripes in each, and map where "
                                             "lines from several passes cross: emitter candidates")
    sc.add_argument("products", nargs="*", help="Local products instead of searching (.SAFE, .zip, COG or image with "
                                                ".geo.json)")
    sc.add_argument("--at", help="Search around LAT,LON")
    sc.add_argument("--radius-km", type=float, default=150.0, help="Search radius around --at (default 150 km)")
    sc.add_argument("--bbox", help="Search a box W,S,E,N instead")
    sc.add_argument("--start", help="First day, YYYY-MM-DD (default: --days before --end)")
    sc.add_argument("--end", help="Last day, YYYY-MM-DD (default today, UTC)")
    sc.add_argument("--days", type=int, default=24, help="Period when --start isn't given (default 24 days)")
    sc.add_argument("--mode", default="IW", help="Sentinel-1 mode (default IW, the usual over land)")
    sc.add_argument("--max-images", type=int, default=16, help="Read at most this many, newest first, both "
                                                               "directions in turn (default 16)")
    sc.add_argument("--list", action="store_true", help="List the images found and stop")
    sc.add_argument("--pol", default="vv", help="Polarisation (default vv)")
    sc.add_argument("--decimate", type=float, default=16, help="Read the image reduced by about this much (default "
                                                               "16: 160 m pixels, a megabyte or two per image)")
    sc.add_argument("--cache", help="Cache folder (default ~/.ew_toolbox/sentinel1)")
    sc.add_argument("--threshold-db", type=float, default=4.0, help="How far a row must stand out (default 4 dB)")
    sc.add_argument("--stripes-per-image", type=int, default=8, help="Strongest stripes used from each image")
    sc.add_argument("--cluster-km", type=float, default=6.0, help="How close lines must pass to count as crossing "
                                                                  "at one point (default 6 km)")
    sc.add_argument("--min-passes", type=int, default=3, help="Passes whose lines must meet for a candidate "
                                                              "(default 3)")
    sc.add_argument("--max-p", type=float, default=0.01, help="Drop candidates whose lines could meet by chance with "
                                                              "more than this probability (default 0.01)")
    sc.add_argument("--demo", action="store_true", help="Synthetic images of two invented emitters instead")
    sc.add_argument("--json", help="Also write every stripe and candidate to this JSON file")
    sc.add_argument("--out", default="sar_rfi_scan.png")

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

    fr = sub.add_parser("frft-detect", help="Detect linear-FM pulses with the fractional Fourier transform, as a "
                                           "wideband ESM receiver would: peak loss, the oversampled fix, and "
                                           "detection curves; or scan a recording")
    fr.add_argument("--input", help="Scan this recording (SigMF, WAV or raw IQ) instead of the demo")
    fr.add_argument("--fs-mhz", type=float, help="Sample rate, MHz (from the file if it says; demo 1024)")
    fr.add_argument("--fmt", help="Raw IQ sample format (as for other commands: cf32, ci16, cu8 ...)")
    fr.add_argument("--block", type=int, default=1024, help="Samples per block (default 1024)")
    fr.add_argument("--rates", default="-64:8:64", help="Chirp rates to try, MHz/us: start:step:stop or a list")
    fr.add_argument("--pfa", type=float, default=1e-4, help="False-alarm probability over a block (default 1e-4)")
    fr.add_argument("--plain", action="store_true", help="Use N output samples, not the oversampled 2N")
    fr.add_argument("--trials", type=int, default=150, help="Monte Carlo trials per SNR in the demo")
    fr.add_argument("--out", default="frft_detect.png")

    lp = sub.add_parser("lpi", help="LPI radar interception: FMCW and polyphase codes in noise, read by Wigner-Ville "
                                    "and cyclic features; Schleher's intercept factor")
    lp.add_argument("--snr-db", type=float, default=0.0, help="Signal over noise per sample")
    lp.add_argument("--out", default="lpi.png")

    ru = sub.add_parser("radar-usage", help="What is a radar for? Infer its usage from its pulses: fuzzy membership, "
                                           "grey relational grades and evidence fusion against a library")
    ru.add_argument("--input", help="Pulse-word CSV of one emitter (or several with --split) instead of the demo")
    ru.add_argument("--split", action="store_true", help="Deinterleave the CSV into emitters first")
    ru.add_argument("--library", help="Your own usage library (JSON, as ew_toolbox/esm/data/radar_usages.json)")
    ru.add_argument("--top", type=int, default=3, help="Usages to list for each emitter")
    ru.add_argument("--accuracy", type=int, default=0, help="Also test on this many emitters drawn from the library")
    ru.add_argument("--seed", type=int, default=0)
    ru.add_argument("--out", default="radar_usage.png")

    iw = sub.add_parser("isrj-windows", help="Interrupted-sampling jamming with shaped slices (rectangular, Hann, "
                                            "Blackman, flat-top): how many false targets each makes and how even")
    iw.add_argument("--period-us", type=float, default=5.0)
    iw.add_argument("--width-us", type=float, default=1.0)
    iw.add_argument("--js-db", type=float, default=20.0)
    iw.add_argument("--windows", default="rect,hann,blackman,flattop", help="Comma-separated: rect, hann, hamming, "
                                                                            "blackman, flattop")
    iw.add_argument("--out", default="isrj_windows.png")

    dr = sub.add_parser("drfm-spurs", help="Spurs of a phase-quantised DRFM, 1 to 4 bits, against Pace's prediction")
    dr.add_argument("--out", default="drfm_spurs.png")
    kt = sub.add_parser("kiwi-tdoa", help="Locate any HF transmitter from GNSS-timed KiwiSDR recordings by time "
                                         "difference of arrival, with a frequency search and pair checks")
    kt.add_argument("--input", nargs="+", help="kiwirecorder IQ WAV files (--kiwi-wav) of one signal, instead of "
                                               "the demo")
    kt.add_argument("--receiver", action="append", metavar="NAME,LAT,LON",
                    help="A receiver's position, matched to a file by NAME in its file name (repeat)")
    kt.add_argument("--kind", default="psk", choices=["psk", "am", "noise"], help="Demo signal")
    kt.add_argument("--site", type=int, default=0, help="Demo transmitter 0-3")
    kt.add_argument("--receivers", type=int, default=8, help="Demo receivers (nearest the transmitter)")
    kt.add_argument("--doppler", type=float, default=0.4, help="Demo Doppler spread between paths, Hz")
    kt.add_argument("--bad-clock", type=int, default=1, help="Demo receivers with a stale GNSS time")
    kt.add_argument("--compare", action="store_true", help="Also compare both methods over many demo captures")
    kt.add_argument("--trials", type=int, default=8)
    kt.add_argument("--seed", type=int, default=2)
    kt.add_argument("--out", default="kiwi_tdoa.png")

    sd = sub.add_parser("stagger-dsr", help="Separate staggered emitters that share frequency and pulse width by "
                                           "their frames: sparse representation of the pulse train's autocovariance")
    sd.add_argument("--input", help="A pulse-word CSV (toa_s, ...) to deinterleave instead of the demo")
    sd.add_argument("--frame-us", default="100,1000", help="Range of frames to look for, us (default 100,1000)")
    sd.add_argument("--emitters", type=int, default=3)
    sd.add_argument("--miss", type=float, default=0.1, help="Share of pulses missed (demo)")
    sd.add_argument("--spurious", type=float, default=0.1, help="False pulses as a share of real ones (demo)")
    sd.add_argument("--jitter-us", type=float, default=0.1)
    sd.add_argument("--seed", type=int, default=1)
    sd.add_argument("--sweep", action="store_true", help="Also compare with SDIF and the PRI transform over miss rate")
    sd.add_argument("--trials", type=int, default=8, help="Scenes per point in the sweep")
    sd.add_argument("--out", default="stagger_dsr.png")

    ij = sub.add_parser("isrj", help="Interrupted-sampling repeater jamming of a linear-FM radar: the false-target "
                                     "comb, and blanking the slices")
    ij.add_argument("--period-us", type=float, default=5.0, help="Sampling period of the repeater")
    ij.add_argument("--width-us", type=float, default=1.0, help="Length of each stored slice")
    ij.add_argument("--repeats", type=int, default=1, help="Times each slice is sent back")
    ij.add_argument("--js-db", type=float, default=20.0, help="Jamming over the echo, per sample")
    ij.add_argument("--window", default="rect", help="Slice shape: rect, hann, hamming, blackman, flattop")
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

    sp = sub.add_parser("spyserver", help="SpyServer receivers: Airspy's public directory, and full-band IQ from a "
                                          "server with our own client (--demo: a local server into the band buffer)")
    sp.add_argument("--list", action="store_true", help="List servers from the public directory")
    sp.add_argument("--directory", default=None, help="A saved directory JSON to list instead of fetching it")
    sp.add_argument("--near", default=None, metavar="LAT,LON", help="With --list: nearest first")
    sp.add_argument("--n", type=int, default=15, help="With --list: how many to show")
    sp.add_argument("--host", default=None, help="A server to record from")
    sp.add_argument("--port", type=int, default=5555)
    sp.add_argument("--freq-mhz", type=float, default=None, help="Centre frequency (the server's own if it doesn't "
                                                                 "let guests tune)")
    sp.add_argument("--rate-khz", type=float, default=250.0, help="Largest IQ rate wanted")
    sp.add_argument("--seconds", type=float, default=10.0, help="How long to record (at most 60)")
    sp.add_argument("--demo", action="store_true", help="Stream from a local simulated server into the band buffer")
    sp.add_argument("--seed", type=int, default=2)
    sp.add_argument("--out", default="spyserver_capture", help="Base name of the SigMF recording")

    lc = sub.add_parser("live-check", help="Check the internet-receiver tools on real signals: the SpyServer and "
                                           "KiwiSDR directories, a SpyServer recording boxed and named in the band "
                                           "buffer, and KiwiSDR TDOA on WWV, whose place is known; one report file")
    lc.add_argument("--near", default=None, metavar="LAT,LON", help="Prefer receivers near here")
    lc.add_argument("--freq-mhz", type=float, default=None, help="SpyServer centre frequency (default: the server's own)")
    lc.add_argument("--seconds", type=float, default=30.0, help="Seconds to record from each receiver (at most 60)")
    lc.add_argument("--kiwi-mhz", type=float, default=10.0, help="WWV frequency for the TDOA check: 5, 10, 15 or 20")
    lc.add_argument("--kiwiclient", default=None, help="Folder with kiwirecorder.py (else EW_TOOLBOX_KIWICLIENT)")
    lc.add_argument("--skip-spyserver", action="store_true")
    lc.add_argument("--skip-kiwi", action="store_true")
    lc.add_argument("--out", default="live_check", help="Folder for the report, figures and recordings")

    bb = sub.add_parser("band-buffer", help="Keep the last minute of the whole band, box every signal on its "
                                            "waterfall, and name each, even after it has gone off the air")
    bb.add_argument("--input", help="A recording (SigMF, WAV or raw) to stream through the buffer instead of the demo")
    bb.add_argument("--fmt", default=None)
    bb.add_argument("--fs", type=float, default=None, help="Sample rate (Hz): the file's if it says, else 96 kHz demo")
    bb.add_argument("--channel", type=int, default=0)
    bb.add_argument("--start", type=int, default=0)
    bb.add_argument("--samples", type=int, default=None)
    bb.add_argument("--seconds", type=float, default=60.0, help="How much band to keep")
    bb.add_argument("--box", default=None, metavar="T0,T1,FLO,FHI", help="Also identify your own box: seconds and Hz "
                                                                        "from the centre")
    bb.add_argument("--threshold-db", type=float, default=4.0)
    bb.add_argument("--seed", type=int, default=1)
    bb.add_argument("--out", default="band_buffer.png")

    si = sub.add_parser("signal-id", help="Name a signal's modulation among 15 classes (PSK, QAM, MSK, FSK, OFDM, CW, "
                                          "SSB, AM, FM, chirp), with its measurements and the evidence, or Unknown")
    si.add_argument("--input", help="A recording (SigMF, WAV or raw) to identify instead of the demo")
    si.add_argument("--fmt", default=None)
    si.add_argument("--fs", type=float, default=None, help="Sample rate (Hz) if the file does not say it")
    si.add_argument("--channel", type=int, default=0)
    si.add_argument("--start", type=int, default=0, help="First sample")
    si.add_argument("--samples", type=int, default=None)
    si.add_argument("--centre-hz", type=float, default=0.0, help="Box centre, Hz from the recording's centre")
    si.add_argument("--width-hz", type=float, default=None, help="Box width, Hz (default: the whole recording)")
    si.add_argument("--snr", type=float, default=15.0, help="Demo SNR in each signal's occupied bandwidth, dB")
    si.add_argument("--show", default="MFSK", help="Demo class whose evidence to draw")
    si.add_argument("--curves", default=None, metavar="PNG", help="Also measure recognition curves and save them")
    si.add_argument("--snrs", default="0,3,5,7,10,15,20,30,40")
    si.add_argument("--trials", type=int, default=20)
    si.add_argument("--fading", default=None, help="Curves through an HF fading channel first: good, moderate, poor, "
                                                   "flutter or an ITU-R F.1487 name such as mid-disturbed")
    si.add_argument("--seed", type=int, default=1)
    si.add_argument("--out", default="signal_id.png")

    mi = sub.add_parser("mode-id", help="Name the HF mode (RTTY, SITOR, DSC, PSK31, FT8, ALE, MIL-STD-188-110, STANAG "
                                        "4285, HFDL, DRM, WEFAX...) from public standards: proved by a sync, frame, "
                                        "code or rate test, probable, or unknown")
    mi.add_argument("--input", help="A recording (SigMF, WAV or raw) to name instead of the test signals")
    mi.add_argument("--fmt", default=None)
    mi.add_argument("--fs", type=float, default=None, help="Sample rate (Hz) if the file does not say it")
    mi.add_argument("--channel", type=int, default=0)
    mi.add_argument("--start", type=int, default=0, help="First sample")
    mi.add_argument("--samples", type=int, default=None)
    mi.add_argument("--centre-hz", type=float, default=0.0, help="Box centre, Hz from the recording's centre")
    mi.add_argument("--width-hz", type=float, default=None, help="Box width, Hz (default: the whole recording)")
    mi.add_argument("--list", action="store_true", help="List the modes, their proof tests and sources")
    mi.add_argument("--snr", type=float, default=15.0, help="Test signals' SNR in their occupied bandwidth, dB")
    mi.add_argument("--curves", action="store_true", help="Also measure how often each mode is named right")
    mi.add_argument("--snrs", default="5,10,15,20,30")
    mi.add_argument("--trials", type=int, default=5)
    mi.add_argument("--fading", default=None, help="Curves through an HF fading channel: good, moderate, poor...")
    mi.add_argument("--out", default="mode_id.png")

    cy = sub.add_parser("cyclic-spectrum", help="Spectral correlation and coherence by the FFT accumulation method: "
                                                "the non-conjugate and conjugate planes, their cycle-frequency "
                                                "profiles, and the cyclic check the signal identifier makes")
    cy.add_argument("--input", help="A box (SigMF, WAV or raw) to analyse instead of the demo")
    cy.add_argument("--fmt", default=None)
    cy.add_argument("--fs", type=float, default=None, help="Sample rate (Hz) if the file does not say it")
    cy.add_argument("--channel", type=int, default=0)
    cy.add_argument("--start", type=int, default=0, help="First sample")
    cy.add_argument("--samples", type=int, default=None)
    cy.add_argument("--nfft", type=int, default=64, help="Channels of the first transform (frequency resolution)")
    cy.add_argument("--alpha-max-hz", type=float, default=None, help="Show cycle frequencies up to this")
    cy.add_argument("--channel-model", default="poor", help="HF channel for the demo (good, moderate, poor...)")
    cy.add_argument("--out", default="cyclic.png", help="Figure; the demo writes one per signal, _bpsk and _qpsk")

    vd = sub.add_parser("vdsl-check", help="VDSL2 leaking from telephone lines, by its DMT symbols' cyclic extension, "
                                           "with each tone's state and the notched amateur bands; and the "
                                           "inverted-sideband check of the mode namer")
    vd.add_argument("--input", help="A wide recording (SigMF, WAV or raw) to check instead of the demo")
    vd.add_argument("--fmt", default=None)
    vd.add_argument("--fs", type=float, default=None, help="Sample rate (Hz) if the file does not say it")
    vd.add_argument("--channel", type=int, default=0)
    vd.add_argument("--start", type=int, default=0, help="First sample")
    vd.add_argument("--samples", type=int, default=None)
    vd.add_argument("--centre-mhz", type=float, default=None, help="The recording's real centre frequency, for tone "
                                                                    "numbers, bands and notches")
    vd.add_argument("--out", default="vdsl_check.png")

    br = sub.add_parser("bit-reader", help="Read bits out of an unknown FSK or PSK signal: symbol rate, bits, frame "
                                           "length, and the character code (ITA2, ASCII, CCIR 476, DSC) found blind")
    br.add_argument("--input", help="A recording (SigMF, WAV or raw) to read instead of the five test signals")
    br.add_argument("--fmt", default=None)
    br.add_argument("--fs", type=float, default=None, help="Sample rate (Hz) if the file does not say it")
    br.add_argument("--channel", type=int, default=0)
    br.add_argument("--start", type=int, default=0, help="First sample")
    br.add_argument("--samples", type=int, default=None)
    br.add_argument("--centre-hz", type=float, default=0.0, help="Box centre, Hz from the recording's centre")
    br.add_argument("--width-hz", type=float, default=None, help="Box width, Hz (default: the whole recording)")
    br.add_argument("--kind", choices=["fsk", "bpsk", "qpsk"], default=None, help="Default: from the signal identifier")
    br.add_argument("--baud", type=float, default=None, help="Symbol rate (default: measured)")
    br.add_argument("--snr", type=float, default=15.0, help="Test signals' SNR in their occupied bandwidth, dB")
    br.add_argument("--out", default="bit_reader.png")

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

    sa = sub.add_parser("specan-data", help="Rebuild the mock spectrum analyzer's scene (docs/specan/data/specan.json) from the mission on "
                                            "the invented coast, or write the whole analyzer as one HTML file")
    sa.add_argument("--out", default=None, help="Folder for specan.json (default: docs/specan/data in this checkout)")
    sa.add_argument("--html", default=None, metavar="FILE", help="Also write the analyzer, its data and fonts as one HTML file that opens anywhere")
    sa.add_argument("--seed", type=int, default=5)

    ci = sub.add_parser("cmo-install", help="Copy the live bridge's Lua scripts into Command: Modern Operations' Lua folder")
    ci.add_argument("--cmo", default=None, help="CMO's folder (default: the Steam install under Program Files (x86))")

    cl = sub.add_parser("cmo-live", help="Serve the spectrum analyzer on this computer, fed live from CMO through the bridge "
                                         "(open http://127.0.0.1:8781/specan/?live)")
    cl.add_argument("--cmo", default=None, help="CMO's folder (default: the Steam install under Program Files (x86))")
    cl.add_argument("--inst", default=None, help="The bridge file to watch (default: <cmo>/ImportExport/ewtb_live.inst)")
    cl.add_argument("--rx", nargs="+", default=None, metavar="NAME", help="Receivers: player-side units whose names contain these "
                                                                         "(default: up to 8, aircraft first)")
    cl.add_argument("--port", type=int, default=8781)
    cl.add_argument("--record", default=None, metavar="FILE", help="Also append every snapshot to this file, to replay later")
    cl.add_argument("--replay", default=None, metavar="FILE", help="Play a recorded file instead of watching CMO")
    cl.add_argument("--demo", action="store_true", help="Play a synthetic recording (no CMO needed)")
    cl.add_argument("--speed", type=float, default=10.0, help="Replay speed, times scenario time (default 10)")
    cl.add_argument("--db", default=None, metavar="FILE", help="CMO database to take signal parameters from (default: the one in "
                                                              "<cmo>/DB whose sensor names match the scenario)")
    cl.add_argument("--no-db", action="store_true", help="Use generic emitters only, not CMO's database")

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


def _run_scene_command(args) -> None:
    if args.cmd == "ops-mission":
        from ..ops import mission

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
            from ..ops import spread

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
            from ..ops import play
            from ..tacview.scenes import record_mission

            _save_acmi(record_mission(*play(run=args.run or "protected", seed=args.seed)), args.acmi)
        return
    if args.cmd == "cmo-install":
        import os

        from ..cmo.bridge import DEFAULT_CMO, install

        lua = os.path.join(args.cmo or DEFAULT_CMO, "Lua")
        if not os.path.isdir(lua):
            raise SystemExit(f"No Lua folder at {lua}. Give CMO's folder with --cmo.")
        for path in install(lua):
            print(f"Copied {path}")
        print("In CMO, open the scenario in the editor and run in the Lua console:  ScenEdit_RunScript('ewtb_install.lua')")
        return
    if args.cmd == "cmo-live":
        import os
        import tempfile

        from ..cmo.bridge import DEFAULT_CMO, inst_path
        from ..cmo.server import serve

        replay_file = args.replay
        if args.demo:
            from ..cmo.demo import write

            replay_file = write(os.path.join(tempfile.gettempdir(), "ewtb_demo.txt"))
        from ..cmo.db import find

        inst = args.inst or inst_path(args.cmo or DEFAULT_CMO)
        db_paths = [] if args.no_db or args.demo else [args.db] if args.db else find(args.cmo or DEFAULT_CMO)
        serve(inst=inst, replay_file=replay_file, port=args.port, receivers=args.rx, record_file=args.record, speed=args.speed,
              db_paths=db_paths)
        return
    if args.cmd == "specan-data":
        import json

        from ..specan.page import DOCS, single_file, write_data

        print("Building the analyzer's scene: six runs of the mission, and the loss over the relief on every path...", flush=True)
        path = write_data(args.out or f"{DOCS}/specan/data", log=print, seed=args.seed)
        if args.html:
            with open(path, encoding="utf-8") as f:
                single_file(args.html, json.load(f), log=print)
        return
    if args.cmd == "web-data":
        from ..web import STRAIT, fetch_terrain, write_scenes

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
            from ..web.wide import PACIFIC, read_land, read_topography

            meta = PACIFIC.bake(args.out, *read_topography(args.wide_topo), read_land(*args.wide_land) if args.wide_land else None)
            print(f"Baked the wide sheet: {meta['window']['w']} x {meta['window']['h']} cells, highest {meta['highest_m']} m, deepest {meta['deepest_m']} m")
        print("Running the scenes (about two and a half minutes; most of it is the mission's averages, which --plays shortens)...", flush=True)
        write_scenes(args.out, STRAIT, log=print, detail=args.detail, plays=args.plays)
        print(f"Saved the demo's data to {args.out}")
        return
    if args.cmd == "tacview-stream":
        from ..tacview import serve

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
        from ..satcom import demos

        lines, figs, _ = demos.run_link(args.dish_m, args.power_w, args.rate_mbps, args.noise_temp_k, args.need_db,
                                        r001_mm_h=args.rain_mm_h, availability_pct=args.availability,
                                        jammer_dbw=args.jammer_dbw)
        key = "link"
    elif args.cmd == "satcom-locate":
        from ..satcom import demos

        lines, figs, _ = demos.run_locate(args.emitter_km, args.sigma_tdoa_us, args.sigma_fdoa_mhz,
                                          tuple(float(x) for x in args.hours.split(",")), args.trials, args.seed)
        key = "locate"
    else:
        from ..engage import demos

        lines, figs, run = demos.run_engage(args.episodes, args.seed, log=lambda m: print(m, flush=True))
        key = "engage"
        if args.acmi:
            from ..tacview.scenes import record_engagement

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

    from ..sea import demos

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

    from ..df import demos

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

    from .. import recordings
    from ..df import arrays, estimate, files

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

    from ..sar import demos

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

    from .. import terrain as tr
    from ..satcom.link import fspl_db
    from ..terrain.plots import plot_profile, plot_viewshed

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
