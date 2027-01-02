# Changelog

## Unreleased

- **Examples gallery** ([live](https://hongselectronics.github.io/ew_toolbox/examples/), `docs/examples/`,
  `tools/build_examples.py`): all 42 Spyder scripts as their cells, with each cell's saved output from desktop Python.
  Run runs a cell in the browser (the lab's Pyodide worker), after any earlier cells not yet run; the code can be
  edited; Reset clears the variables. Each script opens in Colab (a generated notebook that installs the toolbox
  first) and downloads as its `.py`. `tests/test_examples_gallery.py` keeps the code shown equal to the scripts;
  outputs are refreshed with each release. The lab's Python gained `reset()`, and `plt.show()` no longer prints
  Matplotlib's non-interactive warning there.
- `sar.rfi` ran only on 64-bit NumPy: its pulse counts went to `np.repeat` as int64, which a 32-bit build (Pyodide)
  refuses. Found by running every example in the browser; the other 40 that can run there all did.

- **The toolbox in the browser** ([lab](https://hongselectronics.github.io/ew_toolbox/lab/), `docs/lab/`,
  `docs/browser_lab.md`, `tools/build_lab.py`): the package on Pyodide (Python 3.14, NumPy, Matplotlib) in a Web
  Worker. Make a test signal or open a recording, drag a band out of its spectrum, and name its mode, read its bits,
  identify it or show its cyclic spectrum; run any offline `ew-toolbox` command or a Python snippet. The guides'
  command blocks link to it ("Run in the browser"). The package comes as a reproducible zip rebuilt with each
  release; `docs/lab/lab_glue.py` is tested in CPython (`tests/test_lab.py`).
- The signal identifier's slow AGC and envelope use a running sum instead of a direct convolution: the same
  answers (to 1e-14), in O(n) rather than O(n k). On some CI machines a 0.3 s window on a fast-sampled box took
  minutes; `tests/test_examples.py` now runs each script under faulthandler, so a timeout prints where it was.
- The bit reader refuses a symbol rate that does not fit the box (above half the sample rate).
- `recordings.read_wav` reads one-channel WAV (a receiver's audio, returned as its analytic signal) and 8, 24 and
  32-bit PCM as well as 16-bit.
- **The cyclic spectrum** (`ew-toolbox cyclic-spectrum`, `ew_toolbox/modclass/cyclo.py`,
  `examples/42_cyclic_spectrum.py`, `docs/cyclic_spectrum.md`): non-conjugate and conjugate spectral coherence by the
  FFT accumulation method, averaged in magnitude over blocks so fading does not wash it out; cycle-frequency
  profiles; the symbol rate, twice the carrier and the side features a symbol rate either side.
- The signal identifier checks its QPSK, 8PSK, QAM and OQPSK answers against the cyclic spectrum and drops a class
  that fails (`identify(..., cyclic=True)` by default). White noise: unchanged, point for point. Good, moderate and
  poor channels: confident wrong answers 638 to 533, right 954 to 972; faded MSK is no longer called OQPSK (115 wrong
  to 45) nor faded 4FSK 8PSK in the moderate and poor channels (19 to 0). Faded QPSK is still called QAM.
  The mode namer, which uses the identifier, proves 34.2 % of its 4,560 test signals instead of 33.2 %.
- **The mode namer, tested** ([live page](https://hongselectronics.github.io/ew_toolbox/recognition/),
  `docs/recognition/`, `tools/build_recognition.py`): 4,560 test signals (19 modes, 0 to 30 dB, white noise and three
  F.1487 channels) as a heatmap by mode and SNR, a confusion matrix, and a reliability diagram. `modes.trials()`
  returns one record per test signal.
- **Calibrated confidence for the mode namer**: "proved" names were right 97.4 % of the time, "probable" ones 97.3 %
  (said at 75 %), the weakest probable ones 36 %. Each name now says so (`Naming.chance_right`,
  `modes.CHANCE_RIGHT`); held out, the correction cut the expected calibration error from 6.0 to 1.4 points.
- **HF channel explorer** ([live page](https://hongselectronics.github.io/ew_toolbox/channel/), `docs/channel/`): the
  Watterson channel of `ew_toolbox.hf.fading` in the browser. Its response |H(f, t)| scrolls past across 3 kHz, the
  two FSK tones fade out of step, the scattering function shows the two paths, and a PSK constellation smears as the
  echo grows past half a symbol; a receiver that follows the fading (AGC and carrier loop, 20 dB of gain) takes away
  flat fading but not the smear. Presets from ITU-R F.1487 and CCIR 520. The page's model agrees with the Python
  channel (`tests/test_channel_page.py`: presets, response, pulse, two-path PSK, and the taps' power, Rayleigh depth
  and Doppler width).

## 0.10.0 (2027-01-01)

- **VDSL2 leakage and the inverted sideband** (`ew-toolbox vdsl-check`, `ew_toolbox/modclass/vdsl.py`,
  `examples/41_vdsl_sideband.py`, `docs/vdsl_sideband.md`): VDSL2 (ITU-T G.993.2) found in a wide box by its DMT
  symbols' cyclic extension (fold contrast 49 to 78 for leakage 0 to 10 dB over the noise, 2 to 3.5 for noise), each
  tone on or off from symbol-aligned transforms, its band of plan 998 and the notched amateur bands; VDSL2 is the
  mode namer's 19th mode. The mode namer tries the mirror image of a signal whose proof fails and names it "(inverted
  sideband)"; FT8's Costas proof now knows which way round it is (59 % as sent, 26 % mirrored, 6 % for noise). After
  DecSIG; no code taken.
- **Mode namer** (`ew-toolbox mode-id`, `ew_toolbox/modclass/modes.py`, `examples/40_mode_id.py`, `docs/mode_id.md`):
  HF modes from their published standards, each with a test-signal generator; a name is "proved" only by a test
  for the mode's own structure (ITA2, CCIR 476 or DSC words read, FT8's Costas arrays, AX.25 flags, STANAG 4285's
  and MIL-STD-188-110's frames, DRM's cyclic prefix, the weather-fax line rate, PSK31's and ALE's exact rate and
  tones, time-signal marks, Morse timing), else "probable" or "unknown". In white noise no wrong name at any SNR and
  all 95 test signals right at 20 dB (75 proved); through fading, 0 to 7 wrong in 95 and the rest unknown. After
  DecSIG; no code taken.
- **Bit reader** (`ew-toolbox bit-reader`, `ew_toolbox/modclass/bits.py`, `examples/39_bit_reader.py`,
  `docs/bit_reader.md`): for an unknown two-tone FSK, BPSK or QPSK signal, the symbol rate (with the doubled rate of
  1.5 stop bits caught from the run lengths), the bits, frame lengths from their autocorrelation, and the character
  code found blind with both polarities and bit orders: ITA2 and ASCII start-stop (stop length measured), CCIR 476,
  the DSC ten-bit code and synchronous ASCII, scored against what random bits give; readable strings listed. After
  DecSIG's reader of unknown signals; no code taken.
- **HF fading channels** (`ew-toolbox hf-fading`, `ew_toolbox/hf/fading.py`, `examples/38_hf_fading.py`,
  `docs/hf_fading.md`): the Watterson two-path model of ITU-R F.1487 with Gaussian Doppler spectra, all of its
  Table 1 and the CCIR 520 names; the identifier's test signals and recognition curves take a channel
  (`signal-id --curves --fading poor`). Measured: fading costs the identifier most of its FSK classes, QPSK and FM.
- The signal identifier now has a **slow AGC** for fading: when the power over 0.3 s swings by more than a fifth and
  the signal is not keyed, the box is divided by its slow RMS first. In white noise the curves are point for point
  the same; in the poor channel 54 of 120 test signals are named right instead of 34.
## 0.9.0 (2026-12-31)

- **Live check on real signals** (`ew-toolbox live-check`, `ew_toolbox/sources/live_check.py`): the SpyServer and
  KiwiSDR directories, a SpyServer recording boxed and named in the band buffer, the strongest signal's evidence,
  and KiwiSDR TDOA on WWV, whose place is known, all written to one report; tested offline against a local server
  and simulated recordings.
- **Docs site** (`docs/guide/`, on the project site at `/guide/`): every guide rendered from its markdown in the
  browser, with navigation by area, a page outline, search across the guides and the API, and an API reference read
  from the source by `tools/build_docs_site.py` (which writes `docs/guide/site.json` and `api.json`; run it after
  adding a guide or a module, and `tests/test_docs_site.py` says when it's needed).
- **Live phased-array echo page** (`docs/echo/`, on the project site at `/echo/`): scan angle, spacing, columns,
  tilt, the two reflections, phase-shifter bits, reciprocity, a hidden face and Taylor weights, with the three echo
  terms, Bragg directions, a top view and the detection range updating as you drag; six presets from the guide. The
  model in `docs/echo/js/model.js` is `array_rcs` line for line.
- **How far away a radar sees an array** (`ew-toolbox antenna-rcs --part range`): the radar range equation with
  Albersheim's detection SNR, against the 32 by 32 array face-on, tilted and treated, with the radar horizon.
- **Radar cross section of antennas** (`ew-toolbox antenna-rcs --part load | array | checkerboard`,
  `ew_toolbox/array/rcs.py`, `examples/37_antenna_rcs.py`, `docs/antenna_rcs.md`), after Liu, Jia and Gong: one
  antenna's structural and antenna modes against its load, with the antenna's own mismatch; a phased array's echo as
  the plate, a reflection term and a phased term that follows the beam; Bragg lobes at half the grating-lobe
  spacing, phase-quantization lobes, an oblique installation with and without low sidelobes; checkerboards of two
  reflectors, AMCs and polarization-rotating cells.
- **Arrays on curves and thinned arrays** (`ew-toolbox array --part conformal | thinned`, `ew_toolbox/array/shaped.py`,
  `examples/36_array_shapes.py`, `docs/array.md`): elements on convex and concave arcs with their own normals, steered
  from their exact positions; a concave arc focusing at its centre; a ring round a mast with the facing sector switched
  on, against four flat faces; Chen and Schmiedel's four thinned layouts; random thinning against the
  ``(1 - f) / (f N)`` average sidelobe, and density tapering (Willey).
- **Near-field focusing and planar arrays** (`ew-toolbox array --part focus | planar`, `ew_toolbox/array/nearfield.py`,
  `examples/35_array_focus.py`, `docs/array.md`): the field of every element at every point; focusing phases from
  the exact distance against far-field steering; reactive and Fraunhofer distances; patterns on an arc; the focal spot,
  depth of focus and focal shift; binomial weights and the asymmetric weights of Chen and Schmiedel, compared with a
  Chebyshev taper of equal beamwidth; planar grids with separable weights, far field over direction cosines.
- **A shorter README**: install, a few commands to try, and the parts grouped by area with their commands and guides,
  in 145 lines instead of 1,493. Nothing was dropped: the long walk-through moved to `docs/tools.md`, the diagram and
  file layout to `docs/layout.md`, and the references to `docs/references.md`.
- **SpyServer source** (`ew-toolbox spyserver`, `ew_toolbox/sources/spyserver.py`, `examples/34_spyserver.py`,
  `docs/sources.md`): Airspy's public directory (cached), server choice by frequency, free slots and whether guests may
  tune; our own client for the SpyServer protocol (hello, settings, IQ in four formats, lost messages from sequence
  numbers, a 60 s cap, no retuning of fixed servers); recordings saved as SigMF; a local test server speaking the
  same protocol, streamed into the band buffer by `--demo`. Not yet run against a real server.
- **The last minute of the band** (`ew-toolbox band-buffer`, `ew_toolbox/search/retro.py`, `examples/33_band_buffer.py`,
  `docs/band_buffer.md`): a ring buffer of the whole band that knows every sample's time and survives dropped
  samples; boxes cut from it after the fact; boxes found by themselves (per-frequency floor, runs tracked across
  rows with a hang time, swept tracks joined, each box widened to its long-time average); every box named by the
  signal identifier. Also in the identifier: boxes cut near the band edge no longer wrap, the floor ignores the empty
  bins of a cut box, and the chirp ridge tries three frame lengths. After SignalAssassin; no code taken.
- **Signal identifier** (`ew-toolbox signal-id`, `ew_toolbox/modclass/identify.py`, `ew_toolbox/modclass/signals.py`,
  `examples/32_signal_id.py`, `docs/signal_id.md`): fifteen classes (BPSK, QPSK, OQPSK, 8PSK, QAM, MSK, 2FSK, 4FSK,
  MFSK, Multicarrier, CW, SSB, AM, FM, Chirp), Noise and Unknown below 50 %, from lines in powers of the signal, the
  envelope, I/Q timing, cumulants, tone combs, the spectrogram ridge and a cyclic prefix; measurements and a sentence
  of evidence with each answer; boxes cut from wider recordings; test signals of every class and recognition curves
  with confident wrong answers counted. After SignalAssassin's classes and Unknown rule; no code taken.
- **TDOA for any HF transmitter from KiwiSDR recordings** (`ew-toolbox kiwi-tdoa`, `ew_toolbox/geoloc/hf_tdoa.py`,
  `examples/31_kiwi_tdoa.py`, `docs/kiwi_tdoa.md`): recordings put on one GNSS time grid; each pair's delay from
  the cross-ambiguity function over quarter-second segments, with the frequency difference searched; pair delays
  checked by a least-absolute-deviations fit of one arrival per receiver; a skywave grid fix with receivers that
  disagree dropped (one or two at a time); CEP50 and CEP90. Compared with one correlation per pair on simulated
  two-mode skywave captures. After SignalAssassin's description; no code taken.
- **FrFT chirp detection** (`ew-toolbox frft-detect`, `ew_toolbox/lpi/frft.py`, `examples/27_frft_detect.py`,
  `docs/frft.md`): the fractional Fourier transform (Ozaktas et al.), the amplitude detector over a set of chirp
  rates with a Rayleigh threshold, the peak loss between output samples in closed form, and the oversampled output
  that recovers most of it (Barth et al. 2026); scans recordings.
- **Airborne pulse-Doppler radar** (`ew-toolbox pd-radar`, `ew_toolbox/pdradar/`, `examples/26_pd_radar.py`,
  `docs/pdradar.md`).
  - PRF classes, eclipsing and main-lobe-notch blind zones under an m-of-n rule, and a search for the PRF set with
    the fewest blind zones.
  - Ground clutter from constant-gamma ground on a 4/3 Earth with an altitude return, folded into each PRF's range
    gates and Doppler filters, and the probability of detection over range and closing speed.
  - Range and speed ambiguity resolution (Chinese remainder, coincidence, 2-D unfolding), one simulated dwell with
    a clutter-map detector, and the pulse train as pulse words, classified as dwell-and-switch by the PRI
    classifier. Idea from DecRADAR; no code taken.
- **Shaped ISRJ slices** (`ew-toolbox isrj-windows`, `isrj --window`): rectangular, Hann, Hamming, Blackman and
  flat-top slices; false-target strengths from the window's spectrum, compared with a simulated matched filter;
  how many lie within 3 and 6 dB of the strongest and how evenly (after Liao et al. 2026).
- **Sentinel-1 interference scan** (`ew-toolbox sar-rfi-scan`, `ew_toolbox/sar/scan.py`,
  `ew_toolbox/sources/sentinel1.py`, `examples/25_sar_rfi_scan.py`).
  - Searches Microsoft's Planetary Computer (no account) for Sentinel-1 images of an area and dates and reads each
    image's reduced copy straight from the cloud file by byte range, with its ground control points; reads are cached.
  - Finds the stripes in every image and the points where lines from several passes meet, keeps those with both
    pass directions and a low chance of being a coincidence, and maps them. Slices of one pass count once.
  - Also runs on local products. Tested on synthetic images and archive-format files; not yet run against the live
    archive.
- **Staggered emitters by sparse frames** (`ew-toolbox stagger-dsr`, `ew_toolbox/deinterleave/sparse.py`,
  `examples/29_stagger_dsr.py`, `docs/stagger_dsr.md`): the pulse train's autocovariance fitted as a sparse sum of
  frame combs (non-negative LASSO by FISTA), pulses assigned by periodicity score, frames refined by the sharpest
  fold and each emitter's cycle recovered; compared with SDIF and the PRI transform (after Feng et al. 2026).
- **TIFF reader for cloud reads** (`ew_toolbox/sar/cog.py`): classic and BigTIFF, tiles or strips, Deflate, LZW,
  PackBits and Zstandard, both predictors, overviews, ground control points, and reads over HTTP by byte range.
  Checked against files written by GDAL and Pillow. `sar-rfi-detect` now reads compressed TIFFs through it.

- **Radar usage inference** (`ew-toolbox radar-usage`, `ew_toolbox/esm/usage.py`, `examples/30_radar_usage.py`,
  `docs/radar_usage.md`): features of a deinterleaved emitter (RF, PRF, pulse width, their modulations, scan),
  fuzzy membership in a generic, editable usage library, grey relational grades and Dempster-Shafer fusion; how
  unlike the library an emitter is; tested against a plain lookup (after Guo et al. 2026).
- **HF radar analyser** (`ew_toolbox/hfradar/`, its own command `hf-radar-analyser`, and
  `examples/24_hf_radar_analyser.py`). Inspired by uhf_satcom's HF Radar Analyser (https://x.com/uhf_satcom).
  - Finds the radar signals in a wideband recording and cuts each into a channel of its own.
  - Measures each one: rate to a few parts in a million, pulse, sweep, waveform (swept pulses, continuous sweep,
    switched sweep, plain or coded pulses), widths, SNR, pulse timing against an even clock, and paths in delay and
    Doppler.
  - Works out what the numbers mean for the radar: range cell, unambiguous range, speed, compression, and a rough
    distance from the hop delays.
  - Names each signal from a radar list of 17 entries built from open sources (IARU Monitoring System, Signal
    Identification Wiki and others, each entry citing its own); a list of your own can add to it.
  - Merges stretches of listening, and flags one radar on several frequencies.
  - Where is it: locates a radar from GNSS-timed recordings at several receivers (one matched filter for all,
    arrival phases, a skywave delay model, grid search with a 95 % area, the list's sites checked), with a world map.
- **Sources** (`ew_toolbox/sources/`): internet receivers into captures, KiwiSDR first. Reads and writes KiwiSDR's
  GNSS-stamped IQ WAV files (true sample rate and sample times from the stamps), parses the public receiver list,
  chooses free receivers with GNSS time, and records through KiwiSDR's own `kiwirecorder.py`, run as a separate
  program. The list's page format and several recorder flags are untested against real receivers.
- The radar measurement now works when a swept signal is wider than the channel (a 12 kHz KiwiSDR passband), taking
  the noise floor from the gaps between pulses.
  - Tested on synthetic signals only so far.
- **Spectrum analyzer** (`docs/specan/`, `ew_toolbox/specan/`, `specan-data`): what an analyzer on any receiver in
  the mission would show, swept or real-time.
  - Emitters with notional signal parameters for the mission's radars, decoys, radio link, satellite terminal and
    jammers, with timelines from each run (radiating, locks and the shorter pulse when locked, losses), and the
    knife-edge loss over the relief on every path.
  - Swept model: per-bucket look time, pulse lines, desensitization `20 log10(1.5 tau RBW)`, line spectra at RBW
    under PRF / 3, frequency agility and hopping, peak, sample and RMS detectors, kTB + NF floor.
  - Real-time model: FFT spectra drawn as a density display with persistence.
  - The browser view computes everything itself; the Python model is the reference and a test compares the two.
  - `ew-toolbox specan-data --html FILE` writes the analyzer, its data and fonts as one HTML file.
- **Live from Command: Modern Operations** (`ew_toolbox/cmo/`, `cmo-install`, `cmo-live`): a Lua bridge for the
  Steam edition writes a snapshot of the scenario into an `ImportExport` unit file's comment every 2 s; Python
  watches it, turns active radars into generic emitters by role and range, and serves the analyzer locally with the
  scenario, marking the emitters the player's side has heard. `--record`, `--replay` and `--demo` (synthetic).
  With the game's own SQLite database (picked by matching sensor names), each sensor gets its listed band,
  peak power, pulse width, PRF, beamwidths and scan; jammers with a frequency range come in as noise. Read
  locally only; nothing from it is stored.

### Added

- **Interference stripes in real products** (`ew_toolbox/sar/products.py`, `sar-rfi-detect`):
  - reads Sentinel-1 ground-range products (`.SAFE` or `.zip`) or any image with a `.geo.json` sidecar;
  - a TIFF reader for uncompressed strip and tile layouts that averages the image down while reading, plus a
    writer;
  - finds stripes block by block across the swath;
  - crosses the stripes' ground lines from two or more products to locate the emitter, with an error ellipse;
  - `synthetic_safe` and `--demo` make a synthetic pair from the `sar-rfi` model. Tested on synthetic products
    only so far.

- `hf-area` uses ITU-R P.533's long-distance method for receivers past 9,000 km, blended with the hops from 7,000,
  and matches `hf-link` there exactly. `p533long.long_paths` works out many paths in one batch (468 paths in
  0.4 s), so a whole-world map at 3 degrees takes about 12 seconds.

- **Live demo, Radar image: Locate.** A seventh scenario in the picker: a C-band satellite passes north over the
  1 kW jammer, then on another day south. Each pass's stripe is drawn on the chart as the satellite crosses it,
  the panel builds both images strip by strip, and the two stripes' centre lines cross 125 m from the jammer,
  inside a 95 % ellipse of 1,074 by 170 m (`ew_toolbox.web.radar.locate`, from `ew_toolbox.sar.rfi`).

### Changed

- `ew_toolbox/cli.py` is now the package `ew_toolbox/cli/`: the parser and the dispatch in `__init__.py`, and each
  area's commands in its own module (`_hf`, `_geoloc`, `_scenes`, `_iq`, `_deinterleave`). The `ew-toolbox`
  command, `python -m ew_toolbox.cli` and `from ew_toolbox.cli import main` work as before.
- The tests run in parallel with pytest-xdist (`python -m pytest -n auto`), now in the `dev` extra, and CI uses it.

### Fixed

- Two tests of the missing-driver messages (`test_hw_check_with_and_without_drivers`, `test_missing_driver_message`)
  failed on a computer with UHD installed when run in parallel: they guessed whether UHD was installed from whether
  an earlier test had imported it. They now hide UHD themselves, so they test the message everywhere.

## 0.8.0 (2026-12-24)

Ready for hardware: driver and device checks, receive-only capture to SigMF and a step-by-step plan for the first
session with the radios. HF paths beyond 9,000 km and the long path by ITU-R P.533's method, checked against ITU's
reference program. Interference stripes in radar satellite images, and wide-swath SAR with several channels.

### Added

- **Hardware bring-up kit.**
  - `hw-check`: which radio drivers and devices are installed and plugged in, with the fix for each problem.
    `--probe` opens each radio found and listens for 10 ms.
  - `iq-capture`: receive-only capture from a B205mini-i, B206mini-i, B210 (two coherent channels) or Pluto to
    SigMF, with the level, clipping, DC, strongest lines and two-channel coherence, plus a spectrum plot.
  - Both take `--dry-run`, which installs stand-in UHD, pyadi-iio and libiio modules (`ew_toolbox/iq/fakes.py`)
    and runs the real code paths against them.
  - `docs/hardware_day.md`: a step-by-step plan for the first session with the radios, with what each step
    should show.
  - `iq-loopback` also saves its capture as SigMF, and `iq-process` replays it.
  - `df-file --cal-file` calibrates from a SigMF recording.
  - `UHDRadio(rx_channels=2)` and `capture_rx` for the B210.
  - `write_sigmf` takes `hw`, `datetime_utc` and extra global fields.
- **Paths beyond 9,000 km and the long path** (`ew_toolbox/hf/p533long.py`, `hf-link --long-path`): ITU-R P.533's
  long-distance (composite-mode) method, used by `hf-link` from 9,000 km and blended with the hop sum from 7,000,
  as P.533 does. Checked against ITU-R Study Group 3's reference program's saved outputs: Sydney to Birmingham
  `f_M` 17.60 against 17.63 MHz, `f_L` 8.33 against 8.30 and field -23.0 against -22.9 dB(uV/m). Paths that long
  now take seconds, not minutes. `link.path_point` and `link.destination` give points along either arc.
- `hf-link --view rel` charts the reliability by hour and frequency, with the most reliable frequency each hour
  (`link.plot(view="rel")`, `link.best_reliable`).
- **Interference stripes in radar satellite images** (`ew_toolbox/sar/rfi.py`, `sar-rfi`): a noise jammer or a
  scanning pulsed radar in a C-band satellite's band, followed pulse by pulse through the satellite's antenna
  pattern and the processing, giving a stripe across the swath. `blanking_erp_w` gives the ERP that matches the
  echo (72 W in the main beam here). `locate` and `run` place the emitter where the stripes from ascending and
  descending passes cross, with the error ellipse. Repeat passes average out a scanning radar's bursts.
  `examples/23_sar_interference.py`.
- **Wide swath with several channels** (`ew_toolbox/sar/hrws.py`, `sar-hrws`): high-resolution wide-swath SAR with
  `N` receive subapertures along the track. Echoes with the exact two-way path to each receiver; the Doppler-domain
  reconstruction of Krieger, Gebert and Moreira (2004); its noise cost against PRF, checked with white noise; the
  ghosts with one channel, after reconstruction, and with channel phase and gain errors. Five 2 m channels at
  1,700 Hz: ghosts from -1.5 dB to -32 dB for 0.8 dB of noise, and 76 km of swath where one channel gets 8 km.
  `examples/22_sar_wide_swath.py`.
- **Every command runs in the tests.** 46 of the 84 commands were never run by a test. `tests/test_cli_smoke.py`
  runs each once with small settings, the slowest only with `EW_TOOLBOX_SLOW=1`. The calculators are checked
  against textbook values and their input checks (`tests/test_calculators_checks.py`). Coverage was 84% of
  statements before these tests; `coverage` is now a dev dependency, and the README says how to run it.

### Fixed

- `hf-sounding-video` refuses a non-video `--out` with a clear message, rather than failing inside ffmpeg.

## 0.7.0 (2026-12-22)

HF prediction checked against VOACAP: ITU-R P.372 radio noise for any place and season, VOACAP's excess loss and
reliability in `hf-link`, a coverage map of where one transmitter is heard, and P.372 noise in the radar tools.

### Added

- **Where one HF transmitter is heard** (`ew_toolbox/hf/area.py`, `hf-area`): SNR over a latitude/longitude grid
  at one frequency and time, each receiver treated as an `hf-link` path, with country outlines, range rings, the
  day/night line and the required-SNR contour. Checked against `hf-link` at a grid point.
- **ITU-R P.372 radio noise for any place, month and hour** (`ew_toolbox/hf/p372.py`, `hf-noise`): VOACAP's
  atmospheric-noise maps and frequency curves (US Government, public domain coefficients), galactic and man-made
  noise, and Spaulding's lognormal sum with deciles. Reproduces VOACAP's printed receiver noise on its test
  circuit at all 216 hours and frequencies to within its 1 dB rounding. A world map of atmospheric noise.
- `hf-link` and `hf-area` use it at each receiver in place of the one-site summer curve (`noise.py` keeps that
  curve for the tools with no place). Dayton to London: night-time SNRs change by up to 4 dB.
- **Live demo: HF coverage** (`ew_toolbox/web/cover.py`): an eleventh scene, where a 10 kW transmitter at the
  invented Pacific site is heard through 21 June 2026 at 14 MHz and then 7 MHz, every point of the chart a
  receiver with IRI's ionosphere at each hop and P.372 noise; a shot in the main film. `area.snr_points`
  evaluates any list of receivers.
- `hf-area` (and the demo's coverage scene) runs in about half the time: it lays out every receiver's modes first,
  then computes the ionosphere at all the control-point nodes and VOACAP's excess loss at all the control points
  in one batch each. The results are the same to 1e-12 dB.
- **P.372 noise in the radar tools.** `hf-detect`, `hf-track`, `hf-day` and `hf-swr` take `--noise-at LAT,LON`
  for ITU-R P.372's noise at the receive site and month in place of the one-site curves (`Conditions.site`,
  `scan_day(site=)`, `HFSWR(site=, month=)`). The OTH radar scene in the demo now uses it: against the site's June
  noise it paints the sea from 850 to 3,325 km on 14 to 28 MHz.
- **`hf-link` checked against VOACAP, with reliability.** Run on VOACAP's own test circuit (its printed output is
  kept in `tests/data/`), `hf-link` gets the MUF within 0.5 MHz on average, the noise within 0.5 dB and F-layer
  signal levels within 3 dB nine times in ten (`tests/test_voacap.py`). New: VOACAP's measured excess system
  loss by geomagnetic latitude and local time in place of a flat 9 dB (also in `hf-area`), SNR deciles over the
  month, MUFday and reliability (REL) per hour and frequency.
- Fixed: `hf-link`'s MUF was found only on the frequencies asked for, so a coarse list gave a low MUF; it is now
  found by bisection. A hop whose lowest rays are turned back by the E layer can still be an F-layer mode.
- `examples/21_ionosphere_maps.py` draws the coverage map too.
- Natural Earth 1:110m country outlines (public domain) ship with the package and are drawn on the `hf-maps`
  world map.

## 0.6.0 (2026-12-21)

The ionosphere, for real places and times: IRI's F2 maps and IGRF-14 in NumPy, checked against IRI itself,
and what they feed: HF circuit prediction, rays along a path that crosses the day/night line, a fit to
ionosonde data, and the ionosphere's effect on satellite links and on finding a jammer through two satellites.

### Added

- **The ionosphere anywhere from IRI's F2 maps** (`ew_toolbox/hf/ccir.py`, `hf-maps`, `--maps-at` on the HF
  commands). foF2 from the URSI or CCIR numerical maps and M(3000)F2 from the CCIR maps, interpolated in solar
  activity and between months as IRI-2016 does; foE (Edinburgh method), hmF2 (Bilitza, Sheikh & Eyfrig), B0 and
  B1 (Bilitza's table) and the NeQuick topside, giving a profile for the ray tracer and the vertical TEC.
  Reproduces the `iri2016` package's test case (foF2 to six figures, hmF2 to 0.02 km); the ray-traced 3000 km
  MUF agrees with the map's M(3000)F2 to 3 %. World maps of foF2 and hmF2 and a day at a place.
  `iri2016_table` uses the full IRI model when the `iri2016` package and a Fortran compiler are present.
- **IGRF-14** (`ew_toolbox/geomag.py`): the main field, dip, declination and modified dip latitude, 1900-2030,
  checked against ppigrf to 2 nT. The coefficient table and the CCIR/URSI coefficients ship with the package.
- **Through the ionosphere** (`ew_toolbox/hf/transiono.py`, `iono-link`): slant TEC, group delay and range
  error, dispersion across a band and Faraday rotation (IGRF-14 along the path) for satellite links, space radar
  and GNSS, checked against ITU-R P.531's Table 1.
- **HF circuit prediction** (`ew_toolbox/hf/link.py`, `hf-link`): MUF, FOT, LUF and SNR by frequency and hour
  for a path, with each hop ray-traced through the maps' profile at its control point, antenna gains at the
  mode's elevation, absorption, ground bounces and P.372 noise; the strongest mode's budget term by term.
- `hf-day --maps-at LAT,LON --maps-time DATE`: the skywave radar's day with each hour's profile from the maps
  instead of the generic diurnal model.
- **Live demo: the OTH radar scene uses a real ionosphere**: 21 June 2026 from the maps over a point 1,500 km out
  along the boresight, hour by hour, in place of the teaching model (`oth(maps=False)` brings that back).
- **The ionosphere in the SATCOM tools**: `satcom-link` gives the path's TEC, delay and Faraday rotation through
  the day at the link's frequency and at UHF; `satcom-locate` gives the TDOA and FDOA bias the two uplinks'
  ionosphere puts on the jammer's fix (`satcom.locate.ionosphere_bias`: nothing at Ku band, under half a
  kilometre at UHF). `transiono.faraday_loss_db`, `to_target` and `stec_rate`.
- **Rays through an ionosphere that changes along the path** (`ew_toolbox/hf/raytrace2d.py`, `hf-path`): a
  vertical slice from IRI's maps every 200 km along the great circle, the 2-D ray equations with ground
  reflection, the modes that land on a receiver and the MUF by number of hops. Reduces to the stratified tracer
  to 0.2 % when nothing changes along the path; across the dawn line it shows hops shortening toward the
  sunlit end.
- **Fitting the maps to an ionosonde** (`ccir.fit_index`, `read_ionosonde_csv`, `hf-fit`): the effective IG12
  and sunspot number that make the map's foF2 best match measured soundings, in one least-squares step (the map
  is linear in IG12); made-up soundings to try it on.
- `examples/21_ionosphere_maps.py` for Spyder.

## 0.5.0 (2026-12-21)

The largest release so far: thirteen new parts of the package, each checked against its textbook or the paper
it follows (and saying so where a measurement disagrees), a cell script for each in Spyder with a guided tour,
recordings in SigMF and other formats for the estimators, and two more scenes on the live demo.

### Added

- **Propagation over the sea** (`ew_toolbox/sea/`, `sea-link`, `sea-coverage`, `sea-fading`). Two rays over a
  rough, curved sea (Fresnel reflection of sea water, divergence, Miller-Brown roughness from the wind, optional
  Smith shadowing), smooth-earth diffraction past the horizon (ITU-R P.526), a third ray from an evaporation duct
  with frequency-dependent leakage (Feng et al. 2026), Dahman et al.'s jittered two-ray model of small-scale
  fading, modified-refractivity profiles (standard air, Paulus-Jeske evaporation duct, surface duct) and a
  split-step parabolic-equation solver for coverage diagrams. Checked against published measurements (the
  null of a 5.8 GHz land-to-ship link near 4 km; fading statistics at 1.39 GHz) and against each other (the
  parabolic equation within 1 dB of the rays inside the horizon and 0.5 dB of P.526 beyond). See `docs/sea.md`,
  which also records where the model and the measurements disagree.
- **Live demo: the sea's reflection in the spectrum views.** Emitter hunt and Beam timing add a sea-reflection
  term (two rays over a curved, rough sea) wherever the reflection point lies on water, shown as its own row
  beside terrain and rain; the ship's carrier now fades in and out as the aircraft fly through the lobes. The
  scenes' measurements and fixes are unchanged.
- **Ships at sea in SAR images** (`ew_toolbox/sar/maritime.py`, `sar-sea`). Along-track interferometry (range
  rate from the phase, the ship moved back onto its wake, minimum detectable and blind speeds, the SIMP metric
  of Gao et al.); azimuth-ambiguity ghosts from the antenna's two-way pattern, checked against the
  azimuth-ambiguity-to-signal ratio, and told from the ship by their range drift across sub-aperture looks
  (after Kang et al. 2026); and minimum-entropy refocusing of a ship moving along the track. `echoes` takes
  `antenna_m=` for the pattern, and `backproject` takes a pixel velocity, a beam limit and a subset of pulses.
- **Direction finding** (`ew_toolbox/df/`, `df-spectra`, `df-accuracy`, `df-multipath`, `df-fix`, `df-file`). Circle,
  line and Adcock arrays; Bartlett, Capon and MUSIC with a minimum-description-length count of arrivals;
  forward-backward averaging and spatial smoothing for coherent reflections; Watson-Watt with a sense antenna and
  the Adcock's octantal error (Jenkins); a two-channel interferometer that lists every ambiguous answer; channel
  calibration on a source at a known bearing; the Cramer-Rao bound, which MUSIC meets from 0 dB; a fix from a car
  through the geolocation solver; and readers for recorded IQ (complex NumPy arrays, raw RTL-SDR files), for a
  KrakenSDR or any other coherent receiver. See `docs/df.md`.
- **Spyder cell scripts** (`examples/01_calculators.py` to `examples/10_scenarios_and_tacview.py`). One per
  part of the toolbox, split into `# %%` cells so each runs with Ctrl+Enter, plots go to the Plots pane and
  results stay in the Variable Explorer. `docs/spyder.md` covers setup: installing into Spyder's environment,
  or pointing Spyder at the toolbox's own. The tests run the quick scripts end to end and compile the slow ones.
- **Live demo: Ghosts.** A sixth Radar image scenario: a large ship at anchor and the copies its antenna's
  sidelobes draw 5.15 km up and down the track, 27 dB below it as the antenna pattern predicts, shown side by side
  on one scale; split into six looks, the ship stays within 4 m in range while the copies walk 43 and 52 m and are
  called ghosts. From `ew_toolbox.sar.maritime.ghosts`, which now takes the ship's brightness.
- **Live demo: Direction finding**, an eighth scene (`ew_toolbox/web/dfscene.py`). A van with a five-channel
  coherent receiver drives 86 km of the real coastal plain and takes a MUSIC bearing every 2 km on a transmitter
  on a hill 39 to 61 km inland; the knife-edge loss over the real relief sets each stop's signal (a shoulder of the
  hill takes up to 22 dB), and the geolocation solver's fix closes to 0.9 km off, inside a 5.4 by 2.4 km ellipse.
  The side panel is the latest MUSIC spectrum on a compass. Written only when the relief is baked; the page hides
  the tab without it.

- **DRFM and interrupted-sampling jamming** (`ew_toolbox/drfm/`, `drfm-spurs`, `isrj`). Phase and amplitude
  DRFMs, with a phase DRFM's spurs checked against Pace's `-20 log10|1 + m 2^n|`; interrupted-sampling repeater
  jamming of a linear-FM pulse, with the false-target comb predicted (delay `tw - k / (mu Ts)`, level
  `(tw / Ts) sinc(k tw / Ts)`) and measured to within a decibel; blanking the slices as a counter, with its cost
  to the echo. Spyder script `examples/11_drfm_and_isrj.py`.

- **LPI radar interception** (`ew_toolbox/lpi/`, `lpi`). FMCW, Frank and P4 waveforms; the pseudo-Wigner-Ville
  distribution, whose ridge gives an FMCW sweep's bandwidth, period and chirp rate within 3 % down to -5 dB; the
  cyclic autocorrelation, whose lines give a phase code's chip rate and length, exact at -5 dB; and Schleher's
  intercept factor for an FMCW radar against wideband and matched receivers and against a pulsed radar of the same
  reach. Spyder script `examples/12_lpi_intercept.py`.

- **Phased arrays and adaptive nulling** (`ew_toolbox/array/`, `array`). Taylor and Dolph-Chebyshev tapers, grating
  lobes, squint against true time delay, random excitation errors and phase-shifter bits, each checked against
  its textbook rule; MVDR nulls on sidelobe jammers, sample-matrix inversion converging as Reed, Mallett and
  Brennan predict, sidelobe cancellers and monopulse. Spyder script `examples/13_phased_arrays.py`.
- **ISAR of a ship at sea** (`ew_toolbox/isar/`, `isar`). A generic frigate rolling, pitching and yawing; range-Doppler
  images; choosing the imaging window from straight-line fits to several scatterers' Doppler tracks (after Zhou et
  al.), checked against the known rotation and compared with image contrast, which picks windows where the ship
  hardly turns; and a rotating search antenna whose face flashes once a turn, its rate read from the flash times to
  within 0.6 rpm in 80 cases (after Lu and Krolik). Spyder script `examples/14_isar.py`.
- **Air-to-ground and UAV links** (`ew_toolbox/a2g/`, `a2g`). Line of sight over ITU-R P.1410 built-up areas and the
  Al-Hourani sigmoid refitted to it; coverage radius and the best altitude (the published urban pair reproduces
  the published 42.44 degree optimum); aircraft-to-coast links over the sea compared with Meng and Lee's 5.7 GHz
  measurements, which sit 6 to 9 dB under every model; and where a ground jammer takes a UAV's control link,
  which over buildings depends strongly on altitude. Spyder script `examples/15_air_to_ground.py`.
- **Ships in sea clutter** (`ew_toolbox/cfar/`, `cfar`). K-distributed and generalized-gamma clutter, a
  log-cumulant fit, cell-averaging and order-statistic CFAR (false alarms up 150-fold when spikes change from cell
  to cell; near the design when the sea's texture changes slowly), thresholds from the clutter law, and Li et
  al.'s extended double threshold for weak ship traces in range-compressed data, which holds its false-alarm rate
  and beats a per-pulse threshold but not a whole-window sum unless the trace is short. Special functions in
  NumPy, so no SciPy dependency. Spyder script `examples/16_sea_clutter_cfar.py`.
- **Modulation classification** (`ew_toolbox/modclass/`, `modclass`). BPSK, 4-PAM, QPSK, 8-PSK, 16- and 64-QAM named
  from their normalised fourth-order cumulants (Swami and Sadler), noise-corrected and phase-blind; accuracy
  against SNR and record length; and removal of a residual carrier offset from the second- or fourth-power line,
  without which every constellation reads as 8-PSK. Spyder script `examples/17_modulation_classification.py`.
- **Space-time adaptive processing** (`ew_toolbox/stap/`, `stap`). Clutter covariance of a side-looking airborne
  array with intrinsic motion, crab and barrage jammers; Brennan's rule checked against the eigenvalues; SINR loss
  and minimum detectable velocity for the optimum, three-bin post-Doppler, factored, DPCA and unadapted
  processors; sample-matrix inversion against Reed-Mallett-Brennan; and GMTI range-Doppler maps from simulated
  data cubes. Spyder script `examples/18_stap.py`.
- **Ocean waves in SAR** (`ew_toolbox/sar/waves.py`, `sar-waves`). A linear Pierson-Moskowitz sea imaged through tilt
  modulation and velocity bunching: a single azimuth wave's caustics (one sharp peak when the shift is a quarter
  wavelength, as Yoshida found); wave visibility against R/V by direction (bunching first strengthens azimuth
  waves, then scrambles them); and wave direction from the imaginary part of two looks' cross spectrum (Bao and
  Alpers), right in all 24 cases tried. Spyder script `examples/19_sar_ocean_waves.py`.
- **Your own recordings** (`ew_toolbox/recordings.py`, `iq-info`, `iq-make`, `modclass-file`; `df-file --file`).
  SigMF read and write (eight data types, several channels, sample rate and centre frequency from the metadata),
  raw `.cfile`/`.cs16`/`.cs8`/`.cu8` and two-channel IQ WAV. A blind front end for modulation classification
  (`modclass.blind`): carrier, symbol rate, root-raised-cosine matched filter, timing and noise floor found from
  the samples alone; on test bursts it reads the rate to 0.2 % and Es/N0 to a dB and names all six
  constellations. `iq-make` writes SigMF test captures to try the chain before the hardware. Spyder script
  `examples/20_recordings.py`; `docs/recordings.md`.
- **GMTI scene in the live demo** (`ew_toolbox/web/gmti.py`, tab "GMTI"). An aircraft off the coast cancels the
  ground with three-bin post-Doppler STAP and finds a truck and a car on the real coastal plain in every interval,
  with no false alarms, while a parked lorry stays in the ground's null; the panel shows the range-Doppler map
  before and after. A shot of it is in the film.
- **ISAR scene in the live demo** (`ew_toolbox/web/isarscene.py`, tab "ISAR"). A patrol aircraft images a rolling
  frigate; every 2 s window is imaged and scored, the panel plays them with the score against the true change in
  rotation, then sets the picked window (6 % change, the ship's outline) beside the worst (smeared). In the film too.
- **A guided tour** (`docs/tour.md`): the twenty Spyder scripts in a learning order, each with what to look at,
  one change to try and what it should do, and the page to read next.

### Fixed

- **Works with the oldest NumPy and Matplotlib it asks for** (1.24 and 3.7, as an older Anaconda base has). The
  SAR-at-sea code used `np.trapezoid`, which arrived in NumPy 2.0, and the streaming animation handed Matplotlib 3.7
  a line whose x was all NaN when the pulses had no bearings. A CI job now runs the tests with those versions.

- **Commands no longer need Tcl/Tk.** The command line now draws with matplotlib's file-only backend (unless
  `MPLBACKEND` is set), so commands that save figures work on a Python installed without Tcl/Tk; before, they
  failed on Windows with "Can't find a usable init.tcl". Inside an IPython console (Spyder, Jupyter) the
  command line leaves the console's backend alone.

## 0.4.1 (2026-12-20)

A small release so that Zenodo can archive the project with a DOI.

### Added

- **`CITATION.cff`**, so GitHub offers "Cite this repository" and Zenodo can archive each release with a DOI.

### Fixed

- **Live demo:** the chart's screen-reader label names the chart on screen and the scene (the strait, the invented
  coast or the western Pacific); it said "Taiwan Strait" for every scene.

## 0.4.0 (2026-12-19)

The live 3D demo and the models behind it. Everything below was added after 0.3.0; nothing in 0.3.0 was removed or
renamed. Every ship, radar, receiver and aircraft in the demo and the scenarios is invented, with generic textbook
parameters; only the maps are real.

### Live 3D demo

- **A web page that plays seven scenes** (`docs/demo`, served at
  https://hongselectronics.github.io/ew_toolbox/demo/). It draws only what `ew-toolbox web-data` writes
  (`ew_toolbox/web/`); the curves each measurement puts an emitter on are found by contouring the toolbox's own
  measurement models. Drag to turn the chart, scroll to zoom, scrub the timeline; a side panel reads out the numbers.
  See `docs/web_demo.md`.
  - **Emitter hunt:** two aircraft locate a ship's emitter from time and Doppler differences (95 % ellipse 178 m ×
    12 m after twelve looks). A picker, or a click on the chart, sets them on a radar ashore or a radio relay instead.
  - **Beam timing:** receivers on shore locate three ships from the moments their radar beams sweep past; fixes fall
    86 to 236 m from the ships.
  - Both have a **spectrum view**: receiver picker, peak bin, max hold and a waterfall in step with the replay, with
    simulated levels from free-space loss, terrain diffraction and an optional rain cell.
  - **Radar image:** a radar satellite images the strait from its real relief, a jammer stripes the picture, and one
    ship is focused from simulated echoes. A picker adds a spotlight dwell, a moving ship drawn off its wake, false
    ships from a repeater, and heights from two passes.
  - **Stand-off:** an aircraft jams three ships from outside their weapons. Noise shrinks their reach from 215 km to
    about 96 but three bearings still cross within 3 km of it; a repeater walks a range tracker 3.9 km off; decoys
    with repeaters look like aircraft.
  - **Formation:** four aircraft against a tracking radar in three shapes, and a homing missile flown at two aircraft
    20, 80 and 300 m apart; then a pair jams in turns.
  - **Operations:** one mission on an invented coast, run six ways (alone, low, jammed, links jammed, with missiles,
    against a protected defender), with a card for any unit clicked. Coverage domes follow the relief and shrink
    under jamming; links are drawn cut when jammed; the batteries' missiles and the aircraft they bring down are
    drawn, and the clock slows while missiles fly.
  - **OTH radar:** an invented skywave radar looks out over the western Pacific on a curved Earth. Rays turned back
    by the ionosphere, the band each frequency lights (650 to 3,625 km in all, out to the second island chain), an
    aircraft followed in from 3,325 km, and a day of coverage.
- **Aircraft by type:** strikers as flying wings, escorts as swept-wing fighters, the early-warning aircraft, jammer
  and decoys as arrowheads.
- **A film mode** plays all seven scenes with captions, each up long enough to read: 17 shots, 192.5 s.
  `tools/render_film.py` renders it to MP4 on your own computer's graphics card at any size (`--film sar` for the
  one-minute radar clip, `--hero` or `--hero-only` for the README's animation); `pip install -e ".[film]"`.
- **Artwork:** a banner in the README; the logo in the demo's header, loading screen and browser tab.

### New modules

- **Scenarios on an invented coast** (`ew_toolbox/ops/`, `ops-mission`). A game-level engine for search and
  fire-control radars, noise jamming through sidelobes, a networked picture over radio and relay-satellite links,
  link jamming (`LinkJammer`; hopping takes 25 dB off), batteries that fire when they have held a lock for 8 s and
  need it all the way, anti-radiation missiles, emission control, towed decoys, chaff, frequency agility and
  navigation jamming, on relief generated from a seed. Runs are scored by aircraft: of six, none come home flown
  straight in, two low through the pass, five with jamming and decoys, five with the links jammed too, six once
  the escorts destroy a battery, five against a protected defender. `--plays N` repeats every run over N seeds for
  means and ranges, including the share of plays that lose a battery; `--acmi` writes a run for Tacview. See
  `docs/ops.md`.
- **Synthetic aperture radar** (`ew_toolbox/sar/`). Range-compressed echoes of point scatterers, backprojection with
  snapshots as the aperture grows, a relief image with layover, shadow and speckle, and the jamming-to-signal budget
  for a noise jammer in the beam. Also moving scatterers (a ship off its wake), a repeater's false targets with the
  power they need, a second receive antenna, fringes and heights from two pairs of passes, and a spotlight dwell.
  See `docs/sar.md`.
- **Engagement models** (`ew_toolbox/engage/`, `engage-demo`). An aircraft's noise jammer against search-and-track
  radars, with fixed jamming policies and one learned by tabular Q-learning. Stand-off jamming
  (`engage/standoff.py`): reach under noise and burn-through, crossing jammed radars' bearings, range-gate pull-off
  against a centroid and a leading-edge tracker, and a decoy repeater's gain and power. Formations
  (`engage/formation.py`): what a radar counts from its resolution cell, the two-target glint formula for any
  number of echoes, a homing missile with a lag and a limit, and jammers that take turns. See `docs/engagement.md`.
- **Tacview output** (`ew_toolbox/tacview/`). ACMI 2.2 recordings written with the standard library, a reader for
  checking them, and a real-time telemetry host. `--acmi` on `geo-tdoa`, `geo-fdoa`, `geo-aoa`, `scan-locate`,
  `hf-track`, `engage-demo` and `ops-mission`; `tacview-stream` plays a recording to Tacview live. See
  `docs/tacview.md`.
- **Terrain** (`ew_toolbox/terrain/`, `terrain-los`). Elevation grids, SRTM `.hgt` tiles, synthetic hills, path
  profiles, line of sight over a 4/3 Earth, the knife-edge loss of ITU-R P.526, and viewsheds.
- **Received power as range** (`geoloc/rss.py`, `geo-power`). Log-distance path loss, power and power-difference
  measurements for the existing solver, and the range band from one reading. See `docs/power_terrain.md`.
- **Satellite links** (`ew_toolbox/satcom/`, `satcom-link`, `satcom-locate`). Geostationary geometry, the link
  equation, rain by ITU-R P.838-3 and P.618-13 (checked against the ITU's validation examples), a transparent
  transponder with a jammer on its uplink, and a transmitter located from the TDOA and FDOA between two satellites,
  with orbit errors and a reference transmitter. See `docs/satcom.md`.
- **Wide map sheets** (`ew_toolbox/web/wide.py`). `WideSheet`, an azimuthal equidistant sheet with true range and
  bearing from its centre, baked from a public global grid and coastlines (`web-data --wide-topo FILE --wide-land
  GEOJSON`), for scenes thousands of kilometres across.

### Data credits

Strait relief: Terrain Tiles on AWS Open Data (Mapzen/Tilezen), from SRTM, GMTED, ETOPO1 and GEBCO. Western Pacific:
ETOPO1 (NOAA NCEI) at 10 arc-minutes as packaged by Fatiando a Terra (CC BY 4.0), coastlines from Natural Earth
(public domain). Drawing: three.js (MIT). Type: Newsreader and Barlow (SIL Open Font License).

## 0.3.0 (2026-12-17)

The first tagged release. Version 0.2.0 was the pulse deinterleaving testbed
of 11 December 2026; everything below was added after it.

### Added in the last change set

- **Ground wave over a spherical Earth** (`hf/surface.py`). The residue series
  for a smooth sphere of 4/3 radius, joined to Sommerfeld's plane-Earth
  function at short range, with its own Airy functions, root finder and
  complex error function in NumPy. It reproduces the two ground-level cases
  in NTIA's published LF/MF model test data to 0.1 dB. `hf-groundwave` prints
  it by default and `--flat-earth` gives the old values.
- **Coverage through a day** (`hf-day`). A generic day-long ionosphere
  (`ionosphere.diurnal`), a scan at each local time, a three-panel figure and
  an animation.
- **Animations** for the streaming deinterleaver
  (`stream-deinterleave --gif`), the search receiver (`search-demo --gif`)
  and TDOA geolocation (`geo-tdoa --gif`).
- **`ew_toolbox.gif`**: a GIF writer that keeps one palette for the whole
  film and stores only the pixels that change.
- A lint job in CI (ruff: syntax, unused names, import order).

### Changed

- **`hf-swr` numbers.** The surface-wave radar model now uses the
  spherical-Earth ground wave, so its ranges change. By day a 4.2 kt ship is
  held to 380 km at 3.6 MHz (488 km before) and to 207 km at 12 MHz (130 km
  before). The calibration point is unchanged: about 28 dB at 150 nmi.
- **`hf-groundwave`** tabulates out to 400 km and plots to 1000 km, with the
  loss the Earth's curvature adds.
- Five of the existing GIFs are re-encoded with the new writer: 8.0 MB in
  all before, 3.6 MB now, with the same frames and timing.

### Fixed

- **Two-way surface-wave loss.** `hfswr.py` added four times the one-way
  attenuation in dB to the echo power where the physics calls for twice
  (power goes as the fourth power of the field factor, and the factor was
  already 20 log10). The calibration absorbed the error at the calibration
  range and the fall-off on either side of it was too steep: at 3.6 MHz the
  echo was 2.6 dB too strong at 100 km and 1.9 dB too weak at 400 km, and at
  12 MHz it was 19 dB too strong at 100 km.
- The frequency-sweep animation no longer depends on its frames being drawn
  in order.

### Earlier in this cycle (12 to 16 December 2026)

- IQ front end with SDR loopback (USRP B205mini-i and B206mini-i, Pluto), a
  channelized pulse detector and a monobit receiver model.
- HF propagation: ray tracing through quasi-parabolic layers, skip distance,
  MUF, ionograms, coverage, a sounding video, range-Doppler maps.
- HF surface-wave radar model calibrated to a published detection (#2).
- Emitter geolocation by TDOA, FDOA and AOA, with error ellipses checked by
  Monte Carlo (#3), and a cross-check against ewgeo (#4).
- Streaming deinterleaving, emitter analysis, the ESM chain and the wideband
  search receiver.
- Scan-timing geolocation of rotating radars (#5).
- HF antennas over real ground and the skywave radar equation (#6), checked
  against published figures (#7).
- `hf-track`: an aircraft followed through skywave coverage (#8), drawn on
  the ray picture (#9).
