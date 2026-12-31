# How the package is laid out

## How the parts fit together

```mermaid
flowchart LR
  subgraph hf["HF"]
    iono["Ionosphere model"] --> ray["Ray tracing"] --> prod["MUF, coverage, ionograms,<br/>OTH range-Doppler"]
    sea["Ground wave and<br/>sea clutter"] --> swr["Surface-wave<br/>radar model"]
    ant["Antennas over<br/>real ground"] --> oth["Skywave radar<br/>detection range"]
    iono --> oth
  end
  subgraph comms["Communications signals"]
    wide["Wideband IQ"] --> search["Search receiver<br/>detect, lock out, lease"] --> chan["Channelizer"] --> demod["FM demodulation,<br/>CTCSS tone"]
  end
  subgraph pulses["Radar pulses"]
    scen["Scenario generator"] --> pdw["PDWs: TOA, RF, PW,<br/>amplitude, AOA"]
    iq["IQ from an SDR or<br/>the link simulator"] --> det["Pulse detector"] --> pdw
    iq --> mono["Monobit receiver<br/>model"] --> pdw
    pdw --> batch["Batch deinterleaving<br/>CDIF, SDIF, PRI transform"]
    pdw --> stream["Streaming deinterleaver<br/>with bearing tracking"]
    stream --> report["Emitter analysis<br/>PRI type, scan, report"]
    batch --> bench["Benchmark<br/>difficulty sweeps"]
    batch --> chain["ESM chain: match emitters<br/>across receivers, pulse TDOAs,<br/>clock calibration"]
    pdw --> scanloc["Scan timing of<br/>rotating radars"]
  end
  chain --> geo["Geolocation<br/>TDOA, FDOA, AOA, scan angle,<br/>error ellipses"]
  scanloc --> geo
```


## Folders and files

```text
ew_toolbox/
  calculators.py, cli/, gui.py, plots.py    EW calculators, CLI, GUI
  gif.py          small animated GIFs from Matplotlib figures (one palette, changed pixels only)
  deinterleave/
    pdw.py          PDW container + CSV I/O
    scenario.py     generic emitter / receiver models, seeded generator, JSON I/O
    antenna.py      scan patterns: Gaussian beam, uniform and cosine-tapered apertures
    algorithms.py   CDIF, SDIF, PRI transform, presort, sequence search
    metrics.py      ARI, pulse accuracy, emitter recovery, PRI error
    benchmark.py    difficulty sweeps, CSV I/O, summaries
    streaming.py    online clustering with bearing tracking, split checks, intercept report
    analysis.py     PRI-type classification, scan analysis, emitter report
    plots.py        PDW, histogram, PRI-transform, benchmark, streaming and signature figures
  iq/
    waveform.py     scenario -> baseband IQ, simulated link, cf32 I/O
    detect.py       IQ -> PDWs (pulse detector)
    channelized.py  channelized pulse detector: separates pulses that overlap in time
    monobit.py      monobit receiver model: quantizer, approximated kernels, frame tracker, dynamic-range tests
    plots.py        channelized-detector and monobit figures
    align.py        detected PDWs <-> ground truth (latency, CFO), Pd and accuracy
    pipeline.py     detect -> align -> deinterleave -> score
    sdr.py          UHD (B205mini-i, B206mini-i) and Pluto loopback drivers
  array/
    core.py         tapers, patterns, grating lobes, squint, errors, phase bits, MVDR, SMI, sidelobe canceller, monopulse
    demos.py        patterns, errors and adaptive scenes
  recordings.py   SigMF, raw and WAV IQ readers and a SigMF writer
  stap/
    core.py         space-time clutter and jammer covariance, Brennan's rule, optimum, post-Doppler, factored, DPCA, SMI, data cubes
    demos.py        clutter ridge, SINR loss and range-Doppler map scenes
  modclass/
    core.py         constellations, fourth-order cumulants, nearest-point classifier, carrier-offset removal
    blind.py        carrier, symbol rate, matched filter, timing and noise found from raw samples
    identify.py     15 classes from powers of the signal, envelope, tones, ridge and cyclic prefix; Unknown; curves
    signals.py      a test signal of every class, noise set in the occupied bandwidth
    demos.py        cumulant plane, accuracy and confusion scene
  cfar/
    core.py         K and generalized-gamma clutter, log-cumulant fit, CA and OS CFAR, K-law thresholds, double threshold
    _special.py     incomplete gamma, polygamma and Bessel K in NumPy
    demos.py        clutter false-alarm and weak-trace detection scenes
  a2g/
    core.py         P.1410 line of sight, sigmoid fit, mean loss, coverage and best altitude, sea links, control-link J/S
    demos.py        UAV coverage, over-sea link and control-link jamming scenes
  isar/
    core.py         frigate, roll/pitch/yaw, echoes with a rotating antenna, images, window scores, flash timing
    demos.py        window-selection and rotating-antenna scenes
  lpi/
    core.py         FMCW, Frank and P4 waveforms; pseudo-Wigner-Ville; cyclic profile; FMCW and code estimates; intercept budget
    demos.py        interception and budget scenes
  hfradar/          HF radar analyser (its own command, hf-radar-analyser)
    synth.py        HF radar signals through several ionospheric paths, for testing
    measure.py      rate, pulse, sweep, waveform, widths, pulse timing and paths of one signal
    band.py         finding the signals in a band, cutting out channels, merging stretches
    library.py      the radar list (data/radars.json, open sources) and the matcher
    locate.py       where is it: arrival phases at several receivers, skywave delays, the fix and its map
  pdradar/
    core.py         an airborne pulse-Doppler radar: PRF classes, blind zones, PRF design, clutter, detection
    resolve.py      range and speed ambiguities: Chinese remainder, coincidence, 2-D unfolding
    sim.py, app.py  one dwell end to end, the pulse train as pulse words, the pd-radar command
    plots.py, app.py  figures and the command
  esm/usage.py      what a radar is for: features, fuzzy membership, grey grades, evidence fusion (library in esm/data)
  sources/          internet receivers and archives (SpyServer: public directory, own client, local test server;
                    KiwiSDR: public list, recorder, GNSS-stamped IQ files;
                    Sentinel-1: Planetary Computer search and cloud reads)
  drfm/
    core.py         chirp, matched filter, phase and amplitude DRFMs and their spurs, ISRJ, false targets, blanking
    demos.py        spur and ISRJ scenes
  df/
    arrays.py       circle, line, Adcock and general arrays; steering vectors; lookalike bearings
    estimate.py     Bartlett, Capon, MUSIC, MDL count, smoothing, Watson-Watt, interferometer, calibration, bound
    simulate.py     multichannel samples: sources, coherent reflections, channel gain and phase errors
    files.py        recorded IQ: complex NumPy arrays, raw 8-bit RTL-SDR files
    demos.py        spectra, accuracy, multipath and mobile-fix scenes
  geoloc/
    geodesy.py      WGS-84: ECEF, LLA, local ENU frame
    observables.py  TDOA, TDOA+FDOA (moving platforms), AOA and scan-angle measurement models
    rss.py          received power as range: log-distance path loss, power and power-difference measurements
    solver.py       surface Levenberg-Marquardt, error ellipses, Monte Carlo coverage, GDOP
    dsp.py          cross-correlation TDOA, Cramer-Rao bound, cross-ambiguity function
    hf_tdoa.py      any HF transmitter from GNSS-timed KiwiSDR recordings: frequency search, pair checks, skywave fix
    crosscheck.py   optional comparison with the independent ewgeo library
    scenarios.py    ready-made scenes with known truth
    demos.py        end-to-end runs behind the geo-* commands
    plots.py        isochrons, isodops, bearings, ellipses, GDOP, CAF
  esm/
    chain.py        per-receiver deinterleaving, association, pulse TDOAs, clock calibration, fixes
    scanloc.py      rotating radars: beam-passage timing, rotation fit, scan angle (+ TDOA) fixes
    plots.py        chain, calibration and scan-geolocation figures
  search/
    spectrum.py     windowed-FFT spectra, robust noise floor, false-alarm maths
    events.py       run grouping, tracking with hang time, lockouts, channel leasing
    channel.py      overlap-save channelizer, FM discriminator, CTCSS, reverse burst
    pipeline.py     detect -> lock out -> lease -> channelize -> demodulate, sensitivity checks
    retro.py        the last minute of the band in a ring buffer, boxes found by themselves, named after the fact
    scene.py        synthetic four-signal scene, raw IQ loaders
    timebase.py     double-double timestamps
    plots.py        search summary figure
  terrain/
    model.py        elevation grids, SRTM tiles, synthetic hills, profiles, line of sight, knife-edge loss, viewsheds
    plots.py        path profile and viewshed figures
  sea/
    surface.py      sea-water permittivity, Fresnel reflection, roughness from the wind, shadowing
    rays.py         two and three rays on a curved Earth, smooth-earth diffraction, small-scale fading
    refractivity.py modified refractivity: standard air, evaporation and surface ducts, trapping cut-off
    pe.py           split-step parabolic equation: coverage on a range-height grid
    demos.py        the scenes behind the sea-* commands
  satcom/
    geometry.py     geostationary satellites from the ground, and their daily drift
    rain.py         rain attenuation: ITU-R P.838-3 and P.618-13
    link.py         link equation, transparent transponder, uplink jammer
    locate.py       a transmitter located from the TDOA and FDOA between two satellites
    demos.py, plots.py   the worked scenes and their figures
  engage/
    model.py        radars, jammer, scoring, step-by-step engagement
    agent.py        fixed policies, a rule of thumb, tabular Q-learning
    standoff.py     reach under noise, crossed bearings, range-gate pull-off, a decoy's repeater
    formation.py    what a radar counts, where a tracker points, a homing missile against a pair, jamming in turn
    demos.py, plots.py   the worked example and its figures
  tacview/
    acmi.py         ACMI 2.2 recordings: writer and reader
    host.py         real-time telemetry host
    scenes.py       recordings of the toolbox's scenes
  sar/
    model.py        echoes (with the antenna pattern), backprojection, relief image with layover and shadow, jamming budget
    maritime.py     ships at sea: along-track interferometry, SIMP, azimuth ghosts, minimum-entropy refocusing
    waves.py        ocean waves: a linear sea, velocity bunching, caustics, wave visibility, look cross spectra
    products.py     interference stripes in real products (Sentinel-1 .SAFE/.zip) and where two cross
    scan.py         emitters from stripes across many passes: crossings, candidates, chance, map
    cog.py          TIFF reader for cloud reads: tiles, compression, overviews, ground control points, byte ranges
    demos.py        the sar-sea and sar-waves scenes
  ops/
    coast.py        an invented coast: relief from a seed, line of sight over it
    engine.py       radars, jamming, the network picture, batteries, missiles, emission control
    mission.py      one mission, run six ways, and each run played many times
  web/
    chart.py        the demo's chart sheet: local frame, elevation tiles, baked relief, graticule
    scenes.py       the demo's scenes as JSON, with the curves each measurement draws
    radar.py        the four extra radar-image scenarios
    stand.py        the stand-off scene
    formation.py    the formation scene
  hf/
    ionosphere.py   quasi-parabolic layers, tabulated profiles, a generic day
    raytrace.py     ray tracing, skip/MUF, ionograms, coverage
    surface.py      ground wave over a spherical Earth (residue series), Bragg sea echo
    hfswr.py        HFSWR radar equation, calibrated sea clutter, range-Doppler environment
    noise.py        external HF noise: atmospheric, galactic, man-made
    antennas.py     HF antennas over real ground: monopoles, dipoles, arrays, curtains
    skywave.py      skywave radar equation: ray tubes, absorption, detection range, target tracks, a day's coverage
    rangedoppler.py OTH range-Doppler maps with land/sea clutter
    video.py        sounding video with chirp-sounder audio
    plots.py        ray fans, sweep GIF, ionograms, coverage, dashboard
docs/
  deinterleaving.md   method notes and results
  iq_loopback.md, iq/ SDR loopback setup, IQ front end, channelized detector figure
  monobit.md          monobit receiver model
  hf.md, hf/          HF propagation guide and figures
  hf_detection.md     skywave radar detection range by antenna and site
  hfradar.md, hfradar/  HF radar analyser guide and figures
  sources.md        internet receivers and archives (KiwiSDR, SpyServer, Sentinel-1)
  pdradar.md, pdradar/  airborne pulse-Doppler radar guide and figure
  geolocation.md, geoloc/   TDOA/FDOA/AOA guide and figures
  kiwi_tdoa.md, kiwi_tdoa/  HF TDOA from KiwiSDR recordings, two methods compared
  signal_id.md, signal_id/  naming a signal's modulation among 15 classes, recognition curves
  band_buffer.md, band_buffer/  the last minute of the band in memory, boxes found and named after the fact
  esm_chain.md, esm/        ESM chain guide and figures
  scan_geolocation.md       scan-timing geolocation of rotating radars
  search.md, search/        search receiver guide and figure
  power_terrain.md, terrain/   received power as range, terrain line of sight
  satcom.md, satcom/        satellite link, jamming and jammer location
  engagement.md, engage/    jamming policies
  tacview.md, tacview/      Tacview output and three sample recordings
  web_demo.md, demo/        the live 3D demo: the page, its data, and how to rebuild it
  streaming/, elint/        figures for the streaming and emitter-analysis sections
  benchmark/          benchmark CSVs and figures
examples/
  mixed_scene.json
tests/
```
