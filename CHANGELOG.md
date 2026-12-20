# Changelog

## Unreleased

### Added

- **Scenarios on an invented coast** (`ew_toolbox/ops/`, `ops-mission`). A game-level engine for search
  and fire-control radars, noise jamming through sidelobes, a networked picture with radio and relay
  links, anti-radiation missiles, emission control, decoys and navigation jamming, on relief generated
  from a seed. One mission is run six ways. It is the demo's fifth scene, with
  a picker for the run and a card for any unit clicked on the chart; `--acmi` writes a run for Tacview. Notional throughout; see `docs/ops.md`.
- **Synthetic aperture radar** (`ew_toolbox/sar/`). Range-compressed echoes of point scatterers, image
  formation by backprojection with snapshots as the aperture grows, a relief image with layover, shadow
  and speckle, and the jamming-to-signal budget for a noise jammer in the beam. See `docs/sar.md`.
- **Live 3D demo** (`docs/demo`, `ew_toolbox/web/`, `web-data`). A web page that plays five scenes on a
  chart with real relief and sea-floor depths: an emitter located from time and Doppler differences,
  ships located from the timing of their radar beams, a radar satellite's image of the relief with a
  jammer's stripe across it and one ship brought into focus, and a jammer against four radars with one
  radar's display beside it. The page draws only what `ew-toolbox web-data` writes; the curves each
  measurement puts the emitter on are found by contouring the toolbox's measurement models. A film
  mode plays the scenes in two minutes, one caption a shot, each up long enough to read. Notional scenes on a real map; see `docs/web_demo.md`.
- **Tacview output** (`ew_toolbox/tacview/`). ACMI 2.2 recordings written with the standard
  library, a reader for checking them, and a real-time telemetry host. `--acmi` on `geo-tdoa`,
  `geo-fdoa`, `geo-aoa`, `scan-locate`, `hf-track` and `engage-demo`; `tacview-stream` plays a
  recording to Tacview live.
- **Received power as range** (`geoloc/rss.py`, `geo-power`). Log-distance path loss, power and
  power-difference measurements for the existing solver, and the range band from one reading.
- **Terrain** (`ew_toolbox/terrain/`, `terrain-los`). Elevation grids, SRTM `.hgt` tiles,
  synthetic hills, path profiles, line of sight over a 4/3 Earth, the knife-edge loss of
  ITU-R P.526, and viewsheds.
- **Satellite links** (`ew_toolbox/satcom/`, `satcom-link`, `satcom-locate`). Geostationary
  geometry, the link equation, rain by ITU-R P.838-3 and P.618-13 (checked against the ITU's
  validation examples), a transparent transponder with a jammer on its uplink, and a transmitter
  located from the TDOA and FDOA between two satellites, with orbit errors and a reference
  transmitter.
- **Jamming policies** (`ew_toolbox/engage/`, `engage-demo`). An aircraft with a noise jammer
  against search-and-track radars, fixed policies, and one learned by tabular Q-learning.
- **Four more radar-image scenarios** (`ew_toolbox/sar/`, `ew_toolbox/web/radar.py`). Scatterers that move, so a
  ship is drawn off its own wake; a repeater's late, phase-turned copies, drawn as ships that are not there, with
  the power they need; a second receive antenna that shows where each echo came from; fringes between two passes
  over a relief grid, and the heights back from two pairs of passes without unwrapping; and a spotlight dwell
  against the strip pass. The demo's Radar image scene plays them from a picker, and a one-minute clip shows them.
- **Standing off** (`ew_toolbox/engage/standoff.py`). A radar's reach under noise and its burn-through range, the
  crossing of jammed radars' bearings with its ellipse, a range tracker walked off by a repeater (and a
  leading-edge tracker that is not), and the gain and power of a decoy's repeater. The demo's new Stand-off scene
  plays them in four acts and takes the place of Jammer run, where an aircraft flew a noise jammer past the ships.
- **Emitter hunt: a radar ashore and a radio relay** as well as the ship, from a picker or a click on the chart. The
  same two aircraft and looks; the radar's short pulses time to 50 ns, the relay's narrow signal only to 2 µs but its
  Doppler to 0.02 Hz, and the fixes differ accordingly.
- **Coverage domes** in the demo's Operations and Stand-off scenes. A dome's radius is the radar's reach, its
  lower edge the lowest height the relief lets it see (`Sheet.floors`), and under jamming it shrinks, with a bite
  toward the jammer (`cover` and `notch` in each run).
- **The batteries shoot back** (`ew_toolbox/ops/`). A battery fires at an aircraft it has held for 8 s inside its
  envelope, and its missile needs that lock all the way: it flies wide when the relief breaks the lock, the radar
  goes dark or the radar is destroyed. Aircraft can carry a towed decoy, which takes the first missile, and chaff,
  which widens the miss of the next; a frequency-agile radar takes 10 dB off a noise jammer (`Engine.run(shoot=,
  cm=, agile=)`, `Unit.sams`, `towed`, `chaff`). Tacview recordings show the batteries' missiles and take a
  shot-down aircraft off the map.
- **Flying in formation** (`ew_toolbox/engage/formation.py`). What a radar counts from its resolution cell, where a
  tracker points among echoes it cannot separate (the two-target glint formula, for any number), a homing missile
  with a lag and a limit flown at two aircraft, and jammers that take turns. A pair 40 to 120 m apart is told apart
  too late and passed between in about two flights of three; in turns of 1.5 s or less a pair 400 m apart is never
  hit. The demo's sixth scene, Formation, plays it in three acts, and the film has a shot of it.
- **Link jamming, and a sixth run of the mission** (`ew_toolbox/ops/`). A `LinkJammer` adds noise at the command
  post's radio receiver and in the relay satellite's uplink; a link fails when jamming comes within 10 dB of its
  signal, a sensor with both links jammed is cut off from the picture, and links that hop take 25 dB off the
  jamming (`Engine.run(linkjam=, hop=)`). The new run, between jamming and missiles, takes the defender's last
  four minutes of warning and leaves the batteries to search alone. The demo draws the jamming and the cut links,
  and the film has a shot of it.
- **Every run, played many times** (`ops.spread`, `ops-mission --plays N`, `web-data --plays N`): the mean and the
  range of strikers over the target, aircraft home and missiles fired over N seeds. The demo marks the mean of
  twenty plays on each run's bar.
- **Over-the-horizon radar, on a curved Earth** (`ew_toolbox/web/oth.py`, `ew_toolbox/web/wide.py`). The demo's
  seventh scene: an invented skywave radar well inland looks out past the first island chain to the second, on a
  chart of the western Pacific wrapped onto a sphere. Rays at 18 MHz are turned back by the ionosphere or go
  through, and none lands inside 1,510 km; each frequency from 11 to 28 MHz lights one band of ranges, and
  stepping it paints the sea from 650 to 3,625 km, with a gap at 3,325 to 3,500 km; an aircraft is followed in from 3,325 km on 56 looks of 67; then
  a day passes and the coverage moves with the sun. All of it comes from the skywave model already in
  `ew_toolbox/hf`. `WideSheet` is an azimuthal equidistant sheet with true range and bearing from its centre,
  baked from a public global grid and coastlines (`web-data --wide-topo FILE --wide-land GEOJSON`). The film has a
  shot of it and is now 192.5 s. Notional: the site and the radar are invented.
- **Spectrum view in Emitter hunt and Beam timing** (`ew_toolbox/web/spectrum.py`, `docs/demo/js/spectrum.js`).
  A spectrum analyzer beside the scene: a picker for the receiver, the peak bin read out, max hold and a
  waterfall that keeps step with the replay. Levels are simulated and relative, from one-way free-space loss and
  terrain diffraction with an optional rain cell; slant range and each part of the loss are shown apart from the
  peak. The scenes' own results are unchanged.
- **Operations: the share of plays that lose a battery** (`plays_with_battery_loss` in `ops.spread`, printed by
  `ops-mission --plays N`), decoys left out.
- **Artwork**: a banner in the README, and the logo in the demo's header, loading screen and browser tab.
- **The film, rendered on your own computer** (`tools/render_film.py`). Opens the demo in the Chrome or
  Edge already installed, steps it one frame at a time on the graphics card and writes an MP4 at any
  size; `--hero` also cuts the README's animation. `pip install -e ".[film]"` brings what it needs.

### Changed

- **Operations: the command post stands where the package is going**, with the batteries between it and the
  coast. The East search radar reaches it through the relay satellite, the early-warning aircraft by radio. The
  mission's warning times and exposures are unchanged.
- `tools/render_film.py --film sar` renders the radar clip and `--hero-only` draws just the README's animation.
- **Operations: the stand-off jammer switches on and off** (`NoiseJammer.on_s`, `off_s`), one minute in and as the
  package leaves, so the search radars' domes are seen to collapse and grow back. The results are unchanged.

- **Operations is scored by aircraft, not by exposure.** Each run now reports how many of the four strikers were
  still flying over the target and how many of the six aircraft came home: none flown straight in, two low through
  the pass, five with jamming, towed decoys and chaff, six once the escorts destroy a battery, five against a
  protected defender. Warning times are unchanged. Exposure is still in each run's summary, but it stops for an
  aircraft that is shot down, so it no longer orders the runs. `ops-mission` prints the new columns.
- **Live demo: aircraft by type.** Strikers are drawn as flying wings in Operations, Formation and the
  over-the-horizon scene; Operations' two escorts as swept-wing fighters with tailplanes. The early-warning
  aircraft, the jammer and the decoys keep the arrowhead.
- **Live demo, Operations:** a battery that is destroyed leaves the chart at the moment it was hit, in both
  views, and comes back when the replay is rewound.
- The README's animation is cut from the spectrum views, the radar image, Stand-off and Operations.
- **Live demo, Operations:** the batteries' missiles and the aircraft they bring down are drawn; the clock runs at
  a third of the chosen speed while missiles are in the air, and the camera moves in over the batteries unless the
  viewer has moved it. The film's last Operations shot is two seconds longer and ends on the loss.

### Fixed

- **Live demo: radar beams and range rings over land.** They were drawn flat at sea level, so wherever
  the relief rose above them they were hidden. They now follow the relief and are always drawn.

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
