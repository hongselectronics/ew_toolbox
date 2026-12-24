# The live 3D demo

`docs/demo` is a web page that plays eight of the toolbox's scenes. Six are drawn on a chart of the Taiwan Strait,
with real relief and sea-floor depths; Operations is on a coast the package invents; and the over-the-horizon radar
is on a chart of the western Pacific wrapped onto a sphere. It needs no install; GitHub Pages serves it from this
repository.

**Only the map is real.** Every ship, radar, receiver and aircraft on it is invented, placed so that
ships sit in open water and receivers on land, with the toolbox's generic textbook parameters. No real
site, unit or system is represented.

## What the page shows

| Scene | What happens | Where the numbers come from |
| --- | --- | --- |
| Emitter hunt | Two aircraft locate a ship's emitter. Each look adds a curve of equal time difference and one of equal Doppler difference; the 95 % ellipse shrinks from 1,485 m × 43 m to 178 m × 12 m over twelve looks. A picker above the panel, or a click on another emitter, sets the same two aircraft on a coast radar (short pulses: timing good to 50 ns, and a fix 1,021 m by 16 m) or a radio relay (a narrow steady signal: timing only to 2 µs, Doppler to 0.02 Hz, and a fix 181 m by 79 m) | `ew_toolbox.geoloc` (TDOA and FDOA, 100 ns and 0.1 Hz) |
| Beam timing | Three receivers on shore locate three ships from the moments their rotating radar beams sweep past. Two measured angles put a ship on two arcs; the fixes fall 86 to 236 m from the ships, from 43 to 91 km away | `ew_toolbox.esm.scanloc` |
| Radar image | A radar satellite 600 km up passes west of the sheet and images a 400 km swath in 80 seconds. The picture is computed from the sheet's own relief: slopes facing the radar are bright, high ground leans toward it, the sea is dark. A 1 kW jammer on a ship lands 12 dB above the land echo and stripes the picture from coast to coast. The side panel forms a close-up of one ship from simulated echoes: 224 of them, over 4.3 km of flight, resolve 5 m from 768 km A picker above the panel plays six more scenarios: a spotlight dwell on ships at anchor against the strip pass; a ship under way, drawn 464 m off its own wake; a large ship at anchor whose antenna sidelobes draw copies of it 5.15 km up and down the track, 27 dB down as the antenna pattern predicts, told from the ship because they drift 43 and 52 m in range across six sub-aperture looks while it stays within 4 m; a repeater whose copies of the pulse are drawn as five ships, and the second antenna that shows they all arrive from the repeater's range; a C-band satellite passing north and then, on another day, south over the 1 kW jammer, whose two stripes cross 125 m from it, inside a 95 % ellipse stretched along the bisector because at this latitude the tracks are only 18 degrees apart; and fringes between two passes, counted back into the relief while the sheet stands up | `ew_toolbox.sar`, `ew_toolbox.sar.rfi`, `ew_toolbox.web.radar` |
| Formation | Four aircraft close on a tracking radar. The side panel draws three formations on the radar's own grid of resolution cells and counts the targets it reports for each as the range falls. Then a homing missile is flown at two aircraft 20, 80 and 300 m apart, seen from above over its last twelve kilometres with the points its seeker reported: it reaches both, passes between, and picks one. Last, a pair 400 m apart jams in turn, eight seconds each and then one | `ew_toolbox.engage.formation` ([engagement.md](engagement.md)) |
| Direction finding | A van with five whips on a circle 57 cm across, into one five-channel coherent receiver (a KrakenSDR-style set), drives 86 km of the real coastal plain and takes a bearing every 2 km on a transmitter on a 652 m hill 39 to 61 km inland. Each stop's signal comes through the knife-edge loss of the real profile between them: a shoulder of the hill takes up to 22 dB at the ends of the road, and those bearings are drawn yellow. MUSIC on simulated samples gives the bearing relative to the van; its heading, with an assumed 2 degrees of compass error and 3 degrees from reflections near the van, turns it into a compass bearing. After each one the geolocation solver fixes the transmitter from all so far, and the ellipse closes on it: 44 bearings put it 0.9 km away, inside a 95 % ellipse of 5.4 by 2.4 km. The side panel is the latest stop's MUSIC spectrum on a compass | `ew_toolbox.df`, `ew_toolbox.geoloc`, `ew_toolbox.terrain`, `ew_toolbox.web.dfscene` ([df.md](df.md)) |
| GMTI | An aircraft flies north along the strait at 50 m/s, 6 km up, with eight receive channels along its fuselage, sending ten pulses at a time at 450 MHz and looking east across the real coastal plain. The ground's echo, 40 dB over the noise, fills the Doppler band: without adaptation a truck on the coast road sits 21 dB under it and a car on a road inland 17 dB. Three-bin post-Doppler STAP, at five look angles across the beam, finds both in every one of 15 intervals with no false alarms, and not the parked lorry, which sits in the ground's null by design. The truck drives at 22 m/s but the road runs almost across the beam, so only 10 m/s is toward the aircraft; the slowest it can see is 6.7 m/s. The side panel is the range-Doppler map without adaptation and after STAP | `ew_toolbox.stap`, `ew_toolbox.web.gmti` ([stap.md](stap.md)) |
| ISAR | A patrol aircraft 40 km off images a generic 120 m frigate rolling 5 degrees every 10 s, pitching 2 every 7 s and yawing 1.5 degrees, at 9.4 GHz with 1.0 m range cells. Every 2 s window is imaged and scored from straight-line fits to its brightest scatterers' Doppler tracks; the panel plays the windows and a strip of the score against the true change in rotation, then sets the picked window beside the worst. The pick, at 19.75 s, changes its rotation by 6 % of the mean (median window 35 %) and shows the ship's outline; the worst smears it. The score ranks windows with a correlation of 0.74 against the known motion | `ew_toolbox.isar`, `ew_toolbox.web.isarscene` ([isar.md](isar.md)) |
| Operations | One mission on an invented coast, with a picker for six runs: alone at height, low through the pass, with jamming and decoys, with the links jammed, with anti-radiation missiles, and against a defender that protects itself. The chart shows the radars' reach, the locks, the jamming, each link by radio or relay satellite (dotted once jamming has cut it) and both sides' missiles; an aircraft that is shot down is left as a cross where it fell. The side panel is the defender's picture, with how many aircraft come home in each run: a bar for this play, and a tick for the mean of twenty plays with other draws. While missiles are in the air the clock runs at a third of the chosen speed and the camera moves in over the batteries, unless you have moved it yourself. Click a unit on the chart for its own state. In the last run a tint shows where a low receiver loses satellite navigation. Each radar's cover is drawn as a dome: its radius is the reach against a small aircraft, its lower edge is the lowest height the relief lets the radar see at that range, and under jamming it shrinks, with a bite toward the jammer. A switch hides the domes | `ew_toolbox.ops` ([ops.md](ops.md)) |
| Stand-off | An aircraft orbits 105 to 210 km from three ships, inside their radars' reach and outside their weapons. Its noise shrinks their domes to about 96 km and hides its range, but each ship still has a bearing, and three bearings cross 3 km from it. A repeater then walks one ship's range tracker 3.9 km off and leaves it on empty sky; a leading-edge tracker stays within 9 m. Last, three decoys with repeaters fly in, each ship's picture holds four aircraft, and the real one leaves. The side panel is ship A's display, or its range tracker | `ew_toolbox.engage.standoff`, `ew_toolbox.web.stand` |
| OTH radar | A skywave radar at an invented site well inland looks east-south-east across a 60° sector. The ionosphere is that of 21 June 2026 from IRI's F2 maps (sunspot number 70) over a point 1,500 km out along the boresight, hour by hour. Rays at 18 MHz climb to it: those leaving at up to 32° come back down, the nearest 1,374 km out, and from 34° up they go through. Against ITU-R P.372's June noise at the site, which is strong at the low end of the band, each frequency from 14 to 28 MHz lights one band of ranges just beyond its own skip distance, so stepping it in 1 MHz steps paints the sea from 850 to 3,325 km: past Taiwan, Okinawa, the Bonin Islands and Palau, with Guam beyond. An aircraft 20 m across flies in along one bearing; the radar follows it down the frequencies, first sees it 3,400 km out and holds it on 59 looks of 67, each good to a 15 km range cell. Then a day passes: the layer thins at night, the frequencies fall and the lit ranges move | `ew_toolbox.hf.skywave` (rays, the radar equation, the frequency for each range, the day), `ew_toolbox.hf.ccir` (the ionosphere) and `ew_toolbox.hf.p372` (the noise) through `ew_toolbox.web.oth`; see [hf_detection.md](hf_detection.md) |
| HF coverage | A 10 kW transmitter at the OTH scene's invented site, into a half-wave dipole, through 21 June 2026 (sunspot number 70), first on 14 MHz and then on 7 MHz. Every point of a 150 km grid over the chart is a receiver with its own dipole: each n-hop mode is ray-traced through IRI's profile at its control points, with absorption, ground bounces and VOACAP's excess loss, against ITU-R P.372 noise for that point's place, season and local time. Cyan is 10 dB over the noise in 3 kHz; magenta is heard but weaker. 14 MHz is readable over 92 % of the chart at 17:32 local, with nothing landing within 711 km, but only 22 % at 08:32 when the sunlit D layer absorbs it; before dawn its skip distance grows to 2,127 km. 7 MHz is readable over 10 % at midday and all of the chart from dusk to after midnight. The dashed line is sunrise or sunset; the side panel is the readable share through the day | `ew_toolbox.hf.area` (each receiver), `ew_toolbox.hf.ccir` (the ionosphere) and `ew_toolbox.hf.p372` (the noise) through `ew_toolbox.web.cover`; see [hf.md](hf.md) |

The page only draws. `ew_toolbox.web` runs each scene from a fixed seed and writes what happened to
`docs/demo/data/*.json`: positions, fixes and ellipses, and the curves each measurement puts the emitter
on, found by contouring the toolbox's own measurement model over a grid of surface points. The tests in
`tests/test_web.py` check that those curves pass through the true positions and that the numbers
agree with what the toolbox's own commands print; `tests/test_web_oth.py` does the same for the over-the-horizon
scene and its sheet.

## Spectrum analyzer

Open **Spectrum** in **Emitter hunt** or **Beam timing** and choose a receiver. The cyan trace is the
current spectrum. **Max hold** shows the highest level in each bin since the start in gold. Scrubbing
backward removes later peaks. The newest waterfall row is at the top. **Scene** restores the original view.

* **Emitter hunt** uses the aircraft tracks for both Doppler and slant range. A 256-point Hann FFT of
  a simulated carrier plus seeded receiver noise runs once per scene second. Compare **Carrier level**
  with **Peak bin**. A tone between bins registers a lower peak even at constant received power.
  During the ship replay, RX0 closes from 83.65 to 63.51 km and gains 2.39 dB. RX1 moves away and
  loses 1.14 dB. Receiver noise stays independent of propagation loss.
* **Beam timing** shows a single rectangular pulse across 20 MHz. Each row uses the strongest antenna
  gain over the previous 100 ms and the path at the end of that interval. Switching receivers changes
  both the time of the sweep and its level. The spectrum uses the antenna pattern directly, so the
  range term already present in the separate pulse detection simulation is never counted twice.

### Signal level and environment

The display assumes equal reference signals. A bin-centered carrier or an on-axis pulse peak reads 0 dB
after 120 dB of loss. The model adds antenna gain and subtracts the following one-way losses from that
reference. These relative levels are simulated, with no calibration to dBm.

* **FSPL** uses the carrier frequency and three-dimensional slant range. Doubling range costs 6.02 dB.
* **Terrain loss** uses the chart's elevation grid, with water at sea level, a 25 m transmitting mast,
  and the receiver altitude from the scene. The existing terrain model accounts for Earth curvature
  with a 4/3 effective radius and estimates diffraction at the dominant obstacle. The supplied paths
  are clear. Without a baked elevation map, the panel shows **No map** and omits diffraction.
* **Sea reflection** adds the wave reflected off the water when the reflection point lies on sea: two
  rays over a curved, rough sea (wind 5 m/s, horizontal polarization) from `ew_toolbox.sea`
  ([sea.md](sea.md)). The two waves add or cancel as the path difference changes, so in Emitter hunt
  the ship's carrier swings from about 5 dB above to 19 dB below its free-space level as the aircraft
  fly through the lobes. Negative values are gains. Paths whose reflection point is on land (the
  radar ashore, the radio relay) show **None**, and a path blocked by terrain gets no sea term.
* **Rain cell** applies the toolbox's P.838 specific attenuation for circular polarization and 25 mm/h
  over 10 km or the full path if shorter. At 9.41 GHz, try Ship A in Beam timing with rain off and on
  to see about 5.34 dB of additional loss. At 1 GHz the same rain adds only about 0.005 dB.
  The option is disabled for the 400 MHz relay, below the model's frequency range.

Changing rain recomputes the displayed history for that setting. The comparison affects only the
spectrum panel. The replay's measurements and location estimates stay fixed. The model excludes
multipath other than the sea reflection, evaporation ducts, local clutter and live weather.

## Rebuilding the data

```
ew-toolbox web-data --out docs/demo/data
```

runs the eleven scenes (about two and a half minutes, most of it playing each run of the mission twenty times for
its averages; `--plays 5` is quicker and `--plays 0` leaves them out) and rewrites `hunt.json`, `scan.json`, `standoff.json`, `formation.json`, `oth.json`,
`sar.json` with its pictures, `isar.json`, and `df.json` and `gmti.json` (only when the relief is baked: those scenes need it), and `ops.json` with its invented sheet,
`coast.png` and `coast_geo.json`, and the navigation-jamming footprint `ops_gnss.png`. The radar image is made from the relief
already baked into the same folder.

The relief is baked into `docs/demo/data/terrain.png` and only needs rebuilding if the chart changes:

```
ew-toolbox web-data --out docs/demo/data --fetch-terrain strait_terrain.npz
```

downloads about 200 elevation tiles (15 MB, public, no account) into `strait_terrain.npz`, resamples them
onto the chart's grid (0.5 km cells in the same local east/north frame the scenes use) and packs the
heights into the PNG. Keep the `.npz` out of the repository; pass it again with `--terrain` to skip the download.

The over-the-horizon scene has its own sheet, `pacific.png` with `pacific_geo.json`: 5,200 by 5,000 km in 5 km
cells. It is baked from two public files, which stay out of the repository:

```
ew-toolbox web-data --out docs/demo/data --wide-topo earth-topography-10arcmin.nc --wide-land ne_10m_land.geojson ne_10m_minor_islands.geojson
```

`--wide-topo` takes the NetCDF file of Fatiando a Terra's
[earth-topography-10arcmin](https://github.com/fatiando-data/earth-topography-10arcmin) (reading it needs `h5py`)
or an `.npz` with `lat`, `lon` and `topo`; `--wide-land` takes land polygons such as
[Natural Earth](https://www.naturalearthdata.com)'s 1:10m land and minor islands. The grid is too coarse to place a
shore, so the coastlines decide which cells are land. Without `--wide-topo` the sheet already in the folder is kept.

## Moving the chart

The sheet is one object, `ew_toolbox.web.STRAIT`: a centre latitude and longitude, the sheet's extent in
kilometres, and the water names. The scenes take their positions as arguments in kilometres east and
north of that centre. A different place is a different `Chart` and a new set of positions; nothing in
the page is tied to this one.

The wide sheet is `ew_toolbox.web.PACIFIC`, a `WideSheet`: an azimuthal equidistant map about the radar, so every
point's range and bearing from the middle are true and the page can wrap the sheet onto a sphere exactly. The
scene's site, look direction, sector, hour, aircraft and radar are arguments of `ew_toolbox.web.oth.oth`.

## Seeing it locally

The page loads its data with `fetch`, so open it through a web server rather than as a file:

```
python -m http.server 8765 --directory docs/demo
```

then browse to `http://localhost:8765`. `#hunt`, `#scan`, `#sar`, `#stand`, `#form`, `#ops`, `#oth` and `#film`
at the end of the address open a scene or the film directly.

## Rendering the film

`tools/render_film.py` turns the film into an MP4 on your own computer, drawn by the browser's graphics
card:

```
python -m pip install playwright imageio-ffmpeg
python tools/render_film.py --seconds 5 --out try.mp4
python tools/render_film.py --out film.mp4 --hero docs/demo/hero.gif
```

It uses Google Chrome or Microsoft Edge as installed, opens the page with its clock stopped, steps it one
frame at a time and hands the frames to ffmpeg, so the film comes out the same on any computer. The first
lines it prints name the browser and the graphics card that draws the frames. `--size 3840x2160` gives 4K,
`--seconds` renders only the start for a quick try, and `--hero` also cuts the looping animation at the top
of the README from three of the shots. `--film sar` renders the one-minute radar-image clip instead of the
main film, and `--hero-only docs/demo/hero.gif` draws just the README's animation.

A dome is as tall as it is wide on the chart. Heights on the chart are stretched five times, so its top
stands for a fifth of its radius in true height; read the radius and the lower edge, not the top.

## What is simplified

- The strait's chart is flat: the sheet is a tangent plane, heights are stretched five times, and the Earth's
  curvature is not drawn. The scenes themselves are computed on the WGS-84 ellipsoid.
- The over-the-horizon scene is drawn on a sphere, with the ionosphere, the rays and the aircraft two and a half
  times their true height above it so that a 265 km layer shows against a 4,000 km sea. Its ionosphere is the
  toolbox's teaching model of one quiet day, not a forecast; it uses one hop only, a smooth sea and an aircraft
  whose echo depends on its size alone, and the limits in [hf_detection.md](hf_detection.md) apply. Its relief is a
  10 arc-minute grid, so islands smaller than a few kilometres come from the coastline file alone or are missing.
- Only the radar image uses the relief. It treats the Earth as flat, and the satellite is drawn at its
  true height while the land is stretched five times. Its wide picture is an image-level model (each
  cell of relief placed at its slant range); only the close-up of the ship is formed from echoes.
- The other scenes do not use the relief. The beam-timing scene assumes its receivers stand 400 m up, which
  puts the ships above their radar horizon; it does not check each path against the terrain.
- The radars, the jammer and the detection model are the generic ones described in
  [engagement.md](engagement.md); the limits listed there apply.

## Credits

Elevation: Terrain Tiles on AWS Open Data (Mapzen/Tilezen), from SRTM, GMTED, ETOPO1 and GEBCO.
The western Pacific sheet: ETOPO1 (NOAA NCEI, public domain, [doi:10.7289/V5C8276M](https://doi.org/10.7289/V5C8276M))
at 10 arc-minutes, as packaged by Fatiando a Terra
([earth-topography-10arcmin](https://doi.org/10.5281/zenodo.5882203), CC BY 4.0), with coastlines from Natural Earth
(public domain).
Drawing: [three.js](https://threejs.org) (MIT). Type: Newsreader and Barlow (SIL Open Font License).
The film, the scope panel and the idea that every figure on screen should come from a seeded run owe a
debt to [RadarSim](https://github.com/SpaceEngineerSS/RadarSim).
