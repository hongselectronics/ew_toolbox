# The live 3D demo

`docs/demo` is a web page that plays six of the toolbox's scenes. Five are drawn on a chart of the Taiwan Strait,
with real relief and sea-floor depths; the sixth is on a coast the package invents. It needs no install; GitHub Pages
serves it from this repository.

**Only the map is real.** Every ship, radar, receiver and aircraft on it is invented, placed so that
ships sit in open water and receivers on land, with the toolbox's generic textbook parameters. No real
site, unit or system is represented.

## What the page shows

| Scene | What happens | Where the numbers come from |
| --- | --- | --- |
| Emitter hunt | Two aircraft locate a ship's emitter. Each look adds a curve of equal time difference and one of equal Doppler difference; the 95 % ellipse shrinks from 1,485 m × 43 m to 178 m × 12 m over twelve looks. A picker above the panel, or a click on another emitter, sets the same two aircraft on a coast radar (short pulses: timing good to 50 ns, and a fix 1,021 m by 16 m) or a radio relay (a narrow steady signal: timing only to 2 µs, Doppler to 0.02 Hz, and a fix 181 m by 79 m) | `ew_toolbox.geoloc` (TDOA and FDOA, 100 ns and 0.1 Hz) |
| Beam timing | Three receivers on shore locate three ships from the moments their rotating radar beams sweep past. Two measured angles put a ship on two arcs; the fixes fall 86 to 236 m from the ships, from 43 to 91 km away | `ew_toolbox.esm.scanloc` |
| Radar image | A radar satellite 600 km up passes west of the sheet and images a 400 km swath in 80 seconds. The picture is computed from the sheet's own relief: slopes facing the radar are bright, high ground leans toward it, the sea is dark. A 1 kW jammer on a ship lands 12 dB above the land echo and stripes the picture from coast to coast. The side panel forms a close-up of one ship from simulated echoes: 224 of them, over 4.3 km of flight, resolve 5 m from 768 km A picker above the panel plays four more scenarios: a spotlight dwell on ships at anchor against the strip pass; a ship under way, drawn 464 m off its own wake; a repeater whose copies of the pulse are drawn as five ships, and the second antenna that shows they all arrive from the repeater's range; and fringes between two passes, counted back into the relief while the sheet stands up | `ew_toolbox.sar`, `ew_toolbox.web.radar` |
| Formation | Four aircraft close on a tracking radar. The side panel draws three formations on the radar's own grid of resolution cells and counts the targets it reports for each as the range falls. Then a homing missile is flown at two aircraft 20, 80 and 300 m apart, seen from above over its last twelve kilometres with the points its seeker reported: it reaches both, passes between, and picks one. Last, a pair 400 m apart jams in turn, eight seconds each and then one | `ew_toolbox.engage.formation` ([engagement.md](engagement.md)) |
| Operations | One mission on an invented coast, with a picker for six runs: alone at height, low through the pass, with jamming and decoys, with the links jammed, with anti-radiation missiles, and against a defender that protects itself. The chart shows the radars' reach, the locks, the jamming, each link by radio or relay satellite (dotted once jamming has cut it) and both sides' missiles; an aircraft that is shot down is left as a cross where it fell. The side panel is the defender's picture, with how many aircraft come home in each run: a bar for this play, and a tick for the mean of twenty plays with other draws. While missiles are in the air the clock runs at a third of the chosen speed and the camera moves in over the batteries, unless you have moved it yourself. Click a unit on the chart for its own state. In the last run a tint shows where a low receiver loses satellite navigation. Each radar's cover is drawn as a dome: its radius is the reach against a small aircraft, its lower edge is the lowest height the relief lets the radar see at that range, and under jamming it shrinks, with a bite toward the jammer. A switch hides the domes | `ew_toolbox.ops` ([ops.md](ops.md)) |
| Stand-off | An aircraft orbits 105 to 210 km from three ships, inside their radars' reach and outside their weapons. Its noise shrinks their domes to about 96 km and hides its range, but each ship still has a bearing, and three bearings cross 3 km from it. A repeater then walks one ship's range tracker 3.9 km off and leaves it on empty sky; a leading-edge tracker stays within 9 m. Last, three decoys with repeaters fly in, each ship's picture holds four aircraft, and the real one leaves. The side panel is ship A's display, or its range tracker | `ew_toolbox.engage.standoff`, `ew_toolbox.web.stand` |

The page only draws. `ew_toolbox.web` runs each scene from a fixed seed and writes what happened to
`docs/demo/data/*.json`: positions, fixes and ellipses, and the curves each measurement puts the emitter
on, found by contouring the toolbox's own measurement model over a grid of surface points. The tests in
`tests/test_web.py` check that those curves pass through the true positions and that the numbers
agree with what the toolbox's own commands print.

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
* **Rain cell** applies the toolbox's P.838 specific attenuation for circular polarization and 25 mm/h
  over 10 km or the full path if shorter. At 9.41 GHz, try Ship A in Beam timing with rain off and on
  to see about 5.34 dB of additional loss. At 1 GHz the same rain adds only about 0.005 dB.
  The option is disabled for the 400 MHz relay, below the model's frequency range.

Changing rain recomputes the displayed history for that setting. The comparison affects only the
spectrum panel. The replay's measurements and location estimates stay fixed. The model excludes
multipath, sea reflections, local clutter and live weather.

## Rebuilding the data

```
ew-toolbox web-data --out docs/demo/data
```

runs the six scenes (about two minutes, most of it playing each run of the mission twenty times for
its averages; `--plays 5` is quicker and `--plays 0` leaves them out) and rewrites `hunt.json`, `scan.json`, `standoff.json`, `formation.json`,
`sar.json` with its two pictures, `sar.png` and `sar_chip.png`, and `ops.json` with its invented sheet,
`coast.png` and `coast_geo.json`, and the navigation-jamming footprint `ops_gnss.png`. The radar image is made from the relief
already baked into the same folder.

The relief is baked into `docs/demo/data/terrain.png` and only needs rebuilding if the chart changes:

```
ew-toolbox web-data --out docs/demo/data --fetch-terrain strait_terrain.npz
```

downloads about 200 elevation tiles (15 MB, public, no account) into `strait_terrain.npz`, resamples them
onto the chart's grid (0.5 km cells in the same local east/north frame the scenes use) and packs the
heights into the PNG. Keep the `.npz` out of the repository; pass it again with `--terrain` to skip the download.

## Moving the chart

The sheet is one object, `ew_toolbox.web.STRAIT`: a centre latitude and longitude, the sheet's extent in
kilometres, and the water names. The scenes take their positions as arguments in kilometres east and
north of that centre. A different place is a different `Chart` and a new set of positions; nothing in
the page is tied to this one.

## Seeing it locally

The page loads its data with `fetch`, so open it through a web server rather than as a file:

```
python -m http.server 8765 --directory docs/demo
```

then browse to `http://localhost:8765`. `#hunt`, `#scan`, `#run` and `#film` at the end of the address
open a scene or the film directly.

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

- The chart is flat: the sheet is a tangent plane, heights are stretched five times, and the Earth's
  curvature is not drawn. The scenes themselves are computed on the WGS-84 ellipsoid.
- Only the radar image uses the relief. It treats the Earth as flat, and the satellite is drawn at its
  true height while the land is stretched five times. Its wide picture is an image-level model (each
  cell of relief placed at its slant range); only the close-up of the ship is formed from echoes.
- The other scenes do not use the relief. The beam-timing scene assumes its receivers stand 400 m up, which
  puts the ships above their radar horizon; it does not check each path against the terrain.
- The radars, the jammer and the detection model are the generic ones described in
  [engagement.md](engagement.md); the limits listed there apply.

## Credits

Elevation: Terrain Tiles on AWS Open Data (Mapzen/Tilezen), from SRTM, GMTED, ETOPO1 and GEBCO.
Drawing: [three.js](https://threejs.org) (MIT). Type: Newsreader and Barlow (SIL Open Font License).
The film, the scope panel and the idea that every figure on screen should come from a seeded run owe a
debt to [RadarSim](https://github.com/SpaceEngineerSS/RadarSim).
