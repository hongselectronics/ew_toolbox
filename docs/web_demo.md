# The live 3D demo

`docs/demo` is a web page that plays three of the toolbox's scenes on a chart of the Taiwan Strait:
real relief and sea-floor depths, with the scenes drawn on top. It needs no install; GitHub Pages
serves it from this repository.

**Only the map is real.** Every ship, radar, receiver and aircraft on it is invented, placed so that
ships sit in open water and receivers on land, with the toolbox's generic textbook parameters. No real
site, unit or system is represented.

## What the page shows

| Scene | What happens | Where the numbers come from |
| --- | --- | --- |
| Emitter hunt | Two aircraft locate a ship's emitter. Each look adds a curve of equal time difference and one of equal Doppler difference; the 95 % ellipse shrinks from 1,485 m × 43 m to 178 m × 12 m over twelve looks | `ew_toolbox.geoloc` (TDOA and FDOA, 100 ns and 0.1 Hz) |
| Beam timing | Three receivers on shore locate three ships from the moments their rotating radar beams sweep past. Two measured angles put a ship on two arcs; the fixes fall 86 to 236 m from the ships, from 43 to 91 km away | `ew_toolbox.esm.scanloc` |
| Jammer run | An aircraft with a noise jammer flies 425 km past four search-and-track radars. A policy learned by Q-learning decides when to jam; the side panel is the nearest radar's display | `ew_toolbox.engage` |

The page only draws. `ew_toolbox.web` runs each scene from a fixed seed and writes what happened to
`docs/demo/data/*.json`: positions, fixes and ellipses, and the curves each measurement puts the emitter
on, found by contouring the toolbox's own measurement model over a grid of surface points. The tests in
`tests/test_web.py` check that those curves pass through the true positions and that the numbers
agree with what the toolbox's own commands print.

## Rebuilding the data

```
ew-toolbox web-data --out docs/demo/data
```

runs the three scenes (about ten seconds) and rewrites `hunt.json`, `scan.json` and `run.json`.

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

## What is simplified

- The chart is flat: the sheet is a tangent plane, heights are stretched five times, and the Earth's
  curvature is not drawn. The scenes themselves are computed on the WGS-84 ellipsoid.
- The scenes do not use the relief. The beam-timing scene assumes its receivers stand 400 m up, which
  puts the ships above their radar horizon; it does not check each path against the terrain.
- The radars, the jammer and the detection model are the generic ones described in
  [engagement.md](engagement.md); the limits listed there apply.

## Credits

Elevation: Terrain Tiles on AWS Open Data (Mapzen/Tilezen), from SRTM, GMTED, ETOPO1 and GEBCO.
Drawing: [three.js](https://threejs.org) (MIT). Type: Newsreader and Barlow (SIL Open Font License).
The film, the scope panel and the idea that every figure on screen should come from a seeded run owe a
debt to [RadarSim](https://github.com/SpaceEngineerSS/RadarSim).
