# Spectrum analyzer: what each receiver in a scenario would see

`docs/specan/` is a mock spectrum analyzer in the browser. It plays the mission on the invented coast
([`ops.md`](ops.md)) and shows, for any receiver in it, what an analyzer on that platform would display:
the search radars sweeping past, a fire-control radar's beam settling on the aircraft it has locked, the
stand-off jammer's noise blocks, the defender's radio link hopping, the navigation jammer. Pick the run, the
receiver and the time; then tune it like an instrument.

```bash
ew-toolbox specan-data                    # rebuild docs/specan/data/specan.json from the mission (about 5 s)
ew-toolbox specan-data --html specan.html # also write the whole analyzer as one file that opens anywhere
```

Serve `docs/` (for example `python -m http.server -d docs`) and open `/specan/`, or open the single file.

## What is on the screen

| Part | What it does |
|---|---|
| Screen | 10 dB/div from the reference level, trace 1 clear/write, trace 2 max hold, trace 3 average, marker 1 |
| Swept mode | span, RBW (or auto), sweep time from `2.5 × span / RBW²`, peak, sample or RMS detector |
| Real-time mode | up to 40 MHz, back-to-back FFTs (RBW `2.5 × span / 801`), drawn as a density display with persistence |
| Spectrogram | the same frequency axis, newest at the top |
| Presets | survey 0.1 to 10 GHz, each band, the fire-control radar's pulse spectrum, its PRF lines, three real-time views |
| What is on the air | the scenario's truth: every emitter, whether it radiates, whom it has locked, its peak power at the receiver over the last turn of its antenna. Click a row to tune to it |
| Map | the coast, the units and lines to whatever the receiver hears above its noise |

Drag on the screen to zoom, scroll to zoom about the cursor, click to put the marker on the nearest peak,
double-click to return to the preset. Space plays and pauses; `p` and `n` find the peak and the next one.
`?run=sead&rx=E1&t=1100&preset=7&paused` in the address opens a given moment.

## The model

The browser does the signal work itself (`docs/specan/js/core.js`), so every setting can change while the
mission plays. `ew_toolbox/specan/core.py` is the same model in Python, and a test runs both on the same scene
and compares them bucket for bucket.

**Received power.** Effective radiated power, plus the emitter's antenna gain toward the receiver at that
instant (a Gaussian main beam over a sidelobe floor), less free-space loss and the loss over the relief (one
knife edge at the worst point of the path, from `ew_toolbox/specan/scene.py`). The receiving antenna is 0 dBi
all round. Elevation patterns, multipath and the sea's reflection are left out.

**Antennas.** Search radars and the early-warning aircraft turn once every 10 s. A fire-control radar sweeps
a sector until it locks, then stares at what it holds and changes to a shorter pulse at a higher PRF, so the
aircraft it has locked sees its main beam all the time. The decoys radiate all round. The radio link points
at the command post, the satellite terminal and the uplink jammer at the sky.

**Swept analyzer.** Each of the 801 buckets is looked at for `sweep time / 801` at its own moment of the
sweep. A pulse train shows in a bucket only if a pulse arrives during that look (plus `1/RBW` of filter ring),
so a radar with a long PRI draws as a comb of lines under its sinc envelope, and a scanning radar only in the
part of the trace swept while its beam was on the receiver. When the RBW is narrower than the pulse's spectrum
the peak drops by `20 log10(1.5 τ RBW)`. With the RBW under a third of the PRF and a steady radar, the spectrum
resolves into lines PRF apart, each `20 log10(τ / PRI)` under the peak power. Noise jammers and wide signals
put `RBW / bandwidth` of their power in the filter. The detector draws `sweep time / 801 × RBW` samples
(1 to 24) of the signal in complex Gaussian noise and keeps the largest, the first or their mean. Thermal
noise is `-174 dBm/Hz + 10 log10(RBW) + NF`. Successive sweeps are a few milliseconds apart, as an analyzer's
retrace leaves them, so they do not lock to the link's bursts.

**Real-time analyzer.** FFTs of `1.5 / RBW` (a Hann window). A pulse inside one shows `20 log10(overlap / T)`
under its power with the spectrum of a pulse that long, so short pulses are faint and rare and the density
display colours them by how often they land on each pixel. Each frame takes 160 FFTs spread over the time that
has passed, so the probability of intercept is lower than a real instrument's gapless processing.

**Electronic protection.** In the runs with frequency agility each radar pulse lands on its own frequency
within ±50 MHz (L band), ±75 MHz (S band) or ±250 MHz (X band); a swept analyzer sees scattered spikes that
fill in under max hold, and a 40 MHz real-time view catches only the pulses that fall in it. With frequency
hopping, each burst of the radio link takes one of 720 channels of 25 kHz between 396 and 414 MHz.

## The emitters

All invented; the numbers keep the bands easy to tell apart on a display, nothing more.

| Emitter | Kind | Frequency | Pulse / bandwidth | ERP |
|---|---|---|---|---|
| Search radars West and East | pulsed, turning 10 s | 1.280 and 1.330 GHz | 20 µs every 2.5 and 2.7 ms | 85 dBW |
| Early-warning aircraft | pulsed, turning 10 s | 3.050 GHz | 2 µs every 333 µs | 82 dBW |
| Battery 1 and 2 fire control | pulsed, sector then track | 9.100 and 9.120 GHz | 1 µs every 100 / 110 µs; 0.5 µs every 50 / 55 µs locked | 80 dBW |
| Decoys | pulsed, all round | as their battery | as their battery | 60 dBW |
| Early-warning radio link | 30 ms bursts every 250 ms | 405 MHz (hopping 396 to 414) | 25 kHz | 20 dBW |
| Satellite terminal (search radar East) | carrier, to the sky | 7.985 GHz | 5 MHz | 50 dBW (−30 dB at the horizon) |
| Stand-off jammer | noise, at the coast | 1.30, 3.00 GHz, 405 MHz; 7.985 GHz to the sky | 300, 300, 20, 30 MHz | 33 dBW; 50 dBW |
| Navigation jammer | noise, all round | 1575.42 MHz | 20 MHz | 10 dBW |

Receivers: Escort 1 (NF 8 dB), Striker 1 (12 dB), the stand-off jammer (8 dB, blanked to its own jamming),
the early-warning aircraft (6 dB, blanked to its own radar and link) and the command post (6 dB).

## Next

The scene is plain data: units with tracks, emitters with timelines, path losses. A live feed from another
simulator (positions and emission states, for example from Command: Modern Operations through its Tacview
stream and Lua) can replace the mission without touching the analyzer.
