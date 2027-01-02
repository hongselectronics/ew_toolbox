# EW Toolbox

[![EW Toolbox, Electronic Warfare & Radar Toolbox](docs/demo/brand/ew-toolbox-banner.webp)](https://hongselectronics.github.io/ew_toolbox/demo/)

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f" alt="MIT License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10+"></a>
  <a href="https://github.com/hongselectronics/ew_toolbox/actions/workflows/ci.yml"><img src="https://github.com/hongselectronics/ew_toolbox/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
</p>

Electronic warfare, worked out in Python and drawn on a chart: pulse deinterleaving, emitter geolocation and direction
finding, signal identification, HF propagation and radar, SAR and ISAR, jamming, and whole scenarios, each checked
against the literature or an independent reference.

**[Try the examples in your browser](https://hongselectronics.github.io/ew_toolbox/examples/)**: all 42 Spyder
scripts cell by cell, with their saved output; press Run to run them there, edit and rerun, or open one in Colab.
**[Run it in your browser](https://hongselectronics.github.io/ew_toolbox/lab/)**: the package itself on Pyodide. Make
or open a signal, name its mode, read its bits, or run any offline `ew-toolbox` command; nothing to install and
nothing leaves your computer ([how](docs/browser_lab.md)).
**[Open the live 3D demo](https://hongselectronics.github.io/ew_toolbox/demo/)** in a browser (nothing to install), or
**[play the three-minute film](https://hongselectronics.github.io/ew_toolbox/demo/#film)**. It plays eleven scenes that
the package computes from fixed seeds; [how the demo is built](docs/web_demo.md) lists them with their results.
**[See how well the mode namer does](https://hongselectronics.github.io/ew_toolbox/recognition/)**: 4,560 test
signals by mode, SNR and fading channel, what each was named, and whether the confidences can be believed.
**[Drag a phased array's echo](https://hongselectronics.github.io/ew_toolbox/echo/)**: scan angle, spacing,
phase-shifter bits and tilt, with the echo's Bragg lobes and the detection range updating live.
**[Watch an HF channel fade](https://hongselectronics.github.io/ew_toolbox/channel/)**: two skywave paths, their
delay and Doppler spread, the notches they cut across 3 kHz, and what that does to PSK and FSK. The
[project page](https://hongselectronics.github.io/ew_toolbox/) shows what the package computes and what it is checked
against.

[![Doppler and pulse spectra with waterfalls, a ship coming into focus in SAR, the effect of noise jamming on two ships, and the Operations replay](docs/demo/hero.gif)](https://hongselectronics.github.io/ew_toolbox/demo/)

> Everything here is generic and educational: open-literature methods and synthetic, textbook-style emitter
> parameters. Nothing represents a real system. The live demo draws notional scenes on a real map; the positions in it
> are invented. The models are not for mission planning.

## Install

```bash
git clone https://github.com/hongselectronics/ew_toolbox.git
cd ew_toolbox
python -m pip install -e ".[dev]"
python -m pytest -q -n auto
```

This installs the `ew-toolbox` command (`python -m ew_toolbox.cli` works the same way); `ew-toolbox --help` lists all
its commands. The tests take about fifteen minutes on one core, and every command is run at least once. For Spyder or
any editor with `# %%` cells, [`examples/`](examples) has a script for each part: [`docs/spyder.md`](docs/spyder.md)
sets Spyder up and [`docs/tour.md`](docs/tour.md) is a guided route through them.

## Try it

```bash
ew-toolbox pdw-sim --n-emitters 5 --seed 3 --out pdws.csv --save-scenario scene.json
ew-toolbox deinterleave --in pdws.csv --method sdif --presort --scenario scene.json --plot result.png
ew-toolbox signal-id                 # fifteen modulation classes named, with the evidence
ew-toolbox band-buffer               # a minute of band in memory, every signal boxed and named
ew-toolbox geo-tdoa                  # TDOA fix, GDOP map and a Monte Carlo check
ew-toolbox js --jammer-eirp-dbw 55 --radar-eirp-dbw 70 --target-rcs-m2 3 --frequency-hz 1e10 \
    --jr-range-m 80000 --target-range-m 40000
```

## What's in it

Each part has a guide in [`docs/`](docs) with its method, results and limits, also on a searchable
**[docs site](https://hongselectronics.github.io/ew_toolbox/guide/)** with the API reference of every module.
[`docs/tools.md`](docs/tools.md) walks through all of them with their command lines and figures.

**Pulses and ESM**

| Part | Commands | Guide |
|---|---|---|
| Deinterleaving testbed: seeded pulse scenes, CDIF, SDIF and the PRI transform, difficulty sweeps | `pdw-sim` `deinterleave` `benchmark` `plot-pdw` | [deinterleaving](docs/deinterleaving.md) |
| Streaming deinterleaving with bearing tracking, PRI type, scan and emitter report | `stream-deinterleave` `elint-report` | [deinterleaving](docs/deinterleaving.md) |
| Staggered emitters on one frequency, separated by their frames | `stagger-dsr` | [stagger_dsr](docs/stagger_dsr.md) |
| ESM chain: several receivers, matched emitters, pulse TDOA fixes; rotating radars from beam timing | `esm-chain` `scan-locate` | [esm_chain](docs/esm_chain.md), [scan_geolocation](docs/scan_geolocation.md) |
| What a radar is for, from its pulses | `radar-usage` | [radar_usage](docs/radar_usage.md) |
| LPI radar interception; chirps by the fractional Fourier transform | `lpi` `frft-detect` | [lpi](docs/lpi.md), [frft](docs/frft.md) |

**Signals and receivers**

| Part | Commands | Guide |
|---|---|---|
| Signal identifier: fifteen classes, measurements and evidence, Unknown rather than a guess | `signal-id` | [signal_id](docs/signal_id.md) |
| The HF mode named from public standards (RTTY, SITOR, DSC, PSK31, FT8, ALE, MIL-STD-188-110, STANAG 4285, DRM...): proved, probable or unknown | `mode-id` | [mode_id](docs/mode_id.md) |
| The cyclic spectrum: spectral coherence by the FFT accumulation method, conjugate and non-conjugate, and the check it lets the signal identifier make in fading | `cyclic-spectrum` | [cyclic_spectrum](docs/cyclic_spectrum.md) |
| VDSL2 leaking from telephone lines, found by its symbols' cyclic extension, each tone on or off and the notched amateur bands; signals received on the other sideband | `vdsl-check` | [vdsl_sideband](docs/vdsl_sideband.md) |
| Bits from an unknown FSK or PSK signal: rate, frame length, and the code (ITA2, ASCII, CCIR 476, DSC) found blind | `bit-reader` | [bit_reader](docs/bit_reader.md) |
| The last minute of the band in memory, boxes found and named after the fact | `band-buffer` | [band_buffer](docs/band_buffer.md) |
| Constellations from fourth-order cumulants | `modclass` `modclass-file` | [modclass](docs/modclass.md) |
| Wideband search receiver: detect, channelize, demodulate FM and CTCSS | `search-demo` `search-sensitivity` | [search](docs/search.md) |
| Spectrum analyzer pages | `specan-data` | [specan](docs/specan.md) |
| SDR bring-up, capture and cabled loopback (USRP B2xx, Pluto), monobit receiver | `hw-check` `iq-capture` `iq-loopback` `iq-monobit-demo` | [hardware_day](docs/hardware_day.md), [iq_loopback](docs/iq_loopback.md), [monobit](docs/monobit.md) |
| Your own recordings: SigMF, WAV, raw | `iq-info` `iq-make` | [recordings](docs/recordings.md) |
| Internet receivers and archives: KiwiSDR, SpyServer, Sentinel-1; a check of them all on real signals | `spyserver` `live-check` | [sources](docs/sources.md) |

**Finding emitters**

| Part | Commands | Guide |
|---|---|---|
| Geolocation: TDOA, FDOA, AOA and received power on a WGS-84 Earth, error ellipses, GDOP | `geo-tdoa` `geo-fdoa` `geo-aoa` `geo-power` `geo-crlb` | [geolocation](docs/geolocation.md) |
| Any HF transmitter from GNSS-timed KiwiSDR recordings | `kiwi-tdoa` | [kiwi_tdoa](docs/kiwi_tdoa.md) |
| Direction finding: MUSIC, Capon, Watson-Watt, interferometry, a fix from a moving car | `df-spectra` `df-accuracy` `df-multipath` `df-fix` `df-file` | [df](docs/df.md) |
| Range from received power, and line of sight over terrain | `geo-power` `terrain-los` | [power_terrain](docs/power_terrain.md) |

**HF**

| Part | Commands | Guide |
|---|---|---|
| Ionosphere (IRI maps), ray tracing, MUF, circuits against VOACAP and P.533, noise, ionograms | `hf-maps` `hf-link` `hf-path` `hf-rays` `hf-muf` `hf-noise` `hf-ionogram` | [hf](docs/hf.md) |
| HF fading channels (Watterson, ITU-R F.1487) for testing anything that listens to HF | `hf-fading` | [hf_fading](docs/hf_fading.md) |
| Ground wave, surface-wave radar, antennas over real ground, skywave radar detection and tracking | `hf-groundwave` `hf-swr` `hf-antenna` `hf-detect` `hf-track` `hf-day` | [hf_detection](docs/hf_detection.md) |
| HF radar analyser: find, measure, name and locate HF radars in a recording | `hf-radar-analyser` | [hfradar](docs/hfradar.md) |

**Radar and imaging**

| Part | Commands | Guide |
|---|---|---|
| Synthetic aperture radar: imaging, jamming, ships, interference stripes in Sentinel-1 images | `sar-waves` `sar-rfi` `sar-rfi-scan` `sar-sea` `sar-hrws` | [sar](docs/sar.md) |
| ISAR of ships | `isar` | [isar](docs/isar.md) |
| Airborne pulse-Doppler radar: blind zones, clutter, ambiguity resolution | `pd-radar` | [pdradar](docs/pdradar.md) |
| STAP for airborne GMTI | `stap` | [stap](docs/stap.md) |
| Phased arrays: tapers, errors, adaptive nulling, near-field focusing, planar, conformal and thinned arrays | `array` | [array](docs/array.md) |
| Radar cross section of antennas and phased arrays, and how far away a radar sees them; checkerboard cancellation | `antenna-rcs` | [antenna_rcs](docs/antenna_rcs.md) |
| Ships in sea clutter: K and generalized-gamma clutter, CFAR | `cfar` | [cfar](docs/cfar.md) |

**Jamming, links and scenarios**

| Part | Commands | Guide |
|---|---|---|
| EW calculators: link budget, J/S, burn-through, horizon, hop overlap, with a GUI | `js` `burnthrough` `horizon` `hop-overlap` `plot-js` | [tools](docs/tools.md#ew-calculators) |
| DRFM spurs and interrupted-sampling jamming, shaped slices | `drfm-spurs` `isrj` `isrj-windows` | [drfm](docs/drfm.md) |
| Jamming policies, learned and fixed | `engage-demo` | [engagement](docs/engagement.md) |
| Propagation over the sea: rough sea, ducts, parabolic equation | `sea-link` `sea-coverage` `sea-fading` | [sea](docs/sea.md) |
| Satellite links, uplink jamming and finding the jammer | `satcom-link` `satcom-locate` | [satcom](docs/satcom.md) |
| Air-to-ground and UAV links | `a2g` | [a2g](docs/a2g.md) |
| Scenarios: one mission on an invented coast, six ways | `ops-mission` | [ops](docs/ops.md) |
| Output to Tacview and Command: Modern Operations, and the web demo's data | `tacview-stream` `cmo-live` `web-data` | [tacview](docs/tacview.md), [cmo](docs/cmo.md), [web_demo](docs/web_demo.md) |

## More

- [How the package is laid out](docs/layout.md): how the parts connect, and every folder and file.
- [Benchmark results](docs/deinterleaving.md) for the deinterleaving testbed, with the raw CSVs in
  [`docs/benchmark/`](docs/benchmark/).
- [References](docs/references.md) across the whole toolbox, and [what changed](CHANGELOG.md).

## Acknowledgements

Some of the newer parts took their starting idea from other people's projects. No code was taken from them; each part
is written from the open literature ([references](docs/references.md)).

- [SignalStrike](https://github.com/Shuttdown700/SignalStrike): a range from a bearing and received power, and terrain along a bearing.
- [SignalRange](https://github.com/thkruz/SignalRange): a satellite link's equipment chain, uplink interference through a transponder, and finding the interferer.
- [vCEW](https://github.com/youshixun/vCEW): a learning agent choosing countermeasures against radars that search and track.
- [RadarSim](https://github.com/SpaceEngineerSS/RadarSim): a film in which every figure comes from a seeded run, and a radar's own display beside the scene.
- [DecRADAR](https://github.com/CasualArclamp/DecRADAR): a radar simulator seen from the radar's own side (PRF modes, clutter, ambiguity resolution); the idea for `pd-radar`.
- [DecSIG](https://github.com/CasualArclamp/DecSIG) (Arclamp): an HF signal identifier and decoder that proves a name only by a known sequence, frame or rate, and reads unknown signals; the ideas for `hf-fading`, `bit-reader`, `mode-id` and `vdsl-check` (GPL; ideas only, no code taken).
- [SignalAssassin](https://gergltd.com/signalassassin/) (Isaac Gerg): an SDR receiver with a signal identifier and a minute of the whole band in memory, and TDOA from public receivers with a frequency search; the ideas for `kiwi-tdoa`, `signal-id`, `band-buffer` and the SpyServer source.
- [uhf_satcom on X](https://x.com/uhf_satcom): the HF Radar Analyser, which finds, measures and names HF radars and locates them; the idea and the layout of what `hf-radar-analyser` reports.

## License

MIT. See [LICENSE](LICENSE).
