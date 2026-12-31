# Every tool, in detail

The long tour of the toolbox: each part with its command lines, its headline results and a figure. The
[README](../README.md) has the short list; each part also has a guide of its own, linked from its section.

## Why a deinterleaving testbed?

An ESM receiver sees one interleaved stream of pulses from every radar in view.
It records each pulse as a **pulse descriptor word** (PDW): time of arrival,
frequency, pulse width and amplitude. *Deinterleaving* separates that stream back
into individual emitters and estimates each one's pulse repetition interval
(PRI).

The Alan Turing Institute's
[Turing Synthetic Radar Dataset](https://github.com/alan-turing-institute/turing-deinterleaving-challenge)
(TSRD; Gunn et al., 2026) provides a large fixed benchmark aimed mainly at
learned methods. This testbed is complementary. It offers controllable
single-axis difficulty sweeps, so you can see *where* an algorithm breaks, plus
reference implementations of the classic TOA-based methods. It also extends to
real radio hardware: a cabled SDR loopback path turns the same scenarios into
RF and measures PDWs from the captured IQ.

What it includes:

- **A seeded generator** for constant, jittered, staggered, dwell-and-switch and
  sliding PRI emitters. It models receiver impairments: TOA, frequency and PW
  measurement noise, missed pulses, spurious pulses, sensitivity limits, scan
  modulation and pulse-overlap blanking.
- **Reference algorithms** behind one interface:
  - **CDIF**: Mardia 1989
  - **SDIF**: Milojević & Popović 1992
  - **PRI transform**: Nishiguchi & Kobayashi 2000

  Each runs with or without a frequency/pulse-width **presort** stage. All share
  a sequence-search back end that tolerates missing pulses.
- **Metrics** that stay meaningful from 1 to 10+ emitters:
  - emitter recovery (pulse-level F1 ≥ 0.8)
  - pulse accuracy
  - adjusted Rand index
  - false/fragment clusters
  - PRI estimation error
- **Difficulty sweeps** over emitter count, missed-pulse probability, PRI jitter
  and spurious-pulse rate. Each produces a CSV and a figure.
- **An IQ front end**:
  - baseband waveform synthesis
  - a pulse detector that measures PDWs from IQ
  - a channelized detector and a monobit receiver model for pulses that
    overlap in time
  - truth alignment that handles unknown latency and carrier offset
  - cabled-loopback drivers for USRP B205mini-i / B206mini-i (UHD) and
    ADALM-Pluto (pyadi-iio)

Method details, design decisions and the current results are in
[`docs/deinterleaving.md`](deinterleaving.md).


## Deinterleaving quick start

```bash
# 1. Make a random scene: 5 generic emitters, 5 % missed pulses, 2 kHz of spurious pulses
ew-toolbox pdw-sim --n-emitters 5 --seed 3 --miss-prob 0.05 --spurious-rate-hz 2000 \
    --out pdws.csv --save-scenario scenario.json

# 2. Deinterleave it and score against ground truth
ew-toolbox deinterleave --in pdws.csv --method sdif --presort \
    --scenario scenario.json --plot result.png

# 3. Diagnostic plots: PDW stream, difference histograms, PRI transform
ew-toolbox plot-pdw --in pdws.csv --out-prefix scene

# 4. Full benchmark (all sweeps, 10 scenarios per point; several minutes)
ew-toolbox benchmark --trials 10 --out-dir benchmark_results
```

Example output from step 2:

```text
2630 pulses -> 5 emitters (85.5% of pulses assigned)
  #0: PRI   1154.35 us  stagger x2     334 pulses  f~2.024 GHz
  #1: PRI    423.47 us  stagger x2     896 pulses  f~3.506 GHz
  #2: PRI    731.02 us  periodic       261 pulses  f~3.819 GHz
  #3: PRI   1118.75 us  periodic       170 pulses  f~11.362 GHz
  #4: PRI    320.97 us  periodic       588 pulses  f~11.389 GHz
Score: recovery 1.00  pulse accuracy 1.000  ARI 1.000  false clusters 0  PRI error 3.87e-08
```

The 14.5 % of unassigned pulses are the injected spurious pulses. They are
correctly left out.

To define your own scene, write a JSON file (see
[`examples/mixed_scene.json`](../examples/mixed_scene.json)) and pass it with
`pdw-sim --scenario`. Use it from Python like this:

```python
from ew_toolbox.deinterleave import Emitter, Receiver, Scenario, deinterleave, score, DeinterleaveConfig

sc = Scenario(
    emitters=[
        Emitter("A", "constant", [313e-6], 9.0e9, 1e-6),
        Emitter("B", "stagger", [410e-6, 470e-6, 530e-6], 5.6e9, 1e-6),
        Emitter("C", "jitter", [829e-6], 11.7e9, 14e-6, jitter_frac=0.05),
    ],
    receiver=Receiver(miss_prob=0.05, spurious_rate_hz=1000),
    duration_s=0.2, seed=1,
)
pdws = sc.generate()
result = deinterleave(pdws, "sdif", DeinterleaveConfig(presort=True))
print(score(sc, pdws.label, result))
```

## Bringing up the radios

`ew-toolbox hw-check` lists the radio drivers and devices that are installed and plugged in, with the fix for
anything missing. With `--probe` it also opens each radio found and listens for a moment. `ew-toolbox iq-capture`
records from a B205mini-i, B206mini-i, B210 (both channels, coherent) or Pluto to SigMF, without transmitting, and
reports the level, clipping, the strongest lines and, for two channels, their coherence. Both take `--dry-run`,
which swaps in stand-in drivers so every code path can be rehearsed with no radio attached.
[`docs/hardware_day.md`](hardware_day.md) is the step-by-step plan for the first session with the hardware.

```bash
ew-toolbox hw-check --dry-run                                # rehearse
ew-toolbox hw-check --probe                                  # what is there, and does it stream
ew-toolbox iq-capture --device b205mini --fc 98.0e6 --out fm # receive a known signal to SigMF
```

## SDR loopback (IQ front end)

The same scenarios can be played through real radios, **cabled TX → ≥30 dB
attenuator → RX with no antennas**. The captured IQ goes through a pulse
detector, and the resulting PDWs are deinterleaved and scored:

```bash
ew-toolbox iq-sim --n-emitters 8 --seed 4 --out-prefix sim          # no hardware: simulated link
ew-toolbox iq-loopback --tx-device b205mini --i-have-an-attenuator --out-prefix b205_loop
ew-toolbox iq-loopback --tx-device pluto --rx-device b206mini --i-have-an-attenuator --out-prefix pluto_to_b206
```

Pulses that overlap in time merge in a single wideband channel. Adding
`--channels 8` splits the band into channels first and measures each pulse in
its own:

![Channelized detection](iq/channelized.png)

With 11 emitters in a 20 MHz band, a fifth of all pulses overlap another one.
Detection rises from 82 % to 97 % of pulses. Pulse edges are located less
sharply (around 10 ns against 3 ns), and on a quiet band the plain detector is
the better choice.

Setup, safety notes, levels and simulated performance are in
[`docs/iq_loopback.md`](iq_loopback.md).

### Monobit receiver model

```bash
ew-toolbox iq-monobit-demo
```

![Monobit receiver model](iq/monobit.png)

A monobit receiver is an FFT built without multipliers: a one- or two-bit
converter and a Fourier kernel rounded to four values. It reports several
signals at once, at a price in dynamic range that this model measures.
- **Spurs match theory**: 9.51 and 13.90 dB below a tone, against 9.54 and
  13.98 dB for the third and fifth harmonics of a square wave.
- **A second signal is held only within 6.6 dB of the first** (two-bit
  converter, four-point kernel). An eight-point kernel gives 11.2 dB, an exact
  one 13.7 dB, and a hard limiter 1.7 dB.
- **On dense pulse scenes** it finds 99.9 % of pulses that stand alone and
  87 % of pulses that overlap another; one PDW in eight is a spur or a
  fragment. A full-precision FFT on the same frames finds 99.9 % of both.

**Details:** [`docs/monobit.md`](monobit.md).

## HF propagation and HF radar

![HF ray fan, frequency sweep with an aircraft target and range display](hf/frequency_sweep.gif)

```bash
ew-toolbox hf-dashboard --foF2 8 --freq 14 --out hf_dashboard.png
ew-toolbox hf-sweep --target-range-km 1500 --out sweep.gif
ew-toolbox hf-sounding-video --target-range-km 1500 --out hf_sounding.mp4   # needs: pip install -e ".[video]"
ew-toolbox hf-muf --foF2 10 --ranges-km 500,1000,2000,3000
ew-toolbox hf-range-doppler --freq 12 --coast-km 1200
ew-toolbox hf-bragg --freq 13.4 --current 0.4
ew-toolbox hf-swr --freq 4.5 --hour 12
ew-toolbox hf-antenna --out hf_antenna.png --gif antenna_ground.gif
ew-toolbox hf-detect --foF2 9 --foE 3.5 --hour 12 --out hf_detect.png --gif skywave_sweep.gif
ew-toolbox hf-track --foF2 9 --foE 3.5 --hour 12 --coast-km 600 --out hf_track.gif
ew-toolbox hf-day --out hf_day.png --gif hf_day.gif
ew-toolbox hf-maps --lat 39.78 --lon -84.08 --time 2026-12-21T15:00 --world f2_world.png
ew-toolbox hf-muf --maps-at 45,-40 --maps-time 2026-12-21T15:00 --ranges-km 1000,2000,3000
ew-toolbox iono-link --el 30 --freq-mhz 250 --bandwidth-mhz 5 --time 2026-12-21T18:00
ew-toolbox hf-link --tx 39.78,-84.08 --rx 51.5,-0.1 --date 2026-12-21 --bounce-ground sea
ew-toolbox hf-path --tx 39.78,-84.08 --rx 51.5,-0.1 --time 2026-12-21T12:00 --muf
ew-toolbox hf-fit --file my_soundings.csv --lat 37.94 --lon -75.47
ew-toolbox hf-area --tx 39.78,-84.08 --time 2026-12-21T15:00 --freq 14
ew-toolbox hf-noise --lat 39.78 --lon -84.08 --month 12 --hour 22
```

**What it covers:**
- ray tracing through quasi-parabolic E/F1/F2 layers, or any tabulated
  profile such as IRI or ionosonde data
- the ionosphere for any place and time from the CCIR/URSI numerical maps
  IRI uses (foF2 matches IRI-2016 to six figures on its own test case),
  a whole profile to ray-trace, and the path to space: TEC, group delay,
  dispersion across a band, and Faraday rotation with IGRF-14
- skip distance, MUF and coverage maps
- target illumination by frequency, with the echo's group range by
  propagation mode (the OTH radar frequency-management view)
- a sounding video with audio: the dechirped output of an oblique chirp
  sounder, where each propagation mode is a whistle whose pitch is its group
  delay
- targets over land or ocean: illustrative OTH range–Doppler maps with land
  clutter at 0 Hz and sea clutter at the Bragg lines, in aircraft mode
  (short integration) and ship mode (long integration)
- synthetic ionograms
- ground-wave attenuation over sea vs land, on a spherical Earth
- HF surface-wave radar Bragg sea echo
- an HF surface-wave radar (HFSWR) model built on published numbers:
  - sea clutter from Barrick's σ0 = −17 dB with the two-way ground-wave loss
    over a spherical Earth (residue series)
  - a system constant calibrated to an operational detection (Ponsford,
    Sevgi & Chan, 2001)
  - external noise vs frequency and time of day
  - a range–Doppler signal environment: second-order sea echo, the radar's
    own echo from the ionosphere overhead, meteor trails, co-channel
    interference, Doppler aliasing and range-cell migration

![HF surface-wave radar signal environment](hf/hfswr_environment.png)

**Skywave radar detection range by antenna and site.** The radar equation
through the ionosphere: ray-tube power density with focusing and the skip
zone, D-region absorption, external noise, and the antennas' gain at the
take-off angle over real ground.

![Signal-to-noise ratio against range as the radar steps up in frequency: the skip zone moves outwards](hf/skywave_sweep.gif)

Stepping up in frequency moves the lit band outwards. Each frequency lights a
band a few hundred kilometres deep just past its skip zone, so the radar tiles
its coverage with several frequencies.

![An aircraft flying in from 3400 km, drawn on the ray picture and followed look by look](hf/aircraft_rays.gif)

A 250 m/s aircraft flying in from 3400 km, looked at every 150 s. The radar
follows it down from 28 to 11 MHz, which keeps it just beyond the skip
distance, where a low ray and a high ray both reach it (in bold, green when
the echo is detected). It is detected on 64 of 73 looks, from 3325 km in to
775 km; its echo fades from look to look. On the lower right, clutter from the
surface sits at zero closing speed and the aircraft stands clear of it.

![Skywave radar coverage through a day: signal-to-noise ratio and frequency to use against range, hour by hour](hf/skywave_day.gif)

The same radar through a generic midsummer day, picking the best frequency
for each range at each hour. For 2000 km it uses 11 MHz before sunrise and
22 MHz in the afternoon. By day one hop sets the limit near 3500 km; from
dusk to midnight, with the absorption gone and the F2 layer still dense,
two-hop paths carry coverage out to 6000 km.

![Antenna gain against elevation as the ground changes from dry soil to sea water](hf/antenna_ground.gif)

The same antennas over ground from dry soil to sea water. The vertical ones
fill in at low angles as the ground improves; the horizontal ones stay put.

![Skywave radar detection range for six transmit antenna and ground combinations](hf/skywave_detection.png)

- By day the same 16-monopole transmit array gains 8 dB at 3000 km by standing
  beside the sea instead of on dry ground: vertical polarization cancels
  below 14.5 degrees elevation over dry ground and below 1 degree over sea
  water, and that path leaves at 7 degrees.
- Peak gain is not coverage: a taller dipole curtain has a lower, narrower
  lobe. Against a two-row curtain, four rows starting a wavelength up gain
  7 dB at 3000 km and lose 11 dB at 2000 km.
- At night absorption nearly vanishes but external noise is 17 dB higher, and
  the best frequency for 2000 km falls from 22 to 11 MHz.

**Validation.**
- The ray tracer matches the Breit–Tuve and Martyn theorems to better than
  0.1 %.
- The HFSWR model reproduces the measured Bragg lines quoted by Barrick and
  the calibration detection (tests in `tests/test_hfswr.py`).
- The ground wave over a spherical Earth reproduces the two ground-level
  cases in NTIA's published LF/MF model test data to the 0.1 dB they are
  printed to (5000 km at 1 MHz and 3000 km at 0.45 MHz), and tends to
  Sommerfeld's plane-Earth function at short range (tests in
  `tests/test_groundwave.py`).
- Antenna gains agree with NEC-2 within 0.3 dB (monopole and dipole over sea,
  wet and dry ground) and with the curtain examples in ITU-R BS.705 within
  0.25 dB. The ray-tube power density matches the closed forms for a flat and
  a spherical mirror within 0.01 dB (tests in `tests/test_hf_antennas.py` and
  `tests/test_hf_skywave.py`).
- Given the hardware of the worked example in Fabrizio's *High Frequency
  Over-the-Horizon Radar* (sec. 1.3.9, 22 dB), the skywave model gives 24 dB
  for a winter noon with the book's noise density, and 17 dB with its own
  ITU-R P.372 noise. The comparison is in `docs/hf_detection.md`.

**Details:** [`docs/hf.md`](hf.md) and
[`docs/hf_detection.md`](hf_detection.md).

## HF radar analyser

![One radar signal: one period folded, its paths in delay and Doppler, and its pulse timing](hfradar/signal.png)

A tool of its own (`hf-radar-analyser`, `ew_toolbox/hfradar/`), inspired by
[uhf_satcom's HF Radar Analyser](https://x.com/uhf_satcom). It finds every radar signal in an HF recording and
measures each one: rate to a few parts in a million, pulse, sweep and waveform, widths, its pulse timing against an
even clock, and its paths through the ionosphere in delay and Doppler. From those it works out the radar's range
cell, unambiguous range, speed limit, compression and a rough distance from the hop delays, and names the signal
from a list of 17 radars built from open sources, each entry citing its own (IARU Monitoring System, Signal
Identification Wiki and others).

```bash
hf-radar-analyser --demo                         # a synthetic band with four radars
hf-radar-analyser capture.sigmf-meta --overview list.png
hf-radar-analyser --list                         # the radar list with its sites and sources
```

So far it has been tested on synthetic signals only. See [docs/hfradar.md](hfradar.md).

**Where is it.** Recordings of the same radar from several receivers that keep GNSS time (KiwiSDRs) locate it from
the differences in arrival time through a skywave delay model, and check the sites in the radar list against the
fix (`--where`, `--where-demo`; [docs/hfradar.md](hfradar.md#where-is-it)). Internet receivers come in through
`ew_toolbox/sources/` ([docs/sources.md](sources.md)): the public KiwiSDR list, recording through KiwiSDR's own
client, and its GNSS-stamped IQ files. `ew-toolbox spyserver` lists Airspy's public SpyServers and records full-band
IQ from one with our own client; `--demo` streams a local test server into the band buffer. Tried on synthetic
signals and a local server only so far.

## Airborne pulse-Doppler radar

![Blind zones, detection over the ground, folded clutter and one dwell](pdradar/overview.png)

`ew-toolbox pd-radar` looks at a fighter-type pulse-Doppler radar from its own side. For a set of PRFs it shows
where targets are blind (eclipsing and the main-lobe clutter notch, under an m-of-n rule) and folds the ground into
each PRF's range gates and Doppler filters: main-lobe clutter, the altitude return and sidelobe clutter, from
constant-gamma ground on a 4/3 Earth. From that it charts the probability of detecting a target at each range and
closing speed. It then runs one dwell: detection against a clutter map in each PRF, range and speed resolved across
the PRFs, and ghosts listed. Last, its pulse train goes through the toolbox's PRI classifier the way an ESM receiver
would hear it. Low, medium and high PRF presets, and `--design` searches for a PRF set with the fewest blind zones.
Guide: [docs/pdradar.md](pdradar.md); Spyder: `examples/26_pd_radar.py`.

```bash
ew-toolbox pd-radar
ew-toolbox pd-radar --preset high --look-az 30
```

## Staggered emitters on one frequency

![Sparse frame fit, each emitter folded on its frame, recovery against misses](deinterleave_stagger/overview.png)

When emitters share frequency and pulse width and use staggered PRIs, `ew-toolbox stagger-dsr` separates them by
their frames: the pulse train's autocovariance is fitted as a sparse sum of frame combs (FISTA), each pulse goes to
the frame it fits, and each emitter's cycle comes from its pulses folded on its frame (after Feng et al. 2026). On
three staggered emitters with 10 % false pulses it recovers 97 % of emitters with up to 10 % of pulses missed and
83 % at 30 %, frames to a few nanoseconds; SDIF and the PRI transform recover none in the same scenes. Details:
[`docs/stagger_dsr.md`](stagger_dsr.md); Spyder: `examples/29_stagger_dsr.py`.

## Streaming deinterleaving and emitter analysis

```bash
ew-toolbox stream-deinterleave --compare --plot stream.png --gif stream.gif   # online clustering with bearing tracking
ew-toolbox elint-report --plot signatures.png                # PRI type and scan for every emitter
```

![Streaming deinterleaver on a six-emitter scene: pulses arrive in time order and take their emitter's colour once it is declared](streaming/stream.gif)

![Streaming deinterleaver on a six-emitter scene](streaming/stream.png)

**Streaming.** Pulses are gated against live clusters on frequency, pulse
width and predicted bearing. A Kalman filter on (sin θ, cos θ) follows a
moving platform through north. On a six-emitter scene with 10 % missed pulses
and 300 false alarms per second:
- every emitter is declared 9–29 ms after its first pulse
- with a PRI check per cluster, the result matches the batch method (ARI 1.000)
- a naive mean of bearing in degrees breaks at north (ARI 0.60)

**Emitter analysis.** `classify_pri` names the PRI type (constant, jitter,
stagger, dwell & switch, sliding) from the pulse intervals and measures its
parameters; missed pulses are recognized, not mistaken for a second PRI.
Over 1,000 random emitters it named 997 correctly. `analyze_scan` gives the
scan period and beamwidth.

![PRI signatures](elint/signatures.png)

**Details:** sections 6 and 7 of [`docs/deinterleaving.md`](deinterleaving.md).

## Emitter geolocation (TDOA, FDOA, AOA)

![One pulse reaches four receivers at different times; each time difference draws a hyperbola, and they cross at the emitter](geoloc/tdoa.gif)

![TDOA isochrons, GDOP map, TDOA+FDOA snapshots and AOA bearings](geoloc/overview.png)

```bash
ew-toolbox geo-tdoa --emitter-km 9,9 --sigma-ns 30 --gif tdoa.gif   # 4 ground receivers, GDOP map, Monte Carlo check
ew-toolbox geo-fdoa --snapshots 1,3,10                 # two moving aircraft, plus the cross-ambiguity function
ew-toolbox geo-aoa --sigma-deg 2                       # lines of bearing from DF sites
ew-toolbox geo-crlb                                    # cross-correlation TDOA vs the Cramér-Rao bound
```

**What it covers:**
- WGS-84 geodesy (ECEF, LLA, local ENU) and one Levenberg–Marquardt solver
  that stays on the Earth's surface
- whitened residuals, so correlated errors are handled properly. TDOAs
  against a common reference receiver share its error, and ignoring that
  makes the ellipse overconfident: 75 % coverage instead of 95 %.
- 95 % error ellipses, checked by Monte Carlo coverage, plus χ² consistency
  (a clock bias is flagged)
- GDOP maps: accuracy vs emitter position from geometry alone
- TDOA+FDOA from two moving platforms over several snapshots
- the cross-ambiguity function for joint TDOA/FDOA measurement
- AOA with proper angle wrapping
- an optional cross-check against [ewgeo](https://pypi.org/project/ewgeo/),
  the independent reference code for O'Donoughue's geolocation textbooks:
  coordinates agree to 0.1 mm and error ellipses to 0.02 %
  (`ew-toolbox geo-crosscheck`)

**Details:** [`docs/geolocation.md`](geolocation.md).

### Any HF transmitter from KiwiSDR recordings

`ew-toolbox kiwi-tdoa` locates an HF transmitter from recordings made at the same time by receivers that stamp their
samples with GNSS time (public KiwiSDRs), through a skywave delay model. Each pair's delay is searched over
frequency difference as well, since the ionosphere gives each path its own Doppler shift, and pairs and receivers
that disagree with the rest are dropped, after what SignalAssassin describes. On simulated captures with
two-mode skywave, 0.4 Hz of Doppler spread and one stale GNSS clock, the median miss falls from 604 km for one
correlation per pair to 57 km. Not yet tried on real recordings. See [docs/kiwi_tdoa.md](kiwi_tdoa.md).

![A fix with CEP circles, one pair's delay against frequency difference, and the miss on eight simulated
captures](kiwi_tdoa/overview.png)

```bash
ew-toolbox kiwi-tdoa --compare
ew-toolbox kiwi-tdoa --input *_iq.wav --receiver "Utrecht,52.1,5.1"
```

## Direction finding

```bash
ew-toolbox df-spectra      # two transmitters 20 deg apart on a five-element circle; channel calibration
ew-toolbox df-accuracy     # MUSIC and Watson-Watt against the Cramer-Rao bound; Adcock octantal error
ew-toolbox df-multipath    # a coherent reflection, with and without spatial smoothing
ew-toolbox df-fix          # bearings from a car driving past a transmitter, fixed by least squares
ew-toolbox df-file --npy kraken.npy --freq-mhz 446     # bearings from a recording
```

Arrays (circle, line, Adcock or any positions), simulated samples with
coherent reflections and channel errors, and bearing estimators: Bartlett,
Capon, MUSIC with a minimum-description-length count of arrivals, Watson-Watt
with a sense antenna, and a two-channel interferometer that lists every
ambiguous answer. MUSIC on a KrakenSDR-sized circle meets the Cramér–Rao bound
from 0 dB per element; the Adcock levels off at its octantal error, as Jenkins
gives it. Bearings come out as compass azimuths, ready for the geolocation
solver's `AOA` measurement, and `df-file` reads a complex NumPy array or raw
RTL-SDR files, one per channel.

![Bearings from a moving car, and the fix](df/fix.png)

**Details:** [`docs/df.md`](df.md).

## Received power and terrain

```bash
ew-toolbox geo-power                 # range from received power: one site, then three
ew-toolbox terrain-los               # line of sight over terrain, knife-edge loss, what a site can see
```

![One site with a bearing and a range band from power; three sites with and without power; Monte Carlo](geoloc/power.png)

A bearing says which way; received power says roughly how far. One power reading
gives the range to 46 % (6 dB of shadowing, path-loss exponent 3), so one site
with a bearing gets a fix that is long along the bearing. With three good
bearings, power adds almost nothing.

![What a site on high ground can see, and the profile along one blocked path with its Fresnel zone](terrain/los.png)

Terrain decides whether the signal arrives at all. The ray is drawn over a 4/3
Earth, and the ridge that blocks it costs the knife-edge loss of ITU-R P.526.
Heights come from SRTM `.hgt` tiles or from seeded synthetic hills.

**Details:** [`docs/power_terrain.md`](power_terrain.md).

## Propagation over the sea

```bash
ew-toolbox sea-link                  # loss along a range: two rays on a rough curved sea, diffraction, parabolic equation
ew-toolbox sea-coverage              # coverage diagrams: standard air against an evaporation duct
ew-toolbox sea-fading                # small-scale fading at 1.39 and 4.5 GHz against measurement
```

![Coverage at 10 GHz from an antenna 10 m above the sea: lobes and the horizon's shadow in standard air; a 15 m evaporation duct carrying energy far past the horizon](sea/coverage.png)

Over water the reflection from the sea makes the signal swing with range and
height, the Earth's bulge ends the line of sight, and a thin evaporation duct
just above the waves can carry microwaves far past the horizon. The ray model
puts the deepest null of a 5.8 GHz land-to-ship link at 3.8 km, where the
measured power dropped near 4 km; the parabolic equation, working only from the
air's refractivity, agrees with it within 1 dB inside the horizon and with ITU-R
P.526 within 0.5 dB beyond. With a 15 m duct the field at 80 km is above free
space instead of 120 dB below it.

![Loss against range for a 5.8 GHz land-to-ship link: free space, the textbook two rays, the ray model and the parabolic equation](sea/link.png)

**Details:** [`docs/sea.md`](sea.md).

## Satellite links, jamming and finding the jammer

```bash
ew-toolbox satcom-link               # budget, rain (ITU-R P.618), a jammer on the uplink
ew-toolbox satcom-locate             # the jammer's position from the TDOA and FDOA between two satellites
```

![Eb/N0 against jammer EIRP for barrage and spot noise; rain attenuation against percentage of the year](satcom/link.png)

A jammer on the uplink of a transparent transponder is relayed to the ground as
noise, and it takes the carrier's share of the transponder's power. On this
generic Ku-band link, spot noise at 55 dBW ends it; the carrier's own EIRP is
59 dBW.

![TDOA and FDOA lines crossing at the transmitter; the fix against its ellipse; what orbit errors do to it](satcom/locate.png)

The same transmitter reaches a neighbouring satellite through a sidelobe. The
time and frequency differences between the two paths are two lines on the
Earth that cross at it. Orbit errors matter more than measurement noise, and a
reference transmitter at a known place takes most of them out.

**Details:** [`docs/satcom.md`](satcom.md).

## Jamming policies, learned and fixed

```bash
ew-toolbox engage-demo               # train, compare, and fly the demo scenario
```

![The learned policy's flight with its timeline, the same flight under constant barrage, the policies compared, and the learning curve](engage/engage.png)

Noise keeps a radar from measuring range, and it tells the radar which way to
look. In this model a policy learned by Q-learning from 300 flights costs 45 %
of the best fixed policy, and its table reads as tactics: silent when no radar
can see the aircraft, barrage against radars beyond burn-through, spot noise on
the one that is close or tracking.

`engage.standoff` has the pieces for an aircraft that stays outside instead: a
radar's reach under noise and the range at which it burns through
(`reach_under_noise_km`, `burn_through_km`); where the bearings of jammed radars
cross, with the ellipse (`bearing_fix`); a range tracker with a repeater on its
target, walked off or, tracking the leading edge, not (`range_gate_pull_off`);
and the gain and power that make a decoy's repeater look like an aircraft
(`repeater_gain_db`, `repeater_power_w`).

`engage.formation` is about how far apart aircraft fly: how many targets a
radar counts from its resolution cell (`count`), where a tracker points among
echoes it cannot separate (`apparent`), a homing missile flown at two aircraft
(`intercept`, `spacing_curve`), and a pair that jams in turn (`blink_curve`).

**Details:** [`docs/engagement.md`](engagement.md).

## Spectrum analyzer

A mock spectrum analyzer in the browser (`docs/specan/`) for every receiver in the mission on the invented coast:
swept and real-time (density) views, max hold, spectrogram, markers, presets per band, and a table of what is
really on the air. It shows a fire-control radar's beam settling on the escort it has locked, PRF lines at narrow
RBW, agile pulses scattering across X band, the jammer's noise blocks and a hopping radio link. The browser
computes the traces itself from the scenario, so span, RBW and detector change while the mission plays; the same
model in Python (`ew_toolbox.specan`) is tested against it.

```bash
ew-toolbox specan-data --html specan.html     # the whole analyzer in one file
```

It can also follow a scenario in **Command: Modern Operations** (Steam edition) live: a Lua script inside CMO
writes a snapshot every two seconds, and `ew-toolbox cmo-live` turns each active radar into a generic emitter and
serves the analyzer on your computer.

```bash
ew-toolbox cmo-install     # then, in CMO's Lua console: ScenEdit_RunScript('ewtb_install.lua')
ew-toolbox cmo-live        # open http://127.0.0.1:8781/specan/?live
```

**Details:** [`docs/specan.md`](specan.md), [`docs/cmo.md`](cmo.md).

## Tacview

```bash
ew-toolbox geo-fdoa --acmi tdoa_fdoa.acmi          # also: geo-tdoa, geo-aoa, scan-locate, hf-track, engage-demo, ops-mission
ew-toolbox tacview-stream tdoa_fdoa.acmi           # live, to Tacview's Real-Time Telemetry
```

Scenes can be written as [Tacview](https://www.tacview.net) recordings (ACMI
2.2) or streamed to it over TCP: aircraft and sites as objects, bearings and
radar beams as beams, fixes with their ellipses, events on the timeline. Three
samples are in [`docs/tacview/`](tacview/).

**Details:** [`docs/tacview.md`](tacview.md).

## Synthetic aperture radar

```python
import numpy as np
from ew_toolbox import sar

lam, slant = 0.0555, 768e3                                   # C band, seen from orbit
aperture = sar.aperture_for(lam, slant, 5.0)                 # 4.3 km of flight for 5 m along the track
x = np.linspace(-aperture / 2, aperture / 2, 224)
track = np.c_[x, np.zeros_like(x), np.full_like(x, 600e3)]
echoes = sar.echoes([[0, 480e3, 0]], [1.0], track, lam, bandwidth_hz=50e6)
grid = np.arange(-100, 100, 2.0)
image = sar.backproject(echoes, grid, 480e3 + grid)          # one reflector, focused to 4.5 m
```

Echoes of point scatterers and image formation by backprojection, with the
picture after any number of pulses so the aperture can be watched doing its
work; a radar image of an elevation grid with layover, shadow and speckle; and
the budget for a noise jammer in the beam, which arrives one way while the
echoes go there and back.

Scatterers can also move, which draws a ship off its own wake by `-R v / V`
(`azimuth_shift_m`), or be a repeater's late, phase-turned copies of the pulse,
which the radar draws as ships that are not there (`doppler_for_shift_hz`,
`repeater_erp_w`). A second receive antenna (`receivers=`) shows where each
echo really came from. Two passes a few metres apart give fringes over a relief
grid (`interferogram`), and two pairs of passes give the heights back without
unwrapping (`heights_from_phases`).

Ships at sea (`ew_toolbox.sar.maritime`, `ew-toolbox sar-sea`): an along-track
interferometer's phase measures a ship's range rate and puts it back on its
wake, with the SIMP metric picking it out of the sea; azimuth-ambiguity ghosts
are told from the ship by how they drift between sub-aperture looks; and a ship
smeared by its along-track speed is refocused by searching for the sharpest image.

```bash
ew-toolbox sar-sea --part ati        # a 15 kn ship drawn 400 m off its wake, and put back
ew-toolbox sar-sea --part ghosts     # a ship at anchor and its ghosts 5.2 km either side
ew-toolbox sar-sea --part refocus    # minimum-entropy search for the along-track speed
```

Ocean waves (`ew_toolbox.sar.waves`, `ew-toolbox sar-waves`): the sea's orbital
motion moves every facet in azimuth (velocity bunching). A single azimuth wave
images as one sharp peak when the largest shift is about a quarter wavelength,
as Yoshida found; a random sea's azimuth-travelling waves are brought out, then
scrambled as the range-to-velocity ratio grows; and two looks a fraction of a
second apart tell which way the waves travel, right in all 24 cases tried.

```bash
ew-toolbox sar-waves --part bunching    # one azimuth wave: caustics and the quarter-wavelength peak
ew-toolbox sar-waves --part cutoff      # a wind sea from an aircraft and a satellite; wave visibility against R/V
ew-toolbox sar-waves --part direction   # wave direction from the look cross spectrum
```

Interference stripes (`ew_toolbox.sar.rfi`, `ew-toolbox sar-rfi`): a ground
emitter in a radar satellite's band, as a noise jammer or a scanning search radar,
whites out a stripe across the swath. About 70 W toward the satellite in its main
beam matches the echo. One pass fixes where the emitter is along the track, and an
ascending and a descending pass cross at it.

```bash
ew-toolbox sar-rfi --kind radar --passes-each 6
```

Real images, free and with no account: `ew-toolbox sar-rfi-scan` searches Microsoft's Planetary Computer for the
Sentinel-1 images of an area, reads only the small reduced copy inside each cloud file (a megabyte or two), finds
the stripes and maps the points where lines from several passes meet, with the chance of that happening by
coincidence. Tested on synthetic images and archive-format files; not yet run against the live archive.

```bash
ew-toolbox sar-rfi-scan --at 54.7,20.5 --radius-km 150 --start 2026-12-01 --end 2026-12-25
```

Wide swath with several channels (`ew_toolbox.sar.hrws`, `ew-toolbox sar-hrws`):
five receive channels along the track let the PRF drop to a fifth, for five
times the swath. One channel alone at 1,700 Hz shows ghosts at -1.5 dB; the five
reconstructed leave -32 dB at worst, for 0.8 dB more noise. A few degrees of
phase mismatch between channels brings the ghosts back to about -34 dB.

```bash
ew-toolbox sar-hrws --prf 1700
```

![Along-track interferometry: the ship drawn off its wake, its phase, and the SIMP metric](sar_sea/ati.png)

**Details:** [`docs/sar.md`](sar.md).

## DRFM and interrupted-sampling jamming

```bash
ew-toolbox drfm-spurs      # phase DRFM of 1 to 4 bits: spurs at (1 + m 2^n) f, 20 log10|k| down
ew-toolbox isrj            # a 1-in-5 us repeater on a 10 MHz chirp: false targets every 150 m
```

A DRFM that keeps only phase puts its spurs exactly where Pace says, and an
interrupted-sampling repeater, storing a microsecond of the pulse at a time and
sending it straight back, draws a row of false targets on a linear-FM radar:
the gate's harmonics become shifts in delay of `k / (mu Ts)`, the strongest
one slice-length behind the target and two of them ahead of it. Measured
against prediction to within a decibel; blanking the slices removes them, at
the cost of the blanked share of the echo.

![Interrupted-sampling repeater jamming and blanking its slices](drfm/isrj.png)

Shaping each slice with a window changes the comb: `ew-toolbox isrj-windows` compares rectangular, Hann, Blackman
and flat-top slices. A flat-top slice makes about four times as many false targets within 3 dB of its strongest,
stepping half a decibel apart instead of two, but each is 13 dB weaker at the same peak power (after Liao et al.
2026).

![False-target combs from shaped slices](drfm/isrj_windows.png)

**Details:** [`docs/drfm.md`](drfm.md).

## LPI radar interception

```bash
ew-toolbox lpi             # an FMCW sweep and two polyphase codes at 0 dB, measured; the intercept budget
```

A triangular FMCW sweep's bandwidth, period and chirp rate come off the ridge of
its pseudo-Wigner-Ville distribution to within 3 % down to -5 dB per sample. A
Frank or P4 code's chip rate and length come off its cyclic features, exact at
-5 dB. And the budget says what LPI buys: a 1 W FMCW radar detects a 1 m^2
target at 6.7 km while a 2 GHz wideband receiver hears it only at 1.6 km, but a
receiver matched to its sweep hears it at 64 km.

![LPI waveforms in noise, their cycle lines, and the intercept budget](lpi/lpi.png)

**Details:** [`docs/lpi.md`](lpi.md).

Linear-FM pulses can also be caught with the fractional Fourier transform: `ew-toolbox frft-detect` tries one
order per chirp rate and thresholds the largest magnitude, as a wideband ESM receiver can. It shows the peak loss
when a chirp's peak falls between output samples (down to 0.64 of ideal) and the fix from Barth et al. (2026):
keep the transform's own oversampled output, for a worst case of 0.90 and 2 to 3 dB more sensitivity there. It
also scans recordings. Details: [`docs/frft.md`](frft.md); Spyder: `examples/27_frft_detect.py`.

![FrFT plane, peak loss and detection curves](frft/overview.png)

## Phased arrays and adaptive nulling

```bash
ew-toolbox array --part patterns    # tapers, grating lobes, beam squint against true time delay
ew-toolbox array --part errors      # random errors and phase-shifter bits on a -40 dB design
ew-toolbox array --part adaptive    # two jammers nulled; how many snapshots it takes; sidelobe cancellers
```

Patterns are summed from the element weights, so every number is the array's
own. They land on the rules: Chebyshev and Taylor tapers at their design
sidelobes, grating lobes and squint where the formulas put them, random errors
raising the floor `(sigma_a^2 + sigma_phi^2) / (N eta)` predicts to within
0.2 dB, and phase shifters leaving lobes about 6 dB lower per bit. Adaptive
weights null two sidelobe jammers by more than 100 dB and give back all of the
array's gain; estimated from `K` snapshots they converge exactly as Reed,
Mallett and Brennan say, and a sidelobe canceller needs an auxiliary channel
for each jammer.

![Adaptive nulls on two jammers, and convergence against Reed-Mallett-Brennan](array/adaptive.png)

**Details:** [`docs/array.md`](array.md).

## ISAR of ships

```bash
ew-toolbox isar --part windows      # which 2 s window gives a sharp image of a rolling frigate
ew-toolbox isar --part rotor        # a search antenna on the mast: its flashes and its rate
```

A ship at sea is imaged by its own roll, pitch and yaw, which swing from second
to second; an image is sharp only over a window where the turning holds steady.
Straight-line fits to several scatterers' Doppler tracks find that window: over
30 s they pick the best 2 s window of all, where the turning changes by 6 % of
its mean, against 34 % for the median window. Image contrast, the usual
autofocus measure, picks a window where the ship hardly turns. A rotating
antenna's face flashes once a turn, and its rate comes from the flash times to
within 0.6 rpm across 80 cases.

![Window scores against the true motion, and the images they pick](isar/windows.png)

**Details:** [`docs/isar.md`](isar.md).

## Air-to-ground and UAV links

```bash
ew-toolbox a2g --part uav     # line of sight over four built-up areas; coverage against altitude
ew-toolbox a2g --part sea     # an aircraft to a coastal station over the sea, against measurements
ew-toolbox a2g --part jam     # where a ground jammer takes a UAV's control link, at three altitudes
```

Line of sight from the air comes from ITU-R P.1410's building statistics; the
sigmoid Al-Hourani et al. fitted to it is refitted here, and with their urban
pair the best edge elevation lands on their published 42.44 degrees. Over the
sea at 5.7 GHz, Meng and Lee's measured losses sit 6 to 9 dB under free space
and under every model here; an evaporation duct closes part of the gap. A UAV
over suburban ground keeps its control link over 9 km^2 at 60 m but 115 km^2 at
1500 m against the same jammer, because climbing clears its station's path
while the far jammer's stays behind buildings.

![Where a UAV's control link holds at three altitudes](a2g/jam.png)

**Details:** [`docs/a2g.md`](a2g.md).

## Ships in sea clutter

```bash
ew-toolbox cfar --part clutter    # CA and OS CFAR in K clutter of four shapes, against a K-law threshold
ew-toolbox cfar --part edt        # a weak ship trace in range-compressed data: double threshold against simpler tests
```

Spiky sea defeats cell-averaging CFAR when the spikes change from cell to cell:
designed for 1e-4, it false-alarms 150 times as often in K clutter of shape 0.5,
while a threshold from the K law holds the design. For a weak ship trace along
64 pulses, Li et al.'s extended double threshold holds its false-alarm rate and
beats a threshold on each pulse by up to 6 dB; summing the whole window is better
still when the ship fills it, and the double threshold wins when it does not.

![Detection probability for three trace lengths](cfar/edt.png)

**Details:** [`docs/cfar.md`](cfar.md).

## Modulation classification

```bash
ew-toolbox modclass        # the cumulant plane, accuracy against SNR, a confusion matrix, carrier offset
```

Six constellations are told apart by their fourth-order cumulants, which noise
does not touch: from 1,024 symbols, 90 % are named right from 6 dB, and only
16- and 64-QAM, whose cumulants are 0.086 apart, are still confused at 5 dB. A
residual carrier offset makes everything look like 8-PSK until it is taken out
using the line left by raising the symbols to the fourth power.

![The cumulant plane, accuracy against SNR, and the confusion matrix](modclass/modclass.png)

**Details:** [`docs/modclass.md`](modclass.md).

### Fifteen classes, with the evidence

`ew-toolbox signal-id` names any signal in a box as one of fifteen classes: BPSK, QPSK, OQPSK, 8PSK, QAM, MSK, 2FSK,
4FSK, MFSK, Multicarrier, CW, SSB, AM, FM and Chirp. It gives the measurements behind the answer (symbol rate, tones
and spacing, keying speed, sideband, sweep rate) and a sentence of evidence, and says Unknown below 50 %
confidence rather than guess. It works from lines in powers of the signal, the envelope, frequency levels, the
spectrogram's ridge and a cyclic prefix, after the classes and the Unknown rule of SignalAssassin. On its own test
signals, 13 classes are 95 % right from 5 dB and 8PSK and CW from 10 dB, with three confident wrong answers in 2700
trials. See [docs/signal_id.md](signal_id.md), including what those curves don't show.

![Recognition curves for fifteen classes](signal_id/curves.png)

```bash
ew-toolbox signal-id --snr 7
ew-toolbox signal-id --input capture.sigmf-meta --centre-hz 12500 --width-hz 3000
```

### The last minute of the band, named after the fact

`ew-toolbox band-buffer` keeps every sample of the whole band for the last minute, boxes every signal on the
waterfall by itself, and names each, including a burst that went off the air long before anyone looked: a box
drawn at 60 s around a burst that ended at 9 s is cut out of memory and identified. After SignalAssassin's minute
of band in memory. See [docs/band_buffer.md](band_buffer.md).

![A simulated minute of band, every signal boxed and named](band_buffer/minute.png)

```bash
ew-toolbox band-buffer
ew-toolbox band-buffer --input capture.sigmf-meta --seconds 30 --box 6,9,-31000,-28000
```

## Your own recordings

```bash
ew-toolbox iq-info capture.sigmf-meta                       # SigMF, .cfile, .cs16, .cs8, .cu8 or IQ .wav
ew-toolbox modclass-file burst.sigmf-meta                   # carrier, symbol rate, timing found blind, then named
ew-toolbox df-file --file kraken.sigmf-meta --sources 2     # bearings from a coherent multichannel capture
ew-toolbox iq-make --signal 16QAM --out burst               # SigMF test captures to try it before the hardware
```

The estimators read SigMF recordings (eight sample types, several channels,
sample rate and centre frequency from the metadata), raw sample files and IQ
WAV. Modulation classification gets a blind front end: from a burst at 4.4
samples a symbol, off carrier, it reads the symbol rate to 0.2 % and Es/N0 to a
dB, and names all six constellations.

**Details:** [`docs/recordings.md`](recordings.md).

## STAP for airborne GMTI

```bash
ew-toolbox stap --part clutter   # the clutter ridge and Brennan's rule
ew-toolbox stap --part loss      # SINR loss and minimum detectable velocity for five processors
ew-toolbox stap --part map       # range-Doppler maps of two movers among clutter
```

An airborne array sees the ground on a ridge in angle and Doppler. Adapting 8
channels and 10 pulses together detects movers down to 5.8 m/s; adapting three
Doppler bins at a time gets to 6.7 m/s with under a third of the weights, and
does better on real data because it needs fewer training cells. DPCA works only
at one PRF and has no answer to a jammer; adapting one Doppler bin at a time is
not enough with 10 pulses.

![Range-Doppler maps without adaptation and with two kinds of STAP](stap/map.png)

**Details:** [`docs/stap.md`](stap.md).

## Scenarios: one mission, six ways

```bash
ew-toolbox ops-mission --run protected
```

```
  run                              warning  over target  come home  batteries fired  escorts fired  radars destroyed
  Alone, at height                21.9 min       0 of 4     0 of 6                6              0  none
  Low, through the pass           19.8 min       2 of 4     2 of 6                8              0  none
  With jamming and decoys          3.9 min       4 of 4     5 of 6                9              0  none
  With the links jammed               none       4 of 4     5 of 6                9              0  none
  With missiles                       none       4 of 4     6 of 6                3              1  Battery 2
  Against a protected defender    16.4 min       4 of 4     5 of 6                9              4  none
```

A strike package crosses an invented coast against a defender's network: search
radars and an early-warning aircraft linked to a command post by land line,
radio and relay satellite, and the two batteries that guard it. A battery fires
at an aircraft it has held, and its missile needs that lock all the way. Each
run adds one thing: the relief, noise jamming with towed decoys and chaff,
jamming of the radio link and the relay satellite's uplink, anti-radiation
missiles, then the defender's own protection (sidelobe cancellers, frequency
agility, links that hop, emission control, decoys, navigation jamming). The
score is how many of the four strikers reach the target and how many of the six
aircraft come home. `--plays 20` plays every run twenty times with different
draws and prints the mean and the range. A game-level model with notional
parameters.

**Details:** [`docs/ops.md`](ops.md).

## What is a radar for?

![Belief in each usage for six emitters](usage/overview.png)

`ew-toolbox radar-usage` names a deinterleaved emitter's likely usage (navigation, ATC, weather, airborne fire
control, missile seeker, SAR mapping and others) with a belief in each, from fuzzy membership of its RF, PRF, pulse
width, modulations and scan in a library, grey relational grades and Dempster-Shafer evidence fusion (after Guo et
al. 2026). It names all six demo emitters right, including the toolbox's own `pd-radar` pulse train, and on
library-drawn emitters whose values stray 15 % beyond the ranges it is right 91 % of the time against 69 % for a
plain lookup. The library is generic and editable. Details: [`docs/radar_usage.md`](radar_usage.md); Spyder:
`examples/30_radar_usage.py`.

## ESM chain: from interleaved pulses to positions

```bash
ew-toolbox esm-chain
```

![ESM chain](esm/chain.png)

Four receivers each hear four emitters as one interleaved stream. The chain
deinterleaves each stream, matches the emitters across receivers, averages
pulse arrival-time differences into TDOAs and solves for each position.
- **Averaging pulses** beats down timing noise as 1/√N, until the receivers'
  clock offsets set a floor. The covariance carries both.
- **PRI ambiguity** (a PRI shorter than twice the baseline delay) is resolved
  by trying each candidate and keeping the one whose hyperbolas meet.
- **The ellipses are honest**: 95.3 % of 600 fixes contain the true position.
- **A calibration emitter removes the clock floor** (`esm-chain --calibrate`).
  A beacon at a known position measures the receivers' clock offsets to
  about 2 ns. The ellipses shrink three to five times and still contain the
  true position in 95.4 % of 800 fixes.

**Details:** [`docs/esm_chain.md`](esm_chain.md).

### Rotating radars: scan-timing geolocation

```bash
ew-toolbox scan-locate --gif scan_timing.gif
ew-toolbox scan-locate --receivers 3 --no-tdoa --sigma-clock-ns 10000
```

![A beam sweeps past two receivers; the delay becomes an arc, the pulse time difference a hyperbola, and they cross at the radar](esm/scan_timing.gif)

![Scan-timing geolocation](esm/scanloc.png)

A rotating radar sweeps its beam past one receiver, then the next. The delay,
as a fraction of the rotation period, is the angle the two receivers subtend
at the radar, which puts the radar on a circular arc through both.
- **Two receivers are enough.** The arc crosses the TDOA hyperbola. Three
  radars 23 to 43 km from a 10 km baseline are located with median errors of
  18, 13 and 69 m, and 94.7 % of 300 ellipses contain the true position.
- **Three receivers need no TDOA.** Two arcs cross (the surveyor's resection
  problem). The fix is as good with 10 µs clock offsets as with 10 ns, and
  still good to about 200 m with 1 ms.
- **The limit is an unsteady rotation.** A rotation rate that varies by 0.3 %
  once per turn triples the error and nothing in two receivers' data shows it;
  the solver can be told to allow for it.
- **The pulse simulator gained** aperture antenna patterns with real
  sidelobes, a soft detection threshold, saturation, amplitude-dependent
  timing noise and moving platforms. Existing scenes are unchanged.

**Details:** [`docs/scan_geolocation.md`](scan_geolocation.md).

## Wideband search receiver

```bash
ew-toolbox search-demo --gif search.gif
```

![Search receiver replayed: the spectrum fills in and a box opens on each signal as it is picked up](search/search.gif)

![Search receiver](search/search.png)

Six seconds of 1 MS/s IQ with two FM voice signals, three data bursts and a
beacon. All six transmissions are found, with no false events. The five that
key up during the recording are timed to within 4 ms.
- **The noise floor comes from the data itself**: a low percentile per block
  of bins, then a median across blocks. It stays within 0.7 dB of the truth,
  even underneath a 54 kHz-wide signal.
- **False alarms are predicted exactly.** The usual gamma-law shortcut for an
  exponential average is about 30 times too optimistic at a 6 dB threshold.
  The exact law is implemented and agrees with 30 s of measured noise to
  within 20 %.
- **An overlap-save channelizer** produces 16 narrowband channels in about
  0.6 s. Mixing, filtering and decimating takes about 3 s for one.
- **Both CTCSS tones are read**, one of them on a weak, fading signal, with no
  false tone on the unmodulated carrier.
- It reads raw IQ recordings at any sample rate (`--in capture.cf32 --fs 2.4e6`).
  So far that path is checked on simulated captures only.

**Details:** [`docs/search.md`](search.md).

## Benchmark results

![Emitter-count sweep](benchmark/n_emitters.png)

All four sweeps, with discussion, are in [`docs/deinterleaving.md`](deinterleaving.md).
The raw per-run CSVs are in [`docs/benchmark/`](benchmark/).

## EW calculators

- FSPL and EIRP
- J/S and burn-through range estimates
- PRI, duty cycle and unambiguous range
- Coherent false-target delay-to-range spacing
- Geometric radar horizon
- Frequency-hop overlap probability
- Plots: J/S against target range, RGPO delay profiles

```bash
ew-toolbox js --jammer-eirp-dbw 55 --radar-eirp-dbw 70 --target-rcs-m2 3 \
  --frequency-hz 1e10 --jr-range-m 80000 --target-range-m 40000
ew-toolbox burnthrough --jammer-eirp-dbw 55 --radar-eirp-dbw 70 --target-rcs-m2 3 \
  --frequency-hz 1e10 --jr-range-m 80000
ew-toolbox unambig-range --prf-hz 2000
ew-toolbox horizon --radar-height-m 10 --target-height-m 1000
ew-toolbox hop-overlap --jammer-bw-hz 2.5e7 --hop-set-bw-hz 1e8
ew-toolbox plot-js --jammer-eirp-dbw 55 --radar-eirp-dbw 70 --target-rcs-m2 3 \
  --frequency-hz 1e10 --jr-range-m 80000 --out js_sweep.png
ew-toolbox plot-rgpo --out rgpo.png
python -m ew_toolbox.gui    # Tkinter GUI for the calculators
```
