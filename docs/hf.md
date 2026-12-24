# HF propagation and HF radar tools

`ew_toolbox.hf` covers the two ways HF radars see past the horizon:

- **Skywave:** refraction off the ionosphere, as used by over-the-horizon radar and long-haul HF links.
- **Surface wave:** a vertically polarized ground wave that hugs a conducting sea, as used by coastal HF surface-wave radars that map ocean currents.

Everything here uses textbook models and generic parameters. The ionosphere is
whatever you specify: nothing predicts a real day. For a specific date and
place, take foF2, hmF2 and the rest from IRI or a nearby ionosonde, or load a
tabulated profile (see [Using a real profile](#using-a-real-profile)).

![HF dashboard](hf/dashboard.png)

## Quick start

```bash
ew-toolbox hf-dashboard --foF2 8 --freq 14 --out hf_dashboard.png
ew-toolbox hf-rays --freq 9 --out rays_9MHz.png
ew-toolbox hf-sweep --target-range-km 1500 --target-alt-km 10 --out sweep.gif
ew-toolbox hf-muf --foF2 10 --ranges-km 500,1000,2000,3000
ew-toolbox hf-ionogram --foF2 10 --foF1 4.5 --foE 3.2 --oblique-range-km 1500
ew-toolbox hf-coverage --foF2 8
ew-toolbox hf-groundwave --freqs 5,13,25
ew-toolbox hf-bragg --freq 13.4 --current 0.4
ew-toolbox hf-swr --freq 4.5 --hour 12
```

What each command does:

- `hf-dashboard`: one-page summary figure
- `hf-rays`: ray fan at one frequency
- `hf-sweep`: animated GIF, 3 → 30 MHz, with an optional aircraft target and range display
- `hf-sounding-video`: the same sweep as an MP4 with the sound of an oblique chirp sounding
- `hf-range-doppler`: illustrative OTH range–Doppler maps (aircraft vs ship mode), with land and sea clutter

`hf-rays`, `hf-sweep` and `hf-sounding-video` also accept `--coast-km`, which
draws land up to that range and ocean beyond it.
- `hf-muf`: one-hop MUF table
- `hf-ionogram`: synthetic vertical and oblique ionograms
- `hf-coverage`: ray-landing density, showing the skip zone and caustic
- `hf-groundwave`: sea vs land field-strength table and plot
- `hf-bragg`: sea-echo Doppler, Bragg lines and current shift
- `hf-swr`: HF surface-wave radar: link table, range–Doppler environment, frequency trade-off, noise

Every ionosphere command accepts `--foF2 --hmF2 --ymF2 --foF1 --foE`, or
`--profile file.csv`.

## Skywave

### Ionosphere model (`ionosphere.py`)

**Layers.** E, F1 and F2 are **quasi-parabolic** layers (Croft & Hoogasian,
1968), each set by its critical frequency, peak height and semi-thickness.
They're combined by taking the maximum plasma frequency at each height,
which gives a valley-free profile.

**No magnetic field.** The refractive index is n² = 1 − fp²/f², so there's no
O/X splitting and no absorption.

### Ray tracing (`raytrace.py`)

**Method.** Rays are traced over a spherical Earth with Bouguer's invariant
(n·r·cos β) conserved. Integration is fixed-step RK4 through the ionosphere.
Below the lowest ionization the legs are straight lines, computed exactly.

**Outputs per ray:**
- landing range
- group path P′ (∫ds/n)
- phase path
- apex height
- the full trajectory, for plotting

**Speed.** A single call can trace thousands of (frequency, elevation) pairs.
A 200-ray fan takes about 0.3 s.

**Validation.** Both classic results hold to better than 0.1 %. Each is a
unit test.

| Theorem | Statement (flat Earth, no field) |
|---|---|
| Breit–Tuve | group path = equivalent straight-line path D / cos β₀ |
| Martyn | triangle apex height (D/2)·tan β₀ = vertical virtual height at f·sin β₀ |

![Ray fan](hf/ray_fan_14MHz.png)

**How the fan changes with frequency.** Below foF2, every ray comes back and
there's no skip zone. As frequency rises:
- the high-angle rays punch through (dashed grey);
- the **skip distance** grows, leaving a zone with no skywave coverage;
- rays bunch up just beyond the skip distance. This caustic is where HF
  signals are strongest.

### Target illumination and echo range

**The target.** Pass `--target-range-km` (and optionally `--target-alt-km`,
default 10 km) to `hf-sweep` or `hf-rays` to place an aircraft in the scene.
This is the over-the-horizon radar frequency-management problem in one
picture: which frequencies put energy on the target, and where it shows up
in range.

**What counts as illuminated.** A ray illuminates the target when its
descending leg crosses the target's altitude within ±`--target-window-km`
(default 50 km, standing in for the radar's range cell) of its ground range.
Illumination is computed from a fine 0.25° fan, so the answer doesn't depend
on the display spacing. Up to four illuminating rays are drawn in green.

**The range display.** The panel under the animation plots the echo's
**group range** against frequency, coloured by propagation mode. Group range
is what the radar actually measures: the one-way group path to the target,
computed at the target crossing rather than at the ground. Grey bands mark
frequencies where the target isn't illuminated. Group range exceeds the true
ground range (dashed line), because of the slant geometry and ionospheric
retardation:
- **1E echoes** sit just above the true range;
- **1F echoes** sit 100–250 km beyond it, spreading further toward the MUF.

**Validation.** A flat-earth unit test checks the group range at the target
against the Breit–Tuve geometry.

**Illumination is not detection.** Whether the radar actually *detects* the
aircraft also depends on transmit power, antenna gain, radar cross-section,
absorption, clutter and noise. None of those are modelled here.

![Frequency sweep with target](hf/frequency_sweep.gif)

![Target illumination at 12 MHz, over the ocean](hf/ray_fan_target_12MHz.png)

### Sounding video with audio

`hf-sounding-video` renders the target sweep as an MP4 (H.264 + AAC) with a
soundtrack: what an **oblique chirp sounder** would play from a receiver at
the target's position.

```bash
python -m pip install -e ".[video]"
ew-toolbox hf-sounding-video --target-range-km 1500 --out hf_sounding.mp4 --wav hf_sounding.wav --spectrogram sounding.png
```

The `video` extra installs `imageio-ffmpeg`, which bundles ffmpeg.

**Why each mode is a whistle.** A chirp sounder sweeps its transmitter
linearly at k Hz/s, while a synchronized receiver at the far end sweeps in
step. Mixing the two ("dechirping") turns each propagation mode into a beat
tone at f = k · P′ / c. **Pitch is proportional to group delay**, so each
whistle in the audio is one mode, moving exactly like the dots in the range
panel:

- **1E:** a steady tone just above the true range;
- **1F low ray:** rises with frequency;
- **1F high (Pedersen) ray:** starts high and glides down to meet the low ray
  at the MUF, the "nose" you can hear;
- **above the MUF:** the tones stop and only receiver hiss remains (the
  skip zone).

**Display parameters.** The sweep runs about 100× faster than a real sounder,
so the chirp rate is a display setting (`--chirp-rate-khz-s`, default 150).
At that rate, 1500 km of group path is 750 Hz. Loudness follows how many rays
reach the target. Slow fading and receiver noise are added for realism.

**The spectrogram of the soundtrack is an oblique ionogram,** with group range
on the right axis:

![Sounding audio spectrogram](hf/sounding_spectrogram.png)

### MUF, skip and coverage

**MUF and skip distance.** The MUF for a one-hop path is the highest
frequency whose skip distance is still shorter than the path. `muf_vs_range`
traces a frequency grid once and inverts it; `muf` bisects for one range.

![MUF day and night](hf/muf_day_night.png)

**Coverage map.** This shows where a uniform fan of rays lands, for each
frequency:
- the orange curve is the skip distance, which is the MUF curve read sideways;
- the dark ridge just past it is the caustic;
- empty cells are the skip zone.

![Coverage](hf/coverage.png)

### Synthetic ionograms

**Vertical ionogram.** Virtual height is h′(f) = ∫dh/n. Each grid cell is
integrated exactly, which handles the singularity at reflection. The cusps at
foE, foF1 and foF2 are group retardation near each layer peak.

![Vertical ionogram](hf/vertical_ionogram.png)

**Oblique ionogram.** This shows group path against frequency for a fixed
range. Each layer contributes a low ray and a high (Pedersen) ray, which merge
at that layer's MUF (the "nose"). Modes are labelled 1E or 1F from the ray's
apex height.

![Oblique ionogram](hf/oblique_ionogram_1500km.png)

### Using a real profile

Tabulated profiles can come from IRI output or from an ionosonde true-height
inversion. For the CLI, use a CSV with the header `height_km,plasma_freq_mhz`
and one height–frequency pair per row.

- Provide at least one pair of finite values. Use height in kilometers and
  plasma frequency in megahertz.
- List heights in strictly increasing order and include each height only once.
  Plasma frequencies must be nonnegative. Zero is valid.
- In Python, pass two one-dimensional sequences or arrays of equal length.
  The optional `dh_km` is the finite, positive sampling step in kilometers
  (default `0.05`). The grid starts at 0 km and must contain at least two
  points, which requires a positive maximum input height.

`ProfileTable.from_profile` raises `ValueError` when these checks fail.
It interpolates squared plasma frequency linearly and uses zero outside the
input height range.

```bash
ew-toolbox hf-muf --profile my_profile.csv --ranges-km 1000,2000
```

```python
from ew_toolbox.hf import ProfileTable, trace_fan
prof = ProfileTable.from_profile(heights_km, plasma_freq_mhz)
fan = trace_fan(prof, 12.0, elevations_deg=range(2, 60, 2))
```

### The ionosphere anywhere: IRI's F2 maps (`ccir.py`)

The layer model above takes foF2 and hmF2 as given. `ccir.py` supplies them for any place and time the way the
International Reference Ionosphere (IRI-2016) does: foF2 from the URSI numerical maps (or the CCIR maps of ITU-R
P.1239), M(3000)F2 from the CCIR maps, both interpolated in solar activity and between months exactly as IRI's
Fortran does; foE by the Edinburgh method; hmF2 from M(3000)F2 and foF2/foE (Bilitza, Sheikh & Eyfrig 1979);
Bilitza's bottomside thickness B0 and shape B1; and IRI's NeQuick topside. The maps are written in the modified
dip latitude, which comes from the IGRF-14 main field at 300 km (`ew_toolbox/geomag.py`, checked against
ppigrf to 2 nT).

```bash
ew-toolbox hf-maps --lat 39.78 --lon -84.08 --time 2026-12-21T15:00 --ssn 70 --out hf_maps.png --world f2_world.png
ew-toolbox hf-maps --lat 39.78 --lon -84.08 --mid-to 51.5,-0.1        # also the midpoint of a path to London
ew-toolbox hf-muf --maps-at 45,-40 --maps-time 2026-12-21T15:00 --ranges-km 1000,2000,3000
```

`--maps-at LAT,LON` works with every command that takes the layer options (`hf-rays`, `hf-muf`, `hf-ionogram`,
`hf-coverage`, `hf-dashboard`, `hf-detect`, ...): the profile over that point replaces the layers. In `hf-day`
it replaces the generic day: each hour (local time at that point) gets that hour's profile from the maps, and
the sun's angle and day of the year follow the point and the date of `--maps-time`.

```bash
ew-toolbox hf-day --maps-at 39.78,-84.08 --maps-time 2026-12-21 --maps-ssn 70 --out hf_day_dayton.png
```

```python
from datetime import datetime
from ew_toolbox.hf import ccir, trace_fan
p = ccir.peak(39.78, -84.08, datetime(2026, 12, 21, 15), ssn=70)
p.foF2, p.hmF2, p.muf3000, p.tec()     # MHz, km, MHz, TECU
fan = trace_fan(p.table(), 14.0, elevations_deg=range(2, 60, 2))
```

**The sunspot number is on IRI's scale.** Since 2014 IRI multiplies the new (version 2) SILSO sunspot number by
0.7 to stay on the old Zurich scale its maps were fitted to, so pass 0.7 times the 12-month number SILSO
publishes. `ig12=` and `f107=` (the 12-month F10.7 that sets foE) default to IRI's relations with it.

![foF2 and hmF2 over the world at 15 UT](hf/f2_world.png)

![A day over Dayton and the profile at 15 UT](hf/f2_dayton.png)

**Checked against IRI.** The `iri2016` package's own test case (Fairbanks, 13 December 2015, 10 UT, with the
indices IRI read from its files) gives foF2 2.494338 MHz here against IRI's 2.4943397, and hmF2 312.82 km
against 312.84 (the difference is IGRF-14 against IRI's IGRF-12). Two further checks: the 3000 km MUF
ray-traced through the profile agrees with the map's foF2 x M(3000)F2 to within 3 % (they are independent:
one is the ray tracer, the other an empirical map), and the afternoon equatorial anomaly appears with its two
crests either side of the dip equator.

**What is left out:** IRI's storm-time correction of foF2, the F1 layer and the E-F valley (the E layer here is
an alpha-Chapman layer joined to the F2 bottomside by the larger density), and IRI's newer hmF2 and B0 options
(AMTB, ABT-2009), so the density below the F2 peak differs from IRI-2016's default even where the peak agrees.
These are monthly medians for a quiet day. With a Fortran compiler and `pip install iri2016`,
`ccir.iri2016_table(when, lat, lon)` gives the full IRI profile as a `ProfileTable` instead.

### Fitting the maps to an ionosonde

The maps are a monthly median; any given day can sit well above or below it. The usual remedy is an
*effective* index: the one value of IG12 (and the sunspot number that goes with it) that makes the map match
what an ionosonde measured, used for the maps around that station. At any one time the map's foF2 is a straight
line in IG12, so `ccir.fit_index` gets it by least squares in one step. Give it a CSV of scaled soundings, one
row per sounding with a `time` column (ISO 8601, UTC) and a `foF2` column in MHz, as ionosonde portals export
them:

```bash
ew-toolbox hf-fit --file my_soundings.csv --lat 37.94 --lon -75.47
ew-toolbox hf-fit --lat 37.94 --lon -75.47 --make-example soundings.csv   # made-up data to try it on
```

```text
96 measurements of foF2
  with sunspot number 70: rms misfit 0.53 MHz
  effective IG12 94.3 (sunspot number 83): rms misfit 0.29 MHz
```

![A day of made-up soundings fitted](hf/hf_fit_example.png)

The example data are made up (the maps at IG12 95 with 5 % noise), so the fit should and does give back about
95. With real soundings, pass the effective sunspot number to the other commands (`--ssn`, `--maps-ssn`) for
paths near the station. One number cannot follow a storm's hour-by-hour changes or its gradients; IRI's own
real-time assimilation (IRTAM) goes further.

### A circuit through the day (`link.py`)

`hf-link` answers the question VOACAP or ITU-R P.533 answer for a fixed link: which frequencies work between two
places, and when. Each n-hop mode reflects at the middle of each hop; the profile there comes from the maps and
each hop is ray-traced through its own profile, which gives the hop's MUF, the elevation of the low ray and its
group path. The signal is transmit power, both antennas' gains at that elevation over their ground, spreading
over the group path, D-region absorption for each hop with the sun's zenith angle at its control point, the
loss at each ground bounce, and VOACAP's excess system loss (`--excess-db` to set your own) for what is left out. The noise is
P.372's atmospheric, galactic and man-made noise for the receiver's place, month and local time (see "Radio
noise anywhere" below); the LUF is the lowest frequency
whose SNR reaches what the service needs. The optimum working frequency is 0.85 MUF.

```bash
ew-toolbox hf-link --tx 39.78,-84.08 --rx 51.5,-0.1 --date 2026-12-21 --ssn 70 --bounce-ground sea --budget 15,19
```

```text
6290 km path, 2026-12-21, sunspot number 70; SNR needed 10 dB
   UT    MUF    FOT    LUF   best freq / SNR   mode   REL
   0.0    9.7    8.2      -     7.5 MHz /   0.3 dB   3F    0.06
   3.0   10.5    8.9      -     8.0 MHz /   5.0 dB   3F    0.20
   6.0    8.1    6.9      -     5.0 MHz /  -3.0 dB   4F    0.04
   9.0    9.3    7.9      -     7.5 MHz /   2.9 dB   3F    0.14
  12.0   16.8   14.2      -    12.5 MHz /   0.1 dB   3F    0.06
  15.0   29.0   24.7   17.5    19.0 MHz /  14.2 dB   4F    0.65
  18.0   19.9   16.9      -    14.5 MHz /  -2.3 dB   3F    0.02
  21.0   12.0   10.2      -     8.5 MHz /  -2.5 dB   3F    0.03
15 UT, 19 MHz, strongest mode 4F at 14.6 deg elevation
  transmit power           20.0 dBW
  transmit antenna         +5.2 dBi
  receive antenna          +5.2 dBi
  spreading (6734 km)   -134.6 dB
  D-region absorption      -7.8 dB
  ground bounces           -1.1 dB
  excess loss              -9.3 dB (VOACAP's table unless set)
  signal                 -122.3 dBW
  noise in bandwidth     -136.1 dBW (F_a 33.1 dB)
  SNR (all modes)          14.2 dB, -14.2/+7.8 dB deciles over the month
  MUF on 100 % of days; reliability 65 % (SNR 10 dB or more)
```

(The table above is every third hour; the command prints every second.) With 100 W and dipoles the path is open
for 10 dB SSB only in the early afternoon UT, on 17.5 to 24 MHz, and even then on about two days in three.

![Dayton to London through a December day](hf/hf_link_dayton_london.png)

`--budget UT,MHZ` prints the strongest mode's budget term by term, so you can see what sets the answer (here
the spreading over 6700 km of group path dominates). The excess loss is VOACAP's measured table, by geomagnetic
latitude and local time at each control point: about 9 dB at mid latitudes, 15 to 25 dB under the auroral oval.
The reliability (REL) is the share of the month's days the SNR reaches what the service needs, from the deciles
of the signal and of the noise and the chance that the day's MUF is above the frequency, as VOACAP works it out.

`--view rel` charts the reliability instead, with the most reliable frequency each hour. On this path it is
17 to 19 MHz from 14 to 16 UT, open for 10 dB on half to two thirds of the month's days; at night the best is
about one day in three.

```bash
ew-toolbox hf-link --tx 39.78,-84.08 --rx 51.5,-0.1 --date 2026-12-21 --ssn 70 --bounce-ground sea --view rel
```

![Reliability of Dayton to London through a December day](hf/hf_link_rel.png)

**Checked against VOACAP.** VOACAP's own test circuit (Tangier to Belgrade, June 1994, 500 kW, sunspot number
100) prints its MUF, signal, noise, SNR deciles and reliability for every hour at nine frequencies;
`tests/data/voacap_tangier_belgrade.json` keeps them and `tests/test_voacap.py` runs `hf-link` on the same
circuit:

| | hf-link against VOACAP |
| --- | --- |
| MUF, 24 hours | 0.5 MHz low on average, 0.7 MHz rms |
| noise at the receiver | within 0.5 dB everywhere (VOACAP rounds to 1 dB) |
| signal, F-layer modes below the MUF (92 cases) | 0.4 dB high on average; within 3 dB in 90 % |
| signal, E-layer modes | about 6 dB low on average, 12 dB rms |
| reliability | 0.07 low on average |
| SNR lower and upper deciles | 2 dB and 1 dB smaller on average |

The E-layer difference is a difference of model: by day this ray tracer turns low rays back at the E layer
(screening), so a long F hop can be blocked, where VOACAP lets the F mode through and charges an obscuration
loss. Above the MUF VOACAP still predicts a weak signal on some days; `hf-link` predicts none. It has no long
path or chordal hops.

### Paths beyond 9,000 km, and the long path (`p533long.py`)

Past a few hops, adding up hops one by one stops describing what arrives: rays chord across the dark side,
duct, and come in by many routes at once. ITU-R P.533 switches there to an empirical method (Dambolt and
Suessmann's): the field is a share of free space that falls to nothing at two reference frequencies. The
upper one, `f_M`, is the MUF of a 4,000 km hop at control points near each end, corrected by its own daily
curve. The lower one, `f_L`, comes from the sun's height wherever the rays cross 90 km. `hf-link` uses this
method for paths of 9,000 km and more and blends it with the hop sum between 7,000 and 9,000 km, as P.533
does. Beyond 9,000 km the MUF column is `f_M`, and these paths take a few seconds instead of minutes.
`--long-path` takes the long way round the great circle.

`tests/test_p533long.py` checks the method against two sample outputs saved with ITU-R Study Group 3's
reference program (ITURHFProp, free of copyright assertions). Sydney to Birmingham (17,038 km) at 12 UT:
free-space field 54.61 dB(µV/m) and focusing 7.74 dB, both as printed; `f_M` 17.60 MHz against 17.63; `f_L`
8.33 against 8.30; field strength -23.0 against -22.9 dB(µV/m). On Caracas to Birmingham, through twelve
hours, `f_L` is within 0.25 MHz every hour and the field within 1.5 dB wherever 14 MHz is well below `f_M`.
`f_M` is within 4 % in the median and 16 % at worst. That error comes from foF2: the reference program
interpolates a gridded table, and this package evaluates the CCIR maps directly.

```bash
ew-toolbox hf-link --tx 39.78,-84.08 --rx=-31.95,115.86 --date 2026-12-21 --ssn 70 --budget 15,13.5
ew-toolbox hf-link --tx 39.78,-84.08 --rx=-31.95,115.86 --date 2026-12-21 --ssn 70 --long-path
```

(A latitude starting with a minus sign needs `--rx=`.) Dayton to Perth on 100 W and dipoles, 18,024 km: the
short path is best from 14 to 16 UT, reaching 10 dB on 13.5 MHz at 15 UT on about half the days. The long
path, 22,006 km, opens around 22 to 00 UT, when it runs along the line between day and night: sunset at
Dayton, sunrise at Perth.

### Where one transmitter is heard (`area.py`)

`hf-area` is the map view of `hf-link`: every receiver on a latitude/longitude grid gets the same treatment
(control points from the maps, a ray-traced low ray per hop, antenna gains, spreading, absorption, bounces,
VOACAP's excess loss and P.372 noise), at one frequency and one time. Control points are snapped to a 2 degree grid so
each one's ray fan is traced once. Receivers more than 9,000 km away get ITU-R P.533's long-distance
method, worked out for all of them in one batch, and receivers between 7,000 and 9,000 km get the blend of the
two, as in `hf-link`, which they match exactly. The whole world at 3 degrees takes about 12 seconds:

```bash
ew-toolbox hf-area --tx 39.78,-84.08 --time 2026-12-21T15:00 --freq 14 --ssn 70 --region=-60,80,-180,180 --step 3
```

![14 MHz from Dayton over the whole world: Australia's south-west by P.533's long-distance method](hf/hf_area_world.png)

 The geometry of every receiver's modes is worked out first, so the ionosphere at
all the nodes and the excess loss at all the control points come in one batch each; the full map below takes about
9 seconds here, including the plot, half what it did.

```bash
ew-toolbox hf-area --tx 39.78,-84.08 --time 2026-12-21T15:00 --freq 14 --ssn 70
```

```text
14 MHz from 39.78, -84.08 at 2026-12-21 15:00 UT, sunspot number 70
  a mode reaches 79 % of the grid; 16 % has the 10 dB needed
  usable from 839 to 4831 km
```

![14 MHz from Dayton at 15 UT](hf/hf_area_14mhz.png)

The grey disc around the transmitter is the skip zone; the black line is the 10 dB contour; the dashed line is
sunrise and sunset. The tests check one grid point against `hf-link` on the same path (same mode, SNR within
3 dB). Country outlines are Natural Earth's 1:110m (public domain), also drawn on the `hf-maps` world map.

### Along the path: tilts at dawn (`raytrace2d.py`)

Everything above treats the ionosphere as one profile per hop. On a long path across the day/night line it is
not: at 12 UT in December it is still dark at Dayton (foF2 4 MHz) and midday at London (foF2 9 MHz). `hf-path`
builds the vertical slice along the great circle from IRI's profile every 200 km and traces rays through it with
the 2-D ray equations (which reduce to the stratified tracer when nothing changes along the path; the tests
check that to 0.2 %). A ray that comes down is reflected by the ground and goes on; `modes` finds the rays that
land on the receiver after each number of hops.

```bash
ew-toolbox hf-path --tx 39.78,-84.08 --rx 51.5,-0.1 --time 2026-12-21T12:00 --freq 14 --muf
```

```text
6290 km from 39.78, -84.08 to 51.5, -0.1 at 2026-12-21 12:00 UT; foF2 along the path 4.2, 4.8, 5.7, 6.9, 8.0, 8.9 MHz
Modes at 14 MHz that reach the receiver:
  4F   elevation  7.17 deg, group path   6748 km, reflection heights 245, 202, 185, 179 km
MUF by number of hops: through the changing ionosphere / control points with one profile each
  1 hop :      none        none
  2 hops:      none    16.8 MHz
  3 hops:      none    12.6 MHz
  4 hops:  14.2 MHz    10.1 MHz
```

![Rays at 14 MHz from Dayton to London at 12 UT](hf/hf_path_dawn.png)

The layer gets denser and lower toward the sunlit end, which tilts it like a mirror turned toward the
transmitter: each hop is shorter than the one before (2370, 1520, 1240 and 1160 km here), and even the first is
shorter than the same layer would give if it were level (2610 km). So the long two- and three-hop modes the
control-point method allows never form, and the path needs four hops; and because four short hops reflect
lower in a denser layer, the four-hop MUF is higher than the control points give. Some low rays come down
without reaching the ground and go up again (chordal hops); they land, if at all, far beyond the receiver.

Left out: lateral gradients (rays stay in the great-circle plane), the magnetic field, and anything that
changes during the few milliseconds a ray takes. `hf-link` keeps the control-point method because it needs
thousands of paths; `hf-path` is the check on one.

### Radio noise anywhere (`p372.py`)

Below about 10 MHz, and at night, HF reception is limited by atmospheric noise: lightning, carried round the
world by the ionosphere. It is 30 dB stronger near tropical thunderstorms than over the southern oceans, and
stronger in summer and at night. `p372.py` gives it for any place, month and local time the way VOACAP does:
ITU-R P.372's maps of the noise at 1 MHz (a Fourier series in latitude and longitude for each month and
four-hour block of local time), its curves to other frequencies, and Spaulding's lognormal sum of atmospheric,
galactic and man-made noise, which gives the median of the total and its deciles. The coefficients are VOACAP's
(US Government, public domain).

```bash
ew-toolbox hf-noise --lat 39.78 --lon -84.08 --month 12 --hour 22 --world p372_world.png
```

```text
39.78, -84.08, month 12, 22 h local; man-made: rural
   MHz   atmos  galactic  man-made   total (median)  deciles   N dBW/Hz
  2.00    64.1      45.1      58.9       66.2        +9.0/-7.0     -137.8
  3.50    57.6      39.5      52.1       59.8        +8.1/-6.6     -144.2
  7.00    48.5      32.6      43.8       50.7        +7.3/-5.5     -153.3
 14.00    32.5      25.6      35.5       37.0        +9.1/-4.8     -167.0
 28.00    -4.3      18.7      27.1       27.4        +9.6/-5.7     -176.6
```

![Atmospheric noise at 7 MHz over the world in December at 03:36 UT](hf/p372_world.png)

**Checked against VOACAP.** VOACAP's own test circuit (Tangier to Belgrade, June 1994) prints the total noise at
the receiver for every hour and frequency; this reproduces all 216 values to within VOACAP's 1 dB rounding
(largest difference 0.5 dB, mean 0.01 dB). `hf-link` and `hf-area` use it at each receiver; the older one-site
curve in `noise.py` remains for the tools that have no place (the HF radar models).

### Through the ionosphere: satellite links and space radar (`transiono.py`)

Above the MUF a signal goes through, but the ionosphere still delays it, spreads it across its band and turns
its polarisation, all as 1/f^2 (ITU-R P.531). `transiono.link` follows a straight path from a ground site at an
azimuth and elevation, takes the electron density from the maps over the point where the path crosses 350 km,
integrates the slant TEC, and integrates N B cos(theta) with IGRF-14 along the path for the Faraday rotation.

```bash
ew-toolbox iono-link --lat 39.78 --lon -84.08 --az 180 --el 30 --freq-mhz 250 --bandwidth-mhz 5 --time 2026-12-21T18:00
```

```text
250 MHz at 30 deg elevation; path crosses 350 km at 35.0, -84.1
  vertical TEC 29.8 TECU there, 51.7 TECU along the path
  group delay 1112.2 ns, range error 333.43 m (the carrier phase leads by the same)
  Faraday rotation 399 deg (39 deg modulo a turn)
  across 5 MHz the delay changes by 44.50 ns
```

At 1 GHz the same path gives 21 m of range error and 25 degrees of rotation; P.531's Table 1 (1e18 electrons per
square metre, about four times this TEC) lists 0.25 microseconds of delay and 108 degrees. The tests check the
delay and dispersion formulas against that table and the slant TEC against the thin-shell factor.

### Targets over the ocean: range–Doppler (`rangedoppler.py`)

**What changes over sea.** For skywave OTH radar, the propagation to a
target over the ocean is the same as over land. What changes is the
**clutter**: the backscatter from the whole illuminated footprint, which the
target has to be seen against.
- **Land clutter** sits at 0 Hz Doppler.
- **Sea clutter** splits into the two first-order Bragg lines at ±f_B
  (±0.353 Hz at 12 MHz), with a weaker second-order continuum.

**How the map is built.** `hf-range-doppler` uses the ray trace for all the
geometry:
- clutter appears only at the group ranges where rays actually land (nothing
  in the skip zone, brightest at the caustic);
- footprint before `--coast-km` is land, beyond it is sea;
- each target appears only if a one-hop path illuminates it, at its echo
  group range and at Doppler 2·v·f/c.

**Levels are illustrative.** Clutter-to-noise and target SNR are parameters,
not a radar equation.

**Two processing modes:**

| | Aircraft mode | Ship mode |
|---|---|---|
| Coherent integration time (CIT) | ~2 s | ~40 s |
| Doppler span | ±30 Hz | ±1.2 Hz |
| Sea clutter | collapses to a narrow ridge near 0 Hz | Bragg lines resolved |
| What it finds | a 250 m/s aircraft (+20 Hz), far outside the clutter | a 6 m/s ship (+0.48 Hz), just outside a Bragg line |

**High rays and the coast.** Land clutter also appears *above* the coast's
group range. High-angle (Pedersen) rays landing on land come back with longer
group paths, so land and sea echoes overlap in range.

![OTH range-Doppler: aircraft vs ship mode](hf/range_doppler_oth_modes.png)

```bash
ew-toolbox hf-range-doppler --freq 12 --coast-km 1200 --aircraft-range-km 1500 --aircraft-speed 250 --ship-range-km 1300 --ship-speed 6
ew-toolbox hf-sweep --target-range-km 1500 --coast-km 1200 --out sweep_ocean.gif
```

### Detection range by antenna and site

The tools above show where a frequency lands. How strong the echo is, and so
how far a radar with given antennas detects a target, is on its own page:
[`hf_detection.md`](hf_detection.md). It covers antenna patterns over real
ground (`antennas.py`) and the skywave radar equation (`skywave.py`).

```bash
ew-toolbox hf-antenna --out hf_antenna.png
ew-toolbox hf-detect --foF2 9 --foE 3.5 --hour 12 --out hf_detect_day.png
```

## Surface wave and HF surface-wave radar (`surface.py`)

### Ground wave

`surface.py` gives the attenuation of a vertically polarized ground wave
between two points on the ground, relative to the field over a perfectly
conducting plane. Close in it is Sommerfeld's plane-Earth function. Beyond a
few km it is the residue series for a smooth spherical Earth (van der Pol and
Bremmer, in Fock's and Wait's form), with the Earth's radius taken as 4/3 of
the true one to allow for refraction in the lower atmosphere:

    W = exp(-i pi/4) sqrt(pi x) * sum_s exp(-i x t_s) / (t_s - q^2)

Here x is the distance and q the ground's surface impedance, both scaled by
(k a / 2)^(1/3), and the t_s are the roots of an equation in Airy functions
that the module solves for each frequency and ground. Far out only the first
term is left, and the field falls by a fixed number of dB per km.

```
$ ew-toolbox hf-groundwave --out hf_groundwave.png
Field strength, dBuV/m, 1 kW short monopole, spherical Earth of 4/3 radius (residue series):
  MHz      ground       10km       50km      100km      200km      400km
    3         sea       89.4       74.7       67.5       58.2       43.9
    3  wet ground       78.8       47.8       33.4       15.5      -12.6
    3  dry ground       58.4       29.2       15.0       -3.1      -32.2
    5         sea       89.3       74.2       66.4       55.9       39.0
    5  wet ground       68.9       38.2       23.3        3.6      -29.5
    5  dry ground       53.4       24.0        9.2      -10.8      -44.6
   13         sea       88.6       70.8       59.8       43.1       14.3
   13  wet ground       53.2       22.9        6.3      -18.4      -63.6
   13  dry ground       44.8       14.5       -2.1      -27.1      -72.6
   25         sea       86.6       61.9       44.8       19.4      -26.6
   25  wet ground       45.6       14.5       -3.9      -33.6      -89.4
   25  dry ground       39.0        7.8      -10.7      -40.5      -96.7
Loss added by the Earth's curvature over the sea, dB one way (spherical against plane Earth):
    3         sea        0.0        0.6        1.6        4.5       12.0
    5         sea        0.1        0.7        2.0        5.4       14.2
   13         sea        0.1        1.0        2.6        7.1       21.5
   25         sea        0.1        1.2        4.0       15.8       49.2
```

- **Sea against land.** Sea water (about 5 S/m) keeps the attenuation small.
  Over dry land the field is 52 to 62 dB weaker at 100 km (3 to 25 MHz), which
  is why HF surface-wave radars sit on the coast and look out to sea.
- **What the curvature costs.** Under a dB inside 50 km at low HF, 4 to 7 dB
  at 200 km up to 13 MHz, and 12 dB or more at 400 km. A radar pays it twice.
  The classical limit for plane-Earth theory is 80 / f_MHz^(1/3) km (47 km at
  5 MHz); the two forms are already 0.6 to 1.2 dB apart there.
  `--flat-earth` prints the plane-Earth values, from Norton's fit.

**Checks** (`tests/test_groundwave.py`).
- NTIA's published test data for its LF/MF propagation model has two
  vertically polarized cases at ground level: 5000 km at 1 MHz (536.5 dB
  basic transmission loss) and 3000 km at 0.45 MHz (264.3 dB). The model
  gives 536.5 and 264.3 dB.
- At short range the series tends to the plane-Earth function: 0.07 to
  0.15 dB apart at x = 0.1 for sea, wet and dry ground at 3, 10 and 30 MHz.
- The Airy functions, their zeros, and the complex error function agree with
  SciPy to 2e-9 or better where SciPy is installed. The repo itself needs
  only NumPy.
- The worked example in Fabrizio (2013, sec. 5.1.2) takes about 230 dB for
  the two-way path term `L_b^2 lambda^2 / 4 pi` at 5 MHz and 200 km over a
  smooth sea, read from curves. The model gives 225.5 dB with a 4/3 Earth and
  229.0 dB with the true radius; the plane-Earth form gives 214.9 dB.

![Ground wave](hf/ground_wave.png)

### Sea echo and currents

**Bragg scatter.** First-order HF sea echo comes from ocean waves half the
radar wavelength long (Crombie, 1955; Barrick, 1972). They give two Doppler
lines at ±f_B = ±√(g f / π c). That's ±0.374 Hz at 13.4 MHz, from 11.2 m
ocean waves.

**Current mapping.** A radial surface current v shifts both lines by 2v/λ;
inverting that shift is how coastal HF radars map currents.

**The plotted spectrum is illustrative:** first-order lines, a smooth
second-order continuum, Rayleigh speckle and noise.

![Sea echo](hf/sea_echo.png)

### HF surface-wave radar model (`hfswr.py`, `noise.py`)

The Bragg spectrum above shows where sea echo sits. `hfswr.py` sets **how
strong** it is, and how strong a ship or aircraft is against it, from
published numbers rather than guesses.

**Sea clutter.** Barrick (1972) derived the first-order cross section of a
fully developed sea near grazing: σ0 ≈ −17 dB (vertical polarization). He
checked it against calibrated NRL measurements at 10 MHz. He also showed that
the loss over the sea separates out as the Norton attenuation factor, once
each way. So the echo from a range cell of area A is

    CNR = K + 10 log10(λ² σ0 A T / R⁴) + 2 F_dB(R)

where T is the coherent integration time (CIT), A is range × beamwidth ×
range-cell depth, and F_dB = 20 log10 |W| is the one-way attenuation of the
ground wave over the spherical sea (above), counted once each way.

**Targets.** Targets use the same equation with their own cross section.
- Ships: Skolnik's empirical HF rule, σ ≈ 52 √f_MHz · D_kt^1.5 m².
- Aircraft: in the resonant region at HF. The peak is near that of a
  half-wave dipole on the wing, 0.86 (2 l_w)², and the median is 10–20 dB
  lower (Kolosov et al., 1987).

**The system constant K comes from a measurement.** Transmitter power,
antenna gains and losses are all folded into one constant, K. It is
calibrated so the model reproduces a detection reported for the operational
Canadian HFSWR: a 4,200 grt supply vessel at 150 nmi at about 28 dB SNR,
with the 164 s ship-mode CIT (Ponsford, Sevgi & Chan, 2001). Two inputs are
assumptions: treating 4,200 grt as ~4.2 kt, and taking 3.6 MHz at midday as
the operating point.

**Noise is external.** At HF, atmospheric, galactic and man-made noise set
the floor, not the receiver. `noise.py` combines three sources:
- atmospheric noise against frequency and local time, digitized from
  Kolosov et al. (1987) Fig. 5.3 (summer, mid-latitude)
- galactic noise, ITU-R P.372; it reaches the ground only above foF2
- man-made noise, the ITU-R P.372 environment lines

SNRs are scaled by the noise relative to the calibration point.

![External HF noise](hf/hfswr_noise.png)

**The frequency trade-off.** Sea-path loss grows quickly with frequency,
while external noise falls. By day, the lowest frequencies reach farthest:
the calibrated radar holds a 4.2 kt ship to 380 km at 3.6 MHz (the 200 nmi
economic-zone limit is 370 km) and to 207 km at 12 MHz. At night,
atmospheric noise at low HF rises by 20 dB or more and detection ranges
shrink, to 229 km at 3.6 MHz and 185 km at 12 MHz at 23:00, so the choice
of frequency matters much less. This is why operational HFSWRs sit at about
3–6 MHz and quote longer ranges by day.

![Detection range vs frequency](hf/hfswr_frequency.png)

**The signal environment.** `range_doppler_environment` builds the map a
coastal HFSWR actually sees (after Ponsford et al. 2001, Fig. 3):

- **First-order Bragg lines** at ±f_B. The approaching line is stronger when
  the wind blows toward the radar.
- **A second-order continuum**, with peaks near ±√2 f_B (a shaped
  approximation, not Barrick's second-order integral).
- **The radar's own echo from the ionosphere overhead**, at the virtual
  height h′ (and 2h′) for the radar frequency. The repo's vertical ionogram
  supplies h′. The echo is spread in Doppler by ionospheric motion.
- **Meteor-trail echoes**: brief, wide in Doppler, 25–35 dB above noise.
- **Co-channel interference**: one Doppler line across every range.
- **Doppler aliasing and range-cell migration.** The ship-mode sweep
  repetition gives a Doppler extent of only ±2 Hz, so an aircraft at 4.5 Hz
  aliases. During a 164 s CIT it also crosses several range cells, so it
  smears. Air mode repeats faster and integrates for 20 s, so it sees the
  same aircraft cleanly. This is the problem Khan & Power (1995) solved with
  velocity-matched filtering.

![HFSWR signal environment](hf/hfswr_environment.png)

```bash
ew-toolbox hf-swr --freq 4.5 --hour 12 --noise-env "quiet rural"
```

It prints a link table (sea CNR and target SNRs vs range) and writes the
three figures.

By default the external noise is the one-site curve the radar was calibrated
with. `--noise-at LAT,LON --month M` takes it from ITU-R P.372's maps for that
coast and season instead (see "Radio noise anywhere"); the calibration still
sets the system constant, so only the noise moves. For the 4.2 kt ship at
4.5 MHz:

| noise | F_a 02 h | detected to | F_a 12 h | detected to |
| --- | ---: | ---: | ---: | ---: |
| one-site curve | 58.1 dB | 232 km | 37.6 dB | 359 km |
| Singapore, June | 63.3 dB | 202 km | 39.4 dB | 348 km |
| North Sea coast, December | 53.3 dB | 261 km | 35.2 dB | 375 km |

**Limits.**
- The sea is smooth and the path is all sea. A rough sea adds path loss that
  grows with frequency, range and sea state (Barrick, 1971): at 10 MHz it is
  put at more than 17 dB two-way at 370 km in sea state 4 and above
  (Fabrizio, 2013, sec. 5.2.3). Both ends are on the surface, with no height
  gain, and the atmosphere is a 4/3 Earth radius rather than the exponential
  profile of ITU-R P.368 (GRWAVE).
- Without `--noise-at` the atmospheric-noise table is one site and season.
- Clutter and target fluctuations are simple exponential (Rayleigh-power)
  draws.

## Limitations

- **No geomagnetic field.** O/X splitting, absorption, and the extra
  ionospheric tilts and gradients a 3-D ray tracer handles are all left out.
- **Spherically layered ionosphere.** There are no horizontal gradients, so
  everything is one-hop and in-plane.
- **The layer model is a teaching and coverage model, not a forecast.** The F2 maps (`ccir.py`) are monthly
  medians: a quiet-day climatology, not a forecast for a disturbed day.
- **The ground-wave model is a smooth, homogeneous sphere**: no sea-state loss, no mixed land and sea paths, no height gain; this also applies to `hfswr.py`.
- **The HFSWR model is calibrated, not measured.** It is set by one published detection and one site's noise curves.
- **The sea-echo spectrum is a cartoon of the physics, not an inversion.**

## References

- J. M. Kelso, *Radio Ray Propagation in the Ionosphere*, McGraw-Hill, 1964.
- K. Davies, *Ionospheric Radio*, Peter Peregrinus / IEE, 1990.
- T. A. Croft and H. Hoogasian, "Exact ray calculations in a quasi-parabolic ionosphere with no magnetic field," *Radio Science*, 3(1), 1968.
- E. C. Jordan and K. G. Balmain, *Electromagnetic Waves and Radiating Systems*, 2nd ed., Prentice-Hall, 1968, ch. 16.
- J. R. Wait, "Electromagnetic surface waves," in *Advances in Radio Research*, vol. 1, Academic Press, 1964.
- D. A. Hill and J. R. Wait, "Ground wave attenuation function for a spherical earth with arbitrary surface impedance," *Radio Science*, 15(3), 637–643, 1980.
- G. A. Fabrizio, *High Frequency Over-the-Horizon Radar*, McGraw-Hill, 2013, ch. 5 (surface-wave propagation and the HFSWR equation).
- D. E. Barrick, "Theory of HF and VHF propagation across the rough sea, 2, Application to HF and VHF propagation above the sea," *Radio Science*, 6(5), 527–533, 1971.
- J. A. C. Weideman, "Computation of the complex error function," *SIAM J. Numer. Anal.*, 31(5), 1497–1518, 1994.
- NTIA/ITS, LF/MF propagation model test data, <https://github.com/NTIA/LFMF-test-data>.
- ITU-R Recommendation P.368, *Ground-wave propagation curves for frequencies between 10 kHz and 30 MHz*.
- D. D. Crombie, "Doppler spectrum of sea echo at 13.56 Mc./s.," *Nature*, 175, 1955.
- D. E. Barrick, "First-order theory and analysis of MF/HF/VHF scatter from the sea," *IEEE Trans. Antennas Propag.*, 20(1), 1972.
- D. E. Barrick, "Remote sensing of sea state by radar," *Ocean 72, IEEE Int. Conf. Engineering in the Ocean Environment*, 1972.
- A. M. Ponsford, L. Sevgi and H. C. Chan, "An integrated maritime surveillance system based on high-frequency surface-wave radars, Part 2: Operational status and system performance," *IEEE Antennas Propag. Mag.*, 43(5), 2001.
- R. H. Khan and D. Power, "Aircraft detection and tracking with high frequency radar," *IEEE International Radar Conference*, 1995.
- A. A. Kolosov et al., *Over-the-Horizon Radar*, Artech House, 1987 (transl. W. F. Barton), ch. 4–5.
- M. I. Skolnik, *Introduction to Radar Systems*, McGraw-Hill (HF ship cross-section rule).
- ITU-R Recommendation P.372, *Radio noise*.
- D. Bilitza et al., "International Reference Ionosphere 2016: from ionospheric climate to real-time weather predictions," *Space Weather*, 15, 418–429, 2017.
- ITU-R Recommendation P.1239, *ITU-R reference ionospheric characteristics* (the CCIR maps).
- C. M. Rush et al., "Ionospheric mapping: an update of foF2 coefficients," *Telecommun. J.*, 56, 179–182, 1989 (the URSI maps).
- D. Bilitza, N. M. Sheikh and R. Eyfrig, "A global model for the height of the F2-peak using M3000 values from the CCIR numerical map," *Telecommun. J.*, 46, 549–553, 1979.
- B. Nava, P. Coïsson and S. M. Radicella, "A new version of the NeQuick ionosphere electron density model," *J. Atmos. Sol.-Terr. Phys.*, 70, 1856–1862, 2008.
- P. Alken et al., "International Geomagnetic Reference Field: the thirteenth generation," *Earth Planets Space*, 73, 49, 2021 (IGRF-14 uses the same method; coefficients doi:10.5281/zenodo.14012302).
- ITU-R Recommendation P.531, *Ionospheric propagation data and prediction methods required for the design of satellite networks and systems*.
- J. A. Klobuchar, "Ionospheric effects on GPS," in *Global Positioning System: Theory and Applications*, AIAA, 1996, vol. 1, 485–515.
