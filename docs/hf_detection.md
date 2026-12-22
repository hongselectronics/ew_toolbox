# Skywave radar detection range by antenna and site

How far a skywave (over-the-horizon) radar detects a target depends on the
ionosphere, the hour, the frequency, and on two things the designer chooses:
the antennas and the ground they stand on. This part of the toolbox computes
the signal-to-noise ratio against range for a chosen transmit and receive
antenna, from public models only, and compares antennas and sites.

```bash
ew-toolbox hf-antenna --out hf_antenna.png --gif antenna_ground.gif
ew-toolbox hf-detect --foF2 9 --foE 3.5 --hour 12 --out hf_detect_day.png --gif skywave_sweep.gif
ew-toolbox hf-detect --foF2 5 --hmF2 350 --ymF2 110 --foE 0.6 --hour 0 --out hf_detect_night.png
```

`--gif` adds an animation to either command, `hf-track` follows an aircraft
through the coverage (see [Following an aircraft](#following-an-aircraft)),
and `hf-day` runs the scan through a day (see [Through a day](#through-a-day)).

![Signal-to-noise ratio against range as the radar steps up in frequency](hf/skywave_sweep.gif)

`hf-detect` takes about half a minute: it scans 221 frequencies for six
transmit antennas.

The antennas are generic types with round dimensions and the radar parameters
are illustrative. Nothing here describes a particular system, and the results
are for the ionospheric profile supplied, which in practice changes by the hour.

The [live demo](https://hongselectronics.github.io/ew_toolbox/demo/#oth) plays
this model as a scene on a curved Earth: the rays, the band each frequency
lights, an aircraft followed in and a day of coverage. `ew_toolbox.web.oth`
builds it; see [web_demo.md](web_demo.md).

## Method

The free-space radar equation does not hold through the ionosphere. The
ionosphere focuses and spreads the beam, puts nothing inside the skip distance,
and lets only the part of the antenna pattern that leaves at the right
elevation reach a given range. The general form (Kolosov et al., ch. 2) keeps
the radar equation's structure and replaces each `4 pi R^2` spreading term by a
path loss found by ray tracing:

```
              P_avg  T_coh  sigma  lambda^2
    SNR  =  ----------------------------------  x  T_t(D)  x  T_r(D)
               4 pi  k T0  F  L
```

`T_t(D)` is the power density at ground range `D` for one radiated watt, and
`T_r(D)` the same sum weighted by the receive antenna. Each is built this way
(`ew_toolbox/hf/skywave.py`):

1. **Paths.** Find the landing range, group path and reflection height of each
   ray in a fan from 0.25 to 50 degrees elevation, 0.05 degrees apart. In a
   spherically layered ionosphere this is an integral over height, done here
   exactly for each height step.
2. **Ray tubes.** Two neighbouring rays bound a tube. The power radiated into
   it is the antenna gain at that elevation times the tube's solid angle, and
   it lands on the strip of ground between the two rays. Power over area is
   the power density. Focusing, the skip-zone edge and the thin spread of the
   high rays all follow from that geometry, and tubes arriving by different
   modes (E or F layer, one hop or two) add in power.
3. **Absorption.** Each tube loses power in the D region by the Lucas-Haydon
   formula, which depends on the sun's zenith angle, the sunspot number, the
   frequency and how obliquely the ray crosses the layer. A second hop adds the
   loss of the ground reflection between hops.
4. **Return.** The echo comes back the same way, so the received power is the
   product of the two path sums.
5. **Noise.** Noise is external: atmospheric, galactic and man-made
   (ITU-R P.372, `ew_toolbox/hf/noise.py`), plus the receiver's own. By
   default the atmospheric part is one site's curve against local time;
   `--noise-at LAT,LON` (on `hf-detect`, `hf-track` and `hf-day`) takes all
   three from P.372's world maps for the receive site and the month instead
   (`ew_toolbox/hf/p372.py`, checked against VOACAP). With `--maps-at` the
   hours are local time at the map point, and the noise is taken at the
   receive site's own local time.

Two details matter for the results.

- **Receive directivity, not gain.** External noise arrives through the same
  antenna as the signal, so ground loss under a receive array lowers both and
  the ratio stays the same. The receive side therefore uses directivity. The
  receiver's own noise is included, and only shows when the antenna is so lossy
  that external noise falls to it.
- **The skip-zone edge.** There neighbouring rays land on top of each other and
  ray theory gives an unbounded power density. Every tube is spread over at
  least 100 km of ground per hop, which bounds the focusing gain; irregularities
  in the real ionosphere blur the edge at least that much. With that limit the
  one-way gain over inverse-square spreading at 22 MHz by day is 5 dB well past
  the edge (the curved ionosphere acts as a concave mirror) and 9 dB at it.

## Antennas over real ground

`ew_toolbox/hf/antennas.py` gives the gain of an antenna as a function of
elevation and azimuth over a ground of given permittivity and conductivity. The
far field is the direct wave plus the wave reflected from the ground with its
Fresnel coefficient, the method of ITU-R BS.705 and of NEC-2's far field. Gain is
referred to the power the same currents radiate over a perfect ground, so power
absorbed by real ground shows up as lost gain.

| Kit | What it is |
|---|---|
| `monopole` | one quarter-wave vertical monopole |
| `dipole` | one half-wave horizontal dipole, half a wavelength up |
| `monopole-array` | 16 quarter-wave monopoles in a line, half a wavelength apart |
| `lpda-array` | 16 vertical log-periodic elements in a line, half a wavelength apart |
| `curtain` | dipole curtain HR 4/3/0.5: 4 half-wave dipoles across, 3 rows, lowest half a wavelength up, reflector |
| `curtain-pair` | two such curtains, cut for 0.6 and 1.2 times the design frequency |
| `rx-short` | receive line of 32 monopole pairs, 310 m long |
| `rx-long` | receive line of 200 monopole pairs, 2 km long |

The classes behind them (`Monopole`, `HorizontalDipole`, `Directional`,
`LinearArray`, `Curtain`, `Banded`) take any dimensions.

```
$ ew-toolbox hf-antenna
15 MHz (lengths cut for 15 MHz)
antenna         ground   peak dBi  at deg  3 dB span deg  at 5 deg ground loss az beam deg
monopole        dry           0.0    26.8    9.5-53.5         -6.6        -5.2       360.0
monopole        wet           1.0    24.0    7.8-51.2         -4.1        -4.0       360.0
monopole        sea           4.5    10.5    1.2-42.0          4.2        -0.6       360.0
dipole          dry           7.4    28.2   13.5-47.0         -3.1        -1.2        85.8
dipole          wet           7.8    28.5   13.8-46.5         -2.9        -0.9        87.4
dipole          sea           8.4    29.8   14.5-48.2         -2.9        -0.1        92.6
monopole-array  dry          13.3    26.8    9.5-53.5          6.7        -4.8         7.1
monopole-array  wet          14.3    24.0    7.8-51.2          9.3        -3.7         7.0
monopole-array  sea          17.8    10.5    1.2-42.0         17.5        -0.5         6.5
lpda-array      dry          17.0    19.5    7.5-37.0         11.8        -5.6         6.7
lpda-array      wet          17.8    17.2    6.2-34.8         13.8        -4.9         6.6
lpda-array      sea          22.3     7.8    1.2-27.5         22.2        -0.8         6.4
curtain         dry          20.0    12.0    6.0-18.8         16.0        -0.5        25.5
curtain         wet          20.2    12.0    6.0-18.8         16.1        -0.3        25.5
curtain         sea          20.4    12.2    6.0-19.0         16.1         0.0        25.6
dry: vertical polarization cancels below about 14.5 deg elevation
wet: vertical polarization cancels below about 9.2 deg elevation
sea: vertical polarization cancels below about 0.7 deg elevation
```

![Gain against elevation for five antennas over dry ground, wet ground and sea water](hf/antenna_patterns.png)

![The same patterns as the ground changes continuously from dry soil to sea water](hf/antenna_ground.gif)

A one-hop path to 3000 km leaves the ground at about 7 degrees, so the column
that matters for long range is the gain at low angles.

- **Vertical polarization depends on the ground.** Below the pseudo-Brewster
  angle the reflected wave cancels the direct one. That angle is under a degree
  over sea water and 14.5 degrees over dry ground. The same 16 monopoles have
  17.5 dBi at 5 degrees by the sea and 6.7 dBi on dry ground.
- **Horizontal polarization depends on height.** The reflection coefficient is
  near -1 over any ground, so the pattern is fixed by height in wavelengths:
  the first lobe is at `sin(elev) = wavelength / (4 h)`. The curtain's gain
  changes by 0.4 dB between dry ground and sea.

Left out: the change of feed impedance with ground type, coupling between
array elements, and metal ground screens. Skywave radars lay mesh screens
reaching 100 to 200 m in front of their transmit elements to raise the
low-angle gain and to even out the ground under the array (Fabrizio,
sec. 3.2.1). A reflection-point model would make such a screen look as good as
a perfect ground, but low-angle radiation from an antenna on the ground forms
over a Fresnel zone that reaches about `wavelength / sin(elev)^2` in front of
it, 2.6 km at 5 degrees and 15 MHz, and what a screen recovers of that is a
diffraction problem. Compare `dry` with `perfect` to bracket it.

## Detection range

The example is a midsummer noon at latitude 40 with sunspot number 100, which
is a high-absorption case: 200 kW average power, 4 s of coherent integration, a
15 m wingspan aircraft (median cross-section from the resonance model in
`hfswr.py`, 14 m^2 at 15 MHz) and a 2 km receive array. Losses are 13 dB (3 dB
of polarization mismatch and 10 dB of system losses) and detection needs 15 dB;
both figures follow the representative values in Fabrizio (sec. 1.3).

```
$ ew-toolbox hf-detect --foF2 9 --foE 3.5 --hour 12
12.0 h local, latitude 40, day 172: sun 17 deg from the zenith, sunspot number 100
200 kW average, 4 s integration, aircraft, 15 m wingspan (14 m^2 at 15 MHz); receive: rx-long on wet ground

lpda-array on wet ground: best frequency and signal-to-noise ratio by range
 range km  best MHz  SNR dB  take-off deg  one-hop share  absorption dB
      750      11.7    21.2          39.1           100%            8.3
     1000      13.8    25.1          30.5           100%            7.6
     1500      18.1    28.3          20.1           100%            6.5
     2000      21.9    28.7          14.0           100%            5.9
     2500      24.9    27.3          10.0           100%            5.6
     3000      27.1    23.7           7.1           100%            5.5
     3500      28.0     8.0           4.1           100%            5.8
     4000      21.9     4.8          14.1             0%           12.2
     5000      24.9     3.9          10.1             0%           11.8
15 dB or better from 600 to 3300 km (2700 km of it covered)

21.9 MHz, ground range 1988 km
  average power                                            53.0 dBW
  spreading over the group path, one way                 -137.6 dB(1/m^2)   path 2133 km
  absorption and ground reflections, out                   -5.9 dB   100 % of power by one hop
  focusing by the ionosphere, out                           8.8 dB
  transmit gain over the take-off angles in use            19.1 dB   take-off 14.0 deg
    = power density at the target                         -62.6 dBW/m^2
  target cross-section                                      9.7 dBsm (9 m^2)
  spreading over the group path, back                    -137.6 dB(1/m^2)
  absorption and ground reflections, back                  -5.9 dB
  focusing by the ionosphere, back                          8.8 dB
  receive directivity over the arrival angles in use       31.6 dB
  wavelength^2 / 4 pi                                      11.7 dB(m^2)
  coherent integration                                      6.0 dB(s)
  noise density                                          -179.8 dBW/Hz   external noise factor 23.8 dB
  polarization and system losses                          -13.0 dB
    = signal-to-noise ratio                                28.7 dB
  clutter in the same cell, over noise                     83.5 dB   cell 284 km^2
  target over that clutter, before Doppler                -54.8 dB
  at 21.9 MHz alone, 15 dB or better from 1900 to 2225 km (325 km)

Best-frequency signal-to-noise ratio (dB) at 1000, 2000, 3000, 4000 km, and the range covered at 15 dB or better:
  lpda-array on wet ground       25.1   28.7   23.7    4.8    2700 km (600 to 3300 km)
  dipole on wet ground           16.7   17.0   10.8   -6.9    1675 km (700 to 2375 km)
  monopole-array on dry ground   22.4   23.7   18.5   -0.2    2675 km (575 to 3250 km)
  monopole-array by the sea      25.6   29.2   26.8    5.3    2900 km (550 to 3450 km)
  lpda-array by the sea          27.6   33.0   30.5    9.0    3075 km (575 to 3650 km)
  curtain-pair on wet ground     19.8   29.6   13.3    5.6    2275 km (625 to 2900 km)
```

![Transmit patterns, signal-to-noise ratio against range, the frequency-range map and range covered, for six transmit antenna and ground combinations at noon](hf/skywave_detection.png)

The middle block is the radar equation at one range, term by term. Focusing
is the gain of the path over inverse-square spreading along it, and belongs to
the ionosphere, not the antenna. Here the best frequency puts 2000 km just past
the skip-zone edge, where focusing is strongest: 8.8 dB each way. At that one
frequency the aircraft is detectable over only 325 km of range, because past
the edge the focusing falls back, the path leaves at lower angles where a
vertical antenna on wet ground has less gain, and absorption rises.

The next two lines estimate the surface clutter in the target's range-azimuth
cell, for a scattering coefficient of -20 dB (the `sigma0_db` parameter; land
runs from about -40 to -10 dB and the sea varies by 20 dB). The cell's width is
the receive beamwidth and its depth comes from the bandwidth. Clutter is far
above noise and the aircraft is 55 dB below the clutter, which is why these
radars separate targets from the ground by Doppler and why a longer receive
array, with its smaller cell, helps twice.

### What the comparison shows

- **Site ground is worth as much as the antenna.** The same monopole array
  gains 8 dB at 3000 km by moving from dry ground to the sea, because the path
  there leaves at 7 degrees. At 1000 km, where the path leaves at 30 degrees,
  the move is worth 3 dB.
- **Elements with gain help everywhere.** Log-periodic elements in place of
  monopoles add 2 to 4 dB at every range on the same ground.
- **Peak gain is not coverage.** The curtain pair gives the best land-site
  result at 2000 km and the worst of the arrays at 3000 km: that path wants
  27 MHz and the pair stops at 25.2 MHz. A curtain's lobe is also narrow in
  elevation, and its stacking decides which ranges it serves (next section).
- **The best frequency climbs with range**, from 12 MHz at 750 km to the top of
  the band at 3500 km, staying just under the highest frequency the path
  supports. One hop ends near 3600 km, since a ray leaving at the horizon
  lands at about 3800 km. Two-hop paths beyond are 19 dB weaker and stay under
  the 15 dB needed.
- **Coverage is one hop.** The arrays cover from about 600 km to between 2900
  and 3650 km, which matches the 1000 to 3000 km usually quoted for such
  radars (Fabrizio, sec. 1.4.1).

At midnight (`--foF2 5 --hmF2 350 --ymF2 110 --foE 0.6 --hour 0`) the balance
changes:

```
Best-frequency signal-to-noise ratio (dB) at 1000, 2000, 3000, 4000 km, and the range covered at 15 dB or better:
  lpda-array on wet ground       12.7   24.6   25.0   20.0    3300 km (1075 to 4600 km)
  dipole on wet ground            5.6   10.2    9.1    2.9       0 km
  monopole-array on dry ground   10.6   18.9   18.4   12.8    2275 km (1275 to 3725 km)
  monopole-array by the sea      13.7   24.2   26.4   24.9    3875 km (1050 to 5225 km)
  lpda-array by the sea          14.9   28.4   31.1   29.6    5000 km (1000 to 6000 km)
  curtain-pair on wet ground      6.2   26.0   25.0   19.4    3250 km (1300 to 5075 km)
```

![The same comparison at midnight](hf/skywave_detection_night.png)

The best frequency for 2000 km falls from 21.9 to 11 MHz. One-way absorption
falls from 5.9 to 1.4 dB, but the external noise factor rises from 23.8 to
41.3 dB, so the net signal-to-noise ratio at 2000 km is 4 dB lower than by day.
The F layer is higher at night, so one hop reaches 4000 km. The skip zone
grows: nothing closer than 1000 km is covered, the figure such radars are
usually sited to tolerate. A single dipole no longer detects the aircraft at
any range.

## Following an aircraft

`hf-track` flies an aircraft along the boresight and looks at it at a fixed
revisit interval. On each look the radar uses the scanned frequency that gives
the best signal-to-noise ratio at the aircraft's range, so the frequency
follows the aircraft inwards.

```
$ ew-toolbox hf-track --foF2 9 --foE 3.5 --hour 12 --coast-km 600 --out hf_track.gif
15 m wingspan aircraft at 250 m/s from 3400 to 700 km, a look every 150 s; lpda-array on wet ground, 200 kW, 12.0 h local
  min  range km    MHz  median dB  this look dB  Doppler Hz  seen
    0      3400   28.0       11.2          13.1        46.5  no
   15      3175   27.8       21.3          19.9        46.1  yes
   30      2950   26.9       24.0          27.8        44.5  yes
   45      2725   26.0       25.9          25.9        42.9  yes
   60      2500   24.9       27.3          29.6        40.9  yes
   75      2275   23.6       28.2          33.7        38.6  yes
   90      2050   22.2       28.8          31.2        36.0  yes
  105      1825   20.6       28.7          28.1        33.1  yes
  120      1600   18.9       28.6          29.3        29.9  yes
  135      1375   17.0       27.8          27.3        26.3  yes
  150      1150   15.1       26.3          22.2        22.5  yes
  165       925   13.1       24.4          30.1        18.4  yes
  180       700   11.3       19.9          10.1        14.2  no
detected on 64 of 73 looks; first at 3325 km, last at 775 km
```

![An aircraft flying from 3400 km to 700 km, drawn on a cross-section of the Earth and ionosphere with the rays of the frequency in use, over the history of looks and a range and closing-speed display](hf/aircraft_rays.gif)

The picture is a cross-section of the Earth and the ionosphere, with heights
drawn three times too large. On each look it shows the ray fan of the
frequency in use, one ray for every 2 degrees of take-off angle, and in bold
the rays that pass through the aircraft: green when the echo is detected, grey
when it is missed. Under it are every look so far against time, and a range
and closing-speed display, where the clutter from the surface sits at zero
speed from the skip zone outwards and the aircraft's echo stands clear of it.

`--view panels` puts the signal-to-noise ratio against range at the frequency
in use in place of the ray picture, with the aircraft riding just past the
skip zone:

![The same flight with the signal-to-noise ratio against range at the frequency in use in place of the ray picture](hf/aircraft_track.gif)

- **The rays.** They are the detection model's own. `rays_to` solves for the
  take-off angles that put a ray through the aircraft, and `ray_paths` gives
  each path by the quadrature that the power density is computed from. On
  every look of this flight there are two, a low ray and a high one: they
  leave at 2 and 8 degrees with the aircraft at 3400 km, and at 37 and 50
  degrees at 700 km. The scan stops at 28 MHz, which holds the first five
  looks. After that the best frequency keeps the aircraft 29 to 60 km beyond
  the skip distance, which is where the two rays meet and the focusing is
  strongest. An aircraft beyond one-hop reach is drawn with the two-hop rays
  and their ground bounce. `--coast-km` only draws the coast: the clutter
  estimate does not tell land from sea.
- **Fading.** The echo power changes from look to look with an exponential
  distribution about the median cross-section and is steady within a dwell
  (Swerling I), the usual description of skywave aircraft echoes (Fabrizio,
  sec. 4.1.1). Nine of the 73 looks miss: two at the far end, where the
  median itself is under the 15 dB needed, and seven fades of 3 to 20 dB
  below the median.
- **Closing speed.** A ray that arrives at elevation `e` sees the ground speed
  times `cos(e)`, so 250 m/s reads as 249 m/s at 3300 km and 197 m/s at 775 km,
  where the path leaves at 38 degrees.
- **What the display is.** It is drawn from the model's own numbers: noise,
  the clutter power in each range cell spread over the speed of the sea's Bragg
  lines, and the echo, in cells of 25 km by 4 m/s. It is not processed from a
  simulated waveform. The Doppler shift runs from 47 Hz down to 14 Hz, which a
  real waveform's repetition frequency would fold; range and Doppler
  ambiguities and window sidelobes are not drawn.
- **Frequency selection.** Picking the best frequency for the aircraft's own
  range is the most a frequency management system could do for one target. A
  real radar lights range bands a few hundred kilometres deep and the aircraft
  crosses them.

## Through a day

`hf-day` repeats the scan at each local time of a day, with the ionosphere,
the absorption and the external noise of that time, and lets the radar pick
the best frequency for each range. The ionosphere is `ionosphere.diurnal`, a
teaching model and not a forecast:

- **E layer.** It follows the sun as a Chapman layer does: foE = 0.9 [(180 +
  1.44 R) cos χ]^0.25 MHz for sunspot number R and solar zenith angle χ, and
  0.5 MHz at night.
- **F2 layer.** The electron density is that of a layer produced in
  proportion to cos χ and lost at a fixed rate, dN/dt = q − N/τ with τ = 4 h.
  It peaks a couple of hours after noon, decays through the night and is
  lowest just before sunrise. foF2², which is proportional to N, runs between
  the two values given: here 5 MHz and 9 MHz.
- **Height.** The F2 peak is at 300 km while the sun is up and 350 km at
  night.

```
$ ew-toolbox hf-day --out hf_day.png --gif hf_day.gif
15 m wingspan aircraft; lpda-array on wet ground, 200 kW; latitude 40, day 172, sunspot number 100
foF2 from 5 MHz before sunrise to 9 MHz after noon; the E layer follows the sun
 hour  sun deg  foF2   foE  Fa 10 MHz     covered km  MHz 1000 km  MHz 2000 km  MHz 3000 km
  0.0      -27   5.7   0.5       44.5       875-5875          8.2         12.6         15.8
  2.0      -21   5.3   0.5       43.2       950-4550          7.6         11.8         14.6
  4.0       -5   5.1   0.5       41.4       825-4675          7.2         11.2         14.0
  6.0       15   5.2   2.7       39.6       650-4050          8.0         12.6         15.6
  8.0       37   6.3   3.4       36.3       825-3525          9.6         15.0         18.6
 10.0       60   7.5   3.7       33.7       650-3775         11.4         18.0         22.4
 12.0       73   8.4   3.8       34.1       650-3875         12.8         20.4         25.4
 14.0       60   8.9   3.7       34.5       575-3375         13.6         21.8         27.0
 16.0       37   8.9   3.4       36.2       525-3475         13.6         21.6         27.0
 18.0       15   8.3   2.7       39.5       525-6000         12.8         20.4         25.2
 20.0       -5   7.3   0.5       42.3       625-6000         10.4         16.2         20.2
 22.0      -21   6.4   0.5       44.2       775-5975          9.0         14.0         17.4
widest at 18.5 h (5450 km covered), narrowest at 08.0 h (2525 km); frequencies in use 6.2 to 28.0 MHz
```

![Three panels over one day: the critical frequencies of the E and F2 layers, the signal-to-noise ratio at the best frequency against range, and the frequency that gives it](hf/skywave_day.png)

![The same day played hour by hour: signal-to-noise ratio and frequency to use against range at the time shown, beside the two maps of the whole day](hf/skywave_day.gif)

- **The frequency follows the ionosphere.** For 2000 km the radar uses
  11 MHz at 04:00 and 22 MHz at 14:00, with foF2 at 5.1 and 8.9 MHz. A radar
  that cannot retune over at least that much loses the range for part of the
  day.
- **By day one hop sets the limit.** From 08:00 to 16:00 coverage ends
  between 3350 and 3875 km. Two-hop paths cross the absorbing D region four
  times each way and stay under 5 dB at noon.
- **At dusk and in the evening the reach is longer.** With the sun down the
  absorption nearly vanishes while the F2 layer is still dense, so two-hop
  paths come in: from 18:00 to 23:30 coverage runs to within 100 km of the
  6000 km edge of the range bins. As the layer thins after midnight it pulls
  back, to 4600 km by 01:00. External noise is 8 to 11 dB higher than at noon
  (at 10 MHz), which costs the near edge: coverage starts at 525 km at 16:00
  and 950 km at 02:00.
- **The morning is the narrowest.** At 08:00 the sun is already 37 degrees up
  and absorbing, while foF2 has only recovered to 6.3 MHz.

The scan here uses a 0.2 MHz step, which leaves a ripple of about 2 dB rms on
the two-hop part of the curves, because each frequency peaks just past its
own skip distance. A finer `--fstep` smooths it and takes longer in
proportion. The command runs the hours on several threads (`--workers`) and
takes a few minutes.

## Example: stacking a curtain

The Python interface takes any antenna. This compares four curtains that differ
only in rows and height, each as a low-band and high-band pair covering 6.3 to
25.2 MHz, over wet ground at noon:

```python
import numpy as np
from ew_toolbox.hf import Ionosphere
from ew_toolbox.hf.antennas import Banded, Curtain, kit, summarize
from ew_toolbox.hf.hfswr import aircraft_rcs_m2
from ew_toolbox.hf.skywave import Conditions, compare

day = Conditions.at(Ionosphere.simple(foF2=9.0, foE=3.5), hour=12.0)
freqs = np.arange(6.0, 28.01, 0.1)
cases = []
for across, rows, height in ((4, 4, 1.0), (4, 4, 0.5), (4, 3, 0.5), (4, 2, 0.5)):
    pair = Banded([Curtain(across, rows, height, 9.0), Curtain(across, rows, height, 18.0)])
    cases.append((f"HR {across}/{rows}/{height}", pair, "wet"))
scans = compare(cases, kit("rx-long"), day, lambda f: aircraft_rcs_m2(f, 15.0), freqs)
for (label, pair, ground), scan in zip(cases, scans):
    s = summarize(pair.antennas[1], 18.0, ground)
    best = scan.best()[0]
    at = [best[int(np.argmin(np.abs(scan.range_km - r)))] for r in (1000, 2000, 3000)]
    print(label, round(s.peak_dbi, 1), s.takeoff_deg, np.round(at, 1), scan.span(15.0).covered_km)
```

| Curtain | Peak gain | Lobe (3 dB) | SNR at 1000 km | 2000 km | 3000 km | Covered |
|---|---|---|---|---|---|---|
| HR 4/4/1.0 | 22.1 dBi at 7.25° | 3.75° to 11.25° | 16.9 dB | 18.5 dB | 17.2 dB | 2450 km |
| HR 4/4/0.5 | 21.2 dBi at 9.25° | 4.75° to 14.5° | 13.1 dB | 26.6 dB | 15.7 dB | 1850 km |
| HR 4/3/0.5 | 20.2 dBi at 12.0° | 6.0° to 18.75° | 19.8 dB | 29.6 dB | 13.3 dB | 2275 km |
| HR 4/2/0.5 | 18.7 dBi at 16.75° | 8.25° to 26.5° | 24.4 dB | 29.7 dB | 10.1 dB | 2100 km |

Gain and lobe are at 18 MHz, the high-band curtain's design frequency, with angles to the nearest 0.25°.

Each row added narrows the lobe and lowers it, which trades the near ranges
for the far ones. The tallest curtain is 7 dB better than the two-row one at
3000 km and 7.5 dB worse at 1000 km, and 11 dB worse at 2000 km for all its
extra gain. Range covered does not follow peak gain.

## Checks

| Check | Result |
|---|---|
| Monopole and horizontal dipole against NEC-2, 13 antenna and ground cases at 9 elevations | within 0.3 dB wherever the gain is above -12 dBi |
| Lines of 4, 8 and 16 monopoles against NEC-2, which includes the coupling between elements | within 0.1 dB |
| Six curtain examples in ITU-R BS.705 (gain and elevation of the maximum) | within 0.25 dB and 0.5 degrees |
| Gain over a perfect ground integrated over the sky, every kit | 4 pi within 1 % |
| A published pair of line arrays (Kolosov et al., Table 9.1) at 15 MHz: 18 log-periodic elements, 6 degrees and 20 dB; 256 monopole pairs over 2.5 km, 0.5 degrees and 27 to 30 dB | 5.7 degrees and 17.5 to 23.8 dBi from dry to perfect ground; 0.41 to 0.60 degrees (uniform to Hamming weights) and 27.1 to 29.5 dBi over dry and wet ground |
| Path quadrature against the stepped ray tracer (`trace_fan`, 0.1 km steps) | landing ranges agree to a median 0.3 to 0.6 km |
| Power density from a flat mirror, against inverse-square | 0.003 dB |
| Power density from a thin layer, against the closed form for a spherical mirror | 0.001 dB |
| Power landing on the ground against power launched | equal to 0.05 % |
| A ray fan four times finer | median change 0.1 dB |
| The worked example in Fabrizio, sec. 1.3.9 (next section) | 23.9 dB against the book's 22 dB, for a winter noon and the book's noise density |

The NEC-2 numbers are stored in `tests/test_hf_antennas.py`. If PyNEC is
installed, one test reruns NEC-2 and compares again; without it that test is
skipped. The ground at the published arrays' site is not given, so the check
there is that the published gains fall between the model's values for poor and
for perfect ground.

There is no end-to-end check of signal-to-noise ratio against a measured
detection: the open literature gives too few of the inputs for one. The
nearest thing is the published worked example below.

## Against published figures

Fabrizio's *High Frequency Over-the-Horizon Radar* works one example by hand
(sec. 1.3.9): 200 kW at 20 MHz, antenna gains of 20 and 30 dB, a 15 dBsm
aircraft at 3000 km slant range (2900 km on the ground), 1 s of integration,
10 dB of system losses, a propagation factor of +3 dB, 6 dB of two-way
absorption and noise at -185 dBW/Hz. The plain radar equation
(`radar_equation_db`) gives 21.5 dB for those numbers; the book rounds each
term and prints 22 dB.

Given the same hardware, the model works out the path, the focusing, the
absorption and the noise for itself:

| | Worked example | Model, winter noon, sunspot number 50 | Model, midsummer noon, sunspot number 100 |
|---|---|---|---|
| One-way path | 3000 km | 2984 km | 2984 km |
| Focusing, two-way, less 3 dB of polarization mismatch | +3 dB | +8.6 dB | +8.6 dB |
| Absorption, two-way | 6 dB | 9.2 dB | 21.7 dB |
| Noise density | -185 dBW/Hz | -178.3 dBW/Hz | -178.3 dBW/Hz |
| Signal-to-noise ratio | 22 dB | 17.2 dB | 4.7 dB |
| The same with the book's noise density | 22 dB | 23.9 dB | 11.4 dB |

Three differences are worth knowing.

- **Focusing.** Ray theory for a smooth, spherically layered ionosphere gives
  11.6 dB over the two-way path at this range, most of it from the curvature of
  the layer at a 4 degree take-off angle. The book's +3 dB is a representative
  net figure. Treat the model's focusing as an upper bound.
- **Absorption.** The Lucas-Haydon formula gives 5 dB two-way at 22 to 25 MHz on
  a winter noon, inside the book's 3 to 6 dB for usual daytime conditions, and
  11 to 12 dB at midsummer noon with sunspot number 100, inside its 10 to 20 dB
  for unfavourable ones. At 20 MHz and a 4 degree take-off angle it gives more
  than either figure: 22 dB at midsummer noon.
- **Noise.** The model's ITU-R P.372 median, -178 dBW/Hz at 20 MHz at noon, sits
  between the book's quiet-day figure of -185 and its statement that the median
  is above -175 in mid-band. The default receiver noise figure of 10 dB puts
  internal noise at -194 dBW/Hz, where the book has -195.

Other figures in the book that the model can be set beside:

| Quantity | Book | Model |
|---|---|---|
| Ray leaving at 5 degrees, reflected at a virtual height of 300 km | lands at about 3000 km | 2877 km (mirror geometry) |
| Power returned from just past the skip zone, against farther ranges | up by an order of magnitude | 7.4 dB two-way |
| Resolution cell, 10 kHz bandwidth and 3 km aperture | 80 to 90 dB(m^2) | 81.5 to 84.6 dB(m^2) at 15 and 20 MHz, 2000 and 3000 km |
| Aircraft of 10 to 20 dBsm against the clutter in its cell, backscatter coefficient -20 dB | 40 to 60 dB below | 46.5 to 49.6 dB below, for 15 dBsm |
| One-hop coverage | 1000 to 3000 km nominal, 500 to 4000 km at the limits | 600 to 3300 km by day, 1075 to 4175 km at night (`lpda-array` on wet ground) |
| Skip zone tolerated | about 1000 km | 1000 to 1300 km at night |
| Range depth lit at one frequency | 500 to 1000 km, more for large targets by day | 325 km (wet ground, midsummer noon) to 2000 km (by the sea, winter noon) for the 15 m aircraft at 21.9 MHz |
| Transmit and receive gain | 15 to 25 dB; 25 to 35 dB with a 0.2 to 2 degree beam | 13 to 22 dBi for the three transmit arrays; 30.8 dBi and 0.77 degrees for `rx-long` at 15 MHz |

The book's figures are representative values, not measurements of one radar,
so this is a check that the model lands in the published range and not a
validation of any single number.

## What is left out

- The Earth's magnetic field. The two magnetoionic modes are one ray here, and
  Faraday rotation is a fixed 3 dB polarization loss.
- Absorption near the reflection height, sporadic E, auroral absorption and
  horizontal gradients in the ionosphere.
- Ground reflection close to the target, which adds lobing in height.
- Target fading. The cross-section is a median.
- Detection statistics. "Detected" means the signal-to-noise ratio reaches a
  stated value.
- Spread-Doppler clutter and interference from other users of the band, which
  often set the limit in practice.
- Irregularities that weaken focusing. The ionosphere here is smooth, so the
  focusing gain is the most ray theory allows (see the comparison above).

The absorption formula is an empirical median for undisturbed days. Its form
and absorption index are from the 1966 report; the two constants (677.2 and
10.2) are the commonly quoted values, of which the scanned report legibly shows
the integer parts.

## References

- A. A. Kolosov et al., *Over-the-Horizon Radar*, Artech House, 1987 (transl. W. F. Barton), ch. 2, 5 and 9.
- G. A. Fabrizio, *High Frequency Over-the-Horizon Radar: Fundamental Principles, Signal Processing, and Practical Applications*, McGraw-Hill, 2013, ch. 1 to 4.
- D. L. Lucas and G. W. Haydon, "Predicting statistical performance indexes for high frequency ionospheric telecommunications systems," ESSA Tech. Rep. IER 1-ITSA 1, 1966.
- ITU-R Recommendation BS.705, *HF transmitting and receiving antennas characteristics and diagrams*.
- ITU-R Recommendation P.527, *Electrical characteristics of the surface of the Earth*.
- ITU-R Recommendation P.372, *Radio noise*.
- G. J. Burke and A. J. Poggio, "Numerical Electromagnetics Code (NEC) - Method of Moments," Lawrence Livermore Laboratory, 1981.
- K. Davies, *Ionospheric Radio*, Peter Peregrinus / IEE, 1990.
