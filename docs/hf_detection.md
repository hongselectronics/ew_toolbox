# Skywave radar detection range by antenna and site

How far a skywave (over-the-horizon) radar detects a target depends on the
ionosphere, the hour, the frequency, and on two things the designer chooses:
the antennas and the ground they stand on. This part of the toolbox computes
the signal-to-noise ratio against range for a chosen transmit and receive
antenna, from public models only, and compares antennas and sites.

```bash
ew-toolbox hf-antenna --out hf_antenna.png
ew-toolbox hf-detect --foF2 9 --foE 3.5 --hour 12 --out hf_detect_day.png
ew-toolbox hf-detect --foF2 5 --hmF2 350 --ymF2 110 --foE 0.6 --hour 0 --out hf_detect_night.png
```

`hf-detect` takes about half a minute: it scans 221 frequencies for six
transmit antennas.

The antennas are generic types with round dimensions and the radar parameters
are illustrative. Nothing here describes a particular system, and the results
are for the ionospheric profile supplied, which in practice changes by the hour.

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
   (ITU-R P.372, `ew_toolbox/hf/noise.py`), plus the receiver's own.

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
array elements, and metal ground screens. A reflection-point model would make
a short screen look as good as a perfect ground, but low-angle radiation from
an antenna on the ground forms over a Fresnel zone that reaches about
`wavelength / sin(elev)^2` in front of it, 2.6 km at 5 degrees and 15 MHz. What
a 100 to 200 m screen recovers of that is a diffraction problem. Compare `dry`
with `perfect` to bracket it.

## Detection range

The example is a midsummer noon at latitude 40 with sunspot number 100: 200 kW
average power, 4 s of coherent integration, a 15 m wingspan aircraft (median
cross-section from the resonance model in `hfswr.py`, 14 m^2 at 15 MHz), a 2 km
receive array, 6 dB of polarization and processing losses.

```
$ ew-toolbox hf-detect --foF2 9 --foE 3.5 --hour 12
12.0 h local, latitude 40, day 172: sun 17 deg from the zenith, sunspot number 100
200 kW average, 4 s integration, aircraft, 15 m wingspan (14 m^2 at 15 MHz); receive: rx-long on wet ground

lpda-array on wet ground: best frequency and signal-to-noise ratio by range
 range km  best MHz  SNR dB  take-off deg  one-hop share  absorption dB
      750      11.7    28.2          39.1           100%            8.3
     1000      13.8    32.1          30.5           100%            7.6
     1500      18.1    35.3          20.1           100%            6.5
     2000      21.9    35.7          14.0           100%            5.9
     2500      24.9    34.3          10.0           100%            5.6
     3000      27.1    30.7           7.1           100%            5.5
     3500      28.0    15.0           4.1           100%            5.8
     4000      21.9    11.8          14.1             0%           12.2
     5000      24.9    10.9          10.1             0%           11.8
12 dB or better from 475 to 3600 km (3125 km of it covered)

21.9 MHz, ground range 1988 km
  average power                                            53.0 dBW
  spreading over the group path, one way                 -137.6 dB(1/m^2)   path 2133 km
  absorption and ground reflections, out                   -5.9 dB   100 % of power by one hop
  transmit antenna at take-off angle, with focusing        27.9 dB   take-off 14.0 deg
    = power density at the target                         -62.6 dBW/m^2
  target cross-section                                      9.7 dBsm (9 m^2)
  spreading over the group path, back                    -137.6 dB(1/m^2)
  absorption and ground reflections, back                  -5.9 dB
  receive directivity at arrival angle, with focusing      40.5 dB
  wavelength^2 / 4 pi                                      11.7 dB(m^2)
  coherent integration                                      6.0 dB(s)
  noise density                                          -179.8 dBW/Hz   external noise factor 23.8 dB
  polarization and processing losses                       -6.0 dB
    = signal-to-noise ratio                                35.7 dB
  clutter in the same cell, over noise                     87.5 dB   cell 284 km^2
  target over that clutter, before Doppler                -51.8 dB

Best-frequency signal-to-noise ratio (dB) at 1000, 2000, 3000, 4000 km, and the range covered at 12 dB or better:
  lpda-array on wet ground       32.1   35.7   30.7   11.8    3125 km (475 to 3600 km)
  dipole on wet ground           23.7   24.0   17.8    0.1    2775 km (500 to 3275 km)
  monopole-array on dry ground   29.4   30.7   25.5    6.8    2925 km (475 to 3400 km)
  monopole-array by the sea      32.6   36.2   33.8   12.3    4800 km (450 to 5325 km)
  lpda-array by the sea          34.6   40.0   37.5   16.0    5525 km (475 to 6000 km)
  curtain-pair on wet ground     26.8   36.6   20.3   12.6    4125 km (500 to 5125 km)
```

![Transmit patterns, signal-to-noise ratio against range, the frequency-range map and range covered, for six transmit antenna and ground combinations at noon](hf/skywave_detection.png)

The middle block is the radar equation at one range, term by term. The "with
focusing" lines are what is left after spreading and absorption are taken out:
the antenna's gain at the take-off angle plus the focusing gain. Here the best
frequency puts 2000 km just past the skip-zone edge, where focusing is
strongest, so those lines are about 9 dB above the antenna gain alone.

The last two lines are an estimate of the surface clutter in the target's
range-azimuth cell, for an assumed scattering coefficient of -23 dB (the
`sigma0_db` parameter). The cell's width is the receive beamwidth and its depth
comes from the bandwidth. Clutter is far above noise and the aircraft is 52 dB
below the clutter, which is why these radars separate targets from the ground
by Doppler and why a longer receive array, with its smaller cell, helps twice.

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
  lands at about 3800 km. Coverage resumes with two-hop paths, 19 dB weaker.
- **Range covered is a threshold statistic.** Two-hop signal-to-noise ratios
  here sit within a few dB of the 12 dB needed, so a 1 dB change in any term
  moves the covered range by more than 1000 km. The dB columns are the robust
  comparison.

At midnight (`--foF2 5 --hmF2 350 --ymF2 110 --foE 0.6 --hour 0`) the balance
changes:

```
Best-frequency signal-to-noise ratio (dB) at 1000, 2000, 3000, 4000 km, and the range covered at 12 dB or better:
  lpda-array on wet ground       19.7   31.6   32.0   27.0    5250 km (750 to 6000 km)
  dipole on wet ground           12.6   17.2   16.1    9.9    2700 km (950 to 3825 km)
  monopole-array on dry ground   17.6   25.9   25.4   19.8    3825 km (750 to 4775 km)
  monopole-array by the sea      20.7   31.2   33.4   31.9    5300 km (700 to 6000 km)
  lpda-array by the sea          21.9   35.4   38.1   36.6    5275 km (725 to 6000 km)
  curtain-pair on wet ground     13.2   33.0   32.0   26.4    5050 km (950 to 6000 km)
```

![The same comparison at midnight](hf/skywave_detection_night.png)

The best frequency for 2000 km falls from 21.9 to 11 MHz. One-way absorption
falls from 5.9 to 1.4 dB, but the external noise factor rises from 23.8 to
41.3 dB, so the net signal-to-noise ratio at 2000 km is 4 dB lower than by day.
The F layer is higher at night, so one hop reaches 4000 km. The skip zone
grows: nothing closer than 700 km is covered.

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
    print(label, round(s.peak_dbi, 1), s.takeoff_deg, np.round(at, 1), scan.span(12.0).covered_km)
```

| Curtain | Peak gain | Lobe (3 dB) | SNR at 1000 km | 2000 km | 3000 km | Covered |
|---|---|---|---|---|---|---|
| HR 4/4/1.0 | 22.1 dBi at 7.25° | 3.75° to 11.25° | 23.9 dB | 25.5 dB | 24.2 dB | 3075 km |
| HR 4/4/0.5 | 21.2 dBi at 9.25° | 4.75° to 14.5° | 20.1 dB | 33.6 dB | 22.7 dB | 3600 km |
| HR 4/3/0.5 | 20.2 dBi at 12.0° | 6.0° to 18.75° | 26.8 dB | 36.6 dB | 20.3 dB | 4125 km |
| HR 4/2/0.5 | 18.7 dBi at 16.75° | 8.25° to 26.5° | 31.4 dB | 36.7 dB | 17.1 dB | 4500 km |

Gain and lobe are at 18 MHz, the high-band curtain's design frequency, with angles to the nearest 0.25°.

The tallest curtain has the most gain and the least coverage. Each row added
narrows the lobe and lowers it, which trades the near ranges for the far ones.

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

The NEC-2 numbers are stored in `tests/test_hf_antennas.py`. If PyNEC is
installed, one test reruns NEC-2 and compares again; without it that test is
skipped. The ground at the published arrays' site is not given, so the check
there is that the published gains fall between the model's values for poor and
for perfect ground.

There is no end-to-end check of signal-to-noise ratio against a measured
detection: the open literature gives too few of the inputs for one.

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

The absorption formula is an empirical median for undisturbed days. Its form
and absorption index are from the 1966 report; the two constants (677.2 and
10.2) are the commonly quoted values, of which the scanned report legibly shows
the integer parts.

## References

- A. A. Kolosov et al., *Over-the-Horizon Radar*, Artech House, 1987 (transl. W. F. Barton), ch. 2, 5 and 9.
- D. L. Lucas and G. W. Haydon, "Predicting statistical performance indexes for high frequency ionospheric telecommunications systems," ESSA Tech. Rep. IER 1-ITSA 1, 1966.
- ITU-R Recommendation BS.705, *HF transmitting and receiving antennas characteristics and diagrams*.
- ITU-R Recommendation P.527, *Electrical characteristics of the surface of the Earth*.
- ITU-R Recommendation P.372, *Radio noise*.
- G. J. Burke and A. J. Poggio, "Numerical Electromagnetics Code (NEC) - Method of Moments," Lawrence Livermore Laboratory, 1981.
- K. Davies, *Ionospheric Radio*, Peter Peregrinus / IEE, 1990.
