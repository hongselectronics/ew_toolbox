# Synthetic aperture radar

`ew_toolbox.sar` works a side-looking imaging radar out from first principles: what sets its detail,
what its echoes look like, how an image is formed from them, what relief does to the picture, and what a
noise jammer does to it.

## Detail

| | Rule | Function |
| --- | --- | --- |
| In range | `c / 2B` for a pulse of bandwidth `B` | `range_resolution` |
| Across the line of sight | `lambda R / 2L` for an aperture `L` flown at range `R` | `cross_range_resolution`, `aperture_for` |
| Strip-map limit | half the antenna length, at any range | `stripmap_limit` |

From 768 km at 5.55 cm, a 10 m antenna lights a footprint 4.3 km wide. One echo cannot say where in that
footprint a ship is. Adding the echoes from 4.3 km of flight in phase resolves 5 m.

## Echoes and image

`echoes` writes the range-compressed echo of every scatterer for every pulse: a sinc `c / 2B` wide at
the scatterer's range, carrying the two-way phase. Receiver noise and a noise jammer add complex
Gaussian samples.

`backproject` forms the image directly. For each pixel and each pulse it looks up the echo at the
pixel's range, removes the phase a scatterer there would have had, and adds. With `snapshots` it
returns the picture after any number of pulses, so the detail can be watched sharpening as the aperture
grows. `width_3db` measures a point's width in the result; the tests hold it within 8 % of
`0.886 lambda R / 2L` and `0.886 c / (2B sin(incidence))`.

```python
import numpy as np
from ew_toolbox import sar

lam, slant = 0.0555, 768e3
aperture = sar.aperture_for(lam, slant, 5.0)
x = np.linspace(-aperture / 2, aperture / 2, 224)
track = np.c_[x, np.zeros_like(x), np.full_like(x, 600e3)]
echoes = sar.echoes([[0, 480e3, 0]], [1.0], track, lam, bandwidth_hz=50e6)
grid = np.arange(-100, 100, 2.0)
frames = sar.backproject(echoes, grid, 480e3 + grid, snapshots=[1, 56, 224])
```

## A picture of real relief

`relief_image` is an image-level model for a whole swath; it does not make echoes. Each cell of an
elevation grid is placed at its slant range, which is what lays high ground over toward the radar and
piles slopes that face it into bright lines. Cells hidden behind higher ground are dropped. Brightness
follows the local angle of incidence by Muhleman's empirical law, and the result carries multi-look
speckle. The live demo lays this picture over the chart it was computed from.

## Noise jamming

The echo falls as `1 / R^4` and is lifted by pulse compression and by adding pulses in phase. A jammer
in the beam arrives one way, `1 / R^2`, and gains nothing from the processing.
`jamming_to_signal_db` is that budget for one image cell. In the demo's wide mode (4 kW peak, 45 dB
gain, 100 m cells, time-bandwidth 150, 60 pulses) a jammer of 1 kW effective radiated power 744 km
away lands 12 dB above the echo from flat land. In the picture it is a stripe across the whole swath, as
wide along the track as the radar's beam, with the beam's sidelobes either side.

## A moving ship

The radar files each echo along the track under the moment its Doppler shift passes through zero. A
scatterer whose slant range opens at `v_r` shifts that moment, so it is drawn

```
shift = -R v_r / V          sar.azimuth_shift_m(R, v_r, V)
```

along the track from where it is, `V` being the platform's speed. `echoes(..., velocities=, times=)`
moves the scatterers during the pass. In the demo a ship making 16 knots on heading 070 opens at
4.64 m/s from 750 km and is drawn 464 m back along the track, while its wake, which is water, stays put.
Read the other way, the gap gives the range rate, and the wake's direction turns that into 16.0 knots.

## A repeater's false ships

A repeater sends each pulse back late and turning in phase: `echoes(..., range_offset_m=, doppler_hz=)`
puts such copies at the repeater's place. The radar draws a copy farther out by the extra range and
along the track by `doppler_for_shift_hz`. Because a copy is the radar's own pulse it gains everything
the processing gives a real echo, so the power it needs is only what the target would have scattered:

```
ERP = P G sigma / (4 pi R^2)          sar.repeater_erp_w(sigma, R, P, G)
```

which is 91 mW for a 5,000 m^2 ship here, against the kilowatt the noise jammer spends. A repeater
cannot answer before the pulse arrives, so its copies lie beyond it in range.

A second receive antenna a little to the side (`receivers=`, used by `backproject` as well) measures
the angle each echo arrives from. Formed on both antennas, a real ship has the same phase in the two
pictures. A copy carries the phase of the repeater's direction, off by

```
2 pi b cos^2(theta) dy / (lambda R)
```

for a baseline `b` and a ground distance `dy` between where it is drawn and where it came from: 11.2
degrees a kilometre for 2 m here. The five copies in the demo read 53 to 84 degrees, which places their
source 4.7 to 7.5 km short of them: the repeater's range.

## Height from two passes

Two passes a distance `B` apart (at right angles to the line of sight) see a point at height `h` with a
phase difference of `2 pi h / h_a`, where the height of ambiguity is

```
h_a = lambda R sin(theta) / (2 B)          sar.height_of_ambiguity(lambda, R, theta, B)
```

`interferogram` gives that phase, wrapped, over a relief grid, with phase noise from the coherence and
the number of looks (`phase_noise_rad`, the Cramer-Rao bound). The sea does not hold its phase between
passes, shadow returns nothing and folded slopes mix heights, so those cells are marked not valid.

`heights_from_phases` takes two or more such pictures. The one with the largest `h_a` must span the
whole relief and gives a rough height directly; each finer one then only has to say which of its own
cycles that height falls in. Nothing is unwrapped across the picture, so steep ground that packs the
fringes closer than two cells does no harm. Over the strait, passes 11.7 m and 2.3 m apart (1,000 m
and 5,000 m of height a cycle) with 64 looks give the relief back to 9 m on mountains 3,827 m high.

## Spotlight

A strip pass lights each point only while the beam's footprint crosses it, which fixes the detail at
half the antenna's length. Holding the beam on one patch lengthens the aperture: `aperture_for` gives
the flight needed, 15 km for 1.4 m from 759 km, a 2 s dwell. The demo forms the same ships at anchor
with the strip pass (5 m, with a 50 MHz pulse) and with that dwell and 150 MHz; a mooring buoy measures
1.24 m along the track and 1.43 m in range.

## What is simplified

Flat earth and a straight track; the radar stands still for each pulse; scatterers are isotropic; no
range or azimuth ambiguities, no motion errors, no atmosphere. The radar and the jammer are generic:
the numbers are typical of open textbooks, not of any system.

In the wake picture the dark water astern is added to the image, not simulated, and the wake's direction
is taken as known when the gap is measured. The repeater is ideal: its copies are exact, and nothing
limits how many it sends. The fringes leave out the loss of coherence with baseline and slope, the
atmosphere and errors in the baseline; real height maps are limited by those, not by phase noise.

## References

- I. G. Cumming and F. H. Wong, *Digital Processing of Synthetic Aperture Radar Data*, Artech House, 2005.
- W. G. Carrara, R. S. Goodman and R. M. Majewski, *Spotlight Synthetic Aperture Radar*, Artech House, 1995.
- L. A. Gorham and L. J. Moore, "SAR image formation toolbox for MATLAB", Proc. SPIE 7699, 2010 (backprojection).
- D. O. Muhleman, "Radar scattering from Venus and the Moon", *Astronomical Journal* 69, 1964 (the backscatter law).
- R. K. Raney, "Synthetic aperture imaging radar and moving targets", *IEEE Trans. Aerospace and Electronic Systems* AES-7, 1971.
- P. A. Rosen and others, "Synthetic aperture radar interferometry", *Proceedings of the IEEE* 88, 2000.
- R. Bamler and P. Hartl, "Synthetic aperture radar interferometry", *Inverse Problems* 14, 1998.
- W. W. Goj, *Synthetic Aperture Radar and Electronic Warfare*, Artech House, 1993.
