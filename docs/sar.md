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

## What is simplified

Flat earth and a straight track; the radar stands still for each pulse; scatterers are isotropic; no
range or azimuth ambiguities, no motion errors, no atmosphere. The radar and the jammer are generic:
the numbers are typical of open textbooks, not of any system.

## References

- I. G. Cumming and F. H. Wong, *Digital Processing of Synthetic Aperture Radar Data*, Artech House, 2005.
- W. G. Carrara, R. S. Goodman and R. M. Majewski, *Spotlight Synthetic Aperture Radar*, Artech House, 1995.
- L. A. Gorham and L. J. Moore, "SAR image formation toolbox for MATLAB", Proc. SPIE 7699, 2010 (backprojection).
- D. O. Muhleman, "Radar scattering from Venus and the Moon", *Astronomical Journal* 69, 1964 (the backscatter law).
