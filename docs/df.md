# Direction finding

`ew_toolbox.df` turns the samples of a phase-coherent multichannel receiver into bearings. It is written
for a KrakenSDR (five coherent channels, 24 MHz to 1.766 GHz) on a circle of whips, and works for any
array: a two-channel USRP as an interferometer, a line of elements, or a four-element Adcock with a sense
antenna. Bearings are compass azimuths (from north, clockwise) in radians, the convention the geolocation
solver's `AOA` measurement uses, so they go straight into a fix.

```python
import numpy as np
from ew_toolbox import df

f = 446e6
array = df.uca(5, df.uca_radius_for(f))                 # neighbours half a wavelength apart: r = 0.286 m
x = df.snapshots(array, f, [df.Source(95, 10), df.Source(115, 4)], 1024)
bearings, az, spectrum = df.bearing(x, array, f, "music", sources=2)
np.degrees(bearings)                                     # about 95 and 116
```

| Piece | Function |
| --- | --- |
| Arrays: circle, line, Adcock, any positions | `uca`, `ula`, `adcock`, `Array` |
| Plane-wave response and its derivative | `Array.steering`, `Array.steering_derivative` |
| Lookalike bearings (beam sidelobes over the compass) | `Array.worst_ambiguity` |
| Simulated samples: sources, coherent reflections, channel errors | `snapshots`, `Source`, `random_gains` |
| Spectra: delay-and-sum, minimum variance, MUSIC | `bartlett`, `capon`, `music`, `bearing` |
| Number of arrivals (minimum description length) | `count_sources` |
| Coherent arrivals: forward-backward, spatial smoothing | `covariance(forward_backward=True)`, `smoothed_covariance` |
| Watson-Watt on an Adcock, and its octantal error | `watson_watt`, `octantal_error_rad` |
| Two-channel interferometer, with every ambiguous answer | `interferometer` |
| Channel calibration on a source at a known bearing | `calibrate`, `apply_calibration` |
| Cramer-Rao bound for one source | `crb_rad` |
| Recordings: NumPy arrays, raw 8-bit RTL-SDR files | `load_npy`, `load_rtl_u8` |

## Resolution and calibration

`ew-toolbox df-spectra` puts two transmitters 20 degrees apart in front of the circle. Its aperture,
0.54 m at 446 MHz, gives a delay-and-sum beam far wider than that, so Bartlett shows one lobe and the
Capon spectrum one peak; MUSIC, which looks for directions orthogonal to the noise eigenvectors, puts
peaks at 95.1 and 115.8 degrees. The minimum description length rule counts two arrivals from the
eigenvalues alone.

A multichannel receiver's channels differ in gain and phase. With phases up to 40 degrees apart and 1 dB
of gain spread, MUSIC still points to the right bearing for one strong source here, but its floor rises
from 40 dB to 8 dB below the peak, and a second, weaker transmitter would be lost in it. A KrakenSDR
measures and removes these differences with its own internal noise source before saving samples; for any
other set of receivers, `calibrate` takes a recording of a source at a known bearing, reads the gains off
the covariance's principal eigenvector, and `apply_calibration` divides them out (0.4 % gain error left
here).

![Spectra](df/spectra.png)

## Accuracy

`ew-toolbox df-accuracy` measures bearing error over 200 trials of 256 samples against SNR, with the
Cramer-Rao bound for one source (Stoica and Nehorai): `var >= 1 / (2 N snr d^H P d)`, with `d` the
steering vector's derivative and `P` the projection away from it. For a line array this reduces to the
textbook `6 / (N snr M (M^2 - 1) (k d)^2)`, which the tests check. MUSIC on the circle meets its bound
from 0 dB up (0.67 against 0.60 degrees at 0 dB, 0.062 against 0.060 at 20 dB). Below that, a few
trials pick the wrong peak and the error leaves the bound.

The Adcock (four elements 0.15 wavelengths apart and a sense antenna) has far less aperture, so its bound
is several times higher, and Watson-Watt processing levels off at about 0.5 degrees for this bearing. That
is the Adcock's octantal error. Watson-Watt reads `atan(EW / NS)`, but the two difference patterns are
`sin(pi d sin(phi) / lambda)` and `sin(pi d cos(phi) / lambda)`, not `sin(phi)` and `cos(phi)` (Jenkins,
eq. 5.47; Poisel, eqs. 20.1 to 20.5). The error is zero on the baselines and halfway between them, and
largest at odd multiples of 22.5 degrees. For small spacing it is `(pi d / lambda)^2 sin(4 phi) / 24`
radians: 0.54, 2.3 and 5.6 degrees at 0.15, 0.3 and 0.45 wavelengths. Correlating each difference with
the sense channel keeps its sign, so the bearing holds all round the compass. A gain mismatch between the
two pairs adds `atan(rho tan(phi)) - phi` (Poisel, eq. 20.34): nearly 10 degrees at 45 degrees for 3 dB.

![Accuracy](df/accuracy.png)

## Reflections

A reflection off a building carries the same signal as the direct path, so the two arrivals are coherent
and the covariance has one signal eigenvalue, not two. `ew-toolbox df-multipath` uses an eight-element
line half a wavelength apart, with the direct path at 20 degrees and a reflection 2 dB weaker at 55. MUSIC
on the plain covariance shows one peak, shifted to 22.8 degrees, and a 3 dB bump near the reflection.
Averaging the covariances of the four five-element subarrays (spatial smoothing; Shan, Wax and Kailath)
restores the rank, and MUSIC then finds 20.0 and 55.0. A line cannot tell a bearing from its mirror
across the line, so the search runs from -90 to 90 degrees about broadside. A circle has no mirror, but
needs smoothing done in its phase modes, which the module does not do; on a circle, average over
frequency or over the car's motion instead.

![Multipath](df/multipath.png)

## A fix from a moving car

`ew-toolbox df-fix` drives the circle on a car roof along 5 km of gently winding road, taking a bearing
every 250 m. The bearing relative to the car comes from MUSIC on simulated samples, at an SNR that falls
30 dB per decade of range from 12 dB at 1 km. The car's heading turns it into a compass bearing, with
2 degrees of heading error. The 21 bearings go to the geolocation package's `AOA` measurement and its
least-squares `locate`. The fix lands 67 m from the transmitter, 3.1 km off the road, inside a 95 %
ellipse of 179 by 75 m. The heading error sets most of the spread: the receiver's own bound is 0.8
to 1.2 degrees along the road, against 2 degrees from the compass.

![Fix](df/fix.png)

## Real recordings

`ew-toolbox df-file` runs the estimators on a recording. It takes a SigMF recording with the channels
interleaved (`--file`, frequency read from the file; see [`recordings.md`](recordings.md) for the formats), a complex NumPy array (channels by
samples, or the transpose) or one raw 8-bit RTL-SDR file per channel (interleaved I and Q centred on
127.5), all starting at the same instant:

```bash
ew-toolbox df-file --npy kraken.npy --freq-mhz 446 --array circle --elements 5 --first-az-deg 0
ew-toolbox df-file --rtl ch0.bin ch1.bin ch2.bin ch3.bin ch4.bin --freq-mhz 446 --cal-npy beacon.npy --cal-az-deg 0
ew-toolbox df-file --npy b210.npy --freq-mhz 915 --array line --elements 2 --spacing-m 0.15
```

Set the circle's radius, the azimuth of channel 0 and the winding to match the mast. Without a
calibration recording, the channels must already be coherent and calibrated, as a KrakenSDR's are once
its software has synchronised them. The reader does not talk to a receiver; record with the receiver's own
software.

## What is simplified

Plane waves in the horizontal plane (a source's elevation can be set, but the estimators search azimuth
only); identical, isotropic elements with no coupling between them and no mast or vehicle in their
patterns; narrowband signals (the array is small next to the inverse bandwidth); white noise, equal in
every channel. The car's road, path loss and heading error are illustrative. Real mobile DF is limited
mostly by multipath near the vehicle, which these scenes leave out.

## References

- R. O. Schmidt, "Multiple emitter location and signal parameter estimation", *IEEE Trans. Antennas and
  Propagation* 34(3), 1986.
- J. Capon, "High-resolution frequency-wavenumber spectrum analysis", *Proceedings of the IEEE* 57(8), 1969.
- P. Stoica and A. Nehorai, "MUSIC, maximum likelihood, and Cramer-Rao bound", *IEEE Trans. Acoustics,
  Speech, and Signal Processing* 37(5), 1989.
- T.-J. Shan, M. Wax and T. Kailath, "On spatial smoothing for direction-of-arrival estimation of coherent
  signals", *IEEE Trans. Acoustics, Speech, and Signal Processing* 33(4), 1985.
- M. Wax and T. Kailath, "Detection of signals by information theoretic criteria", *IEEE Trans. Acoustics,
  Speech, and Signal Processing* 33(2), 1985.
- H. H. Jenkins, *Small-Aperture Radio Direction-Finding*, Artech House, 1991 (Adcock arrays, octantal error).
- R. A. Poisel, *Electronic Warfare Receivers and Receiving Systems*, Artech House, 2014, ch. 20.
