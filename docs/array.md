# Phased arrays and adaptive nulling

`ew_toolbox.array` builds a phased array's pattern from its element weights and checks it against the
textbook rules, then turns to what matters in electronic warfare: how an array puts nulls on jammers, how
many samples that takes, and what a sidelobe canceller needs.

```python
import numpy as np
from ew_toolbox import array as A

pos = A.positions_linear(16)                       # half-wavelength spacing
v = A.steering(pos, 0.0)                            # looking at broadside
jammers = [(np.radians(-33), 40.0), (np.radians(21), 35.0)]
R = A.covariance(pos, jammers)
w = A.mvdr(R, v)                                    # nulls on both jammers, gain kept on the target
10 * np.log10(A.sinr(w, v, R))                      # 12.0 dB: all of the array's gain
```

## Patterns, tapers and scanning

`pattern` sums the weights over the elements' phases for each angle; nothing is approximated.
`ew-toolbox array --part patterns`, on 32 elements half a wavelength apart:

| Taper | Peak sidelobe | Beamwidth | Taper efficiency |
| --- | --- | --- | --- |
| uniform | -13.2 dB | 3.18 deg (0.886 / N d: 3.17) | 1.000 |
| Taylor, 30 dB, nbar 5 | -30.2 dB | 4.02 deg | 0.855 |
| Dolph-Chebyshev, 30 dB | -30.0 dB | 3.90 deg | 0.876 |
| Taylor, 40 dB, nbar 6 | -40.1 dB | 4.48 deg | 0.767 |

Grating lobes stay out of real space while the spacing is under `1 / (1 + |sin(theta_0)|)` wavelengths: 0.61
for a beam scanned to 40 deg. At 0.8 wavelengths a second main beam appears at -37.4 deg, where
`sin(theta) = sin(theta_0) - 1/d` puts it. Phase shifters are set for one frequency, so the beam squints across a
band, to `sin(theta) = sin(theta_0) / (f / f0)`: scanned to 45 deg it points at 48.1 deg 5 % low and 42.3 deg 5 %
high. True time delay steers correctly at every frequency, and stays at 45.

![Patterns](array/patterns.png)

## Errors and phase-shifter bits

Random amplitude and phase errors leave an average sidelobe floor of `(sigma_a^2 + sigma_phi^2) / (N eta)` of
the peak, with `eta` the taper efficiency; a low-sidelobe design is the one that suffers. On 64 elements with a
40 dB Taylor taper, averaged over 200 draws (`--part errors`):

| Errors (rms) | Floor measured | Predicted |
| --- | --- | --- |
| 0.5 dB, 3 deg | -39.3 dB | -39.1 dB |
| 1 dB, 6 deg | -33.2 dB | -33.1 dB |
| 2 dB, 11.5 deg | -27.1 dB | -27.2 dB |

Phase shifters of `k` bits round each element's phase. Rounded plainly, the error repeats along the array and
gathers into quantisation lobes about `6 k` dB down: -16.9, -22.9, -29.2 and -34.5 dB for 3 to 6 bits, against
-18, -24, -30 and -36. A random offset per element (dithering) spreads the same error into a floor, 5 to 8 dB
lower for 3 to 5 bits.

![Errors](array/errors.png)

## Nulling jammers

Two noise jammers in the sidelobes of a 16-element array, 40 and 35 dB over the noise at each element
(`--part adaptive`):

- The conventional beam leaves a unit signal 18 dB under the jamming.
- Minimum-variance distortionless weights, `R^-1 v / (v^H R^-1 v)`, put nulls more than 100 dB deep on both,
  keep unit gain on the target, and restore the full 12.0 dB of array gain.
- In practice `R` is estimated from `K` snapshots (sample-matrix inversion). Reed, Mallett and Brennan give the
  mean SINR against the optimum as `(K + 2 - N) / (K + 1)`: within 3 dB from `K = 2N - 3`. Measured over 200
  draws: 0.116, 0.386, 0.553, 0.773 and 0.907 for `K = N, 1.5N, 2N, 4N, 10N`, against 0.118, 0.400, 0.545, 0.769
  and 0.907.
- A sidelobe canceller subtracts weighted auxiliary channels from the main beam, `w = R_aux^-1 r`. With one
  auxiliary against two jammers the jamming falls only from 17.9 to 15.0 dB over the element noise; with two it
  falls to -11.9 dB, the main beam's own noise floor. Each jammer needs a degree of freedom.

For the jammer this is the lesson: against an adaptive array, one noise jammer in the sidelobes buys little;
it takes more jammers than the array has spare degrees of freedom, jamming through the main beam, or signals
that change faster than the array's snapshots can follow.

![Adaptive](array/adaptive.png)

`monopulse` and `monopulse_ratio` give a line array's sum and difference beams and the ratio that measures
angle within the beam, for later use.

## What is simplified

Line arrays of isotropic elements (an element pattern `cos^q` can be applied); no mutual coupling; narrowband
signals; jammers and noise independent from snapshot to snapshot; ideal channels behind the weights.

## References

- R. J. Mailloux, *Phased Array Antenna Handbook*, 3rd ed., Artech House, 2018.
- R. C. Hansen, *Phased Array Antennas*, 2nd ed., Wiley, 2009.
- H. L. Van Trees, *Optimum Array Processing*, Wiley, 2002.
- I. S. Reed, J. D. Mallett and L. E. Brennan, "Rapid convergence rate in adaptive arrays", *IEEE Trans.
  Aerospace and Electronic Systems* 10(6), 853-863, 1974.
- T. T. Taylor, "Design of line-source antennas for narrow beamwidth and low side lobes", *IRE Trans. Antennas
  and Propagation* 3(1), 16-28, 1955.
- C. L. Dolph, "A current distribution for broadside arrays which optimizes the relationship between beam width
  and side-lobe level", *Proc. IRE* 34(6), 335-348, 1946.
- C. J. Miller, "Minimizing the effects of phase quantization errors in an electronically scanned array",
  Proc. Symposium on Electronically Scanned Array Techniques and Applications, RADC, 1964.
