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

## Focusing in the near field

Within a few array lengths, the far-field rule for element phases (``2 pi x sin(theta0)``) puts the elements out of
step where their rays meet: the rays are no longer parallel. Phases from the exact distance to the point,
``2 pi |F - r_m|``, put them back in step. That is focusing, and far-field steering is its limit as the point
recedes. `ew_toolbox.array.nearfield` computes every element's field at every point (``exp(-j k r) / r`` times a
patch's ``cos`` pattern), with no far-field approximation. This follows Chen and Schmiedel's
*RF Antenna Beam Forming* (ch. 3 and 4), which measured an 8-patch array at 5.8 GHz at 5.6, 10 and 35 wavelengths.

```bash
ew-toolbox array --part focus        # the book's 8 patches, a 32-element focal spot, the focal shift
ew-toolbox array --part planar       # a 16 by 16 array steered in two angles and focused on a point
```

![Focused against far-field steering on an arc 5.6 wavelengths away; the loss at a near point against distance;
a focal spot; the focal shift](array/focus.png)

**The book's array.** 8 patches half a wavelength apart span 3.5 wavelengths, so the Fraunhofer distance
``2 D^2 / lambda`` is 24.5 wavelengths (1.27 m at 5.8 GHz), as the book has it. The far-field rule's phase error
at the ends, ``pi D^2 / (4 lambda R)``, is then ``pi / 8``. On the arc where the book measured:

| Distance | Weights, scan | Focused: peak, highest sidelobe | Far-field phases: peak, highest sidelobe | Loss at the point |
|---|---|---|---|---|
| 5.6 wl | uniform, 0 deg | 0.0 deg, -12.9 dB | 0.0 deg, -13.6 dB | 1.7 dB |
| 5.6 wl | Chebyshev 25 dB, 30 deg | 29.0 deg, -21.2 dB | 30.9 deg, -19.3 dB | 0.9 dB |
| 10 wl | Chebyshev 25 dB, 30 deg | 28.9 deg, -22.7 dB | 29.5 deg, -22.8 dB | 0.25 dB |
| 35 wl | Chebyshev 25 dB, 30 deg | 28.9 deg, -23.7 dB | 28.9 deg, -22.5 dB | 0.02 dB |

With phases corrected for the near field, the patterns at 5.6 and 10 wavelengths look like the far-field ones, as
the book found by measurement. For an array this small, far-field phases cost little: about a degree of pointing,
up to 6 dB of sidelobe and under 2 dB at the point. The peak sits a degree short of 30 because the patch pattern
leans it toward broadside.

**A bigger array, and the focal shift.** 32 elements span 15.5 wavelengths (Fraunhofer distance 480):

| Aimed at | Brightest on axis | Depth of focus (-3 dB) | Width across (-3 dB) | ``0.886 lambda R / D`` | Far-field phases lose |
|---|---|---|---|---|---|
| 16 wl | 14.8 wl (-7.5 %) | 7.2 wl | 0.92 wl | 0.85 wl | 12.8 dB |
| 32 wl | 25.8 wl (-19 %) | 19 wl | 1.54 wl | 1.47 wl | 10.5 dB |
| 64 wl | 38.4 wl (-40 %) | 40 wl | 2.45 wl | 2.19 wl | 4.0 dB |
| 128 wl | 48.5 wl (-62 %) | 61 wl | 3.47 wl | 2.77 wl | 1.0 dB |
| 256 wl | 55.0 wl (-79 %) | 101 wl | 4.68 wl | 3.14 wl | 0.24 dB |

Aimed close (a few aperture lengths), the spot is where you aim it and as narrow as ``0.886 lambda R / D``. Aimed
farther, the brightest point on axis falls short of the aim, and from about a tenth of the Fraunhofer distance on
there is no real focus left: the beam simply forms. This is the focal shift of focused apertures (Sherman 1962;
Hansen).

**The book's asymmetric weights.** For a focused beam steered off broadside, the book adds an asymmetric ramp to
Chebyshev weights (its eq. 4.7 to 4.10), with a factor ``s`` found by trial (``best_asymmetry`` searches it). On 10
elements focused 10 wavelengths away at 30 degrees, it lowers the highest sidelobe from -22.1 to -36.6 dB at
``s = 0.95``, but widens the beam from 13.6 to 17.6 degrees. A plain Chebyshev taper of the same width (52 dB) gives
-45.3 dB, so in this model the ramp buys nothing that a stronger symmetric taper doesn't. The book compared it with
the same 25 dB Chebyshev weights, not with a taper of equal beamwidth.

![A 16 by 16 array's far field over direction cosines, steered 30 and 20 degrees, and its field around a point 20
wavelengths away, focused and with far-field phases](array/planar.png)

**Planar arrays.** `grid` lays out an ``m`` by ``n`` array, `planar_weights` makes separable weights (a Chebyshev
or binomial line each way, the book's simplification of its eq. 4.1 to 4.4), and `far_pattern_uv` draws the far
field over direction cosines. Separable weights leave the cross of sidelobes along the principal planes seen in
the left panel. Steered 30 degrees across and 20 up, the peak lands at ``u = 0.470``, ``v = 0.340`` against
0.470 and 0.342 aimed. Focused on a point 20 wavelengths away in the same direction, far-field phases would lose
2.8 dB there.

## Arrays on curves, and thinned arrays

`ew_toolbox.array.shaped` puts elements on an arc, each looking along its own normal (outward on a convex arc,
inward on a concave one), and leaves elements out of full arrays. It follows Chen and Schmiedel's chapters on
conformal arrays (ch. 5) and thinned arrays (ch. 7), with the statistics of random and density-tapered thinning
from Skolnik, Willey, Steinberg and Mailloux.

```bash
ew-toolbox array --part conformal    # flat, convex and concave arcs; a concave focus; a ring round a mast
ew-toolbox array --part thinned      # the book's four layouts; random and density-tapered thinning
```

![Arcs and their element normals; patterns steered to 60 degrees; a concave arc focusing at its centre; gain round
a mast from a ring and from flat faces](array/conformal.png)

**Arcs.** Steering phases from each element's exact position, ``-2 pi r . u``, point any shape's beam; the arc only
changes how much of each element's pattern faces the beam. 8 patches half a wavelength apart, Chebyshev 25 dB, on
arcs of radius 2.5 wavelengths:

| Shape | Scan | Peak | Highest sidelobe | Beamwidth | Directivity (azimuth plane) |
|---|---|---|---|---|---|
| flat | 0 / 30 / 60 deg | 0.0 / 28.9 / 53.6 | -25.8 / -23.8 / -10.9 dB | 15.0 / 17.0 / 22.1 deg | 13.6 / 13.0 / 10.7 dB |
| convex or concave | 0 / 30 / 60 deg | 0.0 / 28.7 / 54.0 | -23.4 / -18.1 / -8.4 dB | 16.6 / 18.5 / 23.7 deg | 13.1 / 12.5 / 9.8 dB |

A small arc is a little worse than a flat line everywhere: its outer elements face away from every beam. In the far
field, a convex arc and the concave arc of the same radius give the same pattern magnitude (one pattern is the
other's complex conjugate: element ``k`` of one is element ``-k`` of the other, mirrored). They differ in the near
field: every element of a concave arc is the same distance from its centre, so with equal phases it focuses there,
the book's special case. 16 patches on a concave arc of radius 5 wavelengths reach exactly the sum of their
magnitudes at the centre.

**Round a mast.** A convex arc carried all the way round can serve every direction: switch on the elements facing
it (here within 60 degrees), taper them and phase them. 64 patches half a wavelength apart round a mast 10.2
wavelengths across give 17.1 dB in the azimuth plane, varying by 0.12 dB over a quarter turn (the ripple is the
sector stepping one element at a time). Four flat faces of 16 each give 16.7 dB at broadside and 1.5 dB less at 45
degrees, where the next face takes over, because a face's projected aperture shrinks as it scans.

![The book's four layouts; 100 elements with half left in, at random and density-tapered; peak and average
sidelobes against fill](array/thinned.png)

**The book's layouts.** Chen and Schmiedel compare (a) 8 elements at half a wavelength, (b) 8 at a wavelength, (c) 8
unevenly spaced over 13 half wavelengths and (d) 15 at half a wavelength over the same 7 wavelengths as (b). With
uniform weights and patch elements:

| Layout | Aperture | Highest sidelobe | Directivity | With isotropic elements |
|---|---|---|---|---|
| 8 at lambda/2 | 3.5 wl | -13.4 dB | 15.2 dB | 9.0 dB |
| 8 at lambda | 7.0 wl | -12.5 dB | 17.7 dB | 9.0 dB |
| 8 uneven | 6.5 wl | -9.4 dB | 16.0 dB | 9.0 dB |
| 15 at lambda/2 | 7.0 wl | -13.3 dB | 17.9 dB | 11.8 dB |

Leaving out every other element of (d) to get (b) keeps the beamwidth and gives up only 0.2 dB of directivity with
patches: the grating lobes at 90 degrees fall in the patches' null. With isotropic elements a full grating lobe
appears at endfire, and the directivity of 8 elements is 8 (9.0 dB) at either spacing. The uneven layout spreads
those lobes into raised sidelobes nearer the beam (this is one layout over the book's aperture; any uneven one
does much the same). The book reports reduced directivity for (b) against (a); this model gives more, because (b)
has twice the aperture and the patches hide its grating lobes.

**Thinning at random.** Keep each of 100 half-wavelength elements with probability ``f`` (the two ends always
kept). Over 200 arrays at each fill:

| Kept | Highest sidelobe, random | Density-tapered | Average sidelobe, random | ``(1 - f) / (f N)`` |
|---|---|---|---|---|
| 30 % | -8.8 dB (-10.4 to -6.9) | -10.0 dB (-11.5 to -8.1) | -16.2 dB | -16.3 dB |
| 50 % | -11.7 dB (-13.1 to -9.5) | -14.0 dB (-15.5 to -12.3) | -19.9 dB | -20.0 dB |
| 70 % | -12.9 dB (-14.9 to -11.0) | -18.0 dB (-19.3 to -16.7) | -23.4 dB | -23.7 dB |
| 90 % | -13.2 dB (-14.4 to -12.0) | -18.8 dB (-20.0 to -17.2) | -28.5 dB | -29.5 dB |

(median, and 10th to 90th percentile). The average sidelobe of a randomly thinned array is
``(1 - f) / (f N)`` of the peak, as the theory says; the highest of some hundreds of sidelobes sits about 7 to 15 dB
above that. At high fill the random array's highest sidelobe is just the full array's -13 dB first sidelobe.
**Density tapering** (Willey 1962) keeps each element with a probability that follows a 35 dB Taylor taper, so the
array's average illumination is the taper while every element left has the same amplitude: lower peak
sidelobes (1 dB at 30 % fill, 5 to 6 dB from 70 %), with no attenuators.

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
- S.-P. Chen and H. Schmiedel, *RF Antenna Beam Forming: Focusing and Steering in Near and Far Field*, 2nd ed.,
  Springer, 2024 (1st ed. 2023).
- J. W. Sherman, "Properties of focused apertures in the Fresnel region", *IRE Trans. Antennas and Propagation*
  10(4), 399-408, 1962.
- L. Josefsson and P. Persson, *Conformal Array Antenna Theory and Design*, Wiley-IEEE, 2006.
- R. E. Willey, "Space tapering of linear and planar arrays", *IRE Trans. Antennas and Propagation* 10(4),
  369-377, 1962.
- M. I. Skolnik, J. W. Sherman and F. C. Ogg, "Statistically designed density-tapered arrays", *IEEE Trans.
  Antennas and Propagation* 12(4), 408-417, 1964.
- B. D. Steinberg, *Principles of Aperture and Array System Design*, Wiley, 1976.
- C. J. Miller, "Minimizing the effects of phase quantization errors in an electronically scanned array",
  Proc. Symposium on Electronically Scanned Array Techniques and Applications, RADC, 1964.
