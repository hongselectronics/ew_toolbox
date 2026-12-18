# Emitter geolocation: TDOA, FDOA and AOA

`ew_toolbox.geoloc` turns "several receivers heard the same signal" into a
point on a WGS-84 Earth with an error ellipse you can trust. It also checks
that trust with Monte Carlo trials.

| Observable | What it measures | One measurement constrains the emitter to |
|---|---|---|
| **TDOA** (time difference of arrival) | difference in range between two receivers | a hyperbola on the ground (an isochron) |
| **FDOA** (frequency difference of arrival) | difference in range rate; the receivers must move | an isodop curve |
| **AOA** (angle of arrival) | bearing from one receiver | a line of bearing |

![Geolocation overview](geoloc/overview.png)

## Quick start

```bash
ew-toolbox geo-tdoa --emitter-km 9,9 --sigma-ns 30
ew-toolbox geo-tdoa --emitter-km 50,-40          # outside the array: the ellipse stretches radially
ew-toolbox geo-fdoa --snapshots 1,3,10
ew-toolbox geo-aoa --sigma-deg 2
ew-toolbox geo-crlb
```

The same pieces from Python:

```python
import numpy as np
from ew_toolbox.geoloc import tdoa_scene, locate, monte_carlo_coverage

sc = tdoa_scene(emitter_km=(9, 9), sigma_ns=30)
z = sc.problem.measure(sc.x_true, np.random.default_rng(0))
fix = locate(sc.problem, z, sc.frame)
print(fix.lla, fix.summary())                  # lat, lon, h; 95 % ellipse axes (m) and azimuth
```

## How it works

**One solver for every observable** (`solver.py`). Each observable
(`observables.py`) supplies three things:
- a measurement model h(x), vectorized over Earth-centered, Earth-fixed
  (ECEF) points
- a whitening matrix L⁻¹, where C = LLᵀ
- a mask of residuals that are angles

The solver minimizes ‖L⁻¹(z − h(x))‖² over the two surface coordinates.
1. **Coarse grid search first.** TDOA and FDOA costs can have more than one
   minimum, because the curves can cross twice.
2. **Then Levenberg–Marquardt.** Each step moves east and north in the local
   tangent plane, then drops back onto the ellipsoid at the known emitter
   height.
3. **Covariance.** At the solution, P = (JᵀJ)⁻¹ is the 2×2 east/north
   covariance. The 95 % ellipse scales its axes by √χ²₂(0.95) = 2.45σ, not
   2σ, because the ellipse is two-dimensional.

**Geodesy** (`geodesy.py`) uses WGS-84 throughout. ECEF does the physics,
latitude/longitude/height (LLA) carries the ground constraint, and a local
east-north-up (ENU) frame is used for plotting.

## TDOA: four ground receivers

There are four receivers about 20 km apart, with GPS-disciplined clocks and a
TOA error of σ = 30 ns (9 m) each. All TDOAs are taken against receiver 0,
so they share its error and are correlated: C = σ²(I + 11ᵀ).

![One pulse spreads from the emitter and reaches the four receivers at different times; each time difference draws a hyperbola, and the three cross at the fix](geoloc/tdoa.gif)

The animation (`ew-toolbox geo-tdoa --gif tdoa.gif`) shows the idea: the same
pulse reaches rx1 8.1 µs before rx0 and rx3 27.7 µs after it, each difference
puts the emitter on a hyperbola, and the hyperbolas cross at the fix, here
15 m from the true position.

![TDOA](geoloc/tdoa.png)

- **Left:** the isochrons cross at the emitter.
- **Middle:** geometry is everything. This map shows the 95 % ellipse major
  semi-axis for an emitter at every grid point, computed from P = (JᵀC⁻¹J)⁻¹
  alone, with no noise and no solving. Inside the receiver polygon it is
  tens of metres. Outside, it grows quickly along the radial direction,
  because the hyperbolas become nearly parallel.
- **Right:** is the ellipse honest? In 400 noisy trials, 95.2 % of the
  ellipses contain the truth. If the TDOAs are wrongly treated as
  independent (C = σ²I), coverage drops to about 75 %: the ellipse is
  overconfident.

The χ² of each fix is a consistency check. A 1 µs clock bias on one receiver
is not noise: it moves the fix by hundreds of metres, and χ² flags it
(`tests/test_geoloc.py`).

## Where a TDOA comes from: cross-correlation and its limit

The peak of the cross-correlation gives the delay to within one sample, and
parabolic interpolation gives a fraction of a sample. The best possible
accuracy is the Cramér–Rao bound,

    σ_τ ≥ 1 / (2π B_rms √(N · SNR_eff)),   SNR_eff = SNR₁SNR₂ / (1 + SNR₁ + SNR₂)

so wide bandwidth buys timing accuracy.

![TDOA accuracy vs the Cramér–Rao bound](geoloc/crlb.png)

From 0 to 20 dB, the estimator tracks the bound. Below about −10 dB, noise
peaks outgrow the true correlation peak. The estimate then jumps to random
lags, and the error leaves the bound: this is the threshold effect.

## TDOA + FDOA from two moving aircraft

TDOA needs at least three receivers for a ground fix. Two moving receivers
can fix an emitter by adding the Doppler difference:

    FDOA = −(f₀/c)(ṙ₁ − ṙ₀),   ṙᵢ = vᵢ · (sᵢ − x)/‖sᵢ − x‖

![TDOA + FDOA](geoloc/fdoa.png)

A single snapshot gives a cost surface with a long, narrow valley along the
isochron. It pins the emitter tightly in one direction and loosely in the
other. As the aircraft fly, more snapshots shrink the ellipse:

| Snapshots | 95 % ellipse (major × minor) |
|---|---|
| 1 | 743 m × 22 m |
| 3 | 442 m × 12 m |
| 10 | 228 m × 7 m |

### Measuring TDOA and FDOA together: the cross-ambiguity function

    A(τ, ν) = Σₙ r₁[n] r₀*[n − τ] e^(−j2πνn/f_s)

For each candidate lag, multiply one recording by the lagged conjugate of the
other, then take an FFT. The peak of |A| sits at (TDOA, FDOA).
- Lag resolution is about 1/B.
- Doppler resolution is about 1/T, so long integration buys FDOA accuracy,
  the mirror image of TDOA wanting bandwidth.

Each aircraft records a 40 kHz-wide signal for 0.5 s at 0 dB SNR. The CAF
recovers the TDOA to about 0.1 µs, against 5 µs samples, and the FDOA to a
few mHz.

![Cross-ambiguity function](geoloc/caf.png)

## AOA: lines of bearing

Three direction-finding sites measure bearings with σ = 2°. The lines of
bearing never meet at one point, so the same solver finds the
maximum-likelihood fix.

**Angles wrap.** A measured 359° against a predicted 1° is a 2° residual, not
358°. The solver wraps angular residuals, and a test checks a bearing written
as 360° + θ.

![AOA](geoloc/aoa.png)

**The ellipse is long and thin.** A bearing error of σ at range R moves the
line sideways by about σR. Sites that view the emitter from very different
directions make the ellipse rounder. The 400-trial coverage is about 96 %.
Bearings are nonlinear in position, though, so the linearized ellipse is
only an approximation, and it gets worse as σR grows.

## Cross-check against an independent library

```bash
pip install ewgeo            # optional, needs Python 3.12 or newer
ew-toolbox geo-crosscheck
```

[ewgeo](https://pypi.org/project/ewgeo/) is the Python companion to
N. A. O'Donoughue's two geolocation textbooks (see the references). It was
written independently of this package, so where the two agree, both are
probably right. Nothing else here needs it, and the tests that use it
(`tests/test_against_ewgeo.py`) skip themselves when it is not installed.

Against ewgeo 1.2.5:

| Comparison | Cases | Worst difference |
|---|---|---|
| Geodetic to ECEF | 6 | 0.11 mm |
| ECEF to geodetic | 6 | 0.11 mm |
| Local east/north/up to ECEF | 9 | 0.11 mm |
| TDOA range differences | 10 | 9 × 10⁻¹³ m |
| FDOA (Doppler differences) | 6 | below 10⁻⁹ Hz |
| TDOA error ellipse vs ewgeo's Cramér-Rao bound | 10 | 0.02 % |
| TDOA + FDOA error ellipse vs ewgeo's bound, 1 and 3 snapshots | 6 | 0.003 % |

- **The 0.1 mm in the coordinates is a constant, not an error.** ewgeo uses
  e² = 6.69438002290 × 10⁻³ for the ellipsoid (the GRS 80 value). This
  package derives it from the WGS-84 flattening, 6.69437999014 × 10⁻³.
- **The FDOA row also fixes the sign convention.** Swapping which platform
  is the reference flips the sign, and the two libraries agree on it.
- **The ellipse rows hold the emitter height fixed**, as the solver here
  does. ewgeo applies such a constraint through its gradient. Its own
  gradient for an ellipsoidal Earth raises an error in 1.2.5 (a
  matrix-multiply operator is applied to a scalar), so the local vertical is
  supplied instead.
- **Not compared:** AOA, because ewgeo measures an angle from the x axis of
  one Cartesian frame and this package measures a bearing from north in each
  site's own tangent plane. The signal-level TDOA bound is also defined
  differently in the two.

## Limitations

- **The emitter height is known.** It is solved on the surface at that
  height, so there is no 3-D solve.
- **Errors are Gaussian.** Real DF errors are heavier-tailed; a robust
  (Huber) loss would be the next step.
- **Platforms fly straight lines at constant height.** Platform positions and
  velocities are assumed exact.
- **The CAF is brute force** (one FFT per lag), with no decimation or
  coarse-to-fine search.

## References

- N. A. O'Donoughue, *Emitter Detection and Geolocation for Electronic Warfare*, Artech House, 2019.
- N. A. O'Donoughue, *Practical Geolocation for Electronic Warfare Using MATLAB*, Artech House, 2022. Software: [ewgeo](https://pypi.org/project/ewgeo/).
- D. J. Torrieri, "Statistical theory of passive location systems," *IEEE Trans. Aerospace and Electronic Systems*, AES-20(2), 1984.
- K. C. Ho and Y. T. Chan, "Geolocation of a known altitude object from TDOA and FDOA measurements," *IEEE Trans. Aerospace and Electronic Systems*, 33(3), 1997. doi:10.1109/7.599239
- S. Stein, "Algorithms for ambiguity function processing," *IEEE Trans. Acoustics, Speech, and Signal Processing*, 29(3), 1981. doi:10.1109/TASSP.1981.1163621
