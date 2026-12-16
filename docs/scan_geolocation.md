# Locating rotating radars from scan timing

`ew_toolbox.esm.scanloc` locates a radar with a rotating antenna from the
moment its beam sweeps past each receiver. It gives a fix in two cases where
pulse TDOA on its own cannot:

- **Two receivers.** One TDOA is one hyperbola, not a position. Scan timing
  adds a second curve.
- **Three receivers whose clocks are only good to ten microseconds.** No
  pulse TDOA is used at all.

```
per receiver   sort pulses into emitters             frequency and pulse-width cells
               find the main-beam passages           a parabola (in dB) through each burst -> its centre time
per emitter    fit the rotation                      one period, one phase per receiver, over all turns
               scan angles                           phase differences as angles, with their covariance
               pulse TDOA (optional)                 pulses seen by both receivers
               fix                                   scan angles (+ TDOA) -> position and 95 % ellipse  (geoloc/)
```

![A beam sweeps past two receivers; the delay becomes an arc, the pulse time difference a hyperbola, and they cross at the radar](esm/scan_timing.gif)

![Scan-timing geolocation with two receivers](esm/scanloc.png)

## Quick start

```bash
ew-toolbox scan-locate                                   # two receivers: scan timing + pulse TDOA
ew-toolbox scan-locate --gif scan_timing.gif             # ... and the animation above
ew-toolbox scan-locate --receivers 3 --no-tdoa --sigma-clock-ns 10000   # three receivers, 10 us clocks, no TDOA
ew-toolbox scan-locate --ripple 0.003                    # antennas whose rotation rate varies by 0.3 %
ew-toolbox scan-locate --ripple 0.003 --assume-ripple 0.003   # ... and an ellipse that allows for it
ew-toolbox scan-locate --sense unknown                   # sense of rotation not known: both answers
ew-toolbox scan-locate --level-db -30                    # weak emitters: no sidelobe pulses, so no TDOA
```

```python
from ew_toolbox.esm.scanloc import demo_scene, run_scanloc, report_lines
res = run_scanloc(demo_scene(seed=1))
print("\n".join(report_lines(res)))
```

## The idea

A radar that turns at a steady rate sweeps its beam past one receiver, then
the next. The delay between the two passages, as a fraction of the rotation
period, is the angle the two receivers subtend at the radar:

```
angle = 2 pi x (passage at receiver B - passage at receiver A) / rotation period
```

Every point that sees two fixed points under the same angle lies on a circular
arc through both (the inscribed-angle theorem). One delay therefore puts the
radar on an arc through the two receivers. The model in
`geoloc.observables.ScanAngle` is that angle, measured in the direction the
antenna turns in the radar's own horizontal plane, plus a small term for the
pulses' different travel times to the two receivers.

A second curve completes the fix:

| Receivers | Second curve | Timing needed |
|---|---|---|
| 2 | the TDOA hyperbola of pulses both receivers saw | nanoseconds, as for any TDOA |
| 3 | a second arc, from the third receiver | ten microseconds |
| 3, with TDOA too | two arcs and two hyperbolas | nanoseconds; redundancy resolves the sense of rotation |

Three receivers with scan timing alone is the surveyor's three-point resection
problem with the radar as the unknown station. It has the same weak spot: the
fix degrades when the radar lies on the circle through the three receivers.
The accuracy map in the three-receiver figure shows that circle.

![Scan-timing geolocation with three receivers and no TDOA](esm/scanloc3.png)

The idea of combining rotation phase with TDOA for two receivers comes from one
paragraph in Høye and Opland's PDW simulator report (section 5.1), which gives
no equations. The measurement model, the estimator and the error analysis here
are written from the geometry.

## The demo scene

Two receivers 10 km apart watch three generic rotating radars 23 to 43 km away
for 20 s. Pulse amplitude is measured to 1 dB and arrival time to 30 ns for
strong pulses (worse for weak ones); each receiver's clock is off by about
10 ns; there are 200 false alarms per second. Each receiver sees about 70,000
pulses. The receivers saturate 50 dB above their sensitivity, which clips the
top of the main beam of the two nearer radars.

`ew-toolbox scan-locate` (seed 1):

| Radar | Turns seen | Scan angle | Pulses in the TDOA | Error | 95 % ellipse |
|---|---|---|---|---|---|
| A: 9.410 GHz, 2.5 s turn, 26 km | 8 | 339.367° ± 0.015° | 20,001 | 2.6 m | 48.6 × 28.4 m |
| B: 9.375 GHz, 2.0 s turn, 23 km | 10 | 340.024° ± 0.010° | 33,328 | 3.9 m | 42.1 × 19.8 m |
| C: 3.050 GHz, 4.0 s turn, 43 km | 5 | 348.183° ± 0.023° | 13,329 | 54.0 m | 207.1 × 51.1 m |

Ellipse sizes are semi-axes. This seed's errors are on the lucky side; the next
section gives the spread.

## How accurate

Over 100 seeds (300 fixes each):

| | Two receivers, scan + TDOA | Three receivers, scan only | Three receivers, scan only, 10 µs clocks |
|---|---|---|---|
| Fixes | 300 of 300 | 300 of 300 | 300 of 300 |
| Truth inside the 95 % ellipse | 94.7 % | 97.7 % | 98.0 % |
| A (26 km): median error, 90th percentile | 18 m, 42 m | 14 m, 33 m | 15 m, 32 m |
| B (23 km) | 13 m, 25 m | 9 m, 14 m | 9 m, 16 m |
| C (43 km) | 69 m, 175 m | 74 m, 131 m | 75 m, 130 m |

The three-receiver ellipses are a little conservative: when the passage times
scatter more than their error bars predict the covariance is scaled up, and it
is never scaled down.

Where the accuracy comes from. A main-beam passage is timed by fitting a
parabola in dB to the pulse amplitudes. For a beam with −3 dB dwell `t3`,
amplitude noise `sigma` dB and `N` pulses in the fit down to 9 dB below the
peak, the centre is good to

```
sigma_t = sigma x t3 / (12 sqrt(N))
```

For radar A (1.8° beam, 2.5 s turn, 1 ms PRI, 1 dB noise) that is 0.22 ms per
passage. Measured over 160 turns: 0.24 ms for a Gaussian beam, 0.23 ms for a
cosine-tapered aperture and 0.26 ms for a uniform one. 0.22 ms of a 2.5 s turn
is 0.03°; the difference of two receivers over 8 turns is 0.016°, which is the
error bar in the table. At 26 km from a 10 km baseline, 0.016° is about 20 m of
range.

## What limits it

**Rotation that is not steady.** This is the important one. If the rate varies
once per turn (wind on the antenna), the pointing runs ahead of and behind a
steady rotation, the same way on every turn. Averaging turns does not remove
it, and with two receivers nothing in the data shows it. Two receivers, 40
seeds:

| Rate ripple | Truth inside 95 % ellipse | Median error | With `assumed_ripple` set to match: inside, ellipse major semi-axis |
|---|---|---|---|
| none | 94 % | 21 m | |
| 0.1 % | 86 % | 31 m | 93 %, 71 m |
| 0.3 % | 39 % | 63 m | 95 %, 148 m |
| 1 % | 32 % | 135 m | 95 %, 459 m |

`assumed_ripple` adds the covariance of a ripple of that size and unknown
phase, so the ellipse stays honest at the price of its size. Rate changes that
are not locked to the rotation do show up, as scatter in the passage times, and
widen the ellipse on their own.

**Clocks.** A clock offset moves a passage time as well as a pulse time, but a
passage is only timed to a fraction of a millisecond in the first place.

| Clock offset per receiver | Two receivers, scan + TDOA: median error | Three receivers, scan only: median error |
|---|---|---|
| 10 ns | 20 m | 15 m |
| 100 ns | 101 m | |
| 1 µs | 0.9 km | |
| 10 µs | no useful fix | 16 m |
| 100 µs | | 34 m |
| 1 ms | | 205 m |

**Sidelobes, for the TDOA.** The two receivers are never in the main beam
together, so a pulse seen by both is in a sidelobe at one of them. At the demo
level the main beams are 47 to 54 dB above the receivers' sensitivity and
nearly every sidelobe pulse is detected. 20 dB weaker, only radar B (the one
with the highest sidelobes) still gives a two-receiver fix; 30 dB weaker, none
does. Three receivers with scan timing alone still locate all three radars
40 dB down, to the same accuracy, because they only need the main beam.

**Sense of rotation.** The arc lies on one side of the baseline for a clockwise
antenna and on the mirror side for an anticlockwise one. With two receivers, or
three without TDOA, there are as many measurements as unknowns and both answers
fit exactly. `clockwise=None` solves both and marks the result unresolved (in
120 of 120 fixes in each case). Three receivers with TDOA have two measurements
to spare, and the wrong sense is rejected in 120 of 120.

**Saturation.** A clipped beam is timed from its two skirts: the pulses just
outside the clipped run, fitted with two symmetric models. With the top 6 dB
clipped the timing is as good as unclipped (0.18 to 0.21 ms) and at least 70 %
of passages are still timed for all three antenna patterns. Beyond that the
skirts hold too few pulses and more and more passages are dropped (dropped, not
mistimed); with 9 dB clipped a uniform aperture gives almost none.

**Dwell.** Two passages at each receiver are the minimum. With a 6 s dwell
16 % of the fixes are missing (radar C turns once in 4 s); from 10 s every
radar is located in every run. Median error over the three radars: 28 m at
10 s, 21 m at 20 s, 15 m at 40 s.

**Motion.** The fix is the emitter's mean position over the dwell. With radar C
moving at 8 m/s (160 m during the dwell), 95 % of its ellipses still contain
its mid-dwell position; its median error against that position is 80 m,
against about 70 m when it stands still.

## The simulator behind it

Scan timing needs pulse amplitudes that depend on geometry, so the pulse
simulator gained several options. All are off by default, and every existing
scene in the toolbox produces bit-identical pulses (13 scene hashes compared
before and after).

| Option | Where | What it models |
|---|---|---|
| `pattern="sinc"` or `"cosine"` | `Emitter` | an aperture pattern with real sidelobes (first sidelobes 13.3 dB or 23.0 dB down) and nulls, on top of the original Gaussian beam |
| `scan_clockwise`, `scan_ripple` | `Emitter` | sense of rotation; a once-per-turn variation of the rotation rate |
| `detect_width_db` | `Receiver` | detection probability that rises smoothly through the sensitivity level |
| `saturation_db` | `Receiver` | measured amplitudes clipped at a ceiling |
| `toa_knee_db` | `Receiver` | arrival-time noise that grows as pulses get weaker |
| `ScanScene` | `esm.scanloc` | emitters and receivers with positions and velocities: range loss, and each receiver sees the beam when it points at that receiver |

Høye and Opland's simulator has the same ingredients (range loss, a lobe
pattern, amplitude-dependent detection, saturation, moving platforms, a varying
rotation period); the code here is independent.

## Limits of the model

- Flat terrain, no multipath, no elevation pattern. The antenna pattern is
  symmetric about its boresight, which is what makes the beam centre the
  centre of the burst.
- Pulses are sorted by frequency and pulse width only. Two radars that share
  both need bearing or PRI to separate (see [`deinterleaving.md`](deinterleaving.md)).
- The TDOA step assumes the PRI is longer than twice the delay across the
  baseline, so each pulse has one partner. Shorter PRIs need the ambiguity
  handling of the full chain ([`esm_chain.md`](esm_chain.md)).
- Everything is synthetic. It has not been run on recorded data.

## References

- G. Høye and E. J. Opland, "Pulse Descriptor Word (PDW) simulator – Version 1.0," FFI-rapport 2013/00048, Norwegian Defence Research Establishment, 2013.
- M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001 (aperture patterns).
- R. G. Wiley, *ELINT: The Interception and Analysis of Radar Signals*, Artech House, 2006 (scan analysis).
- D. J. Torrieri, "Statistical theory of passive location systems," *IEEE Trans. AES*, 20(2), 1984.
