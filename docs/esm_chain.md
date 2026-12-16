# ESM chain: from interleaved pulses to emitter positions

`ew_toolbox.esm` joins the two halves of the toolbox. Several receivers each
hear every emitter as one interleaved pulse stream. The chain deinterleaves
each stream, works out which pulse trains are the same emitter, turns pulse
arrival times into TDOAs and solves for a position with an error ellipse.

```
per receiver    deinterleave the stream into pulse trains            (deinterleave/)
across sites    match the trains that belong to the same emitter     (PRI, frequency, pulse width)
per site pair   pair up pulses, average their time differences       -> one TDOA
per emitter     solve the TDOAs for a position and a 95 % ellipse    (geoloc/)
```

![ESM chain](esm/chain.png)

Rotating radars can also be located from the moment their beams sweep past each
receiver, with two receivers or without nanosecond timing: see
[`scan_geolocation.md`](scan_geolocation.md).

## Quick start

```bash
ew-toolbox esm-chain                      # demo scene, prints the table below, saves the figure
ew-toolbox esm-chain --sigma-clock-ns 0   # perfect clocks: ellipses shrink to about a metre inside the array
ew-toolbox esm-chain --calibrate          # measure the clock offsets with a beacon at a known position
```

```python
from ew_toolbox.esm import demo_scene, run_chain, report_lines
res = run_chain(demo_scene(seed=7))
print("\n".join(report_lines(res)))
```

## The demo scene

Four receivers about 20 km apart see four generic emitters for 100 ms. Each
pulse's time of arrival (TOA) is measured to 30 ns, 5 % of pulses are missed,
there are 500 false alarms per second, and each receiver's clock is off by
about 10 ns. Every receiver sees about 1,500 pulses.

| Emitter | PRI | Receivers | Pulse pairs | Ambiguity | Error | 95 % ellipse |
|---|---|---|---|---|---|---|
| constant 1 ms (inside the array) | 1000.0 µs | 4 | 87 | none | 1.9 m | 6.3 × 5.2 m |
| 3-position stagger (outside) | 2470.0 µs frame | 4 | 110 | none | 84.7 m | 221 × 12 m |
| high PRF 90 µs (inside) | 90.0 µs | 4 | 991 | 2 candidates, resolved | 2.2 m | 8.3 × 4.8 m |
| 5 % jitter (far outside) | 499.4 µs | 4 | 180 | none | 62.5 m | 171 × 14 m |

Every true position is inside its ellipse. The whole chain takes about 0.3 s.

## What happens in the middle

**Matching trains across receivers.** Each receiver deinterleaves on its own
(SDIF with presort by default). Trains are then grouped when their frequency,
pulse width and PRI agree. A group needs at least three receivers for a fix.

**From pulse times to a TDOA.** For two trains of the same emitter, take every
arrival-time difference that the baseline allows (a signal cannot arrive more
than baseline / c apart). The differences pile up at the true TDOA. Averaging
the N pairs in the pile gives a TDOA good to √2 σ_TOA / √N.

**Averaging stops at the clocks.** TOA noise is different for every pulse, so
it averages down. A clock offset is the same for every pulse, so it does not.
The covariance used for the fix carries both:

    Var_i  = 2 σ² / n_i + 2 σ_c²
    Cov_ij = σ² n_ij / (n_i n_j) + σ_c²

Here n_ij counts the reference-receiver pulses that both pairs used. The
bottom-right panel shows the result: with 30 ns of TOA noise, the ellipse
shrinks as 1/√N for the first ten pulses or so, then flattens at the 10 ns
clock floor.

**PRI ambiguity.** If the PRI is shorter than twice the delay across a
baseline, a pulse at one site can be paired with two different pulses at the
other. The differences then make several piles, one PRI apart (top-right
panel: 90 µs PRI against a 61 µs baseline delay). The chain tries every
combination of candidates. With four receivers there is one more TDOA than
unknowns, and the wrong combinations are rejected because their hyperbolas do
not meet at a point: in the demo the wrong candidate has a χ² of 1.9 × 10⁷
against 0.04 for the right one. With only three
receivers nothing is left over to decide, and the fix is flagged as
unresolved.

## Is the ellipse honest?

Over 150 random scenes (600 fixes, using true pulse labels to isolate the
geolocation step):

- **95.3 % of the ellipses contain the true position**, and the mean χ² is
  1.09 against an expected 1.0.
- If the solver is told the clocks are perfect, coverage drops to about 12 %:
  the ellipses are far too small.

End to end, with real deinterleaving, 25 scenes gave 100 of 100 emitters
located, every ambiguity resolved, and 94 % coverage.

## Calibration emitter: removing the clock floor

```bash
ew-toolbox esm-chain --calibrate                # adds a beacon at a known position; every fix before and after
ew-toolbox esm-chain --calibrate --survey-m 2   # the beacon's position is only known to 2 m
```

![Calibration emitter](esm/calibration.png)

A receiver's clock offset is the same for every pulse, so averaging never
removes it. An emitter at a known position does. Its TDOAs can be predicted,
and what is left after subtracting the prediction is the difference between
two clock offsets. This is the two-stage use of calibration emitters in
O'Donoughue (2022), section 6.3: estimate the measurement biases first, then
locate the targets with them.

1. **Find the calibration emitter** among the deinterleaved, associated
   trains by its known frequency, pulse width and PRI.
2. **Measure the offsets.** Residual = measured TDOA − predicted TDOA,
   averaged over its pulse pairs. A timing offset enters a TDOA linearly, so
   this is one weighted least-squares step with no iteration. The result is
   combined with what was assumed before (independent clocks, 10 ns each).
3. **Locate everything else** with the offsets subtracted. The covariance
   drops the clock term and carries the calibration's own uncertainty instead.

The demo adds a beacon with a 250 µs PRI at (4, 9) km. In 100 ms it supplies
367 pulse pairs per baseline, which measures each offset to 2.2 ns.

| Emitter | Ellipse, clocks unknown | Ellipse, calibrated | Error before | Error after |
|---|---|---|---|---|
| constant 1 ms | 6.3 × 5.2 m | 2.1 × 1.7 m | 1.1 m | 1.1 m |
| 3-position stagger | 221.8 × 12.2 m | 71.0 × 3.9 m | 66.5 m | 17.0 m |
| high PRF 90 µs | 8.3 × 4.8 m | 1.5 × 0.9 m | 2.1 m | 1.0 m |
| 5% jitter | 170.9 × 14.2 m | 46.3 × 3.8 m | 65.8 m | 7.9 m |

In this run the high-PRF emitter's true position lies just outside its
calibrated ellipse. About one fix in twenty should, so the statistics below
are the real test.

**Is it still honest?** Over 200 random scenes (800 fixes, true pulse labels):

- **95.4 % of the calibrated ellipses contain the truth**, with a mean χ² of
  0.95 against an expected 1.0.
- **Median error** falls from 2.9 m to 0.9 m and from 3.5 m to 0.6 m for the
  two emitters inside the array, and from 63.5 m to 20.5 m and from 50.3 m to
  12.1 m for the two outside.
- **The stated offset accuracy is right.** Offset errors divided by their
  stated σ have a mean of 0.02 and a standard deviation of 0.98.
- **End to end**, with real deinterleaving, 25 scenes: the beacon was found
  every time, and all 100 targets were located inside their ellipses.

**What decides how much it helps.**

- **Pulses from the calibration emitter.** The offset error is σ_TOA √(2/N)
  for N pulse pairs. That equals the uncertainty of an uncalibrated offset
  (14.1 ns, the difference of two 10 ns clocks) at N = (σ_TOA/σ_clock)² = 9.
  Because the earlier assumption is kept in the estimate, a weak calibration
  emitter cannot make a fix worse.

  | Beacon PRI | Pulse pairs | Offset known to | Ellipse of "constant 1 ms" |
  |---|---|---|---|
  | none | 0 | 14.1 ns | 6.3 m |
  | 10 ms | 9 | 10.0 ns | 4.6 m |
  | 2 ms | 46 | 5.6 ns | 3.0 m |
  | 250 µs | 367 | 2.2 ns | 2.1 m |

- **Dwell time** (bottom right panel). Uncalibrated, the ellipse stops near
  6 m however long the dwell. Calibrated, it is 2.0 m at 0.1 s, 0.63 m at 1 s
  and 0.20 m at 10 s, close to the perfect-clock values of 1.8, 0.57 and
  0.18 m. This holds only while the offsets stay put for the whole dwell.
- **How well the calibration emitter's position is known.** An error there
  shifts every predicted TDOA. With that error in the covariance
  (`--survey-m`) the ellipses grow and stay honest. Left out, they fail
  (120 scenes, 480 fixes per row):

  | Survey error (1σ per axis) | Coverage, error in the covariance | Coverage, error ignored | Ellipse of "constant 1 ms" |
  |---|---|---|---|
  | 0.5 m | 95 % | 79 % | 2.5 m |
  | 2 m | 94 % | 19 % | 4.6 m |
  | 5 m | 92 % | 2.5 % | 5.8 m |

  At 5 m the calibrated ellipse is almost back to the uncalibrated 6.3 m: a
  poorly surveyed beacon is worth little.
- **Which receivers it reaches.** A receiver that does not hear the
  calibration emitter stays nearly as uncertain as before (11.6 ns against
  14.1 ns), and the fixes that need it improve less: the stagger emitter's
  ellipse is 126 m, between the calibrated 71 m and the uncalibrated 222 m.

**What this model leaves out.** The offsets here are pure clock errors, the
same in every direction, so it does not matter where the calibration emitter
sits. Real biases such as multipath and receiver position errors depend on
direction, and a calibration emitter far from the target corrects those less
well. Receiver position errors, the second stage in the book, are not
modelled.

## Limitations

- **Synthetic and generic.** Receiver positions are exact, and emitter height
  is known.
- **Stationary emitters and receivers** over the 100 ms collection.
- **Clock offsets are constant** during the collection and Gaussian across
  receivers. Real offsets drift.
- **Association uses PRI, frequency and pulse width only.** Two identical
  radars at different places would be matched arbitrarily; pulse-pattern
  correlation would be the next step.
- **Frequency-agile and sliding-PRI emitters** are limited by the batch
  deinterleaver, as described in [`deinterleaving.md`](deinterleaving.md).

## References

- N. A. O'Donoughue, *Practical Geolocation for Electronic Warfare Using MATLAB*, Artech House, 2022. Chapter 6 covers sensor uncertainties and calibration emitters.
- N. A. O'Donoughue, *Emitter Detection and Geolocation for Electronic Warfare*, Artech House, 2019.
