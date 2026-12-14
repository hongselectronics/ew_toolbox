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

## Quick start

```bash
ew-toolbox esm-chain                      # demo scene, prints the table below, saves the figure
ew-toolbox esm-chain --sigma-clock-ns 0   # perfect clocks: ellipses shrink to about a metre inside the array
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
