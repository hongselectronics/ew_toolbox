# Staggered emitters on one frequency: sparse frames

`ew-toolbox stagger-dsr` (`ew_toolbox/deinterleave/sparse.py`) separates emitters that share frequency and pulse
width, so only their times of arrival tell them apart, when they use staggered PRIs: each emitter repeats a fixed
cycle of intervals. That defeats methods built on the gaps between neighbouring pulses, because one emitter's gaps
are several values and misses and false pulses scramble them. What a staggered emitter keeps is its frame, the sum
of its cycle, after which everything repeats. This follows Feng et al. (2026).

![Autocovariance and its sparse fit, the coefficients, each emitter folded on its frame, and recovery against
misses](deinterleave_stagger/overview.png)

```bash
ew-toolbox stagger-dsr                          # three staggered emitters, 10 % missed, 10 % false pulses
ew-toolbox stagger-dsr --sweep --trials 10      # and the comparison against SDIF and the PRI transform
ew-toolbox stagger-dsr --input pulses.csv --frame-us 100,1000
```

## How

1. The pulse times become a uniformly sampled impulse train; each pulse is split between its two nearest samples
   so it keeps its mass and its mean time.
2. The train's autocovariance has a comb of peaks at the multiples of every emitter's frame (left panel).
3. A dictionary holds one such comb per candidate frame, each peak spread over neighbouring lags the way the
   two-sample split spreads it, zero-mean, tapered for the shorter overlap at long lags. The autocovariance is
   then a sparse sum of a few columns: a non-negative LASSO, solved by FISTA with the penalty lowered step by step,
   picks them (second panel).
4. Strong groups of coefficients are candidate frames. Whole multiples of a stronger frame are dropped, and a frame
   whose pulses fit a submultiple of it just as well becomes that submultiple.
5. Each pulse is scored against each frame: of the times one to three frames before and after it that fall inside
   the record, the share with a pulse there. It goes to the shortest frame it fits about as well as its best, if it
   fits well enough; false pulses fit none. An emitter must keep at least 0.6 pulses per frame.
6. Each emitter's frame is refined to the value that folds its pulses most tightly, and the folded pulses give its
   cycle (third panel: each horizontal line is one interval's place in the cycle).

No training and no knowledge of the patterns; only a coarse range for the frames (`--frame-us`, default 100 to
1000 us).

## How well

On random scenes of three staggered emitters (cycles of 2 to 6 intervals of 40 to 160 us, frames 150 to 800 us,
60 ms of pulses, 0.1 us timing jitter, 10 % false pulses), 97 % of emitters are recovered (F1 at least 0.8) with
no pulses missed or 10 % missed, 93 % at 20 % and 83 % at 30 %. Frames come out within a few nanoseconds and
each cycle's intervals within 0.06 us. The toolbox's SDIF and PRI transform, on the same pulses without a presort,
recover none of them in these scenes (they do recover one or two clean staggered emitters). In 16 test scenes,
2 of 48 emitters were missed and 2 extra emitters reported, where a spurious shorter frame took pulses from a real
one.

## Limits

The model is a periodic stagger: a fixed cycle repeated. Jittered or sliding PRIs, and emitters whose frames are
whole multiples of one another, are outside it. The peak-spreading kernel is computed numerically from the
two-sample split, not in the paper's closed form, and pulses are assigned by their best score, not by the paper's
chain tracking.

## Reference

K. Feng, M. Wang, X. Yu, Y. Huang, W. Yi and L. Kong, "TOA-based fine deinterleaving of periodic staggered PRI
sequences via dictionary sparse representation," *IEEE Trans. Aerospace and Electronic Systems*, 62, 2026.
