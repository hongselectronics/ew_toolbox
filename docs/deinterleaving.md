# Radar pulse deinterleaving testbed: methods and results

This document describes what the testbed models, how the reference algorithms
are implemented (including where they depart from the published versions), and
what the current benchmark shows.

All emitters are generic, textbook-style parameter sets, and all methods come
from the open literature. Results are on synthetic data only.

## 1. Problem

An ESM receiver outputs one pulse descriptor word (PDW) per detected pulse:
time of arrival (TOA), carrier frequency, pulse width (PW) and amplitude. With
several radars in view, their pulses arrive interleaved. Deinterleaving
recovers:

- which pulses belong together, and
- each group's pulse repetition interval (PRI) pattern.

These two outputs feed emitter identification and everything downstream.

## 2. Synthetic environment (`scenario.py`)

**PRI types**

| Type | Definition |
|---|---|
| constant | fixed PRI |
| jitter | PRI × (1 + U(−j, j)), drawn independently per pulse |
| stagger | fixed sequence of k sub-intervals; the frame period is their sum |
| dwell_switch | each PRI in a list is held for N pulses |
| sliding | sawtooth ramp between PRI_min and PRI_max over N pulses |

**Per-emitter options**

- fixed or frequency-agile carrier
- pulse width
- received amplitude
- optional circular-scan modulation (Gaussian main lobe with a sidelobe floor)

**Receiver impairments**

- Gaussian TOA noise (50 ns), frequency noise (1 MHz), PW noise (2 %) and
  amplitude noise (1 dB)
- independent missed pulses
- Poisson spurious pulses spread uniformly over the band
- sensitivity threshold
- optional pulse-overlap blanking (dead time)

**Reproducibility.** A scenario plus its seed fully determines the PDW stream.
`random_scenario()` draws PRIs log-uniformly between 100 µs and 1.5 ms, and
rejects draws within 3 % of each other or of an integer multiple of each other,
so the ground truth is always well posed.

## 3. Algorithms (`algorithms.py`)

Each method only *proposes* candidate PRIs. A shared **sequence search** then
assigns pulses: it walks forward from a start pulse at the candidate PRI, takes
the closest pulse within tolerance, and skips up to four consecutive missed
pulses. A train is accepted with at least 6 pulses and at least 55 % coverage
over its span. Extracted pulses are removed and the method runs again on the
residual. Trains that share a PRI and an RF/PW signature are merged; when they
ran at the same time, the merged train is reported as a stagger.

| Method | Candidate PRIs from | Reference |
|---|---|---|
| CDIF | cumulative difference histogram over levels 1…c. A level-1 candidate is confirmed only if the histogram at 2× its PRI also exceeds the threshold | Mardia 1989 |
| SDIF | level-c difference histogram alone, with threshold x(E − c)·e^(−τ/kN); smallest PRI first | Milojević & Popović 1992 |
| PRI transform | magnitude of Σ exp(2πi·tₙ/(tₙ − tₘ)) over pulse pairs, which cancels sub-harmonics; three-part threshold (α·C, β·T/τ, γ·noise) | Nishiguchi & Kobayashi 2000 |
| presort (optional) | gap clustering on frequency (15 MHz) then on log PW (25 %), before any of the above. A `density` mode splits at sparse histogram bins instead, so a few overlap-corrupted pulses can't bridge two emitters; the IQ pipeline uses it | standard ESM practice |

### 3.1 Departures from the published algorithms

These were added because the plain implementations failed in specific, repeatable
ways on the generator's scenes or on the IQ loopback path. Each one has a
regression test.

1. **Integrated histograms.** Each histogram value is the count within ±3 % of
   that PRI rather than in one fine bin. Without this, a jittered PRI spreads
   over dozens of bins and never crosses the threshold.
2. **Non-maximum suppression** when picking peaks. One broad peak otherwise
   produced several near-duplicate candidates. Those used up the per-level
   candidate budget before the true stagger frame was ever tried.
3. **Tolerance ladder.** The sequence search tries ±0.4 %, then ±2 %, then
   ±7 % of the PRI. A looser step is kept only if it captures at least 15 %
   more pulses. A single loose window let random pulses form false trains
   around stable PRIs; a single tight window cannot follow jitter.
4. **Randomness test for loose-tolerance trains.** At ±7 %, partial sums of a
   stagger (for example 561/594 µs alternating) look like one jittered train.
   A train accepted at a loose step must be at least 16 pulses long, and its
   timing residuals must pass two checks:
   - no autocorrelation above 0.6 at lags 1 to 4
   - no collapse onto a few discrete values (top-4 bins of 0.25 µs holding at
     most 60 % of residuals)

   Stagger residuals fail both checks; uniform jitter passes. The second check
   still works when missed pulses break the periodic pattern.
5. **Collapse of uniform pseudo-staggers.** If a candidate is an integer
   multiple of the true PRI, sequence search returns n interleaved sub-trains.
   When the merged positions are evenly spaced with random residuals, the
   result is reported as one periodic train at frame/n.
6. **Step-pattern test for gappy trains.** A chain with missed pulses
   (coverage ≤ 90 %) is accepted only if its "single-step or not" sequence
   shows no autocorrelation (lags 1–3, limit max(0.5, 2.5/√n)), and only if it
   has at least 8 steps so the test means something. Following a stagger at
   one of its sub-intervals can produce chains that alternate 1- and 2-step
   gaps (302 µs, then 354 + 252 = 2 × 302 µs). Real missed pulses don't repeat
   like that.
7. **Harmonic merge.** Concurrent trains with the same RF/PW signature whose
   PRIs are 2–4× each other are merged into one emitter. Some 4-position
   staggers have nearly equal pairwise sums (101.7 + 130.6 ≈ 144.8 + 87.1 ≈
   232 µs), so half their pulses form a genuinely periodic train at frame/2.
   The merged train keeps the frame if the longer train is a stagger,
   otherwise the shorter PRI.
8. **Segmented PRI transform** (`prit_segment_s = 0.02`). Over a 0.1–0.2 s
   record, tₙ/τ reaches thousands of cycles, so ordinary 50 ns TOA noise
   scrambles the phase of high-PRF trains. The phase reference restarts every
   20 ms, and segment magnitudes are summed non-coherently. Set
   `prit_segment_s=None` for the original transform.

Default thresholds (`hist_x=0.12`, `hist_k=0.3`, `prit_alpha=0.35`,
`prit_beta=0.15`, `prit_gamma=4`) were set empirically on this generator. They
are all fields of `DeinterleaveConfig`.

## 4. Metrics (`metrics.py`)

- **Emitter recovery**: the fraction of true emitters matched, one-to-one and
  greedily, by a predicted cluster with pulse-level F1 ≥ 0.8.
- **Pulse accuracy**: the fraction of real (non-spurious) pulses that land in
  the cluster matched to their own emitter. Unlike ARI, it stays meaningful
  for a single emitter.
- **ARI**: the adjusted Rand index over all pulses. Spurious and unassigned
  pulses count as singletons, so leaving everything unassigned scores zero,
  not perfect.
- **False clusters**: predicted clusters matched to no emitter.
- **PRI error**: median relative error of the reported PRI, for recovered
  emitters that have a single nominal PRI. For a stagger, that is the frame
  period.

## 5. Benchmark (`benchmark.py`)

**Baseline scene**

- 4 emitters, each randomly constant, jittered (±5 %) or staggered (2–4
  positions)
- 0.1 s record
- 5 % missed pulses
- default receiver noise

**Sweeps.** Each sweep varies one axis:

| Sweep | Values |
|---|---|
| number of emitters | 1–10 |
| missed-pulse probability | 0–0.3 |
| PRI jitter, with every emitter jittered | 0–12 % |
| spurious pulse rate | 0–10 000 /s |

**Runs.** There are 10 random scenes per point and 6 algorithm configurations
(3 methods × presort on/off), for 1 260 runs in total. Seeds are fixed, so a
rerun reproduces the CSVs exactly. Reproduce with:

```bash
ew-toolbox benchmark --trials 10 --out-dir docs/benchmark
```

The full run takes 10–15 minutes on one CPU core.

### 5.1 Results

![Emitters](benchmark/n_emitters.png)
![Missed pulses](benchmark/miss_prob.png)
![Jitter](benchmark/jitter.png)
![Spurious pulses](benchmark/spurious_rate.png)

**Emitter recovery** (mean over 10 scenes):

| | 1 emitter | 4 | 10 | 30 % missed | 10 k spurious/s |
|---|---|---|---|---|---|
| CDIF | 1.00 | 0.68 | 0.01 | 0.50 | 0.03 |
| SDIF | 1.00 | 0.70 | 0.02 | 0.45 | 0.13 |
| PRI transform | 0.70 | 0.58 | 0.06 | 0.13 | 0.10 |
| CDIF + presort | 1.00 | 1.00 | 0.98 | 0.98 | 1.00 |
| SDIF + presort | 1.00 | 1.00 | 0.99 | 0.98 | 1.00 |
| PRI transform + presort | 0.70 | 0.80 | 0.63 | 0.58 | 0.58 |

### 5.2 Observations

1. **Presorting matters more than the choice of TOA algorithm.** Without
   presort, every method degrades steeply past about four emitters: recovery
   falls to 5–15 % at six, with 7–18 false clusters per scene. With presort,
   CDIF and SDIF stay at ≥ 98 % recovery and ≥ 96 % pulse accuracy up to ten
   emitters, with under one false cluster per scene.
2. **Spurious pulses are absorbed by presorting.** Spurious pulses scattered
   across 2–18 GHz rarely share a frequency/PW cell with a real emitter: with
   presort there are no false clusters even at 10 000 spurious pulses/s.
   Without presort, CDIF builds up to 42 false clusters per scene.
3. **Missed pulses are handled gracefully.** With presort, recovery is 98 % at
   a 30 % miss rate. Pulse accuracy falls from 1.00 to 0.95, and PRI error
   stays below 0.1 %.
4. **The jitter cliff comes from the tolerance setting, not the method.**
   Recovery is flat up to ±5 % jitter, then falls to 83 % at ±8 % and 55 % at
   ±12 %, past the ±7 % top step of the tolerance ladder. Widening the ladder
   extends the range, at the cost of more false trains in dense scenes.
5. **The PRI transform has a structural blind spot for staggers.** Each stagger
   position has its own phase, so the positions partly cancel at the frame
   period, and roughly 30 % of baseline emitters (the staggered ones) are
   never found. On constant and jittered emitters with presort it matches
   CDIF/SDIF (1.00 recovery up to ±5 % jitter) and is the fastest method
   (≤ 0.3 s per scene).
6. **CDIF vs SDIF.** With presort they are nearly identical everywhere. Without
   presort, CDIF's cumulative histogram builds more false clusters in dense
   scenes (44 against 18 at ten emitters) and runs about 10× slower (10 s
   against 1 s).
7. **Runtime.** With presort, a 10-emitter, 0.1 s scene takes under 0.8 s with
   SDIF and under 2 s with CDIF, in pure Python/NumPy.

### 5.3 Limitations and next steps

- **Synthetic only.** The generator and the algorithm thresholds were developed
  together, so absolute numbers are optimistic. The relative comparisons and
  failure modes are the useful output.
- **Untested emitter types.** Dwell-and-switch and sliding PRIs are generated
  but not in the sweeps. None of the reference methods models them, and
  `examples/mixed_scene.json` shows them fragmenting. That makes them a natural
  target for new methods. Section 7 reads both types correctly once a cluster
  on frequency and pulse width has isolated the emitter.
- **Agile and overlapping emitters.** Frequency-agile emitters defeat
  frequency presorting, and two emitters inside one presort cell must be
  separated on TOA alone. Both deserve their own sweeps.
- **IQ path.** PDWs can now come from waveforms instead of directly from the
  model: synthesized IQ, a simulated link or a cabled SDR loopback, then a
  pulse detector. See [`iq_loopback.md`](iq_loopback.md). Its default
  detector is a single wideband channel, so overlapping pulses merge;
  `--channels 8` selects a channelized detector that separates them.
- **Planned additions:**
  - the improved PRI transform with time-origin shifts for jitter
  - learned deinterleavers (clustering, sequence models) scored on the same
    harness

## 6. Streaming deinterleaving (`streaming.py`)

The methods above are **batch**: collect every pulse, then analyse. A real-time
receiver cannot wait. Pulses arrive continuously, emitters come and go,
platforms move, and an answer is needed within milliseconds.
`streaming.py` is the online counterpart. It adds one measurement the batch
methods ignore: **angle of arrival** (AOA).

```
PDW stream  -> gate against live clusters (frequency, pulse width, predicted bearing)
            -> update the winner's running statistics and its bearing tracker
            -> or start a new tentative cluster
every 10 ms -> decay weights, merge converged clusters, declare / age off
afterwards  -> check each cluster for a second emitter (by PRI, or Gaussian mixture + BIC)
```

```bash
ew-toolbox stream-deinterleave --compare --plot stream.png --trackers-plot trackers.png --gif stream.gif
ew-toolbox stream-deinterleave --in pdws.csv --split pri     # your own PDWs; an aoa_deg column is optional
```

**Scenario support.** `Emitter` gained `aoa_deg`, `aoa_rate_dps` (a moving
platform) and `on_s` (an on/off window), and `Receiver` gained
`aoa_noise_deg`. PDW CSVs carry an `aoa_deg` column when bearings exist.
Scenes without bearings generate exactly the same pulses as before.

### 6.1 Bearings live on a circle

The mean of 359° and 1° is 0°, not 180°. The tracker is a constant-velocity
Kalman filter on (sin θ, cos θ). Between pulses it **predicts** where the
bearing will be, and the gate is drawn around that prediction, so a cluster
follows a moving platform through north. Two simpler estimators are kept for
comparison.

![Bearing trackers](streaming/trackers.png)

One emitter moves at 15°/s through north, with 3° of bearing noise per pulse:

| Estimator | Every pulse (95th-percentile error) | 30 ms bursts every 0.5 s (error at burst start) |
|---|---|---|
| naive mean of degrees | 84° | 7.4° |
| circular mean (sin/cos) | 0.9° | 7.4° |
| Kalman on (sin, cos) | 0.4° | 0.3° |

- The **naive** mean swings across the whole compass at north.
- The **circular** mean survives the wrap. With a pulse every 0.4 ms it lags
  by under a degree.
- **Sparse pulses separate the two.** A scanning radar is seen in short
  bursts. Between bursts the bearing moves about 7°, and an average starts
  every burst that far behind (the staircase on the right). The Kalman
  filter knows the bearing rate and predicts across the gap.

### 6.2 The streaming clusterer

- **Gate.** Each pulse is compared with every live cluster using a normalized
  distance in frequency, log pulse width and bearing. It joins the closest
  cluster inside the gate, or starts a new one.
- **Running statistics** are exponentially weighted, so a cluster forgets old
  pulses and can drift.
- **Declare.** A cluster's weight grows by one per pulse and decays with a
  0.25 s time constant. It is declared an emitter at weight 12, so isolated
  false alarms never are.
- **Merge and age off.** Declared clusters that have converged are merged, and
  clusters silent for 0.3 s are closed and reported.

Greedy gating can let one cluster swallow two close emitters. Two checks
repair that afterwards:
- **`split_by_pri`** runs the batch deinterleaver inside each cluster. This is
  the classic two-stage ESM chain: cluster on monopulse parameters, then PRI
  analysis per cell.
- **`split_merged`** fits Gaussian mixtures with 1–3 components and splits
  when the Bayesian information criterion prefers more than one.

### 6.3 Result on a six-emitter scene

Two seconds, six generic emitters, 10 % missed pulses, 300 false alarms per
second (`demo_scenario`):

| Emitter | What it tests |
|---|---|
| E1, E2 | same frequency and pulse width; separable only by bearing or PRI |
| E3 | moving platform, bearing crosses north, ±5 % jittered PRI |
| E4 | on for only 0.6 s (appears, then ages off) |
| E5, E6 | close in everything: 3° and 8 MHz apart |

![Streaming result](streaming/stream.png)

![The same scene replayed: pulses arrive in time order, stay grey until their cluster is declared and then take its colour](streaming/stream.gif)

The animation (`--gif stream.gif`) replays the scene through the streaming
stage alone and shows what the deinterleaver holds every 25 ms. Each emitter
is declared within 30 ms of its first pulse, E3 is followed through north, E4
appears at 0.8 s and ages off after 1.4 s, and E5 and E6 share one cluster:
it is the PRI check afterwards that splits them.

| Method | ARI | Clusters | ARI after GMM/BIC | ARI after PRI split |
|---|---|---|---|---|
| stream, naive bearing | 0.597 | 8 | 0.618 | 0.683 |
| stream, circular bearing | 0.883 | 6 | 0.966 | 0.972 |
| stream, Kalman bearing | 0.867 | 5 | 0.991 | **1.000** |
| batch SDIF + presort (all pulses at once) | 1.000 | 6 | | |

- The naive bearing breaks E3 into three clusters. The main break is where
  it crosses north, at 0.67 s.
- Raw streaming with the Kalman tracker leaves E5 and E6 in one cluster
  (5 clusters). The PRI split separates them, and the result matches the
  batch method that sees all two seconds at once.
- **Latency is the point.** Every emitter is declared 9–29 ms after its first
  pulse, and E4's on and off times are reported to within a few ms. The
  per-intercept report also gives bearing, bearing rate (E3: 15.4°/s against
  15 true), PRI and PRI spread.
- It runs at about 70,000 pulses per second in pure Python.

**Limits.**
- The gate assumes Gaussian measurement noise with known sizes.
- Frequency-agile emitters fragment, as they do for presorting.
- The split checks run after the stream ends. A production system would run
  them periodically on live clusters.
- Without bearings (`aoa_mode="none"`), only frequency and pulse width
  separate emitters, and the PRI split does the rest.

## 7. Emitter analysis (`analysis.py`)

Deinterleaving says which pulses belong together. `analysis.py` says what the
emitter is doing: its PRI type, its antenna scan, and a one-line report.

```bash
ew-toolbox elint-report --plot signatures.png     # built-in scene with every PRI type
ew-toolbox elint-report --in pdws.csv             # your own PDWs
```

### 7.1 PRI type from the intervals

`classify_pri` takes one emitter's pulse times and looks at the intervals
between consecutive pulses.

![PRI signatures](elint/signatures.png)

| Type | What the intervals do | What is reported |
|---|---|---|
| constant | one sharp level | PRI from a least-squares line through the TOAs |
| jitter | one level with random spread, no memory | mean and ± fraction |
| stagger | a few levels, changing every pulse in a repeating pattern | the pattern and the frame period |
| dwell & switch | a few levels, each held for a run of pulses | the PRIs and the pulses per dwell |
| sliding | a smooth ramp that resets | the limits and the pulses per sweep |

- **Levels.** Stable types put the intervals on a few sharp levels (within
  0.3 %). A missed pulse makes an interval equal to the sum of two levels.
  Those are recognized and set aside, so a constant PRI with 15 % of its
  pulses missing is not mistaken for two PRIs.
- **Order decides between stagger and dwell & switch.** Both have several
  levels. A stagger changes level every pulse; dwell & switch holds one for a
  run.
- **Memory decides between sliding and jitter.** Neither has sharp levels. A
  sliding PRI changes a little every pulse; a jittered one jumps at random.
- **Constant PRIs are fitted across gaps.** The fit is tᵢ = t₀ + nᵢ·P, where
  nᵢ counts the missed pulses too. That gives the PRI to about 1 part in 10⁷
  from a few hundred pulses.

A stress test over 1,000 random single emitters (200 per type, 60–1,000
pulses, 0–15 % missed) named 997 correctly. The three misses had about 50
pulses and were reported as "irregular", not as a wrong type.
`tests/test_analysis.py` runs a smaller version.

Naming the type is easier than measuring every parameter. Dwell & switch was
named correctly in all 200 cases, but the complete set of PRIs and the dwell
length came out right in 84 %. A short train cannot show every PRI: in a
further 400 dwell & switch trials the parameters were right in 47 % of trains
holding less than one full cycle of dwells, 95 % with one to two cycles, and
all 237 with two or more.

### 7.2 Antenna scan

`analyze_scan` finds main-beam illuminations in amplitude against time. Each
is fitted with a parabola in dB (a Gaussian beam), which gives its centre and
−3 dB width through the amplitude noise. The scan period is the spacing of
the centres, and the beamwidth is illumination time / period × 360°. On the
scene above it reports 100.0 ms and 8.4° against a true 100 ms and 8°.

### 7.3 The emitter report

`emitter_report` runs the whole chain:

1. Cluster the stream on frequency, pulse width and bearing (section 6).
2. Classify each cluster.
3. If a cluster has no clear type, it probably holds several emitters, so run
   the batch PRI deinterleaver inside it and classify each train.

Clustering first is what makes dwell & switch and sliding emitters readable.
PRI-based deinterleavers break them up (section 5.3), but their pulses share
a frequency and a pulse width, so a cluster keeps them whole.

On the built-in scene (seven emitters, 5 % missed pulses, 200 false alarms
per second) every emitter is reported with the right type and parameters,
including two that share a frequency and pulse width and differ only in PRI:

```
  f GHz  PW us   AOA pulses PRI and scan
  3.100   1.00     -   1517 constant PRI 250.000 us (fit rms 50 ns); scan period 100.0 ms, illumination 2.34 ms, beamwidth about 8.4 deg
  5.400   2.00     -    756 jittered PRI 499.5 us +/-7.8%; steady (no scan modulation)
  6.200   2.00     -   1044 3-position stagger 300/360/420 us (frame 1080.0 us); steady (no scan modulation)
  8.800   0.80     -    718 dwell & switch: PRIs 400, 520, 650 us, about 24 pulses per dwell; steady (no scan modulation)
  9.600   0.50     -    585 sliding PRI 500 to 800 us, about 40 pulses per sweep; steady (no scan modulation)
 15.000   1.50     -    547 constant PRI 700.000 us (fit rms 48 ns); steady (no scan modulation)
 15.000   1.50     -    399 constant PRI 930.000 us (fit rms 50 ns); steady (no scan modulation)
```

**Limits.**
- The classifier needs a mostly pure train. Two emitters in one cluster are
  reported as "irregular" and handed to the PRI deinterleaver.
- A stagger element equal to the sum of two others, or a dwell PRI that is an
  exact multiple of another, is read as a missed pulse.
- A sliding PRI whose longest interval is more than about 1.8 times its
  shortest cannot be told from missed pulses.
- The scan analysis assumes a circular scan, and needs at least two
  illuminations for a period.
