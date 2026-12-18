# Wideband search receiver

`ew_toolbox.search` watches a wide slice of spectrum, notices when something
keys up, drops a narrowband channel onto it and demodulates it. It is the
front half of a signal-search system, in plain numpy.

```
wideband IQ    windowed FFTs, averaged over time            -> power spectrum per frame
per frame      noise floor from the data, threshold above it -> bins that hold energy
across frames  group bins into runs, track runs in time      -> events (start, stop, centre, width)
per event      lockouts, priority, a channel from the pool   -> leases
per lease      channelize, FM-demodulate, look for a tone    -> what it was
```

![Search receiver](search/search.png)

![The six seconds replayed: the spectrum fills in, a box opens on each signal as it is picked up, and the spectrum of the moment is drawn with its noise floor and threshold](search/search.gif)

## Quick start

```bash
ew-toolbox search-demo                                  # built-in scene, prints the table below
ew-toolbox search-demo --gif search.gif                 # ... and the animation above
ew-toolbox search-demo --channels 4                     # a bigger channel pool: nothing is denied
ew-toolbox search-demo --write-iq scene.cf32            # also save the scene as raw IQ
ew-toolbox search-demo --in scene.cf32 --fs 1e6 --lockout=-222:-218
```

```python
from ew_toolbox.search import demo_scene, run_search, report_lines, Lockout
x, fs, truth = demo_scene()
res = run_search(x, fs, lockouts=[Lockout(-222e3, -218e3, "discard")])
print("\n".join(report_lines(res, truth)))
```

## Your own recordings

```bash
ew-toolbox search-demo --in capture.cf32 --fs 2.4e6 --lockout=-2:2 --channels 4
ew-toolbox search-demo --in capture.sc16 --fmt sc16 --fs 8e6 --start 10 --seconds 3
```

- **Formats.** `--in` reads raw interleaved IQ: `cf32` (float32, GNU Radio's
  file format), `sc16` (int16, the default of UHD's `rx_samples_to_file`) or
  `cu8` (unsigned 8-bit, the RTL-SDR format). Give the sample rate with `--fs`.
- **Frequencies** are offsets from the recording's centre, in kHz. A lockout
  that starts with a minus sign needs the equals form shown above.
- **Any sample rate.** The FFT size follows the sample rate so the bins stay
  about 244 Hz apart (4096 points at 1 MS/s, 32768 at 8 MS/s). The channelizer
  sizes its blocks to fit its filter the same way.
- **The DC spike.** Most SDRs leave a carrier at the centre frequency. It shows
  up as an event that lasts the whole recording and takes a channel. The
  command points it out and suggests `--lockout=-2:2`.
- **Memory.** The whole averaged spectrum is held in memory, about 40 bytes per
  input sample. `--max-samples` (default 30 million, about 1.2 GB) limits how
  much is read. Use `--start` and `--seconds` to pick the part you want.

This path has been checked on simulated captures only: the demo scene at
2.4 and 8 MS/s, written as int16 at a low level, with a DC offset and a
receiver passband that rolls off 30 dB toward the band edges. At 2.4 MS/s the
same events and both tones come out. At 8 MS/s (a 2.5 s capture) the events
come out and the one tone that lasts long enough to read. The floor follows
the roll-off without false events. It has not been run on a real recording
yet.

## The demo scene

Six seconds at 1 MS/s with unit-power noise and four generic signals:

| Signal | Offset | On air | What it is |
|---|---|---|---|
| A | +150 kHz | 0.80–4.60 s | Narrowband FM voice with a 100.0 Hz CTCSS tone and a reverse burst |
| B | −220 kHz | always | Unmodulated carrier (a beacon) |
| C | −50 kHz | three bursts, 0.4–0.7 s each | 50 kBd QPSK data |
| D | +330 kHz | 2.00–5.50 s | Weak FM voice with a 131.8 Hz tone, under Rayleigh fading |

```
RBW 489 Hz, floor-estimate bias +1.15 dB, 6 events detected, 5 kept after lockouts
 #   t1 s   t2 s   fc kHz  BW kHz prio chan  demodulation
 0   0.80   4.63    150.0     4.6    1  ch0  CTCSS 100.0 Hz (100% of windows), reverse burst at 4.40 s
 1   1.50   2.21    -49.8    53.7    0  ch1  too short for CTCSS
 2   2.00   5.52    330.0     2.2    1  ch1  CTCSS 131.8 Hz (73% of windows), reverse burst at 5.28 s
 3   3.00   3.41    -50.0    54.7    0    -  not leased
 4   5.00   5.61    -50.0    54.2    0  ch0  too short for CTCSS
  discard  fc= -219.97 kHz  (known CW beacon)
  t= 2.00  PREEMPT ch1  fc=  -49.8 kHz ->   330.0 kHz
  t= 3.00  DENIED        fc=  -50.0 kHz  (all 2 channels in use)
```

All six transmissions are found, with no false events. Start times are within
4 ms of the truth. Stop times run 10 to 33 ms late, which is the time the
averaged spectrum takes to decay. (The beacon, on air from the first sample, is
picked up at 0.05 s, once the average has settled.) The whole run takes about
1.3 s, a little over four times faster than real time on two CPU cores.

## 1. Seeing the band

Each frame is a 4096-point FFT (at 1 MS/s) with a Blackman-Harris window and
50 % overlap.

- **Resolution bandwidth.** RBW = ENBW × fs / N. Blackman-Harris has an
  equivalent noise bandwidth of 2.00 bins, so the RBW is 489 Hz although the
  bins are 244 Hz apart. In return its sidelobes are 92 dB down, so a strong
  signal does not smear across the band and hide weak ones.
- **Averaging.** Frames are smoothed with an exponential average of gain 0.2.

## 2. The noise floor, from data that also holds signals

The detector needs the noise level at every frequency, but the spectrum it
measures also contains the signals. A plain average would be pulled up by them.
`floor_estimate` does this instead:

1. Split the spectrum into blocks of 64 bins and take the 25th percentile of
   each. A narrow signal fills a few bins of a block and does not move a low
   percentile.
2. Run a median across 15 neighbouring blocks. A signal that fills whole blocks
   is still outvoted by the blocks around it.
3. Add back a known bias. A low percentile reads below the mean by a fixed
   amount that depends on the settings. `calibrate_bias` measures it on noise
   alone (+1.15 dB here).

On the demo scene the estimate stays within 0.7 dB of the true floor at every
bin and frame, including underneath the 54 kHz-wide data bursts. The median
must span more bins than the widest signal expected. With a 3-block median
(192 bins, about 47 kHz) the floor climbs almost 11 dB under those bursts and
would hide them.

## 3. Threshold and false alarms

A bin is "hot" when it is 6 dB above the floor. How often does noise alone do
that?

- **Equal-weight average of K frames.** Normalized noise power follows a gamma
  law, P_fa = Q(K, K · 10^(T/10)), where Q is the regularized upper incomplete
  gamma function (`pfa_gamma`, `threshold_for_pfa`).
- **Exponential average.** With gain α it has the variance of an equal-weight
  average of (2 − α)/α = 9 frames, so the common shortcut is the gamma law
  with K = 9. That predicts 2.4 × 10⁻⁸ at 6 dB.

**Measured on 30 s of noise: 7.2 × 10⁻⁷, about thirty times higher.** The shortcut
fails in the tail. An exponential average gives the newest frame a weight of
α = 0.2, far more than the 1/9 of an equal-weight average, so one strong frame
goes a long way toward a high threshold. The exact law for a weighted sum of
exponential variates (`pfa_ema`) gives 6.5 × 10⁻⁷. The measurement (60 million
bin-looks) runs 3 to 18 % above the exact law at every threshold:

| Threshold | Gamma law, K = 9 | Exact law | Measured |
|---|---|---|---|
| 2 dB | 5.4 × 10⁻² | 5.7 × 10⁻² | 5.8 × 10⁻² |
| 3 dB | 7.2 × 10⁻³ | 9.6 × 10⁻³ | 1.0 × 10⁻² |
| 4 dB | 3.9 × 10⁻⁴ | 8.7 × 10⁻⁴ | 9.4 × 10⁻⁴ |
| 5 dB | 6.4 × 10⁻⁶ | 3.7 × 10⁻⁵ | 4.4 × 10⁻⁵ |
| 6 dB | 2.4 × 10⁻⁸ | 6.5 × 10⁻⁷ | 7.2 × 10⁻⁷ |

For a false-alarm rate of 10⁻⁶ per bin the shortcut asks for 5.4 dB and the
exact law for 5.9 dB (`threshold_for_pfa_ema`).

![Sensitivity and false alarms](search/sensitivity.png)

## 4. From hot bins to events

- **Runs.** Hot bins in one frame are grouped into runs. Gaps of up to 3 bins
  are closed, and runs shorter than 3 bins are dropped.
- **Tracking.** A run that persists for 30 ms becomes an event. An event ends
  when its run has been gone for 250 ms (the hang time).

The hang time is what keeps a fading signal in one piece. Signal D fades
below the threshold many times while it is on air. With the hang time it is
one event. With the hang time set to zero it breaks into eight.

**Sensitivity**, measured with 1 s unmodulated key-ups at random frequencies
(20 trials per level, carrier-to-noise ratio in one RBW; left panel above):

| A run must span | 3 dB | 4 dB | 5 dB | 7 dB | 8 dB | 9 dB | 10 dB | 11 dB and up |
|---|---|---|---|---|---|---|---|---|
| 3 bins or more (default) | 0 % | 0 % | 0 % | 5 % | 25 % | 75 % | 85 % | 100 % |
| 1 bin or more | 10 % | 80 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % |

Neither rule produced a false event in 30 s of noise.

A pure carrier puts most of its power in one bin, and its neighbours are
about 3 dB down. The 3-bin rule needs all three above the threshold, which
costs about 5 dB here. On white noise the rule bought nothing: the 30 ms persistence test
already removed every false alarm. The rule is there for single-bin spurs that
real receivers produce, which white noise does not model. For clean hardware,
`SearchConfig(min_bins=1)` is the more sensitive choice.

```bash
ew-toolbox search-sensitivity --out docs/search/sensitivity.png    # about 5 minutes
```

## 5. Lockouts, priority and the channel pool

There are fewer narrowband channels than there can be signals. Each event goes
through two steps:

- **Lockouts.** A frequency range can be discarded (the known beacon) or
  marked low priority (the data bursts).
- **Leasing.** An event takes a free channel. If none is free, a
  normal-priority event preempts a low-priority one. Otherwise it is denied.

With two channels the demo shows both outcomes: signal D preempts a data burst
at 2.00 s, and the burst at 3.00 s is denied. With four channels neither
happens.

## 6. The channelizer

A leased event needs its own narrowband stream: shift to baseband, low-pass
filter, decimate by 32. The filter is a Kaiser-window design (6.25 kHz
passband, 3 kHz transition, 70 dB stopband) and comes out at 1,443 taps. Done
directly, that is 1,443 multiply-adds per input sample for every channel.

`os_channelize` is an overlap-save (fast convolution) channelizer:

1. One 8192-point FFT of the input, shared by every channel.
2. Per channel, pick the 256 bins around its centre (the frequency shift),
   multiply by the filter's response (the filtering) and take a 256-point
   inverse FFT (the decimation).
3. Keep the samples that are free of wrap-around, and fix the phase so
   consecutive blocks join up.

| | Time for 6 s of 1 MS/s input |
|---|---|
| Mix, filter, decimate: 1 channel | about 3 s |
| Overlap-save: 1 channel | about 0.2 s |
| Overlap-save: 4 channels | about 0.25 s |
| Overlap-save: 16 channels | about 0.6 s |

(Timed on two CPU cores; repeat runs differ by 10 to 20 %.)

The two methods agree to 2 × 10⁻⁵ of full scale (a test checks this, with a
centre frequency that is deliberately not on a bin).

## 7. What was it? FM and CTCSS

The channel is FM-demodulated with a phase discriminator,
f[n] = fs/2π · arg(y[n] · y*[n−1]).

Many FM radios add a sub-audible **CTCSS** tone under the voice, one of 50
standard frequencies from 67.0 to 254.1 Hz. The audio is low-pass filtered,
decimated to 1.25 kS/s, and the power at each of the 50 tones is measured
with the Goertzel recursion over 1 s windows.

- **Decision rule.** A window locks when its strongest tone is 13 dB above the
  average of the others. On noise a tone's power is exponentially distributed,
  so the strongest of 50 passes that test with probability of about
  50 · e⁻²⁰ ≈ 10⁻⁷. A tone is reported when at least half the windows lock on
  the same one.
- **Why 13 dB.** A first version used 10 dB above the average of the dB
  values, which is only about 7.5 dB above the average power. It reported a
  tone on the unmodulated beacon. No false lock appeared in 2,400 noise-only
  trials with the current rule, and a test keeps the beacon tone-free.
- **Reverse burst.** At the end of a transmission the tone's phase flips by
  180° so the receiver can mute before the carrier drops. After mixing the
  tone to DC it shows as a phase step. The demo finds it within 0.05 s on both
  voice signals.

Signal A locks in every window. Signal D, weak and fading, locks in 73 % of
them and is still identified.

## 8. Timestamps

At 1.77 × 10⁹ s since the epoch, a float64 steps in units of 238 ns. At 1 GS/s
that is 238 samples per step. Adding 1 ns to such a timestamp 100,000 times
leaves it unchanged, an error of 100 µs. `timebase.dd_add` keeps time as an
unevaluated sum of two float64s (double-double) and gets the same sum right to
below 10⁻¹⁵ s.

## Limits

- The scene is synthetic: white noise, no spurs, no adjacent-channel splatter,
  no interference. Real recordings have not been tried yet.
- The whole recording is processed in memory, not as a stream.
- The detector measures energy only. It does not classify modulation.
- The FM voice is filtered noise with a syllable-rate envelope, not speech.
- One FFT size serves the whole band, so very short bursts and very narrow
  signals cannot both be resolved well.
