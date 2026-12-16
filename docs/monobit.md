# Monobit receiver model

A monobit receiver is an FFT receiver built without multipliers. It digitizes
with one or two bits and replaces the Fourier kernel `exp(-j 2 pi k n / N)` by
the nearest of four values, `1, -j, -1, j`. Every product in the transform
becomes a sign change or a swap of real and imaginary parts, so a whole FFT
fits in adders and runs at gigasamples per second. Unlike an
instantaneous-frequency receiver it reports several signals that are present
at the same time.

The price is *instantaneous dynamic range*: how much weaker a second signal
may be and still be reported. `ew_toolbox.iq.monobit` is a software model of
this receiver family, built to measure that price and to put the receiver next
to the toolbox's other pulse detectors.

![Monobit receiver model](iq/monobit.png)

## Quick start

```bash
ew-toolbox iq-monobit-demo                 # every table on this page and the figure (about 2 minutes)
ew-toolbox iq-monobit-demo --seeds 0       # skip the pulse scenes (about 30 seconds)
ew-toolbox iq-monobit-demo --seeds 0 --nfft 256   # the same tests with 256-point frames
```

```python
from ew_toolbox.iq.monobit import MonobitConfig, detect_pulses_monobit, dynamic_range_db
cfg = MonobitConfig.preset("monobit")            # 2-bit converter, four-point kernel
pdws, info = detect_pulses_monobit(iq, fs, cfg)  # complex baseband in, PDWs out
print(dynamic_range_db(cfg))                     # 6.6 dB
```

## The receivers compared

Six receivers, from most hardware to least. Everything after the transform is
the same for all of them.

| Preset | Converter | Kernel | Window |
|---|---|---|---|
| `fft` | none (full precision) | exact | Hann |
| `fft-rect` | none | exact | none |
| `2bit-fft` | 2 bits | exact | none |
| `tribit` | 2 bits | 8 values: ±1, ±j, ±1±j | none |
| `monobit` | 2 bits | 4 values: 1, −j, −1, j | none |
| `limiter` | 1 bit (a hard limiter) | 4 values | none |

The processing follows the staged design in Pelan's thesis:

| Stage | Here |
|---|---|
| Converter: 2 bits, thresholds at 0 and at half of full scale | `quantize` |
| Monobit FFT on a sliding frame | `kernel_matrix`, `frame_spectra` |
| Magnitude as I² + Q², no square root | `frame_spectra` |
| Sort: take the largest bin, blank it, repeat for N signals | `pick_peaks` |
| Track each reported bin from frame to frame and emit a PDW | `detect_pulses_monobit` |

The 2-bit presets set the converter's full scale frame by frame, which is the
best case for them. With one fixed gain, any signal more than 6 dB below full
scale only toggles the sign bit, and the converter is a limiter for it.

## Where the spurs come from

A hard limiter turns the phasor `exp(j phi)` into the square-wave phasor
`sign(cos phi) + j sign(sin phi)`. Its Fourier series has terms at 1, −3, 5,
−7, ... times the frequency, with amplitudes 1, 1/3, 1/5, 1/7, ... The third
harmonic is 20 log10(3) = 9.54 dB down and the fifth 13.98 dB. The four-point
kernel is the same square wave on the other side of the product, so bin k also
answers to inputs at −3k and 5k, at the same levels.

The model reproduces both (one tone, no noise, 64-point frames):

| | Strongest spur | Next |
|---|---|---|
| Theory | 9.54 dB | 13.98 dB |
| 1-bit converter, exact transform | 9.51 dB | 13.90 dB |
| No quantization, four-point kernel | 9.51 dB | 13.90 dB |
| 2-bit converter, eight-point kernel | 16.35 dB | 16.90 dB |

A second signal has to stand above these spurs to be believed.

## Two signals at once

Two tones at random frequencies and phases in each frame, the second weaker
than the first by a set amount, with noise 15 dB below the stronger. The test
asks whether the two strongest reported bins are the two signals. The
instantaneous dynamic range is taken as the ratio at which that is still true
in 90 % of frames.

| Receiver | 64-point frames | 256-point frames |
|---|---|---|
| FFT, Hann window, no quantization | 21.5 dB | more than 24 dB |
| FFT, no window, no quantization | 16.1 dB | 16.5 dB |
| 2-bit converter, exact kernel | 13.7 dB | 15.3 dB |
| 2-bit converter, 8-point kernel (tribit) | 11.2 dB | 13.0 dB |
| 2-bit converter, 4-point kernel (monobit) | 6.6 dB | 7.5 dB |
| 1-bit converter, 4-point kernel | 1.7 dB | 2.7 dB |

- The full-precision FFT is limited by the noise at this signal level, not by
  the receiver. Without a window it is limited by the sidelobes of the strong
  signal's own spectrum.
- Going from an exact kernel to eight values costs 2.5 dB. Going from eight
  values to four costs another 4.6 dB. Dropping the second converter bit costs
  another 4.9 dB.
- The patent literature on these receivers quotes about 5 dB for the
  four-point kernel and about 10 dB for the eight-point one. The definitions
  differ (this is a 90 % criterion at random frequencies), so the agreement is
  in size, not in detail.
- A hard limiter also compresses. A second signal that goes in 2 dB down comes
  out 4.8 dB down; 4 dB becomes 8.0 dB and 6 dB becomes 10.4 dB. With two bits
  and gain set per frame the output ratio stays within about 0.6 dB of the
  input ratio.
- Noise helps a limiter a little, as dither: its range is 1.3 dB with noise
  30 dB down, 1.7 dB at 15 dB and 2.5 dB at 5 dB.

## Many equal signals

Signals of equal strength are the easy case. Share of frames in which all of
them are among the strongest bins (64-point frames, noise 15 dB down):

| Signals present | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| 2-bit converter, exact kernel | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % |
| 2-bit converter, 8-point kernel | 100 % | 100 % | 100 % | 100 % | 100 % | 98 % |
| 2-bit converter, 4-point kernel (monobit) | 100 % | 100 % | 100 % | 99 % | 92 % | 77 % |
| 1-bit converter, 4-point kernel | 100 % | 99 % | 95 % | 86 % | 51 % | 20 % |

Longer frames help here: with 256-point frames every receiver but the limiter
holds eight equal signals in every frame, and the limiter in 95 % of them.

Pelan's thesis reports that its monobit FFT falls short with more than two
signals. This model holds equal signals better than that (four at 99 %), so the
two do not agree in detail: the thesis samples a real signal and tests
particular on-bin frequencies, where harmonics fold onto other bins. What the
model adds is the other axis. Two signals are held only while they are within
about 7 dB of each other, and that range is what runs out first in practice.

## From frames to pulses

`detect_pulses_monobit` turns the frame-by-frame reports into PDWs.

- **Threshold.** The strongest bin of a frame is reported if it is 12 dB above
  that frame's own noise level (the median bin). The test uses nothing from
  outside the frame, so it does not depend on gain, on noise power, or on how a
  limiter has rescaled the frame. Further bins are reported only if they are
  within the receiver's dynamic range of the strongest.
- **A limiter's ceiling.** A hard limiter normalizes its input, so the
  strongest possible bin is 10 log10(N) dB above the noise level however strong
  the signal: 18 dB for 64-point frames. The threshold has to leave room under
  that; longer frames give more room.
- **Runs.** Reports in the same or an adjacent bin on consecutive frames form
  a run, and a run is a pulse.
- **Edges.** Arrival time and width are where the bin's amplitude crosses half
  of the level *next to that edge*, interpolated between frames. Using the
  pulse's overall level fails in a normalizing receiver: when another signal
  comes or goes, the frame is rescaled and levels far apart in time are not
  comparable.
- **Carriers between bins.** With no window, the bin of a carrier that sits
  between two bin centres fills faster at first, so the half-amplitude point
  comes early. The frequency estimate gives the offset, and the edge times and
  the amplitude are corrected for it.
- **Edge transients.** A frame that straddles a pulse's edge holds a truncated
  tone, whose spectrum is wide. Weaker runs that lie wholly at an edge of a
  stronger pulse are dropped.

Two limits come with the method. A pulse shorter than one frame is detected,
but its width reads as the frame length. With one or two bits the reported
amplitude is only a rough guide.

## On dense pulse scenes

Random scenes with pulses of 8 to 40 µs at 20 MS/s (3.2 µs frames), amplitudes
spread over 10 dB, five scenes per row. "Overlapping" pulses share some of
their time with another pulse.

With 11 emitters, 45 % of pulses overlap another:

| Receiver | Pulses found | Of those standing alone | Of those overlapping | PDWs matching no pulse | Median TOA error |
|---|---|---|---|---|---|
| Wideband energy detector | 59.3 % | 98.7 % | 10.9 % | 19.5 % | 2 ns |
| Channelized, 8 channels | 94.9 % | 99.6 % | 89.3 % | 9.0 % | 8 ns |
| FFT, Hann window, no quantization | 99.9 % | 99.9 % | 99.9 % | 1.2 % | 13 ns |
| FFT, no window, no quantization | 100.0 % | 100.0 % | 100.0 % | 0.0 % | 15 ns |
| 2-bit converter, exact kernel | 98.6 % | 99.9 % | 97.1 % | 2.4 % | 80 ns |
| 2-bit converter, 8-point kernel (tribit) | 98.7 % | 99.9 % | 97.2 % | 2.9 % | 86 ns |
| 2-bit converter, 4-point kernel (monobit) | 94.1 % | 99.9 % | 87.1 % | 12.2 % | 88 ns |
| 1-bit converter, 4-point kernel | 87.0 % | 99.6 % | 71.5 % | 15.9 % | 209 ns |

With 8 emitters (30 % overlapping) the monobit receiver finds 96.9 % with 7.1 %
unmatched, and with 4 emitters (8 %) 99.8 % with 2.5 %.

- Every receiver finds a pulse that stands alone. The differences are all in
  the overlapping ones.
- A monobit receiver loses about one overlapping pulse in eight and a hard
  limiter more than one in four: the weaker pulse of a pair is hidden until the
  stronger one ends, so its arrival time is wrong. About one PDW in eight is a
  spur or a fragment.
- Two converter bits with an eight-point kernel recover nearly all of that.
- Arrival time is good to 2 to 8 ns in the time-domain detectors, about 15 ns
  in the full-precision frame receivers, 80 to 90 ns with two bits and about
  200 ns with a limiter.
- These scenes suit a frame-based receiver: every pulse is at least 2.5 frames
  long. A real monobit receiver samples at gigahertz rates, where even a
  256-sample frame lasts a fraction of a microsecond.

## What the model leaves out

- It works on complex baseband (I and Q each quantized). Pelan's design
  samples a real signal; the harmonic levels are the same, the places they
  alias to differ.
- No converter imperfections beyond quantization: no offset, no threshold
  errors, no clock jitter.
- Frame-by-frame gain is an idealization. A real receiver has a fixed gain or
  a slower control loop.
- A carrier at a simple fraction of the sample rate (one eighth, say) folds
  all of its harmonics onto a few bins, and its spurs are then stronger than
  the figures above. `drop_coincident=True` removes such runs, at the cost of
  true pulses that share an edge with a stronger one.
- Everything is simulated. It has not been run on recorded data or compared
  with hardware.

## References

- D. S. K. Pok, C.-I. H. Chen, J. J. Schamus, C. T. Montgomery and J. B. Y. Tsui, "Chip design for monobit receiver," *IEEE Trans. Microwave Theory Tech.*, 45(12), 1997.
- J. Grajal, R. Blázquez, G. López-Risueño, J. M. Sanz, M. Burgos and A. Asensio, "Analysis and characterization of a monobit receiver for electronic warfare," *IEEE Trans. Aerosp. Electron. Syst.*, 39(1), 2003.
- J. Tsui, *Digital Techniques for Wideband Receivers*, 2nd ed., SciTech, 2004.
- J. D. Pelan, "Modular multi-signal tracking pulse descriptor word (PDW) generator with field programmable gate array (FPGA) implementation," M.S. thesis, Wright State University, 2016.
- J. B. Y. Tsui, D. H. Kaneshiro and J. J. Schamus, "Monobit kernel function electronic warfare receiver for characterizing two input signals," US Patent 5,963,164 (the four-value kernel).
- "Quadbit kernel function algorithm and receiver," US Patent 6,690,315 (quotes about 5 dB for the monobit receiver and about 10 dB for the tribit receiver).
