# DRFM and interrupted-sampling jamming

`ew_toolbox.drfm` models the digital RF memory at the heart of a coherent jammer, and the
interrupted-sampling repeater jamming (ISRJ) it makes possible against linear-FM pulse compression.

```python
import numpy as np
from ew_toolbox import drfm

chirp = drfm.Chirp(bandwidth_hz=10e6, width_s=50e-6, fs_hz=40e6)   # 15 m range resolution
pulse = chirp.samples()
jam = drfm.isrj(pulse, chirp.fs_hz, period_s=5e-6, width_s=1e-6)   # what the repeater sends back
profile = drfm.matched_filter(jam, pulse)                          # the radar's view: a row of false targets
for t in drfm.false_targets(chirp, 5e-6, 1e-6):
    print(t["order"], round(t["range_m"]), round(t["db"], 1))
```

## The memory and its spurs

A DRFM stores the radar's pulse as samples and plays it back changed. Many DRFMs keep only phase.
Rounding the phase of a tone to `2^n` steps puts spurs at `(1 + m 2^n)` times its frequency, the `k`-th
`20 log10 |k|` below the tone (Pace, eq. 2.1). So the worst spur of a 2-bit DRFM is the third harmonic,
mirrored, 9.5 dB down; 3 bits, the 7th, 16.9 dB; 4 bits, the 15th, 23.5 dB. `ew-toolbox drfm-spurs` measures
them on an 8192-sample tone: -9.7, -17.3 and -24.2 dB, a few tenths under the prediction because the
window's scalloping splits the difference between bins. One bit is a special case: a binary phase cannot
tell a rising phase from a falling one, so the tone's mirror at `-f` comes out as strong as the tone. The
smaller lines in the plot are higher harmonics folded back by the sampling. `amplitude_quantise` is the
other kind of DRFM, with I and Q each on `2^n` levels.

![Spurs](drfm/spurs.png)

## Interrupted sampling

A jammer with one antenna cannot listen and transmit at once. An interrupted-sampling repeater stores a short
slice of the pulse, sends it back, stores the next slice, and so on (Wang et al., 2007; Feng et al., 2017; Tang
et al., section 6.4, "intermittent sampling storage"). It needs only a short memory, keeps up with the pulse
as it goes, and stays coherent with it.

Against a linear-FM pulse that is enough to draw a row of false targets. The slicing gate, period `Ts` and
width `tw`, is a sum of tones `k / Ts` apart with weights `(tw / Ts) sinc(k tw / Ts)`. Each tone shifts the
copy's frequency, and the radar's matched filter reads a frequency shift on a chirp as a shift in delay:
`k / (mu Ts)` for a chirp rate `mu`. Sending each slice back a slice-length late adds `tw`. `false_targets`
gives the row:

| Order | Delay | Level against a full-power repeat |
| --- | --- | --- |
| 0 | `tw` behind the target | `20 log10(tw / Ts)` |
| `k` | `tw - k / (mu Ts)` | `20 log10((tw / Ts) sinc(k tw / Ts))` |

`ew-toolbox isrj` uses a 10 MHz chirp 50 us long (15 m resolution) and a repeater that samples 1 us of every
5 us, 20 dB over the echo per sample. The false targets fall every 1 us (150 m), the strongest 150 m behind the
target. Measured against prediction:

| Order | Range | Expected (dB re the echo) | Measured |
| --- | --- | --- | --- |
| -3 | +600 m | +0.1 | -0.8 |
| -2 | +450 m | +3.6 | +2.6 |
| -1 | +300 m | +5.4 | +4.5 |
| 0 | +150 m | +6.0 | +6.0 |
| +1 | 0 m | +5.4 | +7.5 (on the echo itself) |
| +2 | -150 m | +3.6 | +3.7 |
| +3 | -300 m | +0.1 | -0.0 |

The later orders read about a decibel low because the last slices are cut short at the end of the pulse. Two
of the false targets come ahead of the true echo: a repeater that can only answer late still puts targets in
front. `repeats=2` sends each slice back twice; the second repeat's row lands `tw` behind the first and adds
to it.

## Blanking the slices

`blank_slices` is a simple counter: the repeater's slices are far stronger than the echo and switch on and
off abruptly, so the envelope gives them away, and zeroing those stretches before pulse compression takes the
jamming with them. At 20 dB of jamming the strongest false target falls from +6.0 to -13.4 dB, and the jamming
itself leaves nothing measurable. The price is in the echo: a quarter of the pulse is gone, so it loses 2.5 dB,
and gating it on the same period gives it a weaker comb of its own (-13.3 dB at the same place). The plot
separates the two. Better counters (time-frequency filtering, waveform agility, mismatched filters) are the
subject of the papers below.

![ISRJ](drfm/isrj.png)

## Shaped slices: more, evener false targets

`ew-toolbox isrj-windows` (and `ew-toolbox isrj --window flattop`) cuts each stored slice with a window instead of
square. The matched filter weighs false target `k` by the sampling window's spectrum at `k / Ts`, so a wider,
flatter main lobe spreads the jamming over more false targets of more even strength (Liao et al. 2026, who used a
five-term flat-top window on a microwave photonic jammer).

![Slice shapes, their false-target combs, and the radar's matched filter at each false target](drfm/isrj_windows.png)

With 1 us slices every 5 us on a 10 MHz chirp, false targets fall every 150 m:

| window    | strongest (dB re a full repeat) | within 3 dB | within 6 dB | adjacent step (dB) |
|-----------|--------------------------------:|------------:|------------:|-------------------:|
| rect      | -14.0 | 5  | 7  | 1.98 |
| hann      | -20.0 | 7  | 9  | 0.94 |
| blackman  | -21.5 | 9  | 11 | 0.90 |
| flat-top  | -27.3 | 19 | 23 | 0.48 |

The flat-top window gives about four times as many false targets within 3 dB of its strongest, and they step by
half a decibel from one to the next instead of two. The price is power: at the same peak power each one is 13 dB
weaker, the window's mean (0.216) squared. Whether that is a good trade depends on how much jamming power there is
to spare over the radar's threshold. The simulated matched filter (right panel) follows the prediction to within
a decibel on the near side; false targets on the far side lose another decibel or two, because their Doppler
offset slides the chirp partly off the end of the pulse.

## What is simplified

Complex baseband throughout; an ideal DRFM apart from its quantisation (no delay but the slicing, no
amplitude error, no clock jitter); the repeater sees the pulse at full strength; one target, white noise, no
Doppler. The levels are per sample at the radar's receiver; the jammer's power budget is the calculators'
business.

## References

- P. E. Pace, *Developing Digital RF Memories and Transceiver Technologies for Electromagnetic Warfare*,
  Artech House, 2022 (sections 2.4 and 5.10: phase quantisation and its spurs).
- S. Tang and others, *Techniques and System Design of Radar Active Jamming*, Springer, 2023 (section 6.4).
- X. Wang, J. Liu, W. Zhang, Q. Fu, Z. Liu and X. Xie, "Mathematic principles of interrupted-sampling
  repeater jamming (ISRJ)", *Science in China Series F* 50(1), 113-123, 2007.
- D. Feng, L. Xu, X. Pan and X. Wang, "Jamming wideband radar using interrupted-sampling repeater",
  *IEEE Trans. Aerospace and Electronic Systems* 53(3), 1341-1354, 2017.
- X. Liao, L. Lei, Y. Dai, Z. Zhang, Y. Peng, T. Zhou, L. Zhang and T. Jiang, "Flat-top window-based innovative
  interrupted sampling radar jamming: method and microwave photonic implementation", *IEEE Trans. Microwave Theory
  and Techniques* 74(12), 2026.
