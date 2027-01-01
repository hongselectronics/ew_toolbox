# HF fading channels

A skywave signal arrives by more than one path, and each path fades as the ionosphere moves. `ew_toolbox.hf.fading`
is the standard model for that, the Watterson channel of ITU-R F.1487, so that anything in the toolbox that listens
to HF can be tested on fading signals and not only on white noise. Prompted by DecSIG (Arclamp), which tests its
names under F.1487's channels; no code taken.

```bash
ew-toolbox hf-fading                        # the channels, a check of the taps, and the identifier in each (minutes)
ew-toolbox hf-fading --no-curves            # the figure and the check only
ew-toolbox signal-id --curves c.png --fading poor   # full recognition curves through one channel
```

**[Watch it live](https://hongselectronics.github.io/ew_toolbox/channel/)**: the same channel in the browser
(`docs/channel/js/model.js`, checked against this module by `tests/test_channel_page.py`), with its response
scrolling past, the FSK tones fading out of step, PSK smearing as the echo grows, and what a receiver that follows the
fading can and cannot take away.

In Python, `watterson(x, fs, "poor")` passes any signal through a channel, and the identifier's test signals take
one too: `signals.make("QPSK", 20, rng, channel="moderate")`. In Spyder, `examples/38_hf_fading.py` runs the same.

![One path's fading in three channels; the Doppler spectrum of a tap against the Gaussian it should be; the poor
channel's response over 20 s, with notches 500 Hz apart that move](hf_fading/overview.png)

## The model

Two paths of equal mean power arrive a delay apart. Each has a tap gain that is a complex Gaussian process, Rayleigh
in amplitude, with a Gaussian power spectrum whose standard deviation is half the *frequency spread*:

```
y(t) = (g1(t) x(t) + g2(t) x(t - tau)) / sqrt(2)
```

The delay notches the band every `1 / tau` Hz; the spread sets how fast the signal fades and the notches move. The
taps are made at a low rate (32 times the spread) by filtering white noise in the frequency domain and are
interpolated to the signal's rate; the delay is exact, also for fractions of a sample.

| Channel | Delay | Spread | Notches every | Fades about every |
|---|---|---|---|---|
| good (CCIR 520), mid-latitude quiet | 0.5 ms | 0.1 Hz | 2000 Hz | 10 s |
| moderate (CCIR 520), mid-latitude moderate | 1 ms | 0.5 Hz | 1000 Hz | 2 s |
| poor (CCIR 520), mid-latitude disturbed | 2 ms | 1 Hz | 500 Hz | 1 s |
| flutter (CCIR 520) | 0.5 ms | 10 Hz | 2000 Hz | 0.1 s |
| mid-latitude disturbed NVIS | 7 ms | 1 Hz | 143 Hz | 1 s |
| low-latitude disturbed | 6 ms | 10 Hz | 167 Hz | 0.1 s |
| high-latitude disturbed | 7 ms | 30 Hz | 143 Hz | 0.03 s |

All of F.1487's Table 1 is in `CHANNELS`. Checked: a tap with a 1 Hz spread has a Doppler spectrum of standard
deviation 0.51 Hz (0.5 expected), unit mean power, and spends 9.0 % of the time 10 dB or more below it (Rayleigh:
9.5 %); its autocorrelation follows `exp(-2 pi^2 sigma^2 tau^2)`; two paths 1 ms apart notch every 1000 Hz.

## What fading does to the signal identifier

The [signal identifier](signal_id.md) was built and tuned on white noise. Through these channels, with ten test
signals of each class at each SNR (SNR in the occupied bandwidth), the share named right at 10, 20 and 30 dB is:

| Class | White noise | Good | Moderate | Poor |
|---|---|---|---|---|
| BPSK | 100 / 100 / 100 % | 70 / 90 / 70 % | 80 / 80 / 70 % | 100 / 80 / 100 % |
| QPSK | 100 / 100 / 100 % | 0 / 0 / 0 % | 0 / 0 / 0 % | 0 / 0 / 0 % |
| OQPSK | 100 / 100 / 100 % | 80 / 90 / 100 % | 60 / 50 / 50 % | 70 / 50 / 50 % |
| 8PSK | 100 / 100 / 100 % | 40 / 30 / 20 % | 60 / 30 / 40 % | 70 / 40 / 50 % |
| QAM | 100 / 100 / 100 % | 70 / 60 / 30 % | 10 / 60 / 30 % | 0 / 50 / 80 % |
| MSK, 2FSK, 4FSK, MFSK | 100 / 100 / 100 % | 0 / 0 / 0 % | 0 / 0 / 0 % | 0 / 0 / 0 % |
| Multicarrier | 100 / 100 / 100 % | 30 / 40 / 60 % | 90 / 60 / 70 % | 100 / 70 / 100 % |
| CW, SSB, Chirp | 100 / 100 / 100 % | 90 to 100 % | 100 % | 100 % |
| AM | 70 / 100 / 100 % | 90 / 80 / 80 % | 60 / 30 / 20 % | 20 / 30 / 40 % |
| FM | 100 / 100 / 100 % | 20 / 10 / 0 % | 0 / 0 / 0 % | 0 / 0 / 0 % |

Of 750 signals in each channel, white noise gives no confident wrong answers; the good channel gives 202, moderate
220 and poor 186. The constant-envelope classes suffer most, for two reasons the model makes plain: a Rayleigh fade
gives the envelope the statistics of noise (kurtosis 2 instead of 1), and two paths a millisecond apart attenuate
the tones of an FSK signal unequally, so its envelope steps between two levels and reads as keying (CW) or, with the
lines that FSK has in its square, as BPSK. QPSK becomes QAM or OQPSK as its constellation smears.

One change came of this, in the identifier itself: a **slow AGC**. When the power over 0.3 s windows swings by more
than a fifth and the signal is not keyed, the box is divided by that slow RMS before the measurements. In white noise
it changes nothing (the curves are the same as before, 13 classes 95 % right from 5 dB, 8PSK and CW from 10 dB, 3
confident wrong answers in 2,700 trials). Under fading it raises the share right in the poor channel from 34 to 54 of
120 test signals. Making the FSK classes hold up under selective fading is the identifier's next step; until then,
read its answers for fading HF signals as hints, and prefer tests that read a signal's own structure (a frame, a
sync pattern, a character code), as the [mode namer](mode_id.md) does. The 1200 Bd test signals are also harsher than most HF modes: a millisecond is more than a
symbol at 1200 Bd but a twentieth of one at 50 Bd.

## References

- ITU-R F.1487, *Testing of HF modems with bandwidths of up to about 12 kHz using ionospheric channel simulators*,
  2000.
- C. C. Watterson, J. R. Juroshek and W. D. Bensema, "Experimental confirmation of an HF channel model", *IEEE
  Trans. Communication Technology* 18(6), 792-803, 1970.
- CCIR Recommendation 520-2, *Use of high frequency ionospheric channel simulators*, 1992.
