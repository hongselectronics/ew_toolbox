# Naming a signal's modulation

`ew-toolbox signal-id` (`ew_toolbox/modclass/identify.py`) names the modulation of a signal in a box (complex
samples at a known rate, the signal near the middle with some noise either side, as cut from a waterfall) as one
of fifteen classes. It also gives the measurements behind the answer and a sentence of evidence, and it says
Unknown rather than guess.

| Class | What it covers | Measured and reported |
|---|---|---|
| BPSK, QPSK, OQPSK, 8PSK | phase keying, root-raised-cosine or unfiltered | symbol rate |
| QAM | 16-QAM and denser | symbol rate |
| MSK | MSK and GMSK | symbol rate |
| 2FSK, 4FSK, MFSK | 2, 4, or 8 and more tones, continuous phase, plain or Gaussian-shaped | tones, spacing, symbol rate |
| Multicarrier | OFDM such as DRM | carrier spacing and count (from the cyclic prefix) |
| CW | Morse, keyed on and off | speed in words a minute, dit length |
| SSB | single-sideband voice | which sideband |
| AM | a carrier with two sidebands | carrier share, envelope swing |
| FM | analog FM, voice or broadcast | peak deviation |
| Chirp | a linear sweep that repeats (FMCW sounders, ocean radar) | sweeps a second, sweep rate |

Noise is answered when nothing stands clear of the floor. The dial frequency is never used: a signal is named from
its structure. The classes, the Unknown rule, and the way the recognition curves are measured follow
[SignalAssassin](https://gergltd.com/signalassassin/) (Isaac Gerg). No code is taken from it; the methods are the
classical ones its references describe.

![What one answer rests on: the box's spectrum, lines in powers of the signal, the frequency's levels, and the
start of the spectrogram](signal_id/evidence.png)

```bash
ew-toolbox signal-id                                   # one test signal of each class at 15 dB
ew-toolbox signal-id --snr 7 --show 8PSK               # harder, and 8PSK's evidence drawn
ew-toolbox signal-id --curves curves.png --trials 20   # recognition curves (several minutes)
ew-toolbox signal-id --input capture.sigmf-meta --centre-hz 12500 --width-hz 3000
```

`--centre-hz` and `--width-hz` cut a box out of a wider recording: it is moved to zero, filtered and decimated
before it is identified.

## What it measures

All of it is classical signal processing; nothing is learned from data.

1. **Band.** The noise floor from the lower quantiles of the power spectrum. The band is where the smoothed
   spectrum stands clear of the floor (four standard deviations), trimmed to 99 % of the power above the floor.
   A carrier is clipped first so an AM signal's sidebands set its edges. The SNR is measured in that band, and the
   signal is moved to zero and filtered to it.
2. **Envelope.** The fourth moment of the amplitude over the square of the power, with the noise's share taken
   out: 1 for a constant envelope, about 2 for OFDM, far more for speech. Also how keyed on and off it is, and the
   length of the shortest keyed element.
3. **Lines in powers of the signal** (Hamkins and Simon, ch. 9; Xiong). Raising the signal to the power ``k``
   wipes out a ``k``-fold symmetric modulation and leaves a line near zero: a carrier at ``k = 1``, BPSK at 2,
   QPSK and QAM at 4, 8PSK at 8. MSK squared leaves two lines either side. Lines are searched for near zero only,
   so the symbol-rate lines a shaped signal leaves at every power don't count.
4. **I and Q timing.** With the carrier phase taken from the fourth-power line, the symbol-rate lines of I² and
   Q² are in phase for QPSK and opposite for OQPSK, whose I and Q change half a symbol apart.
5. **Cumulants.** For PSK and QAM, the symbols are recovered at the measured rate (`modclass/blind.py`) and their
   C42 (QPSK −1, 16-QAM −0.68) is scaled back up for the noise by the measured SNR.
6. **Tones.** The peak frequency in short frames (2 to 16 inverse bandwidths), and the instantaneous frequency
   read once a symbol at the best symbol phase, each looked at for a regular comb of levels. Of the nearly
   sharpest combs the coarsest wins, and a comb whose every other level is weak is halved, since the frequency
   passing between two tones can look like a level of its own. The symbol rate comes from the line the frequency
   changes leave. An FSK's bandwidth must be about its tones' span plus two symbol rates; FM voice, whose
   frequency dwells at the ends of each swing, can show two "levels" far too close for its bandwidth.
7. **Ridge.** The peak frequency of about 150 frames: a chirp's climbs at a steady slope and jumps back.
8. **Cyclic prefix.** The signal's correlation with itself one OFDM symbol on; its lag gives the carrier spacing.
9. **Carrier share, envelope swing and frequency spread**, which separate AM, FM and CW.

## How it decides

Each class's score is the product of smooth steps on the measurements its description needs. For example, CW is
keyed on and off, steady in frequency while on, and has a carrier line; 8PSK has an eighth-power line, a weak
fourth-power line, no square line and no carrier. The scores are normalised together with a small "none of these"
term, and the best one's share is the confidence. Below 50 % the answer is Unknown, with the best guess beside it.

An answer of QPSK, 8PSK, QAM or OQPSK is then checked against the [cyclic spectrum](cyclic_spectrum.md), which
fading spares: a circular constellation has no conjugate cyclic feature, and OQPSK has one but none a symbol rate
either side of twice the carrier. A class that fails drops out and the next is taken (`identify(..., cyclic=False)`
turns this off). In white noise it changes nothing; through fading it turns a sixth of the confident wrong answers
into unknown ones.

## Recognition curves

![Share named right and share given a confident wrong class against SNR, fifteen classes, twenty trials a
point](signal_id/curves.png)

Each point is 20 trials with new random data, noise, phase and offset of up to 5 % of the box. SNR is in the
signal's 99 % occupied bandwidth (for AM, its sidebands'). Test signals (`modclass/signals.py`):

- PSK and QAM: 1200 Bd, roll-off 0.35, 5 s.
- MSK: 1200 Bd.
- FSK: 1200 Bd, tone spacing one symbol rate (MFSK: 8 tones).
- Multicarrier: DRM mode A (228 carriers, 41.7 Hz apart, a ninth guard).
- CW: 20 wpm, 4 s.
- SSB: synthetic speech, either sideband.
- AM: 80 % peaks.
- FM: 2.5 kHz deviation.
- Chirp: 10 sweeps a second over 20 kHz.

| | 95 % right from | confident wrong answers, all SNRs |
|---|---:|---:|
| BPSK, QPSK, OQPSK, QAM, MSK, 2FSK, 4FSK, MFSK, Multicarrier, SSB, AM, FM, Chirp | 5 dB | 2FSK 2 (at 3 dB), the rest 0 |
| 8PSK | 10 dB | 1 (at 5 dB) |
| CW | 10 dB | 0 |

Three confident wrong answers in 2700 trials; below 5 dB the answer is mostly Unknown or Noise.

**Read these with care.** The thresholds were set by looking at these same test signals, so the curves show that
the rules are consistent, not how well they hold on signals they haven't seen. Some checks on other variants
(`tests/test_signal_id.py`):

- Named right at 20 dB: QPSK at roll-off 0.2 and 1.0, 8PSK at 2400 Bd, GMSK at BT 0.5, 16-FSK, RTTY (170 Hz shift
  at 45.45 Bd), an OFDM of 20 carriers, a slow 1-sweep-a-second chirp, an FT8-like 8-tone signal at 6.25 Bd,
  FM broadcast (75 kHz deviation), and 30 % AM.
- Harder: Gaussian 4FSK (as DMR and P25 use) is right at 25 dB but Unknown at 10 dB. GMSK at BT 0.3 is sometimes
  taken for FM. A 50 Bd QPSK burst of 250 symbols is too short to measure its symbol rate.
- Not tried: real recordings off the air, fading, interference from neighbouring signals in the box, and boxes
  much wider than the signal.

The named-signal layer SignalAssassin adds (RTTY, FT8, STANAG 4285 and the rest, from symbol rate, tone spacing
and frame structure) is not here yet; the measurements it would need are.

## References

- J. Hamkins and M. K. Simon (eds.), *Autonomous Software-Defined Radio Receivers for Deep Space Applications*, JPL
  DESCANSO series vol. 9, 2006, ch. 9.
- O. A. Dobre, A. Abdi, Y. Bar-Ness and W. Su, "Survey of automatic modulation classification techniques: classical
  approaches and new trends," *IET Commun.*, 1(2), 137-156, 2007.
- F. Xiong, *Digital Modulation Techniques*, Artech House, 2000.
- I. Gerg, SignalAssassin, https://gergltd.com/signalassassin/.
