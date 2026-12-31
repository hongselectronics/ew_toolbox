# Reading bits from an unknown signal

`ew_toolbox.modclass.bits` takes a box with one FSK or PSK signal that nobody has named and reads what it can:
the symbol rate, the symbols, the bits, how long a frame is, and which character code the bits are in. It is the
step after the [signal identifier](signal_id.md): the identifier says "2FSK, 100 Bd, 170 Hz", the bit reader says
"CCIR 476, so this is SITOR or NAVTEX, and here is the text". After DecSIG's reader of unknown signals (by
Arclamp); no code taken.

```bash
ew-toolbox bit-reader                                            # five test signals, read with nothing told
ew-toolbox bit-reader --input capture.sigmf-meta --centre-hz 1200 --width-hz 600
ew-toolbox bit-reader --input capture.wav --kind fsk --baud 50   # when the rate is known
```

In Spyder, `examples/39_bit_reader.py` runs the same in cells.

![The frequency of a SITOR signal and where each bit is read; the bits' autocorrelation; the share of valid
characters or code words for the best code, against random bits](bit_reader/overview.png)

## How it reads

1. **Narrow the box** to the signal's occupied band and centre it (from the identifier's measurements).
2. **Demodulate.** Two-tone FSK through the instantaneous frequency, averaged over a symbol and cut halfway between
   the two tones. BPSK by squaring out the carrier and comparing each symbol with the last, which needs no phase
   reference (a reversal is a 0, the convention of PSK31 and many modems); QPSK the same with the fourth power and
   a Gray map. The symbol clock is the phase that opens the eye widest.
3. **Check the rate.** The identifier's rate comes from a line at the symbol rate, but start-stop codes with 1.5 stop
   bits put every edge on a half-bit grid, so the line shows twice the rate. Then almost no run of equal bits lasts
   one symbol and many last two, and the rate is halved.
4. **Look for a frame** in the autocorrelation of the bits: a repeated sync word or fixed frame shows as peaks at its
   length and multiples, and the shortest strong one is reported first.
5. **Try the codes**, both polarities and both bit orders:

| Code | Where it's used | How it's scored | Random bits score |
|---|---|---|---|
| ITA2 start-stop (Baudot) | RTTY, weather and press teleprinters | share of characters with a start 0 and a stop 1 where they must be | 50 % |
| ASCII start-stop, 7 or 8 bits | modems, telemetry | the same | 50 % |
| CCIR 476 | SITOR, AMTOR, NAVTEX (ITU-R M.476, M.625, M.540) | share of 7-bit words with exactly four marks, at the best alignment | 27 % |
| DSC ten-bit code | digital selective calling (ITU-R M.493) | share of words whose last three bits count the zeros in the first seven | 13 % |
| ASCII synchronous | anything byte-oriented | share of printable bytes | 38 % |

The stop length of a start-stop code is read from the shortest gaps between characters. The text then gets a
score for how English it looks (the share of letters in "etaoin shrdlu"), and **Find strings** lists every run of
four or more readable characters. A code is reported only when it beats chance by 25 points and reaches 80 %;
otherwise the reader says so and shows the bits. Encryption is not attempted.

## The test signals

Each is read with only the box given, at 15 dB in its occupied bandwidth:

| Signal | Rate found | Code found | Valid | Text |
|---|---|---|---|---|
| RTTY: ITA2, 45.45 Bd, 170 Hz, 1.5 stop bits | 45.45 Bd | ITA2 start-stop, 1.5 stop bits | 100 % | right |
| SITOR: CCIR 476, 100 Bd, 170 Hz | 100.01 Bd | CCIR 476, most significant bit first | 100 % | right |
| DSC: dot pattern, then ten-bit words, 100 Bd | 100.00 Bd | DSC ten-bit code | 94 % (the dot pattern is not words) | symbols |
| ASCII 8N1, 300 Bd FSK, 200 Hz | 300.00 Bd | ASCII start-stop, 8 bits | 100 % | right |
| ASCII 8N1 on differential BPSK, 300 Bd | 307.7 Bd | ASCII start-stop, 8 bits | 100 % | right |

An inverted signal (the tones swapped, as on the other sideband) is read as such. Against noise, five tries at each
SNR, the text comes out right from about 10 dB: 4 or 5 of 5 at 10 dB, 1 to 4 of 5 at 6 dB, none at 3 dB. A real
decoder for one known mode does better, because it knows the rate, the shift and the framing before it starts.

## What is simplified

Two-tone FSK, BPSK and QPSK only; no equaliser, so a fading or multipath channel (see [HF fading](hf_fading.md))
costs more than it would in a modem; the clock is one phase for the whole box, which suits synchronous codes and
start-stop codes alike only because start-stop characters are re-timed on each start bit; ITA2's figures are the
international set, so national characters (such as the US "$" for D) show as the international ones.

## References

- ITU-T Recommendation S.1, *International Telegraph Alphabet No. 2*.
- ITU-R M.476-5, *Direct-printing telegraph equipment in the maritime mobile service*, 1995.
- ITU-R M.625-4, *Direct-printing telegraph equipment employing automatic identification in the maritime mobile
  service*, 2012.
- ITU-R M.493-15, *Digital selective-calling system for use in the maritime mobile service*, 2019.
- ITU-R M.540-2, *Operational and technical characteristics for an automated direct-printing telegraph system for
  promulgation of navigational and meteorological warnings and urgent information to ships (NAVTEX)*, 1990.
- DecSIG, Arclamp, 2026: github.com/CasualArclamp/DecSIG (the idea of reading unknown signals; GPL, no code taken).
