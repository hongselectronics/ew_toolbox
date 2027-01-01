# The cyclic spectrum

A power spectrum says how much power sits at each frequency. Every digital modulation also correlates its spectrum
with itself shifted by certain **cycle frequencies** alpha: the symbol rate, twice the carrier, the carrier plus and
minus the symbol rate. Noise correlates at no alpha but zero. So the plane of frequency against cycle frequency shows
a modulation's skeleton even where the power spectrum shows a hump, and it holds up in fading, because a feature that
keeps its place in alpha adds up however the channel turns its phase. `ew_toolbox.modclass.cyclo` draws that plane,
and the signal identifier uses it to check its PSK answers.

```bash
ew-toolbox cyclic-spectrum                  # five test signals in white noise and the poor channel, and two planes
ew-toolbox cyclic-spectrum --input box.sigmf-meta --alpha-max-hz 3000
```

In Python, `cyclo.features(x, fs)` measures a box and `cyclo.figure(x, fs)` draws its planes. In Spyder,
`examples/42_cyclic_spectrum.py` runs the same in cells.

![BPSK's two coherence planes and their cycle-frequency profiles: the symbol rate in the non-conjugate plane; twice
the carrier and a symbol rate either side in the conjugate one](cyclic/bpsk.png)

![QPSK's: the symbol rate, and a flat conjugate plane](cyclic/qpsk.png)

## Two planes

- The **non-conjugate** spectral correlation S^alpha(f), of X(f + alpha/2) with X*(f - alpha/2), has features at
  the symbol rate for any linear modulation with excess bandwidth, at FSK's hop rate and at DSSS's chip rate.
- The **conjugate** one, of X(f + alpha/2) with X(alpha/2 - f), has features only for signals whose constellation is
  not circular: at twice the carrier for BPSK, AM, ASK and CW; at twice the carrier and a symbol rate either side for
  BPSK; at the tones' sums for FSK and MSK; half a symbol rate either side for OQPSK. QPSK, 8PSK, square QAM and FM
  have none (Gardner, *Statistical Spectral Analysis*, 1988; Gardner, Napolitano and Paura, 2006).

Both are shown as **spectral coherence**, the correlation divided by the power at the two frequencies it joins, so a
feature reads from 0 to 1 whatever the signal's level, and a feature is counted by how far it stands above the
profile's median (noise gives 1.5 to 1.8 times).

The estimate is the **FFT accumulation method** (Roberts, Brown and Loomis, 1991): 64-point transforms a quarter
apart channelise the box; each pair of channels is multiplied, and a 256-point transform over time resolves alpha
within the pair's cell, to fs/4096 (2.3 Hz at 9.6 kHz). Blocks of 256 frames are averaged in magnitude, up to 16, so
a feature whose phase wanders with the channel still adds up. Both planes of a 5 s box take well under a second.

## What it shows

Test signals at 20 dB (1200 Bd; `ew-toolbox cyclic-spectrum`), conjugate features in times the floor:

| | white noise | poor channel (2 ms, 1 Hz) |
|---|---:|---:|
| BPSK | 7.0 (sides 6.7) | 5.7 (sides 4.7) |
| QPSK | 1.8 | 1.7 |
| MSK | 6.6 (sides 5.2) | 5.4 (sides 4.6) |
| 2FSK | 7.3 (sides 7.1) | 6.9 (sides 6.3) |
| AM | 6.9 | 6.0 |

8PSK and QAM stay at 1.7 to 1.8 too, in both; OQPSK shows 6.1 to 6.7 in white noise and 4.3 to 5.0 in the poor
channel, but no features a symbol rate either side (1.1 to 1.4). The symbol rate shows in the non-conjugate plane at
3.7 to 7.4 times the floor in both.

## The identifier's cyclic check

The power-of-the-signal lines that name PSK (the square for BPSK, the fourth power for QPSK, the eighth for 8PSK)
smear in fading, and the identifier used to call faded MSK "OQPSK" and faded 4FSK "8PSK". So when its answer is
QPSK, 8PSK or QAM, it now checks for a conjugate feature (there should be none: above 3.5 times the floor, the answer
is dropped), and when it is OQPSK, that there is one (at least 2.4 times) and none a symbol rate either side (above
3.5, dropped). A class dropped that way gives way to the next, and the evidence says why. Only those four answers
trigger the check, so it costs nothing for the others.

Recognition curves with and without it (15 classes, 6 SNRs from 0 to 30 dB, 10 trials each, 900 per channel):

| Channel | right | confident wrong | unknown |
|---|---|---|---|
| white noise | 735, unchanged | 1, unchanged | 164, unchanged |
| good (0.5 ms, 0.1 Hz) | 341 to 347 | 213 to 193 | 346 to 360 |
| moderate (1 ms, 0.5 Hz) | 304 to 307 | 234 to 190 | 362 to 403 |
| poor (2 ms, 1 Hz) | 309 to 318 | 191 to 150 | 400 to 432 |

In white noise nothing changed, point for point. Through fading, a sixth of the confident wrong answers turned into
unknown (638 to 533 over the three channels) and a few into right ones. MSK gained most (115 wrong to 45), then
4FSK (19 to 0 in the moderate and poor channels) and OQPSK (20 to 7). It is no cure. QPSK faded is still called QAM,
since both are circular and second-order features cannot part them. A dropped answer sometimes falls to another
wrong class: 2FSK in the poor channel went from 11 wrong to 17, MFSK in the good one from 28 to 32.

## What is simplified

Only second-order features: the fourth-order cyclic cumulants that part QPSK from 16QAM are not computed. The
thresholds were set on the same test signals as the curves. The box is taken as holding one signal; two signals
in one box add each other's features. The method's cells meet at half-bin steps in f, which the figures merge.

## References

- W. A. Gardner, *Statistical Spectral Analysis: A Nonprobabilistic Theory*, Prentice Hall, 1988.
- R. S. Roberts, W. A. Brown and H. H. Loomis, "Computationally efficient algorithms for cyclic spectral analysis,"
  *IEEE Signal Processing Magazine*, 8(2), April 1991.
- W. A. Gardner, A. Napolitano and L. Paura, "Cyclostationarity: half a century of research," *Signal Processing*
  86(4), 2006.
