# Modulation classification

`ew_toolbox.modclass` names the constellation of an intercepted digital signal from its fourth-order cumulants,
without demodulating it (Swami and Sadler, 2000).

```python
from ew_toolbox import modclass

x = modclass.symbols("16QAM", 1024, snr_db=10)        # unknown carrier phase
modclass.classify(x, noise_power=0.1)                  # '16QAM'
y, f = modclass.derotate(x)                            # remove a residual carrier offset first
```

## The features

With `C21 = E|x|^2`, the normalised cumulants are `C40 = (E[x^4] - 3 E[x^2]^2) / C21^2` and
`C42 = (E|x|^4 - |E[x^2]|^2 - 2 C21^2) / C21^2`. Circular Gaussian noise has no fourth-order cumulants, so only its
share of `C21` needs taking off (`noise_power`). An unknown carrier phase turns `C40` by four times the phase, so
its magnitude is used. `THEORY` computes both from each constellation's points; the tests check them against
Swami and Sadler's table and against 200,000 noise-free symbols:

| | BPSK | 4-PAM | QPSK | 8-PSK | 16-QAM | 64-QAM |
| --- | --- | --- | --- | --- | --- | --- |
| \|C40\| | 2 | 1.36 | 1 | 0 | 0.68 | 0.619 |
| C42 | -2 | -1.36 | -1 | -1 | -0.68 | -0.619 |

`classify` picks the nearest point in that plane.

## How well it works

Symbols at one sample each, timing known, noise power known; averaged over the six constellations:

| symbols | 90 % right from | at 20 dB |
| --- | --- | --- |
| 256 | 10 dB | 93 % |
| 1,024 | 6 dB | 99 % |
| 4,096 | 4 dB | 100 % |

At 5 dB with 1,024 symbols the PSKs and 4-PAM are always right; 16-QAM and 64-QAM, whose points are only 0.086
apart, are confused about a quarter of the time each way. The error in a cumulant falls as one over the square
root of the record, so separating the QAMs is a matter of length.

## A residual carrier offset

Even 0.01 cycles a symbol of offset spins `x^4` round and averages `C40` to nothing, and every constellation
reads as 8-PSK. `derotate` finds the offset from the line left by raising the symbols to the second power (BPSK,
PAM) or the fourth (QPSK, QAM), refined to a hundredth of an FFT bin, and removes it; a line must stand 8 times
over the spectrum's median (noise alone reaches about 4). That brings accuracy at 10 dB back from 17 % to 91 %;
64-QAM, whose fourth-power line is weakest, recovers to only about half. 8-PSK has no line below the eighth power
and is left alone, which costs nothing since its `C40` is zero anyway.

```bash
ew-toolbox modclass               # --symbols 4096 --snr-db 5
```

![The cumulant plane, accuracy against SNR, and the confusion matrix at 5 dB](modclass/modclass.png)

## From a recording

`modclass-file` finds the carrier, symbol rate, matched filter and timing blind, then classifies
(`ew_toolbox.modclass.blind`); [`recordings.md`](recordings.md) has the steps, the file formats and the limits.

## Limits

- `classify` itself wants one sample a symbol at the right timing; `modclass.blind.analyse` gets there from
  raw samples.
- Noise power is taken as known; it can be estimated from an empty channel nearby.
- Only fourth-order features: constellations whose fourth-order cumulants nearly coincide need
  sixth-order ones as well.

## References

- A. Swami and B. M. Sadler, "Hierarchical digital modulation classification using cumulants," *IEEE Trans.
  Commun.*, 48(3), 416-429, 2000.
- O. A. Dobre, A. Abdi, Y. Bar-Ness and W. Su, "Survey of automatic modulation classification techniques:
  classical approaches and new trends," *IET Commun.*, 1(2), 137-156, 2007.
