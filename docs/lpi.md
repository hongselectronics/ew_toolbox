# LPI radar interception

`ew_toolbox.lpi` covers low-probability-of-intercept radar from the interceptor's side: the waveforms such
radars use, how an intercept receiver finds and measures them in noise, and the budget that decides who sees
whom first.

```python
from ew_toolbox import lpi

fs = 100e6
x = lpi.awgn(lpi.phase_code(lpi.p4_phases(100), fs, chip_s=0.2e-6, repeats=24), snr_db=0.0)
lpi.estimate_code(x, fs)          # chip rate 5.002 MHz, 100 chips
```

## Waveforms

- `fmcw`: a triangular sweep, up across its bandwidth in half the period and back down.
- `frank_phases(m)`: the Frank code of `m^2` chips, phase `2 pi i j / m` in row `i`, column `j`. Its
  periodic autocorrelation has no sidelobes at all; the tests check that.
- `p4_phases(n)`: the P4 code, phase `pi k^2 / n - pi k`: a linear-FM chirp sampled once per chip, so its
  phase steps grow linearly.
- `phase_code` puts any code on a carrier with chips of a given length, repeated.

## Finding them

**Pseudo-Wigner-Ville distribution** (`pwvd`; Pace, section 8.3). For each time, the Fourier transform over
lag of `x(t + m) x*(t - m)`, with the lags windowed. A linear-FM sweep becomes a straight ridge, concentrated
better than any other time-frequency distribution manages. `estimate_fmcw` reads a triangular sweep's
bandwidth and period off the ridge, after smoothing over a few columns, and its chirp rate as `2B / T`. A
20 MHz sweep every 20 us, at 0 dB per sample, comes back as 19.4 MHz, 19.4 us and 2.00 MHz/us; at -5 dB it
still does, within 3 %. At -10 dB the ridge breaks up.

**Cyclic features** (`cyclic_profile`; Pace, section 8.6). The cyclic autocorrelation is the Fourier
transform over time of `x(t + tau) x*(t)`; its lines are the signal's hidden periodicities. Noise has none. A
phase code shows two families: lines at multiples of the code's repetition rate `r = 1 / (N Tc)`, and the
strongest of the rest at its chip rate `N r` and twice that. `estimate_code` finds `r` as the strongest line,
then the multiple `k r` with the strongest line and a partner at `2 k r` (the sideband next to the chip rate has
none). That gives the chip rate and `N = k` together. Frank codes of 64 and 36 chips and a P4 of 100, with
0.2 us chips sent 24 times (17 to 48 thousand samples a capture), come back exact at 0 and -5 dB; the P4 codes
at -10 dB too. Six repetitions are enough at 0 dB for codes of 36 chips or more. Noise alone reports no code.

## Who sees whom first

The radar's range to a target goes as the fourth root of its power; an intercept receiver's range to the radar,
as the square root (one way, not two). Schleher's intercept factor is their ratio: below 1, the radar sees the
target before the target's receiver hears the radar. `ew-toolbox lpi` works the budget for a 1 W FMCW radar at
9.4 GHz, 30 dBi, sweeping 50 MHz in 1 ms:

| | Range | Intercept factor |
| --- | --- | --- |
| Radar detects 1 m^2 (13 dB in one 1 kHz range bin) | 6.7 km | |
| Wideband intercept receiver: 2 GHz, 0 dBi, 15 dB needed | 1.6 km | 0.24 |
| Receiver matched to the 50 MHz sweep, 10 dBi | 63.6 km | 9.5 |
| Pulsed radar of the same reach (1 kW peak, 1 us), wideband receiver | 50 km | 7.5 |

So the FMCW radar is quiet only against a wideband receiver. Its advantage is processing gain: it integrates a
whole sweep coherently, and the receiver does not know the sweep. A receiver that does know it, or that
integrates with time-frequency and cyclic processing as above, takes most of the advantage back. Turning the
power down helps the radar, since its range falls more slowly than the interceptor's.

![LPI](lpi/lpi.png)

## What is simplified

Complex baseband with a known sampling rate; one signal at a time; white noise; no multipath or Doppler. The
receivers in the budget are described by bandwidth, gain, noise figure and the SNR they need, not by their
architecture. The estimators assume the signal fills the capture.

## References

- P. E. Pace, *Developing Digital RF Memories and Transceiver Technologies for Electromagnetic Warfare*,
  Artech House, 2022, chapter 8 (time-frequency and cyclostationary detection).
- D. L. Lynch, *Introduction to RF Stealth*, 2nd ed., 2021, section 4.2 (intercept receivers and LPI processing).
- N. Levanon and E. Mozeson, *Radar Signals*, Wiley, 2004, chapter 6 (Frank and P4 codes).
- D. C. Schleher, *Electronic Warfare in the Information Age*, Artech House, 1999 (the intercept factor).
