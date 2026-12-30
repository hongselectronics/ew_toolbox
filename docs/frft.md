# Chirp detection with the fractional Fourier transform

`ew-toolbox frft-detect` (`ew_toolbox/lpi/frft.py`) detects linear-FM pulses the way a digital wideband ESM
receiver can: it tries a set of fractional Fourier transform orders, one per chirp rate of interest, and
thresholds the largest magnitude. It also shows a loss that the usual implementation hides, and the cheap fix
from Barth et al. (2026).

![The FrFT plane of a chirp in noise, peak loss against centre frequency, and detection curves](frft/overview.png)

```bash
ew-toolbox frft-detect                                      # the demo above
ew-toolbox frft-detect --input capture.sigmf-meta           # scan a recording in 1024-sample blocks
ew-toolbox frft-detect --input iq.cf32 --fs-mhz 1024 --fmt cf32 --rates -64:8:64 --pfa 1e-4
```

## The transform

The FrFT of order `a` rotates the time-frequency plane by `a x 90°`. A linear-FM pulse is a straight line in that
plane; at the order that turns it parallel to the frequency axis, all its energy collects at one point, so the
chirp becomes a tone (left panel). `frft()` computes it by the Ozaktas et al. method: interpolate by two, multiply
by a chirp, convolve with a chirp by FFT, multiply by a chirp, keep every other sample. For a chirp of rate `r`
sampled at `fs` over `N` samples, the matched order has `cot(a pi/2) = -r N / fs^2`.

## The loss, and the fix

The output is sampled. A chirp's peak lands at a position set by its centre frequency, and that position rarely
falls exactly on a sample, just as a tone rarely falls on a DFT bin. The peak then drops to `sinc(e sqrt(N))` of
its ideal value, where `e` is the distance to the nearest sample: down to `sinc(1/2) = 0.64` (3.9 dB) halfway
between samples. The transform already computes twice as many samples before its last step; keeping them halves
the spacing and the worst case becomes `sinc(1/4) = 0.90`, about 3 dB better, at no cost in the transform. The
middle panel shows the model and the computed peaks for both.

## The detector

Under noise alone each output sample's magnitude is Rayleigh, so the threshold for a false-alarm probability
`Pfa` over `M` orders and `N` samples (or `2N`) is `sqrt(-s^2 ln(1 - (1 - Pfa)^(1/(M N))))`, with `s^2` the noise
power through the transform (measured once, close to one). The right panel compares the two: on random rates and
centres the oversampled detector gains about 1 dB, and at the worst-case centre about 2 to 3 dB. False alarms stay
at the set rate (tested).

Scanning a file, each block over the threshold reports its time, the matched chirp rate and the centre frequency
its peak position implies.

## Limits

One pulse per block, filling it; partial pulses lose energy in proportion. The chirp rate set should bracket the
rates expected: between two trial rates the peak spreads. The Ozaktas method assumes the signal's time-frequency
content sits within a circle of the sampled span, which a band-limited block meets.

## References

- H. M. Ozaktas, O. Arikan, M. A. Kutay and G. Bozdagi, "Digital computation of the fractional Fourier transform,"
  *IEEE Trans. Signal Process.*, 44(9), 1996.
- C. Barth, O. Saotome, A. de Oliveira and R. Machado, "Enhanced LFM detection in digital ESM receivers via
  oversampled fractional Fourier transform," *IEEE Signal Process. Lett.*, 33, 2026 (open access, CC BY 4.0).
- A. de Oliveira and F. D. Backx, "Detection in the fractional Fourier domain for digital wideband ESM receivers in
  electronic warfare," *21st European Radar Conference*, 2024.
