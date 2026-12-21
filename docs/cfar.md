# Ships in sea clutter

`ew_toolbox.cfar` is about deciding whether a ship is there: how spiky sea clutter breaks the usual adaptive
thresholds, a threshold set from the clutter's own law, and a two-stage detector for a weak ship trace in
range-compressed data before any image is formed.

```python
from ew_toolbox import cfar

x = cfar.k_clutter(shape=0.5, size=100_000)          # spiky sea, mean power 1
hits, thr = cfar.ca_cfar(x, guard=2, train=16, pfa=1e-4)
t = cfar.k_threshold(1e-4, shape=0.5)                # 16.3 dB over the mean, from the K law
g = cfar.ggd_fit(amplitudes)                         # generalized gamma, by log-cumulants
hits, det = cfar.edt_detect(window, pfa=1e-6)        # (pulses, range cells) of amplitudes
```

The special functions (incomplete gamma and its inverse, polygamma, the Bessel `K`) are written in NumPy, so the
module needs no SciPy. Where SciPy is installed, a test checks them against it; they agree to about 1e-12.

## Clutter

- **K distribution** (`k_clutter`, `k_pfa`, `k_threshold`; Ward, Tough and Watts). Exponential speckle times a
  gamma-distributed local power, the texture, of shape `nu`: small is spiky, infinite is plain noise.
  `texture_cells` holds the texture over that many cells, as the swell does over metres to tens of metres. The
  tail is `2 / Gamma(nu) (nu t)^(nu/2) K_nu(2 sqrt(nu t))`; for 1e-4 the threshold is 9.6 dB over the mean
  for noise, 11.9 for shape 4, 14.5 for shape 1 and 16.3 for shape 0.5.
- **Generalized gamma** (`GGD`, `ggd_fit`). The amplitude law Li et al. (2026) use, which holds Rayleigh,
  Weibull and gamma as special cases. `ggd_fit` matches the first three sample log-cumulants: `c3^2 / c2^3`
  depends on the shape alone and is solved for it, then the power and the scale follow. On 300,000 samples
  the tests recover all three parameters to a few per cent, including a negative power.

## CFAR

`ca_cfar` scales the mean of `2 train` cells by `N (Pfa^(-1/N) - 1)`, exact in noise; `os_cfar` uses the
three-quarter order statistic instead. With Pfa 1e-4 and 32 training cells:

| clutter | CA, texture every cell | OS, every cell | CA, texture over 1000 cells | OS, over 1000 | K-law threshold |
| --- | --- | --- | --- | --- | --- |
| noise | 9.2e-5 | 1.1e-4 | 9.1e-5 | 1.1e-4 | 9.3e-5 |
| K, shape 4 | 1.4e-3 | 1.6e-3 | 9.8e-5 | 1.1e-4 | 8.8e-5 |
| K, shape 1 | 7.6e-3 | 1.1e-2 | 1.2e-4 | 1.3e-4 | 9.6e-5 |
| K, shape 0.5 | 1.5e-2 | 2.7e-2 | 1.4e-4 | 1.5e-4 | 9.6e-5 |

When the spikes change from cell to cell, averaging the neighbours cannot follow them, and false alarms rise
150-fold in the spikiest sea. When the texture changes slowly, the training cells see the same local power as
the cell under test and the design holds within half again. A threshold from the K law itself holds either
way, but only if the shape is known (or fitted) and the mean is right.

```bash
ew-toolbox cfar --part clutter
```

![K-distribution tails and measured false alarms](cfar/clutter.png)

## The extended double threshold

After range compression, and once range migration is corrected, a ship lies along many pulses in one range
cell, each pulse too weak to see. Li et al. (2026) proposed a two-stage test for this (`EDT`):

1. A loose first threshold `T1` from the fitted GGD at `Pfa1` keeps each pulse's cell that might be target.
2. Per range cell, the survivors' excesses over `T1`, measured in the GGD's gamma variable
   `kappa (x / sigma)^nu`, are summed. That sum's threshold depends on how many survived, `T2(N)`, set so the
   probability of a false alarm per range cell is `Pfa` whatever `N` turns out to be.

The paper finds `T2(N)` with a saddle-point approximation; here the sum of `N` excesses' distribution is computed
by numerical convolution (and by a Gaussian past 64 survivors). Designed for 1e-4 and counted over 500,000
range cells of 64 pulses, its false-alarm rate is 9.4e-5.

Against two simpler tests at the same Pfa of 1e-6 per range cell, in Rayleigh clutter with 64 pulses, the
signal-to-clutter per pulse each needs for a detection probability of 0.5:

| ship trace | double threshold, Pfa1 0.005 | double threshold, Pfa1 0.2 | one threshold per cell | sum of the window |
| --- | --- | --- | --- | --- |
| on all 64 pulses | 5.2 dB | 1.5 dB | 8.0 dB | -1.5 dB |
| on 16 of 64 | 7.2 | 5.2 | 9.4 | 4.6 |
| on 4 of 64 | 9.6 | 9.2 | 10.8 | 10.6 |

The double threshold always beats testing each pulse alone. A looser first threshold than the paper's 0.005
is worth 2 to 4 dB here. But when the ship fills the window, simply summing every pulse's gamma variable (exact:
the sum of `L` gamma variables of shape `kappa` is gamma of shape `L kappa`) is better by 3 dB; the double
threshold wins only when the trace covers a small part of the window. In spiky GGD clutter (power 1, shape 0.6)
the gap widens, because a pulse has to rise above the spikes to pass the first stage at all. A fair reading:
the double threshold is a guard against not knowing how long the trace is.

```bash
ew-toolbox cfar --part edt
```

![Detection probability against signal-to-clutter for three trace lengths](cfar/edt.png)

## Limits

- Clutter is independent from pulse to pulse within a range cell; real sea clutter decorrelates over
  milliseconds to tens of milliseconds, which makes every test here optimistic.
- The ship is a steady echo with a random phase; no fluctuation (Swerling) model is applied.
- The double threshold is built for clutter laws with a positive power (`nu > 0`).

## References

- K. D. Ward, R. J. A. Tough and S. Watts, *Sea Clutter: Scattering, the K Distribution and Radar Performance*,
  2nd ed., IET, 2013.
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014, chapter 7.
- H. Rohling, "Radar CFAR thresholding in clutter and multiple target situations," *IEEE Trans. AES*, 19(4), 1983.
- Z. Li, X. Qiu, C. Song, M. Shang and J. Chong, "An extended double threshold-based detection method for low-SNR
  maritime scene targets in range-compressed spaceborne SAR data," *IEEE Trans. Geosci. Remote Sens.*, vol. 64,
  5212615, 2026.
- W. H. Press et al., *Numerical Recipes*, 3rd ed., Cambridge, 2007, section 6.2 (incomplete gamma).
