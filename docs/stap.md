# Space-time adaptive processing for airborne GMTI

`ew_toolbox.stap` is the multichannel half of ground moving-target indication: an airborne radar with an
array along its flight path, adapting its channels and pulses together to cancel the ground and see slow
movers.

```python
from ew_toolbox import stap

r = stap.Radar()                                  # 8 channels, 10 pulses, 450 MHz, 300 Hz PRF, 50 m/s, CNR 40 dB
stap.brennan_rank(r), stap.clutter_rank(r)        # (17.0, 17)
loss = stap.sinr_loss(r, stap.post_doppler_weights(r, 3))
x = stap.cube(r, 120, targets=[(40, 0.0, 8.0, 0.0)])   # range cell, azimuth, radial m/s, SNR dB
power, dop = stap.range_doppler(r, x, "post-doppler")
```

## The clutter ridge

A ground patch at azimuth `az` off broadside reaches the array at the spatial frequency
`theta = (d / lambda) sin(az)` and returns at the Doppler `f = (2 v / lambda) sin(az)`. So the clutter lies on
a line, `f / PRF = beta theta`, with `beta = 2 v T / d` the number of half element spacings the platform moves
in a pulse. `clutter_covariance` sums 361 patches round the range ring, weighted by a cosine element pattern
with a -30 dB back lobe; `icm_sigma_v` adds intrinsic clutter motion (wind-blown ground) as a Gaussian taper
across pulses, `crab_deg` turns the array off the velocity vector, and `jammers_deg` adds barrage jammers,
coherent across channels and white from pulse to pulse.

The clutter fills only part of the `NM`-dimensional space. Brennan's rule says how much:
`N + (M - 1) beta` eigenvalues. With 8 channels and 10 pulses:

| case | Brennan's rule | eigenvalues over the noise |
| --- | --- | --- |
| beta 1 | 17 | 17 of 80 |
| beta 2 (half the PRF) | 26 | 26 |
| beta 1.25 | 19.3 | 23 |
| beta 1, ground moving 0.5 m/s rms | 17 | 32 |

The rule is exact for a whole `beta` and an underestimate otherwise; intrinsic motion spreads the ridge in
Doppler and the clutter over many more eigenvalues, which is what makes real clutter harder.

```bash
ew-toolbox stap --part clutter
```

![The Capon spectrum of the clutter ridge at beta 1 and 2, and its eigenvalues](stap/clutter.png)

## SINR loss and the minimum detectable velocity

`sinr_loss` gives the SINR a set of weights reaches at the look direction, against Doppler, over what it
would reach in noise alone (`NM`). The optimum is `R^-1 s`. Four cheaper processors are compared with it:

- **no adaptation**: a fixed beam with a 40 dB Chebyshev taper and a 60 dB Chebyshev Doppler filter;
- **DPCA** (displaced phase centre antenna): channel `n + 1` on one pulse minus channel `n` on the next, which
  cancels the clutter exactly when `beta` is 1 and the platform has carried one channel to where the next was;
- **factored, 1 bin** (Ward's 1DT): Doppler filter each channel, then adapt the 8 channels of that bin;
- **post-Doppler, 3 bins** (Ward's mDT, sometimes called extended factored): adapt the channels of three
  adjacent Doppler bins together, 24 weights instead of 80.

`mdv` reads the minimum detectable velocity as the lowest radial speed where the loss beats -5 dB:

| processor | beta 1 | beta 1.25 | beta 1 with a 30 dB jammer at 40 deg |
| --- | --- | --- | --- |
| optimum | 5.8 m/s | 5.3 m/s | 5.8 m/s |
| post-Doppler, 3 bins | 6.7 | 6.0 | 6.7 |
| DPCA | 8.7 | never | never |
| factored, 1 bin | 35 | 34 | 35 |
| no adaptation | never | never | never |

Three Doppler bins come within about a dB of the optimum everywhere, with less than a third of the weights.
One bin does not: with only 10 pulses, its Doppler filter's mainlobe and sidelobes take in clutter from more
directions than 8 channels can null. DPCA is excellent at exactly `beta` 1 and fails as soon as the PRF moves,
and it has no defence against a jammer; the adaptive processors put a null on the jammer (the tests check its
depth) and lose almost nothing.

```bash
ew-toolbox stap --part loss
```

![SINR loss against Doppler for five processors in three cases](stap/loss.png)

## Training data

The covariance is never known; it is estimated from neighbouring range cells, `smi_weights`. Reed, Mallett
and Brennan showed that with `K` independent snapshots the average SINR is `(K + 2 - NM) / (K + 1)` of the
optimum. Measured here with 80 degrees of freedom: 0.218 at `K` = 100 (theory 0.218), 0.507 at 160 (0.509) and
0.803 at 400 (0.803). Fewer weights need fewer cells, which matters because the ground is rarely the same over
hundreds of range cells.

## A range-Doppler map

`cube` makes a data cube of independent range cells with this covariance and adds movers; `range_doppler`
forms the map, training each cell's weights on the cells round it (two guard cells either side). Two movers at
0 dB per element and pulse, 8 and 25 m/s, in 120 range cells:

| processor | 8 m/s mover over the next strongest cell | 25 m/s |
| --- | --- | --- |
| no adaptation | -24.5 dB (buried) | -11.5 dB |
| post-Doppler, 3 bins | +10.4 | +7.9 |
| full STAP | +9.7 | +4.5 |

With about 115 training cells, estimation costs the 80-weight processor 5 dB and the 24-weight one 1 dB, so
the smaller processor comes out ahead on real data even though it is slightly worse with a known covariance.

```bash
ew-toolbox stap --part map
```

![Range-Doppler maps without adaptation, with post-Doppler STAP and with full STAP](stap/map.png)

## Limits

- One range ring at the horizon with no range ambiguities, no elevation spread and no terrain; every range
  cell has the same clutter statistics (homogeneous). Real clutter changes with range and terrain, and
  heterogeneous training is the main practical problem of STAP.
- Ideal channels: no channel mismatch, which in practice limits cancellation.
- The radar is generic (UHF, 8 by 10), chosen so the computations stay small; nothing here describes a fielded
  system.

## References

- J. Ward, *Space-Time Adaptive Processing for Airborne Radar*, MIT Lincoln Laboratory Technical Report 1015,
  1994 (approved for public release).
- W. L. Melvin, "A STAP overview," *IEEE Aerosp. Electron. Syst. Mag.*, 19(1), 19-35, 2004.
- I. S. Reed, J. D. Mallett and L. E. Brennan, "Rapid convergence rate in adaptive arrays," *IEEE Trans. AES*,
  10(6), 853-863, 1974.
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014, chapter 9.
