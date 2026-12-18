# Received power as range, and terrain in the way

Two things a bearing alone does not tell you: how far along it the emitter is, and whether the
ground lets you see that far. `ew_toolbox/geoloc/rss.py` adds received power to the measurements
the solver understands; `ew_toolbox/terrain/` answers the line-of-sight question.

## Power as a measurement

```bash
ew-toolbox geo-power
```

```
Received power as range: 150 MHz, path-loss exponent 3, 6 dB shadowing, 2 deg bearings, emitter 5 W at (15.0, 12.0) km
one power reading gives range to 46 % (1 sigma), at any range
one site, -72.6 dBm on a bearing of 52.0 deg, transmitter between 1 and 20 W:
  range 7.7 to 20.9 km, most likely 12.7 km (truth 19.2 km); 3.1 to 52.5 km with 2 sigma of shadowing
three sites:
  bearings only                       : error    608.6 m   95% ellipse   1450.7 x   915.9 m (major axis 133 deg from north)   chi2  0.01 on 1 dof
  power differences only              : error   5206.3 m   95% ellipse  19047.6 x 12712.1 m (major axis  84 deg from north)   chi2  0.00 on 0 dof
  bearings + power differences        : error    141.5 m   95% ellipse   1512.9 x   898.8 m (major axis 136 deg from north)   chi2  0.97 on 3 dof
  bearings + power, transmitter known : error    428.8 m   95% ellipse   1517.9 x   911.9 m (major axis 139 deg from north)   chi2  0.73 on 4 dof
95% ellipse coverage over 400 trials, bearings + power differences: 95.0%
```

![One site with a bearing and a range band; three sites with and without power; Monte Carlo](geoloc/power.png)

The model is the log-distance path loss of the textbooks: free space out to 1 km, then
`10 n` dB per decade, with whatever the model leaves out (hills, buildings, foliage) treated as
a Gaussian error in dB.

- **One reading gives the range to within a factor.** `sigma_d / d = ln(10) / (10 n) x sigma_dB`:
  46 % of the range for 6 dB and n = 3, at any range. The solver's ellipse for one site with a
  bearing reproduces this formula to 0.02 % (`tests/test_power.py`).
- **Left:** one site, a bearing and a power reading. If the transmitter's power is only known
  between 1 and 20 W, the range is a band. This reading happened to be 5 dB stronger than the
  model, so the band sits short of the truth; allowing two sigma of shadowing covers it and
  spans a factor of 17 in range.
- **Middle:** three sites. Power differences alone (which need no knowledge of the transmitter)
  give an ellipse 38 x 25 km. Bearings alone give 2.9 x 1.8 km, and adding power to them
  changes that by a few per cent. With good bearings, power adds almost nothing.
- **Right:** the ellipse for bearings and power together is honest: 95.0 % of 400 noisy fixes
  fall inside it.

So power earns its place when there is one site, or no bearings at all.

## Terrain

```bash
ew-toolbox terrain-los                                   # synthetic hills
ew-toolbox terrain-los --hgt N35W107.hgt --site 35.2,-106.6 --to 35.4,-106.3
```

```
Terrain: synthetic hills (seed 4), heights 1600 to 2500 m
path 28.2 km on a bearing of 122 deg, antennas 10 m and 2 m above ground, 300 MHz
line of sight: no; the ray passes 24 m below the dominant ridge at 26.6 km (-0.62 of the first Fresnel zone's radius, 38 m)
knife-edge loss 13.1 dB (nu = 0.88) on top of 111.0 dB of free-space loss: 124.1 dB
over smooth ground these antennas would see each other out to 18.9 km
from the site, 56 % of the ground within 40 km is in view
```

![What the site can see, and the profile along one path with its Fresnel zone](terrain/los.png)

- **Heights** come from a regular grid. `load_hgt` reads SRTM `.hgt` tiles (public data from the
  Shuttle Radar Topography Mission; none is shipped here). `synthetic` makes seeded fractal
  hills for demos and tests.
- **The ray** is straight over an Earth of 4/3 radius, the usual allowance for bending in a
  standard atmosphere. Over smooth ground that gives the textbook horizon, `4.12 (sqrt h1 + sqrt h2)` km.
- **The loss** of the one ridge that matters most is the knife-edge loss of ITU-R P.526:
  6 dB when the ray grazes it, nothing once the ray clears it by 0.6 of the first Fresnel zone.
  The approximation is within 0.15 dB of the Fresnel integrals (`tests/test_terrain.py`).
- **Left:** the same test along every bearing from the site. A site on high ground sees 56 % of
  what lies within 40 km.

Limits: one ridge (real paths with several lose more), bare-earth heights with no trees or
buildings, and no reflection from the ground.

References: T. S. Rappaport, *Wireless Communications*, 2nd ed., ch. 4; N. Patwari et al.,
"Relative location estimation in wireless sensor networks," IEEE Trans. Signal Processing 51(8),
2003; Recommendation ITU-R P.526 (diffraction).
