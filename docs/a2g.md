# Air-to-ground and UAV links

`ew_toolbox.a2g` covers links between the air and the ground: how often buildings block the line of sight
from a UAV, the altitude that covers the most ground, an aircraft talking to a coastal station over the sea,
and where a ground jammer takes a UAV's control link.

```python
from ew_toolbox import a2g

a2g.fit_sigmoid("urban")                            # (8.59, 0.162): P.1410 geometry, refitted
a2g.optimal_altitude_m(110, 2e9, "urban")           # (1992 m, 2311 m): altitude and the radius it covers
link = a2g.ControlLink(env="suburban")
a2g.js_db(link, 3e3, 0.0, 300.0)                    # J/S at a UAV 3 km out at 300 m
```

## Line of sight over buildings

Recommendation ITU-R P.1410 describes a built-up area by the fraction of land under buildings (`alpha`), the
buildings per square kilometre (`beta`) and the Rayleigh scale of their heights (`gamma`), and gives four
standard areas: suburban (0.1, 750, 8 m), urban (0.3, 500, 15 m), dense urban (0.5, 300, 20 m) and
high-rise urban (0.5, 300, 50 m). A ray over a ground range `r` crosses `floor(r sqrt(alpha beta) / 1000)`
buildings and clears each with probability `1 - exp(-h_n^2 / 2 gamma^2)` at its height `h_n` above that
building's slot. `los_probability_geometric` computes that product.

Al-Hourani et al. (2014) fitted it with a sigmoid in the elevation angle, `1 / (1 + a exp(-b (theta - a)))`.
`fit_sigmoid` refits it from the geometry:

| area | a | b | rms misfit | best edge elevation |
| --- | --- | --- | --- | --- |
| suburban | 4.22 | 0.363 | 0.016 | 21.2 deg |
| urban | 8.59 | 0.162 | 0.019 | 40.8 deg |
| dense urban | 10.90 | 0.138 | 0.019 | 47.3 deg |
| high-rise urban | 25.86 | 0.125 | 0.030 | 65.0 deg |

The published urban pair is (9.61, 0.16); against the same geometry it misfits by 0.038 rms, twice the refit,
mostly at low angles. The fit hardly depends on the platform's height (8.59 at 300 m, 1 km and 3 km).

## Coverage and the best altitude

`mean_path_loss_db` is free space plus an excess of `eta_los` in sight and `eta_nlos` out of it, weighted by the
probability of each (1 and 20 dB, Al-Hourani's urban values, by default for every area; set your own). The
excess depends only on the elevation angle, so at the edge of the largest coverage disc the elevation is the
same for any loss budget (`optimal_elevation_deg`), and the best altitude and radius both scale with
`10^(L / 20)`. With the published urban pair this gives 42.44 degrees, which is the optimum Al-Hourani et al.
published: a check that the loss, the coverage edge and the optimisation are all set up as theirs.

```bash
ew-toolbox a2g --part uav
```

![Line of sight against elevation, and coverage radius against altitude](a2g/uav.png)

## Aircraft to a coastal station over the sea

`sea_loss_db` uses the sea module's rays (direct and sea-reflected on a curved Earth, Fresnel reflection,
roughness from the wind, smooth-earth diffraction past the horizon, optionally a third ray from an evaporation
duct). Meng and Lee (2011) flew a Learjet toward a station on Singapore's coast at 0.37, 0.91 and 1.83 km and
measured the loss at 5.7 GHz from 45 to 95 km, at antennas 7.65 and 2.10 m above the sea, and published
least-squares lines through it. Medians of model minus measurement, vertical polarization, 2.1 m/s wind (their
median):

| aircraft | station | free space | two rays | two rays and a 13 m duct |
| --- | --- | --- | --- | --- |
| 1.83 km | 7.65 m | +7.9 dB | +6.3 | +5.0 |
| 1.83 km | 2.10 m | +8.5 | +6.6 | +5.3 |
| 0.91 km | 7.65 m | +6.3 | +3.6 | +3.1 |
| 0.91 km | 2.10 m | +7.5 | +3.7 | +3.6 |
| 0.37 km | 7.65 m | +8.3 | +8.3 | +6.2 |
| 0.37 km | 2.10 m | +8.6 | +14.2 | +8.8 |

Every model loses more than was measured, because the measurements themselves sit 6 to 9 dB under free space.
The authors put that down to ducting: an evaporation duct for the lower antenna and an elevated duct near 1 km
at the highest altitude, both seen in that tropical sea. The evaporation-duct ray closes part of the gap,
most where the aircraft at 0.37 km nears its horizon (85 to 91 km) and the two-ray field falls into
diffraction. Nothing here models an elevated duct.

`specular_delay_s` gives the sea reflection's delay behind the direct ray: under 2 ns at 1.83 km and under
0.3 ns at 0.37 km over these ranges. That is far inside the measurement's 50 ns resolution, so the 20 to
480 ns delay spreads they measured (longest at the lowest altitude) are not the specular reflection; they
point, as the authors say, to longer paths through a duct.

```bash
ew-toolbox a2g --part sea
```

![Loss over the sea at three altitudes against the measured lines](a2g/sea.png)

## Jamming a UAV's control link

`ControlLink` puts a control station and a jammer on the ground; both reach the UAV through
`mean_path_loss_db`, so the jammer-to-signal ratio `js_db` depends on where the UAV is. The link is lost where
J/S exceeds `-required_db`; `spread_db` is processing gain the jammer cannot match (frequency hopping or
spreading). With equal free-space loss on both paths the edge is an Apollonius circle around the station
(`free_space_denial_circle`); the tests check `js_db` reproduces it when the excess losses are zero.

Over suburban ground, with a 10 dBW station, a 20 dBW jammer 15 km away at 2.4 GHz and a link that needs
10 dB over the jamming, free space keeps control inside 1.5 km of the station (7.2 km^2). Buildings change
that, and altitude decides how: control holds over 8.8 km^2 at 60 m, 23 km^2 at 300 m and 115 km^2 at
1500 m. Climbing makes the station's path steep and clear while the far jammer's stays shallow and behind
buildings, worth up to the full 19 dB between the excess losses.

```bash
ew-toolbox a2g --part jam
```

![Where the control link holds at 60, 300 and 1500 m](a2g/jam.png)

## Limits

- The building model is statistical: it gives the chance of a clear line of sight, not whether a given
  street has one. Excess losses are averages; shadowing spread around them is not modelled.
- The jamming maps use mean losses for both paths; real links fade, and the jammer's and station's antennas
  are taken as isotropic toward the UAV.
- Over the sea, the elevated duct Meng and Lee saw is not modelled, and their station antennas' patterns are
  not either.

## References

- Recommendation ITU-R P.1410, *Propagation data and prediction methods required for the design of terrestrial
  broadband radio access systems operating in a frequency range from 3 to 60 GHz*.
- A. Al-Hourani, S. Kandeepan and S. Lardner, "Optimal LAP altitude for maximum coverage," *IEEE Wireless Commun.
  Lett.*, 3(6), 569-572, 2014.
- Y. S. Meng and Y. H. Lee, "Measurements and characterizations of air-to-ground channel over sea surface at
  C-band with low airborne altitudes," *IEEE Trans. Veh. Technol.*, 60(4), 1943-1948, 2011.
- J. Wang et al., "Wireless channel models for maritime communications," *IEEE Access*, vol. 6, 2018.
