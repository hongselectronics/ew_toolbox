# Propagation over the sea

Over water a radio link, a radar or an intercept receiver rarely sees free space. The sea
reflects strongly, so the received power swings with range and height as the direct and reflected
waves add and cancel; the Earth's bulge ends the line of sight; and on most days a thin layer of
humid air just above the water, the evaporation duct, bends microwaves back down and carries them
far past the horizon. `ew_toolbox/sea/` models all three, and checks itself against published
measurements and against a parabolic-equation solver that works from the air's refractivity.

| Module | What it does |
|---|---|
| `sea/surface.py` | Sea-water permittivity, Fresnel reflection (H and V), roughness from the wind (Miller-Brown or Ament), Smith shadowing, the Rayleigh criterion |
| `sea/rays.py` | Direct and sea-reflected rays over a curved Earth, the divergence factor, an optional third ray from an evaporation duct, smooth-earth diffraction (ITU-R P.526) past the horizon, and small-scale fading |
| `sea/refractivity.py` | Modified-refractivity profiles: standard air, the Paulus-Jeske evaporation duct, a surface duct; the lowest frequency a duct traps |
| `sea/pe.py` | Split-step parabolic equation: the propagation factor on a range-height grid from any refractivity profile |
| `sea/demos.py` | The scenes behind the three commands below |

## A link along a range

```bash
ew-toolbox sea-link
```

The default is the land-to-ship geometry of Sun et al. (2026): 5.8 GHz from a rooftop 25 m above the
sea to a ship's mast at 4 m, the ship sailing out to 33 km in a 7.7 m/s wind.

```
Over-sea link at 5800 MHz, antennas 25 m and 4 m, H polarization, wind 7.7 m/s
  wavelength 5.17 cm; sea wave height (1 sigma) 0.30 m
  outermost null                  3.87 km
  break distance                  7.74 km
  0.6 Fresnel clearance lost     13.73 km
  radio horizon                  28.85 km
  deepest null inside the break distance: 3.76 km (flat sea: 3.87 km)

  range km   free space   two rays flat   ray model   parabolic eq.
         1        107.7           110.6       109.4            110.9
         2        113.7           121.4       118.8            119.5
         5        121.7           119.4       118.7            118.5
        10        127.7           122.3       123.7            123.6
        15        131.2           128.0       132.7            132.1
        20        133.7           132.6       141.1            140.5
        25        135.7           136.3       149.0            148.9
        30        137.3           139.3       156.9            157.4
        40        139.8           144.2       174.8            174.8
  (basic transmission loss in dB between isotropic antennas)
```

![Loss against range: free space, the textbook two rays, the ray model on a rough curved sea, and the parabolic equation](sea/link.png)

Inside a few kilometres the two waves beat against each other, and the last and deepest null falls
where their path difference is one wavelength. On a flat sea with a reflection of -1 that is
`2 h1 h2 / lambda`, 3.87 km here; the Earth's curvature lowers both antennas' effective heights and
moves it to 3.76 km. Sun et al. saw the received power "drop substantially around 4 km". Beyond the
break distance `4 h1 h2 / lambda` the two waves only cancel more and more, and the loss climbs at
40 dB a decade instead of 20. The textbook flat-sea formula keeps doing that for ever; the real sea
curves away, so past the distance at which it intrudes into 0.6 of the first Fresnel zone the ray
model hands over to diffraction round a smooth sphere, reached at the radio horizon. The ray model
and the parabolic equation, which knows nothing about rays, agree to within 1 dB from 5 to 40 km.

### The ray model

For antennas at `h1` and `h2` a ground range `d` apart over an Earth of effective radius `k a`
(`k = 4/3` in a standard atmosphere):

* **Reflection point.** The ground range from the higher antenna is
  `d1 = d/2 + p cos((Phi + pi)/3)`, with `p = (2/sqrt 3) sqrt(k a (h1 + h2) + d^2/4)` and
  `Phi = arccos(2 k a (h1 - h2) d / p^3)` (Kerr; Blake). The path lengths and the grazing angle
  `psi` are then computed exactly in the plane of the path; the test checks that the path
  difference agrees with the textbook `2 h1' h2' / d`, where `h' = h - d1^2 / (2 k a)`.
* **The reflected wave** is multiplied by four factors: the Fresnel coefficient of sea water for the
  polarization; the divergence factor `D = (1 + 2 d1 d2 / (k a d tan psi))^(-1/2)` for the curved
  sea spreading the reflected bundle; the roughness factor `exp(-g) I0(g)` with
  `g = 2 (k sigma_h sin psi)^2` (Miller and Brown), where the waves' standard deviation is
  `sigma_h = 0.0051 v^2` m for a wind of `v` m/s; and optionally Smith's shadowing function.
* **Field** relative to free space: `F = |1 + Gamma D rho exp(-j k Delta)|`. Two rays are usually
  enough: Meng and Lee (2011) found two rays described 86 % of their 5.7 GHz air-to-sea channel
  responses and three rays 95 %.
* **Past the horizon**, the first-term residue formula of ITU-R P.526 for a smooth sphere,
  `F(X) + G(Y1) + G(Y2)`. Between the 0.6-Fresnel distance and the horizon the field is interpolated
  linearly in dB.

**Shadowing is off by default.** Sun et al. include Smith's function, but at the very low grazing
angles of long paths it removes far more of the reflection than measurements show: on the 37 km
over-sea path of Inoue and Akiyama (1974), with a grazing angle near 0.25 degrees, it would leave
2 to 3 % of the reflection, while they measured a median effective reflection coefficient of
0.65 to 0.82 at 4 and 6.7 GHz. `SeaPath(shadowing=True)` switches it on.

**Sea water** is one Debye relaxation plus ionic conductivity: relative permittivity about 70 below
a few GHz, 55 at 10 GHz and 22 at 30 GHz, with an effective conductivity of 5 S/m at low
frequencies, in line with ITU-R P.527. Horizontal polarization reflects at nearly -1 at every
grazing angle that matters; vertical polarization dips to a minimum near 7 degrees (its
pseudo-Brewster angle) and is the one that suffers more from the sea.

## Evaporation ducts

```bash
ew-toolbox sea-link --freq-mhz 9400 --h1-m 15 --h2-m 5 --duct-m 12 --max-km 60
ew-toolbox sea-coverage
```

![The same link with a 12 m evaporation duct: the three-ray model and the parabolic equation stay near free space far past the horizon](sea/duct.png)

Over the sea the humidity falls fast in the first metres above the water, and with it the
refractive index; the air bends rays down faster than the Earth curves away, and a layer some 5 to
40 m deep traps the microwaves in it. In the parabolic-equation picture this is a minimum in the
modified refractivity `M = N + 0.157 z` at the duct height `delta`; `refractivity.evaporation` is the
log-linear profile of Paulus and Jeske, `M = M0 + 0.125 (z - delta ln((z + z0) / z0))` with
`z0 = 1.5e-4` m.

![Coverage diagrams at 10 GHz from an antenna 10 m above the sea: standard air (lobes, then the horizon's shadow) and a 15 m evaporation duct](sea/coverage.png)

```
Coverage at 10000 MHz from an antenna 10 m above the sea (parabolic equation, horizontal polarization, smooth sea)
  propagation factor in dB at the antenna's own height:
  range km       standard     duct 15 m
        10            5.5         -10.0
        20           -6.0           2.4
        30          -23.0           4.0
        40          -41.4           4.9
        60          -79.6           6.3
        80         -118.3           7.5
  a 15 m evaporation duct traps frequencies above roughly 1.8 GHz
  radio horizon for a target at the antenna's height: 26.1 km
```

Without the duct the field at 10 m falls below -40 dB re free space by 40 km; with a 15 m duct it is
5 to 8 dB *above* free space from 40 to 80 km, because the trapped energy spreads in two dimensions
instead of three. Above the duct, part of the horizon's shadow is filled with energy that leaks out
of it; some of that comes from the log-linear profile itself, whose gradient stays below the
standard 0.118 M-units per metre for some tens of metres above the duct.

**A duct only traps frequencies high enough.** The usual estimate of the longest trapped
wavelength is `2.5 d sqrt(dM 1e-6)` for a duct `d` m deep with an `M` deficit `dM`: about 3.4 GHz for
a 10 m duct, 1.8 GHz for 15 m and 1.2 GHz for 20 m. The parabolic equation shows the cut-off
directly: at 40 km the 15 m duct raises the field at 10 GHz by more than 30 dB and at 1 GHz by far
less (a test checks both).

**Two models of the duct.**

* `pe.solve` is the physics: the narrow-angle parabolic equation marched by the split-step Fourier
  method (Levy 2000), with the sea as a perfect reflector for horizontal polarization and an
  absorbing layer above. It works from the refractivity profile and nothing else. In a standard
  atmosphere it reproduces the two-ray lobes inside the horizon (correlation above 0.97, within
  1.5 dB) and ITU-R P.526 past it to within 0.5 dB down to -100 dB.
* `SeaPath(duct_m=...)` is the engineering model of Wang et al. (2025) as modified by Feng et al.
  (2026): a third ray reflected at -1 from an effective duct height
  `h_e = delta + 0.157 (delta + h1 + h2)`, less a leakage loss `10 a_ED log10(d / d06)` beyond the
  0.6-Fresnel distance with `a_ED = 2.1 f_GHz^-1.021`. It was fitted to shore-to-ship measurements
  from 2 to 12.7 GHz.

The two agree within 3 to 4 dB from 20 to 60 km for the 12 m duct above. They part further when
the antennas sit low in a deep duct: for 5 m antennas in a 15 m duct at 10 GHz the parabolic
equation gives 11 to 16 dB above free space, the three-ray model about free space. The parabolic
equation here assumes one profile along the whole path and a smooth sea, both of which flatter the
duct, so it is the upper bound; the fitted model reflects what measured links achieved.

## Fast fading

```bash
ew-toolbox sea-fading
```

```
Small-scale fading over the sea: two rays with the path difference jittered by 0.39 cm (Dahman et al. 2019), 4 h at 10 samples/s, SNR 20 dB
  band        within 1 dB   2 dB   5 dB    (measured)
  1.39 GHz          86 %    96 %   100 %    (83 / 96 / 99 %)
  4.50 GHz          57 %    77 %    96 %    (32 / 61 / 93 %)
```

![Distribution of the power about its one-minute mean at 1.39 and 4.5 GHz, model and measurement](sea/fading.png)

Dahman et al. (2019) recorded ship-to-shore links at 1.39 and 4.5 GHz on the St. Lawrence estuary
and found the higher band fading far more about its local mean. Their explanation is a small random
jitter in the path difference between the two rays, from the layered air: a phase error of
`2 pi sigma / lambda` that matters three times as much at 4.5 GHz. `rays.fading_series` adds that
jitter (0.39 cm, their fit) to a slowly drifting path difference (`rays.drift_walk`, after their
description) and `rays.small_scale_fading_db` takes the power about its one-minute mean, as they did.

The 1.39 GHz band comes out as measured. At 4.5 GHz the model gets the 5 dB figure but spends too
much time within 1 to 2 dB of the mean: 52 to 57 % within 1 dB over eight seeds against 32 %
measured. The difference lies in how much time the slow drift spends near a null, which the paper
describes only loosely. Near a perfect null the power swings as a chi-squared variable with variance
`2 (2 pi sigma / lambda)^4`, as they derive; a test checks the code against that.

## Checks against measurement

| Source | What they measured | What the code gives |
|---|---|---|
| Sun et al. 2026, 5.8 GHz, 25 m to 4 m | power "drops substantially around 4 km" | deepest null at 3.76 km |
| Sun et al. 2026 | 0.6-Fresnel distance from P.1546's formula, 12.6 km | 13.7 km from the exact clearance |
| Inoue and Akiyama 1974, 37.2 km, about 190 m and 25 m | median path difference 21, 22.5 and 24 cm at K = 1.2, 1.4 and 1.6 | 15.4, 16.7 and 17.8 cm: the same climb with K, but 5 to 6 cm shorter |
| Inoue and Akiyama 1974 | effective reflection coefficient, median 0.65 to 0.82 at 4 and 6.7 GHz | 0.83 to 0.89 for winds of 3 to 8 m/s; 0.02 to 0.03 with Smith shadowing |
| Dahman et al. 2019, 1.39 GHz | 83 / 96 / 99 % within 1 / 2 / 5 dB | 83 to 94 / 96 to 100 / 100 % over eight seeds |
| Dahman et al. 2019, 4.5 GHz | 32 / 61 / 93 % | 45 to 57 / 67 to 77 / 94 to 96 % |
| ITU-R P.526 smooth earth | diffraction past the horizon | parabolic equation within 0.5 dB to -100 dB |
| two-ray model | lobes inside the horizon | parabolic equation correlates above 0.97 |

The Japanese path difference is the check the model does not pass. The geometry agrees with the
textbook approximation to 1 %, and reaches the flat-Earth 25.5 cm as `K` grows without bound, so the
gap is in the inputs: the paper gives the antenna heights only as "about", and its `K` values were
inferred from the same measurements. It is left as it is rather than tuned away.

## Limits

* Horizontal polarization in the parabolic equation; vertical polarization near grazing reflects
  almost the same way, but its pseudo-Brewster dip is only in the ray model.
* The parabolic equation treats the sea as smooth and the profile as the same along the whole path.
* One reflection point: no ship's superstructure, no other scatterers.
* The duct third ray and its leakage factor are fitted to one set of measurements, with the leakage
  fitted at an 11 m duct.
* Rain, gases and clouds are not included here; `ew_toolbox/satcom` has ITU-R rain attenuation.

## References

* B. Sun et al., "Modeling and analysis of land-to-ship maritime wireless channels at 5.8 GHz",
  *IEEE Trans. Wireless Commun.*, vol. 25, 2026, doi:10.1109/TWC.2025.3634176.
* J. Feng et al., "A modified three-ray model for maritime wireless communication with evaporation
  ducts", *IEEE Wireless Commun. Lett.*, vol. 15, 2026, doi:10.1109/LWC.2026.3651568.
* G. Dahman et al., "Improved 2-ray model for overwater propagation channels: modeling the
  instantaneous variations in the received signal strength", *IEEE Wireless Commun. Lett.*, vol. 8,
  no. 3, 2019, doi:10.1109/LWC.2019.2897664.
* J. Wang et al., "Wireless channel models for maritime communications", *IEEE Access*, vol. 6,
  2018, doi:10.1109/ACCESS.2018.2879902.
* Y. S. Meng and Y. H. Lee, "Measurements and characterizations of air-to-ground channel over sea
  surface at C-band with low airborne altitudes", *IEEE Trans. Veh. Technol.*, vol. 60, no. 4, 2011,
  doi:10.1109/TVT.2011.2136364.
* T. Inoue and T. Akiyama, "Propagation characteristics on line-of-sight over-sea paths in Japan",
  *IEEE Trans. Antennas Propag.*, July 1974.
* A. R. Miller, R. M. Brown and E. Vegh, "New derivation for the rough-surface reflection
  coefficient and for the distribution of sea-wave elevations", *IEE Proc. H*, 1984.
* B. G. Smith, "Geometrical shadowing of a random rough surface", *IEEE Trans. Antennas Propag.*,
  vol. 15, no. 5, 1967.
* C. Cox and W. Munk, "Measurement of the roughness of the sea surface from photographs of the sun's
  glitter", *J. Opt. Soc. Am.*, 1954.
* R. A. Paulus, "Practical application of an evaporation duct model", *Radio Science*, vol. 20,
  no. 4, 1985.
* M. Levy, *Parabolic Equation Methods for Electromagnetic Wave Propagation*, IET, 2000.
* D. E. Kerr (ed.), *Propagation of Short Radio Waves*, MIT Radiation Laboratory Series 13, 1951;
  L. V. Blake, *Radar Range-Performance Analysis*, 1980.
* Recommendations ITU-R P.526 (diffraction), P.527 (electrical characteristics of the Earth's
  surface), P.453 (refractivity) and P.1546 (the 0.6-Fresnel distance).
