# Synthetic aperture radar

`ew_toolbox.sar` works a side-looking imaging radar out from first principles: what sets its detail,
what its echoes look like, how an image is formed from them, what relief does to the picture, and what a
noise jammer does to it.

## Detail

| | Rule | Function |
| --- | --- | --- |
| In range | `c / 2B` for a pulse of bandwidth `B` | `range_resolution` |
| Across the line of sight | `lambda R / 2L` for an aperture `L` flown at range `R` | `cross_range_resolution`, `aperture_for` |
| Strip-map limit | half the antenna length, at any range | `stripmap_limit` |

From 768 km at 5.55 cm, a 10 m antenna lights a footprint 4.3 km wide. One echo cannot say where in that
footprint a ship is. Adding the echoes from 4.3 km of flight in phase resolves 5 m.

## Echoes and image

`echoes` writes the range-compressed echo of every scatterer for every pulse: a sinc `c / 2B` wide at
the scatterer's range, carrying the two-way phase. Receiver noise and a noise jammer add complex
Gaussian samples.

`backproject` forms the image directly. For each pixel and each pulse it looks up the echo at the
pixel's range, removes the phase a scatterer there would have had, and adds. With `snapshots` it
returns the picture after any number of pulses, so the detail can be watched sharpening as the aperture
grows. `width_3db` measures a point's width in the result; the tests hold it within 8 % of
`0.886 lambda R / 2L` and `0.886 c / (2B sin(incidence))`.

```python
import numpy as np
from ew_toolbox import sar

lam, slant = 0.0555, 768e3
aperture = sar.aperture_for(lam, slant, 5.0)
x = np.linspace(-aperture / 2, aperture / 2, 224)
track = np.c_[x, np.zeros_like(x), np.full_like(x, 600e3)]
echoes = sar.echoes([[0, 480e3, 0]], [1.0], track, lam, bandwidth_hz=50e6)
grid = np.arange(-100, 100, 2.0)
frames = sar.backproject(echoes, grid, 480e3 + grid, snapshots=[1, 56, 224])
```

## A picture of real relief

`relief_image` is an image-level model for a whole swath; it does not make echoes. Each cell of an
elevation grid is placed at its slant range, which is what lays high ground over toward the radar and
piles slopes that face it into bright lines. Cells hidden behind higher ground are dropped. Brightness
follows the local angle of incidence by Muhleman's empirical law, and the result carries multi-look
speckle. The live demo lays this picture over the chart it was computed from.

## Noise jamming

The echo falls as `1 / R^4` and is lifted by pulse compression and by adding pulses in phase. A jammer
in the beam arrives one way, `1 / R^2`, and gains nothing from the processing.
`jamming_to_signal_db` is that budget for one image cell. In the demo's wide mode (4 kW peak, 45 dB
gain, 100 m cells, time-bandwidth 150, 60 pulses) a jammer of 1 kW effective radiated power 744 km
away lands 12 dB above the echo from flat land. In the picture it is a stripe across the whole swath, as
wide along the track as the radar's beam, with the beam's sidelobes either side.

## A moving ship

The radar files each echo along the track under the moment its Doppler shift passes through zero. A
scatterer whose slant range opens at `v_r` shifts that moment, so it is drawn

```
shift = -R v_r / V          sar.azimuth_shift_m(R, v_r, V)
```

along the track from where it is, `V` being the platform's speed. `echoes(..., velocities=, times=)`
moves the scatterers during the pass. In the demo a ship making 16 knots on heading 070 opens at
4.64 m/s from 750 km and is drawn 464 m back along the track, while its wake, which is water, stays put.
Read the other way, the gap gives the range rate, and the wake's direction turns that into 16.0 knots.

## A repeater's false ships

A repeater sends each pulse back late and turning in phase: `echoes(..., range_offset_m=, doppler_hz=)`
puts such copies at the repeater's place. The radar draws a copy farther out by the extra range and
along the track by `doppler_for_shift_hz`. Because a copy is the radar's own pulse it gains everything
the processing gives a real echo, so the power it needs is only what the target would have scattered:

```
ERP = P G sigma / (4 pi R^2)          sar.repeater_erp_w(sigma, R, P, G)
```

which is 91 mW for a 5,000 m^2 ship here, against the kilowatt the noise jammer spends. A repeater
cannot answer before the pulse arrives, so its copies lie beyond it in range.

A second receive antenna a little to the side (`receivers=`, used by `backproject` as well) measures
the angle each echo arrives from. Formed on both antennas, a real ship has the same phase in the two
pictures. A copy carries the phase of the repeater's direction, off by

```
2 pi b cos^2(theta) dy / (lambda R)
```

for a baseline `b` and a ground distance `dy` between where it is drawn and where it came from: 11.2
degrees a kilometre for 2 m here. The five copies in the demo read 53 to 84 degrees, which places their
source 4.7 to 7.5 km short of them: the repeater's range.

## Height from two passes

Two passes a distance `B` apart (at right angles to the line of sight) see a point at height `h` with a
phase difference of `2 pi h / h_a`, where the height of ambiguity is

```
h_a = lambda R sin(theta) / (2 B)          sar.height_of_ambiguity(lambda, R, theta, B)
```

`interferogram` gives that phase, wrapped, over a relief grid, with phase noise from the coherence and
the number of looks (`phase_noise_rad`, the Cramer-Rao bound). The sea does not hold its phase between
passes, shadow returns nothing and folded slopes mix heights, so those cells are marked not valid.

`heights_from_phases` takes two or more such pictures. The one with the largest `h_a` must span the
whole relief and gives a rough height directly; each finer one then only has to say which of its own
cycles that height falls in. Nothing is unwrapped across the picture, so steep ground that packs the
fringes closer than two cells does no harm. Over the strait, passes 11.7 m and 2.3 m apart (1,000 m
and 5,000 m of height a cycle) with 64 looks give the relief back to 9 m on mountains 3,827 m high.

## Spotlight

A strip pass lights each point only while the beam's footprint crosses it, which fixes the detail at
half the antenna's length. Holding the beam on one patch lengthens the aperture: `aperture_for` gives
the flight needed, 15 km for 1.4 m from 759 km, a 2 s dwell. The demo forms the same ships at anchor
with the strip pass (5 m, with a 50 MHz pulse) and with that dwell and 150 MHz; a mooring buoy measures
1.24 m along the track and 1.43 m in range.

## Ships at sea

`ew_toolbox.sar.maritime` puts a ship on a C-band pass from 600 km (`Pass`: 10 m antenna, 7.5 km/s,
PRF 1.25 times the Doppler band) and works three problems a maritime analyst meets. `ew-toolbox sar-sea
--part ati|ghosts|refocus` draws each.

**Along-track interferometry.** Two receive antennas a baseline `B` apart along the track see the same
patch of sea `B / 2V` apart in time (one transmitter, so half the baseline counts). A scatterer closing
at `v_r` turns the phase between the two images by `2 pi B v_r / (lambda V)`, which wraps at the blind
speed `lambda V / B`. The same motion draws the ship `R v_r / V` along the track from where it is. A
15 kn ship heading 60 degrees off the track closes at 4.01 m/s; the measured phase gives 4.01 m/s, and
moving the brightest pixel back by `R v_r / V` puts it 28 m from the centre of a 120 m hull, where it
had been drawn 416 m away. The sea's orbital motion (0.6 m/s here) spreads its phase; three times that
spread sets the smallest range rate the phase can see; that minimum detectable velocity and the blind
speed are the measures Makhoul et al. use to compare maritime GMTI missions. SIMP (Gao, Wang and Lai) multiplies the
interferometric magnitude by `1 - cos(phase - sea phase)`, so it is large only where a pixel is both
bright and moving; here the ship scores 227 and the sea, away from the ship, 0.01 at its 99.9th
percentile.

![ATI](sar_sea/ati.png)

**Azimuth ghosts.** The antenna's pattern is not zero outside its main beam, and the pulse rate samples
the Doppler spectrum, so a bright ship's sidelobe echoes fold back in as copies `lambda R PRF / 2V` along
the track: 5.2 km here. `echoes(..., antenna_m=)` now weights each echo by the two-way pattern
`sinc^2(D sin(theta) / lambda)`, so the ghosts appear without being put in. Their level matches the
azimuth-ambiguity-to-signal ratio over the processed band (`aasr_db`): -27.4 dB measured against
-27.3 dB per side without sea clutter. A ghost can be brighter than a small real ship, so it has to be
told apart some other way. Split the aperture into looks, as Kang, Lee and Han do: a real ship sits at
the same range in every look, but a ghost is made from echoes at a different squint, so its range walks
from look to look, by about `offset x beam / sin(incidence)` across the aperture (40 m here). With six
looks the ship drifts 5 m and the ghosts 26 and 37 m, and lining a ghost's looks up sharpens it
(its Renyi entropy falls), which the ship's does not. `ghosts()` calls a chip a ghost when it drifts more
than 15 m. Xu, Xia and Hong take the other route and keep the ghosts out of the image as it is formed.

![Ghosts](sar_sea/ghosts.png)

**Refocusing.** A ship moving along the track changes the Doppler history the image was formed for, so
it smears along the track. Forming the chip again with the pixels moving (`backproject(...,
velocity=, times=)`) at a trial speed and keeping the speed with the lowest image entropy refocuses it,
the idea behind minimum-entropy refocusing (Dong, Liu and Jin give a fast, space-variant version). For a
14 kn ship 15 degrees off the track the search finds 7.0 m/s along the track (true 6.96); with the range
rate from the image shift, that is 14.1 kn on 14.9 degrees.

![Refocus](sar_sea/refocus.png)

These scenes keep the simplifications below, except that they use the antenna pattern and so have
azimuth ambiguities. The ship is a cloud of point scatterers moving rigidly, with no roll, pitch or yaw,
which in rough seas often blur a ship more than its speed does. The sea is points with Gaussian orbital
velocities and no waves, and the two receive channels are perfectly matched.

## Ocean waves

`ew_toolbox.sar.waves` images the sea itself. The sea is a linear deep-water surface from a Pierson-Moskowitz
spectrum with `cos^2s` spreading (`Sea`; at 10 m/s wind its significant height is 2.0 m, against the
spectrum's own 0.21 U^2 / g = 2.1 m). Backscatter carries a tilt modulation from the range slope; every facet
is moved in azimuth by `beta u_r`, with `beta = R / V` and `u_r` its orbital velocity toward the radar, which is
velocity bunching (Alpers and Rufenach).

**One wave travelling in azimuth.** With shift amplitude `D`, the image is the mapping `x' = x + D sin(kx)`.
Below `kD = 1` it is a distorted copy of the uniform sea; at `kD = 1` it focuses into a caustic; beyond, it folds
and the two caustics drift apart, `(2 (acos(-1/kD) + sqrt(k^2 D^2 - 1)) - 2 pi)` over `2 pi` wavelengths.
Yoshida (2016) found a clear single peak a wavelength when the largest shift is about a quarter wavelength;
here the two caustics are then 0.105 of a wavelength apart, so at a resolution of a tenth of a wavelength they
merge into one peak four times the mean, and by `kD = 2` they have split.

![One wavelength of the image for four shift amplitudes, and the caustics' separation](sar_waves/bunching.png)

**A random sea and the azimuth cutoff.** In quasi-linear theory (Hasselmann and Hasselmann) the waves' part
of the image spectrum falls along azimuth as `exp(-(k_x xi)^2)`, `xi = beta sigma_u`. For a 12 m/s sea (3.0 m,
147 m peak, 0.64 m/s rms radial orbital speed) that is 19 m at `R / V` 30 s, an aircraft, and 73 m at 115 s, a
satellite. `wave_visibility` measures the share of the image spectrum at the waves. Waves travelling along
azimuth are nearly invisible to tilt alone (0.04); bunching brings them out (0.27 at 45 s), then scrambles them
(0.07 at 115 s) once `k_p xi` passes about 1. Waves travelling along range stay visible throughout.

![The sea, its image from the air and from space, the spaceborne image spectrum, and wave visibility against R/V](sar_waves/cutoff.png)

**Which way the waves travel.** An image spectrum is symmetric and cannot tell a wave from its opposite. Two
looks from different parts of the synthetic aperture see the sea `dt` apart, so in their cross spectrum each
wave carries the phase `omega dt`, and the imaginary part is odd: positive on the side the waves travel to (Bao
and Alpers). From two single-look images 0.3 s apart, `direction_from_cross` points the right way in all twelve
directions tried at both `R / V` 30 s (8 degrees rms) and 115 s (21 degrees rms, leaning toward range, because the
cutoff removes the azimuth part of each wavenumber).

![Real and imaginary parts of a look cross spectrum, and recovered direction against the truth](sar_waves/direction.png)

```bash
ew-toolbox sar-waves --part bunching
ew-toolbox sar-waves --part cutoff
ew-toolbox sar-waves --part direction
```

Not modelled: hydrodynamic modulation, the orbital acceleration's azimuth smearing within the integration time,
and scene coherence time; the image is formed by moving facets rather than from raw echoes.

## Wide swath with several channels

`ew_toolbox.sar.hrws` (`ew-toolbox sar-hrws`) models high-resolution wide-swath (HRWS) imaging. A strip-map
radar with a `d` antenna resolves `d / 2` along the track, but its echoes spread over a Doppler band of about
`2V / d` that the pulse rate must cover, and the pulse rate also caps the swath at `c / 2 PRF`. Fine detail
and a wide swath pull the PRF opposite ways.

Transmit with a short aperture and receive on `N` subapertures `d` long side by side, and each pulse gives
`N` samples of the Doppler history at once, at phase centres `d / 2` apart midway between transmitter and
each receiver. At the PRF `2V / (N d)` they land on an even grid: the samples one channel would take at `N`
times the PRF, so `N` times the swath. At any other PRF they are uneven. In the Doppler domain the `N`
channels then give `N` equations for the `N` aliased parts of the spectrum at each frequency, and a small
matrix inverse per frequency separates them (Krieger, Gebert and Moreira, 2004). The echoes are simulated
with the exact two-way path to each receiver and each aperture's pattern; one range cell, range-compressed.

With five 2 m channels at 5.55 cm, 7.5 km/s and 850 km, a single channel would need 7,500 Hz and get 8 km of
swath; the uniform PRF is 1,500 Hz, giving 88 km. At 1,700 Hz (76 km):

| | one channel | five channels reconstructed |
| --- | ---: | ---: |
| a target's first ghosts, 5.3 km either side | -1.5 dB | -32 dB at worst, 1 to 4 such spacings out |
| next ghosts, 26.7 km either side | | -47 dB |
| noise | | 0.8 dB more than at the uniform PRF |

![One channel at 1,700 Hz, five reconstructed, and the noise cost of the PRF](sar_hrws/hrws.png)

**The price of an uneven PRF** is noise: the inverse amplifies it, by 0.8 dB at 1,700 Hz and 2.9 dB at 1,800 Hz
(`snr_scaling_db`, as in Gebert, Krieger and Moreira, 2009; the tests check it against white noise put
through the reconstruction). Near PRFs where a later pulse's samples land on an earlier one's, `2V / (k d)`
for `k < N` (1,875 Hz here), the equations become nearly singular and the cost passes 20 dB; exactly on
such a PRF the repeated sample is merely redundant.

**Channel mismatch.** The reconstruction assumes the channels match. A phase error it does not know about lets
the ghosts back in. At the uniform PRF, where the reconstruction leaves nothing else there, four random draws
of 1 degree rms give ghosts at -44 dB on average, 3 degrees -34 dB and 10 degrees -23 dB; a 10 % rms gain error
gives -35 dB. Real systems calibrate the channels for this.

```bash
ew-toolbox sar-hrws                              # 1,700 Hz: one channel against five reconstructed
ew-toolbox sar-hrws --prf 1500 --phase-err-deg 3  # the uniform PRF, with channels mismatched by 3 degrees rms
```

Not modelled: range migration, a squinted or elevation-steered beam (SCORE), and the timing diagram's nadir
and transmit blanking, which further limit which PRFs a real swath can use.

## Interference stripes, and finding the emitter

`ew_toolbox.sar.rfi` (`ew-toolbox sar-rfi`) models what a ground emitter in a radar satellite's band does to its
images. The satellite's echo comes back two ways (`1 / R^4`) and gains from pulse compression and from adding a
few hundred pulses in phase. An emitter arrives one way (`1 / R^2`) and gains nothing, because it matches neither
the chirp nor the Doppler history. For a notional C-band satellite (antenna 12.3 by 0.82 m, 835 km slant range,
50 MHz), matching the echo of one image cell takes about 72 W toward the satellite in its main beam and 4.4 kW in
its second sidelobe. A search radar of 100 kW peak and 35 dBi puts megawatts toward the satellite even through its
own elevation sidelobes, so it can white out tens of kilometres of image without being aimed at the satellite.

Because the processor does not focus that energy, it spreads over every range cell of each pulse and over one
synthetic aperture along the track. The result is a stripe across the whole swath, over the stretch where the
satellite's antenna hears the emitter:

- a **noise jammer** tracking the satellite gives one smooth band, centred where the jammer is broadside;
- a **scanning radar** gives a steady band from its sidelobes, plus a bright burst wherever its beam swept past
  the satellite, once per turn (27.6 km apart for a 4 s turn).

**Finding it.** The middle of the stripe fixes the emitter's along-track position but not where it is across the
swath, so a single image gives a line. An ascending and a descending pass give two lines that cross at the
emitter. A near-polar orbit flies both ways at nearly the same heading, so the lines cross at a shallow angle:
16 degrees at the equator, 31 at 58 N, 49 at 70 N. The error ellipse is therefore long along the stripes.
`locate` solves for any number of passes.

The stripe centre's error was measured over 24 random draws:

| emitter | stripe-centre error, rms | one pass each way, median miss |
| --- | ---: | ---: |
| 10 kW noise jammer (J/S 21 dB) | 9 m | about 25 m |
| 1 kW noise jammer (11 dB) | 50 m | |
| 100 W noise jammer (1 dB) | 390 m | |
| scanning radar, 10 MW as the beam passes, -20 dB sidelobes | 680 m | about 1.5 km |

![A noise jammer from an ascending and a descending pass](sar_rfi/noise_jammer.png)

A radar is harder to pin down than a jammer. A burst that lands near broadside merges with the steady band and
pulls the centre toward it, and where the burst lands depends on where the beam happened to be in its turn.
Repeat passes on other days catch the beam at other points, so the bursts average out. The median miss falls from
1.5 km with one pass each way to 0.8 km with three and 0.4 km with six (eight draws each).

![A scanning radar from six passes each way](sar_rfi/scanning_radar.png)

```bash
ew-toolbox sar-rfi                                    # 10 kW noise jammer, one pass each way
ew-toolbox sar-rfi --kind radar --passes-each 6       # a search radar, six passes each way
```

### Finding stripes in real products

`ew_toolbox.sar.products` (`ew-toolbox sar-rfi-detect`) runs the same idea on real data. It reads Sentinel-1
ground-range products, as the `.SAFE` folder or the `.zip` it comes in, or any image with a `.geo.json` sidecar
giving its corners. The measurement TIFF is read strip by strip from disk and averaged down as it goes, so an
800 MB image needs a few megabytes of memory. The annotation file gives the grid of latitude and longitude, the
pass direction and the heading.

Stripes are found block by block across the swath, because the wide-swath mode images three sub-swaths and a
stripe can sit in just one. A row counts when its median brightness stands out from a rolling median of the rows
around it by more than 4 dB. Each stripe's centre row, traced across the swath on the ground, is a line the
emitter lies on. Given products from both pass directions, the lines cross at the emitter:

```bash
ew-toolbox sar-rfi-detect --demo                        # two synthetic products, an invented site at 50 N, 100 W
ew-toolbox sar-rfi-detect S1A_..._ASC.zip S1A_..._DSC.zip
ew-toolbox sar-rfi-detect A.SAFE B.SAFE --pick 0 2      # cross product A's strongest stripe with B's third
```

![Two synthetic products: the stripes found and where they cross](sar_rfi/detect_demo.png)

On the synthetic pair the crossing lands within 200 m of the site. Its error ellipse (6 by 2 km at 1 sigma) is set
from the stripes' widths and is meant to be conservative: in real wide-swath products the beam is steered within
each burst, which shifts and breaks up stripes, so expect a few kilometres. The detector has been tested on
synthetic products only, not yet on a real one. The `.SAFE` layout and annotation fields it reads are the
published Sentinel-1 product format.

### Many images, straight from the cloud

`ew-toolbox sar-rfi-scan` (`ew_toolbox.sar.scan`, with `ew_toolbox.sources.sentinel1`) does it over weeks of images
without downloading products. It searches Microsoft's Planetary Computer, which keeps every Sentinel-1 ground-range
image as a cloud-optimised GeoTIFF and needs no account, for images over an area and dates. For each image it reads
only the reduced copy stored inside the file (the 1/16 copy of a 26 000 x 17 000 image is a megabyte or two),
fetched by byte range, with the image's ground control points for geolocation. Reads are cached in
`~/.ew_toolbox/sentinel1`.

Every stripe gives a line. Any ascending line crosses any descending one somewhere, so a single crossing means
little; an emitter shows as lines from many passes meeting at one point. The scan looks for the point where lines
from the most passes meet within 6 km, refines it by least squares, and keeps it if lines from at least three
passes go through it, both directions among them, and if the lines beyond the first two (any two cross somewhere)
would come that close by chance with a probability under 1 %. Slices of one pass count once.

```bash
ew-toolbox sar-rfi-scan --demo                                  # synthetic: two invented emitters
ew-toolbox sar-rfi-scan --at 54.7,20.5 --radius-km 150 --list   # what's in the archive for the last 24 days
ew-toolbox sar-rfi-scan --at 54.7,20.5 --radius-km 150 --start 2026-12-01 --end 2026-12-25 --max-images 16
ew-toolbox sar-rfi-scan A.SAFE B.zip C.tif ...                  # or your own products
```

![The scan on synthetic images: two emitters found from lines of six and four passes](sar_rfi/scan_demo.png)

On the synthetic set (two invented emitters, imaged three and two times each way) both are found within 0.5 km.
With two stray stripes added to every image at random rows, both are still found and none of the strays' chance
meetings passes. The reader behind it (`ew_toolbox.sar.cog`: tiled or striped, Deflate, LZW, PackBits or
Zstandard, BigTIFF, overviews, ground control points) is checked against files written by GDAL and Pillow. **It
has not yet been run against the live archive**: the search follows the archive's published records, and real
wide-swath images will need the stripe threshold and the 6 km tuning. Several emitters within a few kilometres, or
one heard from only one direction, aren't separated.

Simplified: flat earth within the scene; strip-map imaging (burst modes steer the beam and break a stripe into
bursts); interference counted as noise of the right power after processing; invented sites; the satellite's
pattern as a uniform aperture's `sinc^2`.

## What is simplified

Flat earth and a straight track; the radar stands still for each pulse; scatterers are isotropic; no
range or azimuth ambiguities, no motion errors, no atmosphere. The radar and the jammer are generic:
the numbers are typical of open textbooks, not of any system.

In the wake picture the dark water astern is added to the image, not simulated, and the wake's direction
is taken as known when the gap is measured. The repeater is ideal: its copies are exact, and nothing
limits how many it sends. The fringes leave out the loss of coherence with baseline and slope, the
atmosphere and errors in the baseline; real height maps are limited by those, not by phase noise.

## References

- W. Alpers and C. L. Rufenach, "The effect of orbital motions on synthetic aperture radar imagery of ocean waves," *IEEE Trans. Antennas Propag.*, 27(5), 685-690, 1979.
- K. Hasselmann and S. Hasselmann, "On the nonlinear mapping of an ocean wave spectrum into a synthetic aperture radar image spectrum and its inversion," *J. Geophys. Res.*, 96(C6), 10713-10729, 1991.
- M. Bao and W. Alpers, "On the cross spectrum between individual-look synthetic aperture radar images of ocean waves," *IEEE Trans. Geosci. Remote Sens.*, 36(3), 922-932, 1998.
- T. Yoshida, "Numerical research on clear imaging of azimuth-traveling ocean waves in SAR images," *Radio Science*, 51, 989-998, 2016.
- A. Monti-Guarnieri, D. Giudici and A. Recchia, "Identification of C-band radio frequency interferences from
  Sentinel-1 data", *Remote Sensing* 9(11), 1183, 2017.
- G. Krieger, N. Gebert and A. Moreira, "Unambiguous SAR signal reconstruction from nonuniform displaced phase
  center sampling", *IEEE Geoscience and Remote Sensing Letters* 1(4), 260-264, 2004.
- N. Gebert, G. Krieger and A. Moreira, "Digital beamforming on receive: techniques and optimization strategies
  for high-resolution wide-swath SAR imaging", *IEEE Trans. Aerospace and Electronic Systems* 45(2), 564-592, 2009.
- I. G. Cumming and F. H. Wong, *Digital Processing of Synthetic Aperture Radar Data*, Artech House, 2005.
- W. G. Carrara, R. S. Goodman and R. M. Majewski, *Spotlight Synthetic Aperture Radar*, Artech House, 1995.
- L. A. Gorham and L. J. Moore, "SAR image formation toolbox for MATLAB", Proc. SPIE 7699, 2010 (backprojection).
- D. O. Muhleman, "Radar scattering from Venus and the Moon", *Astronomical Journal* 69, 1964 (the backscatter law).
- R. K. Raney, "Synthetic aperture imaging radar and moving targets", *IEEE Trans. Aerospace and Electronic Systems* AES-7, 1971.
- P. A. Rosen and others, "Synthetic aperture radar interferometry", *Proceedings of the IEEE* 88, 2000.
- R. Bamler and P. Hartl, "Synthetic aperture radar interferometry", *Inverse Problems* 14, 1998.
- W. W. Goj, *Synthetic Aperture Radar and Electronic Warfare*, Artech House, 1993.
- G. Gao, X. Wang and T. Lai, "Detection of moving ships based on a combination of magnitude and phase in
  along-track interferometric SAR, Part I: SIMP metric and its performance", *IEEE Trans. Geoscience and
  Remote Sensing* 53(7), 2015.
- E. Makhoul, A. Broquetas, J. Ruiz Rodon, Y. Zhan and F. Ceba, "A performance evaluation of SAR-GMTI
  missions for maritime applications", *IEEE Trans. Geoscience and Remote Sensing* 53(5), 2015.
- M.-S. Kang, S.-J. Lee and S. Han, "Image-domain discrimination of real ship targets and azimuth-ambiguity
  ghosts in maritime SAR images", *IEEE Access*, 2026, doi:10.1109/ACCESS.2026.3703874.
- G. Xu, X.-G. Xia and W. Hong, "Nonambiguous SAR image formation of maritime targets using weighted sparse
  approach", *IEEE Trans. Geoscience and Remote Sensing* 56(3), 2018.
- J. Dong, P. Liu and Y.-Q. Jin, "Refocusing of moving ships in spaceborne SAR imagery via space-variant
  phase compensation", *IEEE Trans. Geoscience and Remote Sensing* 64, 2026, 5211114.
