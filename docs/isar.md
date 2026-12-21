# ISAR of a ship at sea

`ew_toolbox.isar` images a ship the way an inverse SAR does: the radar stands still and the ship turns in
front of it. A ship turns because the sea rolls, pitches and yaws it, so the turning swings in size and
direction from second to second. Two questions follow, and the module answers both with a known truth to
check against: which stretch of time gives a sharp image, and what a rotating antenna on the mast reveals
before any image is formed.

```python
from ew_toolbox import isar

ship, motion, radar = isar.Ship.frigate(), isar.Motion(), isar.Radar()
u = isar.look(60, 2)                                    # radar 60 deg off the bow, 2 deg up
e = isar.echoes(ship, motion, radar, u, duration_s=30)
sc = isar.window_scores(e, window_s=2.0)                # steadiness (lower is better) and contrast
power, doppler = isar.image(e, sc["starts"][sc["steady"].argmin()], 2.0)
```

## The model

- `Ship.frigate()`: 120 point scatterers on a generic 120 m warship-like hull: the deck edge, a
  superstructure block, a mast to 32 m, a funnel and a few fittings. Invented, not any real class.
- `Motion`: roll, pitch and yaw as sinusoids (by default 5 degrees over 10 s, 2 over 7 s and 1.5 over 13 s).
- `Radar`: 9.4 GHz, 150 MHz (1 m range cells), 400 Hz PRF.
- `echoes`: range profiles for every pulse after translational motion is compensated. A scatterer at `p`
  on a body turning at `omega` has Doppler `(2 / lambda) u . (omega x p)`; only the part of `omega` across the
  line of sight counts (`effective_rotation`), and Doppler maps to cross-range as `f lambda / (2 |omega_e|)`.
  The tests check a single mast-top scatterer lands at that Doppler and that rolling about the line of sight
  gives none.

## Choosing the imaging window

An image formed over a window is sharp only if `omega_e` holds steady in it; when it swings, every scatterer
smears along a curve. Zhou et al. (2019) observe that over a short time each scatterer's Doppler is close to a
linear-FM chirp, and pick the window where the chirps of several scatterers stay flat. `doppler_tracks` follows
the Doppler of the ten brightest range cells with short Fourier transforms (0.5 s, every 0.05 s);
`steadiness` fits a straight line to each track in the window and scores the median slope times the window plus
the median residual, over the spread of the tracks' mean Doppler (which grows with the rotation and so with
cross-range resolution). Lower is steadier.

The motion is known here, so `truth_variation` says how good each window really is: how much `omega_e` changes
in it, over its mean. Over 30 s of 2 s windows:

| | rank correlation with the truth | the window it picks: change in rotation | angle swept |
| --- | --- | --- | --- |
| steadiness | +0.58 | 0.057 (the best of all windows) | 5.1 deg |
| image contrast | +0.10 | 0.80 | 1.2 deg |
| the median window | | 0.34 | |

Image contrast, the usual autofocus measure, is a poor guide for this: it likes windows where the ship hardly
turns, because a few bright, unresolved blobs score high. The steady window's image resolves the hull, the
superstructure and the mast; the contrast pick and the worst window are smeared.

```bash
ew-toolbox isar --part windows            # --window-s 1 for one-second windows
```

![Window scores against the truth, and the images they pick](isar/windows.png)

## A rotating antenna

`echoes(..., rotor=dict(at=..., radius_m=..., rpm=...))` adds a search-radar antenna turning on the mast. Its
flat face is a mirror, a plate `aperture_m` wide and `height_m` tall: as it sweeps past the radar it flashes
with the plate's `|sinc(L a / lambda) sinc(H c / lambda)|` pattern, once a turn and brighter than any single
part of the hull, and its tip gives the sinusoidal micro-Doppler of its turning (here up to 284 Hz, folded by
the 400 Hz PRF). Lu and Krolik (2026) read such rotating parts from the data before an image is formed and use
them to tell ships apart.

`flashes` finds the pulses where the brightest range cell reaches half the strongest; `rotation_spectrum`
scores each rate from 9 to 90 rpm by the power of that spike train at the rate and its first five multiples;
`rotation_rate` takes the slowest rate within 2 % of the best (any multiple of the true rate fits a spike train
equally well, but would need flashes that are not there). Over 80 cases (rates 10 to 60 rpm, bearings 30 to
150 degrees, 12 and 20 s, two noise draws) it is within 0.6 rpm every time. It needs at least two flashes;
with exactly two, the slowest fit is `1 / gap`.

```bash
ew-toolbox isar --part rotor              # --rpm 40
```

![The antenna's flashes over the mast's roll, and the rate read from them](isar/rotor.png)

## Limits

- Translational motion is assumed already removed (range alignment and phase autofocus are a separate step).
- Scatterers are isotropic points that never shadow each other; only the antenna face has a pattern.
- The rotation vector is taken from the angle rates, which is right for the small angles of a ship's motion.
- The window score uses the strongest line in each range cell; cells holding two strong scatterers can jump
  between them, which is one reason the correlation is +0.58 rather than higher.

## References

- P. Zhou, X. Zhang, Y. Dai, W. Sun and Y. Wan, "Time window selection algorithm for ISAR ship imaging based
  on instantaneous Doppler frequency estimations of multiple scatterers," *IEEE J. Sel. Topics Appl. Earth
  Observ. Remote Sens.*, 12(10), 3799, 2019.
- J. Lu and J. Krolik, "Ship classification by cyclostationary analysis of preimage formation ISAR data,"
  *IEEE Trans. Radar Systems*, vol. 4, 1157, 2026.
- V. C. Chen, *The Micro-Doppler Effect in Radar*, 2nd ed., Artech House, 2019.
