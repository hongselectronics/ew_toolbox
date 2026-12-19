# Jamming policies: an aircraft against search-and-track radars

When should an aircraft jam? Noise keeps a radar from measuring range, but it also tells the
radar which way to look. `ew_toolbox/engage/` is a small engagement model for that trade, with
fixed policies, a rule of thumb, and a policy learned from scratch by Q-learning.

```bash
ew-toolbox engage-demo                         # about 15 s
ew-toolbox engage-demo --acmi engage.acmi      # and a Tacview recording of the learned policy's flight
```

```
Aircraft (5 m^2, 250 m/s) with a 5 dBW noise jammer against three search-and-track radars
burn-through against one radar: 15.9 km with barrage noise, 2.5 km with spot noise
mean cost per flight on 20 unseen scenarios (a second tracked by one radar costs 1):
  always silent       1298.1
  always barrage       385.3
  always spot          379.4
  jam once tracked     568.1
  learned              170.5
learned after 300 flights: 45 % of the best other policy's cost
what it learned (states it met at least 20 times):
  no radar tracking; in range of no searching radars; nearest threat beyond burn-through                   -> silent
  no radar tracking; in range of one searching radar; nearest threat inside barrage burn-through           -> spot
  no radar tracking; in range of one searching radar; nearest threat beyond burn-through                   -> barrage
  no radar tracking; in range of two or more searching radars; nearest threat inside barrage burn-through  -> spot
  no radar tracking; in range of two or more searching radars; nearest threat beyond burn-through          -> barrage
  one radar tracking; in range of no searching radars; nearest threat inside barrage burn-through          -> spot
  one radar tracking; in range of no searching radars; nearest threat beyond burn-through                  -> spot
  one radar tracking; in range of one searching radar; nearest threat inside barrage burn-through          -> spot
  one radar tracking; in range of one searching radar; nearest threat beyond burn-through                  -> spot
  one radar tracking; in range of two or more searching radars; nearest threat inside barrage burn-through -> barrage
  one radar tracking; in range of two or more searching radars; nearest threat beyond burn-through         -> barrage
  two or more radars tracking; in range of no searching radars; nearest threat inside barrage burn-through -> spot
  two or more radars tracking; in range of no searching radars; nearest threat beyond burn-through         -> spot
  two or more radars tracking; in range of one searching radar; nearest threat inside barrage burn-through -> barrage
  two or more radars tracking; in range of one searching radar; nearest threat beyond burn-through         -> silent
demo scenario: always barrage cost 308 (240 radar-seconds tracked), learned cost 108 (24 radar-seconds tracked)
```

![The learned policy's flight on the map with its timeline, the same flight with barrage noise throughout, the policies compared, and the learning curve](engage/engage.png)

## The model

- **Radars** rotate in search. Two detections in three scans start a track, which gets 6 dB more
  signal (the radar dwells on the target) and is dropped after three misses in a row. Detection
  has the probability of a steady target in noise.
- **The jammer** is noise through the radar's main beam, so the jamming to signal ratio is
  `ERP_j 4 pi R^2 / (ERP_r sigma)`, less the part of the jammer's bandwidth outside the
  receiver's. The echo grows as `1/R^4` and the jamming as `1/R^2`, so the radar wins inside the
  burn-through range. Barrage noise covers every radar thinly; spot noise is concentrated on one.
- **Strobes.** A radar jammed 10 dB above its noise sees which way the noise comes from. One
  strobe is a bearing; two cross at the aircraft.
- **The score.** A second costs 1 for every radar tracking the aircraft. With no track, it costs
  0.5 if two or more radars hold strobes and 0.1 if one does. Transmitting costs 0.01. These
  weights are a judgement, not physics. They are fields of `Costs`, and the best policy changes
  with them.

## What comes out

- **Never jamming is worst.** Jamming only once tracked halves the cost and is still worse than
  jamming all the time: by then the radar has its 6 dB.
- **Jamming all the time** cuts the cost to under a third. It pays for strobes wherever a radar
  is near enough to see them, and it is tracked wherever it passes inside burn-through.
- **The learned policy costs 45 % of the best fixed one.** Three training runs with different
  seeds score 157 to 171 on the test scenarios.
- **Its table reads as tactics.** Silent when no radar can see it. Barrage against radars that
  are in range but beyond burn-through: enough to deny detection, and weak enough at long range
  not to raise a strobe. Spot noise on a radar that is close, or tracking.

The policy is a table of 81 numbers: 27 states of the aircraft's warning receiver (how many
radars track it, how many searching radars it is in range of, and how the nearest threat's
range compares with the two burn-through ranges) by three actions.

## Standing off

`ew_toolbox.engage.standoff` covers the aircraft that does not fly past the radars at all. The demo's
Stand-off scene plays its four acts against three ships whose radars reach 215 km on a 5 m^2 target.

**Noise.** A noise jammer's power over the receiver's own noise falls as the square of its range, and by
the sidelobe level when the beam looks elsewhere (`noise_over_noise_db`). The reach falls as the fourth
root of one plus that ratio (`reach_under_noise_km`): 2 kW from 105 to 210 km away, through sidelobes
30 dB down, cuts 215 km to about 96 km. Toward the jammer itself the echo only wins inside the range
where `R^4 (1 + c / R^2) = reach^4` (`burn_through_km`), 1.9 km here, so the aircraft is not seen.

**Bearings.** A jammed radar still knows which way its noise comes from. `bearing_fix` crosses the
bearings from several sites by weighted least squares and gives the 95 % ellipse. With 0.5 degrees on
each, three ships put the jammer in an ellipse 7 km by 5 km; two ships alone give 9 km by 5 km.

**A repeater.** `range_gate_pull_off` runs an alpha-beta range tracker whose gate holds the echo and a
repeater's copy of it. The copy starts on top of the echo, 10 dB stronger, then moves out at 2 g for
20 s and stops. A tracker that follows the power in its gate rides the copy 3.9 km out and is left on
empty sky; it gives up two seconds later. A repeater can only answer late, so a tracker that takes the
nearest return in its gate stays on the echo, within 9 m. So does either tracker when the copy is
weaker than the echo.

**Decoys.** A repeater with gain `4 pi sigma / lambda^2`, antenna to antenna, looks like a target of
`sigma`: 38 dB for 5 m^2 at 3 GHz (`repeater_gain_db`), and a quarter of a watt out at 31 km from an
88 dBW radar (`repeater_power_w`). In the scene each ship's picture goes from one aircraft to four. A
radar in another band, which the repeaters do not answer, would see a bare 0.05 m^2 decoy only inside 68 km.

The tracker is a textbook filter, not any radar's; the repeater is ideal; the bearings carry a fixed
error; and the ships do not talk to each other except to cross those bearings.

## Flying in formation

`ew_toolbox.engage.formation` asks what aircraft gain by how far apart they fly. The demo's Formation
scene plays it in three acts.

**What the radar counts.** A radar tells two aircraft apart when they differ by a resolution cell:
`c / 2B` in range, or the range times the beamwidth across (`cell`). `count` chains aircraft that are
less than a cell apart both ways into one target. For a radar with 1 MHz of bandwidth and a 1.5 degree
beam the cell is 150 m deep and 3.9 km wide at 150 km. Four aircraft in trail 300 m apart are four
targets at any range. Abreast 2.5 km apart they are one target until 96 km. Abreast 60 m apart they
stay one until 2.3 km.

**Where a tracker points.** Echoes it cannot separate add as phasors, and the angle it reports is the
real part of their phasor-weighted mean position (`apparent`). For two echoes that is the two-target
glint formula of the radar textbooks. Equal, steady echoes give the middle. Echoes that fluctuate give
a point that wanders, and when they are nearly equal and opposite in phase it lies far outside the pair.

**A homing missile against a pair** (`intercept`). The missile closes head-on at 900 m/s from 12 km.
Its seeker has an 8 degree beam and looks twenty times a second; while both aircraft are in the beam it
reports `apparent` of two Rayleigh echoes with random phases, and from the range where the beam is
narrower than their spacing it reports the stronger one. The missile steers by proportional navigation
through a 0.3 s lag, up to 20 g, and its warhead reaches 15 m. Over forty flights at each spacing
(`spacing_curve`):

| Apart | Told apart at | Time left | Flights that bring an aircraft down |
| --- | --- | --- | --- |
| 20 m | 140 m | 0.2 s | all, and both aircraft in 36 of 40 |
| 40 m | 290 m | 0.3 s | 38 % |
| 60 m | 430 m | 0.5 s | 15 % |
| 80 m | 570 m | 0.6 s | 33 % |
| 120 m | 860 m | 1.0 s | 40 % |
| 150 m | 1.1 km | 1.2 s | 83 % |
| 300 m | 2.1 km | 2.4 s | all |

A pair lives through it between about 40 and 120 m apart: too far for one warhead to reach both, too
close to be told apart while there is still time to turn. Closer, and one missile is enough for two
aircraft. Farther, and the seeker picks one.

**Jamming in turn** (`blink_s`). A seeker that homes on jamming sees only the jammer that is on. Two
aircraft 400 m apart, which the missile would otherwise tell apart 2.9 km out and hit, take turns.
The missile needs about 3 s to cross from one to the other (`cross_s`). With turns of 8 s it settles on
whichever is on and 85 % of flights bring an aircraft down; with 3 s, half; with 1.5 s or less, none,
and it ends up to 200 m from both (`blink_curve`, over forty starting moments).

The engagement is flat and head-on, the aircraft fly straight, the seeker has one beamwidth and no
range gate, and the missile has one time constant and one limit. A seeker that resolves in range or
Doppler, or a second missile, is not played. It describes no real missile.

## Limits

Flat ground with no terrain masking, a steady cross-section, noise jamming only, radars that do
not share tracks, and a warning receiver that knows more than a real one would. The numbers
describe this model, not any radar or jammer. Nothing here represents a real system.

References: D. O. North, Proc. IEEE 51(7), 1963; W. J. Albersheim, Proc. IEEE 69(7), 1981;
D. C. Schleher, *Electronic Warfare in the Information Age*, ch. 4; R. S. Sutton and
A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., section 6.5.
For the stand-off pieces: D. L. Adamy, *EW 101: A First Course in Electronic Warfare*, Artech House, 2001,
ch. 9; F. Neri, *Introduction to Electronic Defense Systems*, 2nd ed., Artech House, 2001, ch. 5;
R. G. Stansfield, "Statistical theory of d.f. fixing", *J. IEE* 94(IIIA), 1947.
For the formation pieces: M. I. Skolnik, *Introduction to Radar Systems*, 3rd ed., McGraw-Hill, 2001, ch. 4
(resolution, and glint from a target of several scatterers); S. M. Sherman, *Monopulse Principles and
Techniques*, Artech House, 1984 (unresolved targets); Adamy and Schleher as above, on formation and blinking jamming;
P. Zarchan, *Tactical and Strategic Missile Guidance*, AIAA (proportional navigation with a lag and a limit).
