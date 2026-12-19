# Scenarios on an invented coast

`ew_toolbox.ops` is a small scenario engine and one mission played on it. It is a game-level model, in
the manner of an operational wargame: units with radars, jammers, data links and missiles move along
their paths, and each second the engine works out who radiates, who sees whom, what the network knows,
which batteries are locked on, and what the missiles in the air do. The detection and jamming equations
are the toolbox's own.

**Nothing here is real.** The coast is generated from a seed. Every site and aircraft is invented, every
parameter is notional, and each kill rule is a single lethal radius. It describes no real radar, jammer,
missile or place.

```
ew-toolbox ops-mission --run protected
ew-toolbox ops-mission --run sead --acmi mission.acmi      # the same run as a Tacview recording
ew-toolbox ops-mission --plays 20                          # every run twenty times: means and ranges
```

## The coast

`invented()` builds a sheet 420 km by 340 km: sea to the south, a coast with a gulf, a mountain range
behind it with one pass through, and a plain beyond. A `Sheet` answers what a scenario asks of terrain:
the height at a point, the highest ground near a place (where a radar goes), and whether one antenna
sees another over the relief and the curve of the Earth.

## What the engine plays

| Each second | Rule |
| --- | --- |
| Search radars | One look a turn at every aircraft in line of sight. The echo follows the radar equation from a reference range; detection is a draw against North's curve; two hits in three turns make a track |
| Noise jamming | A jammer in the radar's band adds to its noise: through the sidelobes (28 dB down) unless it lies in the beam. A sidelobe canceller adds 20 dB of isolation, and nothing against a jammer in the beam. Frequency agility takes 10 dB off the noise wherever it comes from, because the jammer has to cover the whole band the radar hops in |
| The picture | A track counts when the radar that holds it can reach the command post: by land line, by radio in line of sight, or through a relay satellite |
| Link jamming | A link jammer in sight of the command post adds noise at its radio receiver. Jamming over signal there is the two radiated powers (33 dBW against a sensor's 17) less 20 log of the two ranges, and the radio fails when it rises above −10 dB. The same jammer fills the relay satellite's uplink, where both are at the same range: 50 dBW against a terminal's 45. A sensor with both links jammed is cut off: it still tracks, and nothing it tracks reaches the picture. Links that hop take 25 dB off the jamming |
| Fire-control radars | Cued by the picture, a battery's radar locks in 6 s. Searching alone it takes 45 s and loses 12 dB, because it sweeps a sector instead of staring. Seconds an aircraft spends locked inside the 70 km envelope are *exposure* |
| Batteries | A battery fires at an aircraft it has held for 8 s inside its envelope: one missile in the air for each aircraft, 12 s between its own shots, eight rounds. The missile flies at 1 km/s and needs the battery's lock all the way. If the lock breaks, the radar goes dark or it is destroyed, the missile flies wide. With the lock held to the end the miss is drawn from a spread of 8 m, and 15 m or less brings the aircraft down |
| Towed decoy and chaff | An aircraft that carries them gives its towed decoy to the first missile that arrives. Chaff and a hard turn make the spread of the next misses three times wider, one bundle a missile |
| Escorts | A bearing (1 degree) to every radar they can hear; two bearings shared over their link give a position |
| Anti-radiation missile | Fired at a fire-control radar that has locked on. It homes while the radar radiates. If the radar goes dark it flies to where it last pointed: the miss grows with the range left (0.4 degrees) and with navigation drift |
| Emission control | A radar that sees the missile coming goes dark until it lands, at least 60 s, and its decoy comes on. A decoy draws the missile |
| Navigation jamming | A receiver in sight of the jammer loses satellite navigation where jamming exceeds the signal by 40 dB: 40 km for 10 W. A 25 dB anti-jam antenna would shrink that to 2.3 km. `gnss_footprint` maps where that happens over the relief |

## The mission, six ways

A package of four strikers, two escorts and a stand-off jammer crosses the coast to a command post behind
the range and comes back. Two search radars on coastal hills, an early-warning aircraft behind the range,
and two batteries on the plain, standing between the coast and the command post, wait for it. Each
battery has eight missiles. Each run adds one thing.

| Run | What is added | Warning | Strikers over the target | Aircraft home | Batteries fired |
| --- | --- | --- | --- | --- | --- |
| Alone, at height | nothing: straight in at 6,000 m | 21.9 min | 0 of 4 | 0 of 6 | 6 |
| Low, through the pass | the relief, and a formation that closes into trail through the mountains | 19.8 min | 2 of 4 | 2 of 6 | 8 |
| With jamming and decoys | noise on the search radars and the early-warning radar; a towed decoy and two bundles of chaff on each aircraft | 3.9 min | 4 of 4 | 5 of 6 | 9 |
| With the links jammed | noise at the command post's radio receiver and in the relay satellite's uplink | none | 4 of 4 | 5 of 6 | 9 |
| With missiles | the escorts fire at a battery that locks on | none | 4 of 4 | 6 of 6 | 3 |
| Against a protected defender | sidelobe cancellers, frequency agility, links that hop, emission control, decoys, navigation jamming | 16.4 min | 4 of 4 | 5 of 6 | 9 |

*Warning* is how long the defender has had the package in its picture when it reaches its target.
What the runs show:

- **At height** nothing breaks a lock and nothing draws a missile away: six shots, six aircraft down.
- **Flying low** hides the package from the batteries on the plain, not from a radar in the air: the
  early-warning aircraft still sees it almost at once. The batteries see it late, and three of their
  eight missiles fly wide when the relief breaks the lock. Four still find an aircraft.
- **Jamming** costs the defender its warning, not its batteries. A search radar that saw a small
  aircraft at 170 km sees it at about 42 km. The battery near the target still locks on when the
  package comes over its horizon.
- **Towed decoys and chaff** are what the batteries' missiles are spent on: of nine, four take a decoy
  and three are thrown off by chaff. The one aircraft lost is an escort that had used its decoy and
  both bundles.
- **Link jamming** takes the rest of the warning. The East search radar and the early-warning aircraft
  still track, but the relay's uplink is 5 dB under the jamming where it needs to be 10 dB over, and the
  aircraft's radio up to 8 dB under. The command post never sees the package. The aircraft's radio does
  get through for about two minutes each time its orbit brings it within 13 km of the command post,
  where its own signal wins; it has nothing to report then, because noise still hides the package from
  its radar. The batteries find the package themselves, 9 s later than with a cue, and take 45 s over
  each new lock instead of 6, so aircraft spend 37 % less time under lock. The losses are the same:
  through the pass, the relief decides when a battery can see, not the cue. On open ground it is the
  other way round. A test on an open sea has a cued battery lock an aircraft at 6,000 m from 108 km,
  and a battery whose cue is jammed from 44 km.
- **One missile** ends it: it lands 11 m from the radar, 30 s after the radar first locked on. The
  battery had a missile of its own in the air, which flies wide. All six aircraft come home.
- **A protected defender** hops its links, so both get through 25 dB more jamming and the picture comes
  back. It makes the attacker spend all four missiles. One takes a decoy and three
  miss a radar that has gone dark, by 50 to 86 m. The radar survives, but it was dark for four
  minutes, and the first time it went dark it dropped the missile it was guiding. It comes back on
  each time, and a towed decoy works once: a striker is lost late, with its decoy gone, to a missile
  that chaff did not throw far enough.
- **Navigation jamming** is line of sight. The 10 W jammer's 40 km circle is 38 % shadow for a receiver
  150 m up: the relief hides it. The missile's navigation drifts only while it is inside the lit part.
- **The links**: the West search radar has a land line. The early-warning aircraft, overhead, reaches the
  command post by radio. The East search radar has the range in the way, so its tracks go up to the relay
  satellite and down again.
- **What a radar covers**: `Sheet.floors` gives the lowest height a site can see along each bearing, from
  the line that grazes the highest ground so far over a 4/3 Earth. A battery on the plain sees down to a
  few hundred metres over open ground and not below 3.8 km at 70 km behind the range, which is the room
  the low run uses. Each run also keeps a search radar's reach all round (`cover`) and toward the jammer
  itself, where no sidelobe protects it (`notch`). The demo draws all three as a dome. The stand-off jammer
  switches on one minute in, before the package can be seen, and off as the last aircraft leaves, so the
  domes are seen to collapse and to grow back.

The numbers come from one seed. Another seed moves them; the tests check the order of the results,
not their values.

### Played twenty times

Every detection and every miss is a draw, so one play is one story. `spread` plays each run with
twenty different seeds (`ew-toolbox ops-mission --plays 20`), and gives the mean with the least and
the most:

| Run | Strikers over the target | Aircraft home | Batteries fired |
| --- | --- | --- | --- |
| Alone, at height | 0.0 (0 to 0) | 0.0 (0 to 0) | 7.2 (6 to 10) |
| Low, through the pass | 2.3 (2 to 4) | 2.1 (1 to 5) | 8.1 (8 to 9) |
| With jamming and decoys | 4.0 (3 to 4) | 4.8 (4 to 5) | 8.9 (8 to 9) |
| With the links jammed | 4.0 (4 to 4) | 5.0 (4 to 5) | 9.0 (9 to 9) |
| With missiles | 4.0 (4 to 4) | 6.0 (6 to 6) | 3.0 (3 to 3) |
| Against a protected defender | 4.0 (4 to 4) | 5.6 (5 to 6) | 8.7 (2 to 9) |

The order of the runs holds. The run through the pass without help is the one that depends most on
the dice, and link jamming is worth a tenth of an aircraft here, because the decoys and chaff are
already taking most of the batteries' missiles. The demo marks each of these means on its bars.

### Battery losses in the replay

In **Missiles**, watch Battery 2 at **18:45**. Its marker, label, ring, dome and lock line
disappear from the chart and the defender's display at the recorded destruction time.
Rewind to bring it back. In **Protected**, the first missile destroys a decoy at **18:33**.
Battery 2 stays on the chart even when its radar goes dark.

The panel for these two runs and the `--plays` table show how many plays ended with at least
one battery destroyed. In the bundled simulation, that happened in 20 of 20 plays for
**Missiles** and 1 of 20 for **Protected**. Each play counts once, even if both batteries
are lost. The count comes from battery IDs in `dead_at` and excludes decoy and aircraft losses.
Divide `plays_with_battery_loss` by `plays` for the observed fraction. It describes the whole
simulated run. It does not estimate an individual missile's hit probability or real-world performance.

## What is not modelled

A battery's missile is a point that flies at one speed toward its aircraft and needs its battery's
lock throughout: it has no seeker of its own, and its envelope is one range whatever the height or
the aspect. The towed decoy, the chaff and frequency agility are one rule each, not models of what a
radar does about them. There is no home-on-jam, no clutter or ambiguities, and no fuel or weapons
load. The anti-radiation missile is a point that flies straight. A link is a threshold on jamming
over signal at one receiver: there is no data rate, no error coding, and no antenna pattern on
either end, and the relay satellite is a single uplink at one range. *Exposure*, the seconds aircraft spend locked inside an
envelope, is still in each run's summary; it stops counting for an aircraft that is shot down, so it
no longer orders the runs.

## Using it

```python
from ew_toolbox.ops import invented, mission

runs = mission(invented())["variants"]
s = runs["protected"]["summary"]
print(s["arrived"], s["home"], s["lost"], [(m["kind"], m["outcome"]) for m in runs["protected"]["missiles"]])
```

`play(run="sead")` returns the sheet, the units and one run's record; `ew_toolbox.tacview.scenes.record_mission`
turns that into a Tacview recording, with the invented coast laid down in mid-ocean and its shoreline drawn.

`Engine(sheet, units, rules).run(jam=..., arm=..., emcon=..., gnss=..., cancel=..., net=..., shoot=..., cm=..., agile=..., linkjam=..., hop=...)`
plays any set of `Unit` objects; `tests/test_ops.py` has small examples on an open sea. A battery shoots
when its `Unit` has `sams`, an aircraft uses its `towed` and `chaff` when the run has `cm=True`, and a unit
with a `LinkJammer` jams the links when the run has `linkjam=True`. `spread(sheet, seeds=20)` plays every
run that many times and returns the mean and the range of how each ends.
