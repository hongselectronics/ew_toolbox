# Scenarios on an invented coast

`ew_toolbox.ops` is a small scenario engine and one mission played on it. It is a game-level model, in
the manner of an operational wargame: units with radars, jammers, data links and missiles move along
their paths, and each second the engine works out who radiates, who sees whom, what the network knows,
which batteries are locked on, and what the missiles in the air do. The detection and jamming equations
are the toolbox's own.

**Nothing here is real.** The coast is generated from a seed. Every site and aircraft is invented, every
parameter is notional, and the kill rule is a single lethal radius. It describes no real radar, jammer,
missile or place.

```
ew-toolbox ops-mission --run protected
ew-toolbox ops-mission --run sead --acmi mission.acmi      # the same run as a Tacview recording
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
| Noise jamming | A jammer in the radar's band adds to its noise: through the sidelobes (28 dB down) unless it lies in the beam. A sidelobe canceller adds 20 dB of isolation, and nothing against a jammer in the beam |
| The picture | A track counts when the radar that holds it can reach the command post: by land line, by radio in line of sight, or through a relay satellite |
| Fire-control radars | Cued by the picture, a battery's radar locks in 6 s. Searching alone it takes 45 s and loses 12 dB, because it sweeps a sector instead of staring. Seconds an aircraft spends locked inside the 70 km envelope are *exposure* |
| Escorts | A bearing (1 degree) to every radar they can hear; two bearings shared over their link give a position |
| Anti-radiation missile | Fired at a fire-control radar that has locked on. It homes while the radar radiates. If the radar goes dark it flies to where it last pointed: the miss grows with the range left (0.4 degrees) and with navigation drift |
| Emission control | A radar that sees the missile coming goes dark until it lands, at least 60 s, and its decoy comes on. A decoy draws the missile |
| Navigation jamming | A receiver in sight of the jammer loses satellite navigation where jamming exceeds the signal by 40 dB: 40 km for 10 W. A 25 dB anti-jam antenna would shrink that to 2.3 km. `gnss_footprint` maps where that happens over the relief |

## The mission, five ways

A package of four strikers, two escorts and a stand-off jammer crosses the coast to a command post behind
the range and comes back. Two search radars on coastal hills, an early-warning aircraft behind the range,
and two batteries on the plain, standing between the coast and the command post, wait for it. Each run
adds one thing.

| Run | What is added | Warning | Exposure |
| --- | --- | --- | --- |
| Alone, at height | nothing: straight in at 6,000 m | 21.9 min | 6,396 s |
| Low, through the pass | the relief, and a formation that closes into trail through the mountains | 19.8 min | 1,319 s |
| With jamming | noise on the search radars and the early-warning radar | 3.9 min | 1,262 s |
| With missiles | the escorts fire at a battery that locks on | 3.9 min | 104 s |
| Against a protected defender | sidelobe cancellers, emission control, decoys, navigation jamming | 16.4 min | 593 s |

*Warning* is how long the defender has had the package in its picture when it reaches its target.
What the runs show:

- **Flying low** hides the package from the batteries on the plain, not from a radar in the air: the
  early-warning aircraft still sees it almost at once.
- **Jamming** costs the defender its warning, not its batteries. A search radar that saw a small
  aircraft at 170 km sees it at about 42 km. The battery near the target still locks on when the
  package comes over its horizon.
- **One missile** ends it: it lands 12 m from the radar, 33 s after the radar first locked on.
- **A protected defender** makes the attacker spend all four missiles. One takes a decoy and three
  miss a radar that has gone dark, by 50 to 86 m. The radar survives, but it was dark for four
  minutes, and exposure is less than half of what jamming alone gave. A radar that is being shot at
  is not guarding anything.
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

## What is not modelled

No aircraft is shot down: exposure stands in for what the batteries could have done. There are no
surface-to-air missiles, no chaff or towed decoys, no home-on-jam, no frequency agility, no
ambiguities or clutter, and no fuel or weapons load. The missile is a point that flies straight. The
relay satellite is a link that is up or down.

## Using it

```python
from ew_toolbox.ops import invented, mission

runs = mission(invented())["variants"]
print(runs["protected"]["summary"]["exposure_s"], [m["outcome"] for m in runs["protected"]["missiles"]])
```

`play(run="sead")` returns the sheet, the units and one run's record; `ew_toolbox.tacview.scenes.record_mission`
turns that into a Tacview recording, with the invented coast laid down in mid-ocean and its shoreline drawn.

`Engine(sheet, units, rules).run(jam=..., arm=..., emcon=..., gnss=..., cancel=..., net=...)` plays any
set of `Unit` objects; `tests/test_ops.py` has small examples on an open sea.
