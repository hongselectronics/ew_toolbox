# Airborne pulse-Doppler radar, from its own side

`ew-toolbox pd-radar` (`ew_toolbox/pdradar/`) models a fighter-type pulse-Doppler radar looking down over the
ground: what each PRF can and can't see, how much the ground echo gets in the way, how far it detects a target,
how it sorts out folded range and speed across several PRFs, and what its pulse train looks like to an ESM
receiver. The rest of the toolbox mostly looks at radars from outside (ESM, deinterleaving, ELINT, jamming); this
is the radar's own view, and its last step hands the result back to the ESM side.

![Blind zones, detection over the ground, the folded clutter map and one simulated dwell](pdradar/overview.png)

```bash
ew-toolbox pd-radar                                   # medium PRF, 8 PRFs, 3 of 8
ew-toolbox pd-radar --preset high                     # high PRF: speed plain, range folded
ew-toolbox pd-radar --preset low                      # low PRF: range plain, speed folded
ew-toolbox pd-radar --design --band 8,20              # design an 8-PRF set first
ew-toolbox pd-radar --look-az 40 --speed 300 --alt 3000 --targets "30,450,5;18,80,2"
ew-toolbox pd-radar --pdw-out mprf.csv                # its pulse train, for ew-toolbox deinterleave
```

## What each PRF folds

A PRF folds range every `c / (2 PRF)` and closing speed every `wavelength x PRF / 2`. Low PRFs see range plainly
and fold speed many times; high PRFs see speed plainly and fold range many times; medium PRFs fold both and need
several PRFs to unfold them. The report lists, for each PRF, its class, unambiguous range, blind speed and duty
cycle.

## Blind zones (top left)

In one PRF a target is blind when its echo comes back while the radar is transmitting or blanked after a pulse
(eclipsing), or when its folded Doppler lands in the notch around the main beam's ground echo. The chart counts how
many PRFs see each range and closing speed; the red line marks where fewer than `m` do. Two kinds of blindness
show: vertical bands where several PRFs eclipse at once, and the horizontal line at the closing speed of the
ground in the beam (a target flying across the beam, the classic notch), blind in every PRF. `--design` searches
for the PRF set that leaves the least of a range/speed box blind under the m-of-n rule.

## Clutter (bottom left)

The ground under the radar is laid out as rings of patches out to the horizon of a 4/3 Earth. Each patch has the
Doppler of its direction, the two-way gain of its angle off the beam (a Gaussian main beam over a flat sidelobe
floor), the backscatter of its grazing angle (constant gamma, `sigma0 = gamma sin(grazing)`, with a specular lobe
near vertical for the altitude return) and the radar equation. The patches are folded into one PRF's range gates
and Doppler filters; every filter also gets its gate's clutter through the Doppler sidelobes. The map shows the
main-lobe clutter (the bright Doppler column), the altitude return at the platform's altitude, sidelobe clutter
out to the ground's largest Doppler, and the eclipsed gates.

## Detection (top right)

For a Swerling 1 target of the given RCS in the beam centre, each PRF's signal-to-interference is the integrated
signal over noise plus the clutter in the target's folded cell; the probability of detection with a threshold for
the false-alarm rate is `Pfa ^ (1 / (1 + SINR))`, zero where eclipsed. The m-of-n rule combines the PRFs. The
report gives the farthest range with Pd at least 0.5 for a fast closing target, a slow one and an opening one. In
medium PRF they come out alike, because sidelobe clutter folds into every filter; in high PRF a fast closing target
is clear of all clutter and is seen much farther than slow or opening targets.

## One dwell (bottom right)

The dwell draws each PRF's folded map cell by cell (clutter, noise and targets as exponential powers), detects
against a clutter map (each cell's mean over 16 earlier dwells, as a radar keeps one), and resolves range and speed
across the PRFs: every detection marks all its unfolded (range, speed) cells, and cells marked by at least `m` PRFs
are targets. With few PRFs seeing a target, chance agreements between different targets' folds give ghosts, which
the report lists separately. In low PRF the speed is not resolved, and in high PRF the range is not (real high-PRF
radars range with FM, not with PRFs); the report says so.

## The pulse train, to ESM

`--pdw-out` writes the radar's pulses (each PRF for one CPI plus the pulses that fill the range ambiguities) as
pulse words, the same format `ew-toolbox deinterleave` reads. The report runs it through the toolbox's PRI
classifier, which reads a medium-PRF dwell as dwell-and-switch with the radar's eight PRIs.

## Limits

Uniform ground of one type on a smooth Earth; one target in the beam centre, no straddle losses; all-or-nothing
eclipsing; ideal thresholds in the detection chart (the dwell uses a clutter map, about 2 dB worse); no jamming,
no ECCM, no guard channel; generic values, not any real radar's. The PRF sets in the presets are illustrations.

## References

- G. W. Stimson, H. D. Griffiths, C. J. Baker and D. Adamy, *Stimson's Introduction to Airborne Radar*, 3rd ed.,
  SciTech/IET, 2014.
- G. V. Morris and L. Harkness (eds.), *Airborne Pulsed Doppler Radar*, 2nd ed., Artech House, 1996.
- C. Alabaster, *Pulse Doppler Radar: Principles, Technology, Applications*, SciTech/IET, 2012.
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., McGraw-Hill, 2014.
- F. E. Nathanson, *Radar Design Principles*, 2nd ed., McGraw-Hill, 1991 (constant-gamma clutter).
- G. Trunk and S. Brockett, "Range and velocity ambiguity resolution," *IEEE National Radar Conference*, 1993.

The idea of a radar seen from its own side came from [DecRADAR](https://github.com/CasualArclamp/DecRADAR), a
radar simulator by CasualArclamp. No code was taken from it.
