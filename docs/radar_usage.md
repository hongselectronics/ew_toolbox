# What is a radar for? Usage inference from its pulses

`ew-toolbox radar-usage` (`ew_toolbox/esm/usage.py`) takes one deinterleaved emitter's pulses and says what kind of
radar it most likely is: navigation, air traffic control, weather, airborne fire control, a missile seeker and so
on, with a belief in each. It follows Guo et al. (2026): fuzzy membership of the emitter's parameters in each
library entry, grey relational grades to weigh the parameters together, and Dempster-Shafer evidence fusion.

![Belief in each usage for six generic emitters](usage/overview.png)

```bash
ew-toolbox radar-usage                                   # six generic emitters, from the toolbox's own models
ew-toolbox radar-usage --accuracy 400                    # and a test on emitters drawn from the library
ew-toolbox radar-usage --input emitter.csv               # one emitter's pulse words
ew-toolbox radar-usage --input stream.csv --split        # deinterleave first, then each emitter
ew-toolbox radar-usage --input e.csv --library my_usages.json
```

## Why it is not a lookup

Radars of one usage spread over wide ranges (S-, C- and X-band weather radars), and different usages overlap (a
fire-control radar and a missile seeker are both X-band and high-PRF). A test value can sit in several entries'
ranges, or just outside the one it belongs to. Fuzzy membership grades "just outside" instead of rejecting it, and
evidence fusion weighs the parameters together instead of letting one decide.

## How

1. **Features** of the emitter: RF band and mean (values seen in under 2 % of pulses dropped), PRF range and
   typical values, pulse-width range and typical values, and the modulation of each: RF fixed, agile or hopping
   in dwells; PRF from the toolbox's PRI classifier (constant, jitter, stagger, dwell-and-switch, sliding); one
   pulse width or several; and the scan (a smooth beam pass in the amplitude is mechanical, steps are electronic,
   neither is steady).
2. **Membership** in each library sample for seven quantities (RF band, RF mean, PRF range, typical PRF, PW range,
   typical PW, and the modes and scan together): 1 inside the sample's range, a Gaussian fall-off outside it with a
   width of half the nearer bound.
3. **Grey relational coefficients** against the ideal of full membership everywhere, after normalising each
   quantity across the library, with resolution 0.5. The quantities are weighted by how well they separate the
   library's usages: ranges that overlap a lot weigh less.
4. **Evidence fusion.** Each usage is represented by its best-matching sample (an emitter need only look like one
   radar of that usage). Each quantity is a piece of evidence over the usages; the pieces are averaged with the
   weights and combined with Dempster's rule (Murphy's method for conflicting evidence).

The report also says how unlike the whole library the emitter is (one minus the best weighted membership): an HF
over-the-horizon radar comes out about 76 % unlike it, a warning that the named usage is only the least bad.

## How well

The six demo emitters (generic navigation, ATC, weather, SAR mapping and seeker emitters, plus the toolbox's own
airborne pulse-Doppler radar from `pd-radar`) are all named right. On 400 emitters drawn from the library's own
entries with their values allowed to spill 15 % beyond the ranges and the scan wrong one time in five, the fusion
is right 91 % of the time and a plain lookup (the entry with the most quantities in range) 69 %. With no spill both
reach about 95 %: the fusion earns its keep when parameters stray.

## The library

`ew_toolbox/esm/data/radar_usages.json` holds nine usages with one to three samples each. The ranges are
illustrative, of the kind textbooks tabulate (bands, PRF classes, pulse widths, scan types), not any particular
radar's. Copy it to `~/.ew_toolbox/radar_usages.json` (or point `EW_TOOLBOX_USAGES` or `--library` at your own)
and edit it: a usage is a name and a list of samples, each with `rf_ghz`, `prf_khz` and `pw_us` ranges and the
modes it can show.

## Simplifications

The quantity weights come from the overlap of the library's ranges, not from the paper's interval weight tables;
the evidence pieces are the quantities of each usage's best sample, not the samples themselves; and the fusion is
Murphy's averaged combination, not the paper's weighted correction. Results depend on the library: with generic
ranges, treat the answer as a lead, not an identification.

## Reference

K. Guo, W. Huo, B. Lei, Y. Zhang, Y. Luo, J. Pei and Y. Huang, "Radar usage inference algorithm based on the fuzzy
grey correlation and fusion of evidence theory," *IEEE Trans. Aerospace and Electronic Systems*, 62, 2026.
