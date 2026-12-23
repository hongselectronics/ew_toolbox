# A guided tour in Spyder

This is a route through the twenty-one example scripts, in an order that builds up: first the arithmetic, then
the signals an ESM receiver sees, then finding where they come from, then radar processing and imaging, then
propagation, and last the countermeasures and whole scenarios. Each stop names the script, what to look at
once it has run, one change to try and what that change should do, and the page to read next. Setup is in
[`spyder.md`](spyder.md).

How to use it: open the script in Spyder, run it a cell at a time (Ctrl+Enter, or Shift+Enter to run and move
on), and keep the Variable Explorer open; every result stays there to inspect. The times are for a laptop;
most scripts take seconds.

## 1. The basics (10 minutes)

**`01_calculators.py`**: J/S, burn-through, radar horizon, pulse arithmetic.
- Look at `js_db` and the J/S-against-range plot: a self-screening jammer loses 20 dB a decade as the target
  closes, because the echo grows as `1/R^4` and the jamming only as `1/R^2`.
- Try: raise the jammer from `1e3` to `4e3` W in the first cell. J/S goes up 6 dB at every range, and the
  burn-through ranges in the next cell shrink (from 4.2 to 3.0 km for J/S of 0 dB).
- Read next: the calculators section of the [README](../README.md).

## 2. What the receiver hears (30 minutes)

**`02_deinterleaving.py`**: three radars' pulses interleaved, then sorted.
- Look at `pdws` (one row a pulse) and the `score` printout: SDIF recovers all three emitters with better than
  99.9 % of the pulses right.
- Try: set the jittered emitter's `jitter_frac` from 0.05 to 0.3. Recovery drops to two of three emitters and
  the sorter invents three false ones: heavy jitter hides the PRI that SDIF looks for. Then run the last cell
  to see which other methods cope.
- Read next: [`deinterleaving.md`](deinterleaving.md).

**`12_lpi_intercept.py`**: low-probability-of-intercept waveforms measured in noise.
- Look at the Wigner-Ville picture of the FMCW sweep, and the P4 code's chip rate read from its cycle lines.
- Read next: [`lpi.md`](lpi.md), especially the intercept budget: why a wideband receiver hears an LPI radar only
  at a fraction of the radar's own detection range.

**`17_modulation_classification.py`**: naming a digital signal's constellation without demodulating it.
- Look at `c` (the two cumulants) and the confusion matrix `conf`: the PSKs are always right at 5 dB, and the two
  QAMs are confused with each other.
- Try: in the second cell, classify `xo` before `derotate`: a small carrier offset makes QPSK read as 8-PSK.
- Read next: [`modclass.md`](modclass.md).

**`09_esm_and_search.py`**: the ESM chain end to end, and a wideband search receiver.
- Look at the emitter reports: each radar deinterleaved at several receivers, associated, then located by TDOA.
- Read next: [`esm_chain.md`](esm_chain.md) and [`search.md`](search.md).

## 3. Where it is (30 minutes)

**`04_geolocation.py`**: TDOA and AOA fixes with their error ellipses.
- Look at `fix.summary()` (the 95 % ellipse) and the Monte Carlo check that the truth falls inside it about 95 %
  of the time; then the GDOP map, where the ellipse grows outside the receivers.
- Try: set `sigma_ns=10` in the TDOA cell. The ellipse shrinks from about 18 by 15 m to 6 by 5 m: TDOA accuracy
  is linear in the timing error.
- Read next: [`geolocation.md`](geolocation.md).

**`05_direction_finding.py`**: a five-element circle like a KrakenSDR's.
- Look at the three spectra: Bartlett blurs two transmitters 20 degrees apart, Capon and MUSIC split them.
- Try: move the second source from 115 to 103 degrees (8 apart). MDL still counts two, but MUSIC's second
  bearing jumps to the far side of the circle (about 261 degrees): five elements cannot resolve them. At 99
  degrees MDL counts only one.
- Read next: [`df.md`](df.md).

## 4. Radar processing (45 minutes)

**`13_phased_arrays.py`**: patterns, tapers and adaptive nulls.
- Look at the sidelobe levels in the legend (uniform about -13 dB, the tapers at -30), and at the conventional and
  adaptive SINR with two jammers.
- Try: in the last-but-one cell, train on `n + 2` snapshots instead of `2 * n`. The loss against the optimum grows
  to about 7 dB (Reed-Mallett-Brennan predicts 6.8 dB on average); with `8 * n` it is half a dB.
- Read next: [`array.md`](array.md).

**`18_stap.py`**: an airborne radar cancelling the ground to find slow movers.
- Look at Brennan's rule against the computed clutter rank (17 and 17), the SINR-loss plot (the notch at zero
  Doppler is the ground) and the mover found in range cell 40.
- Try: `r = stap.Radar(prf_hz=150.0)`. The clutter's dimension rises to 26: halving the PRF doubles how far the
  aircraft moves between pulses.
- Read next: [`stap.md`](stap.md).

**`16_sea_clutter_cfar.py`**: thresholds in spiky sea clutter.
- Look at the CA-CFAR threshold riding over the clutter, and at the printed false-alarm rate against the design.
- Read next: [`cfar.md`](cfar.md), where the double threshold is compared fairly with simpler tests.

## 5. Imaging (40 minutes; `08_sar.py` takes over a minute)

**`08_sar.py`**: echoes, backprojection, then ships at sea.
- Look at the focused reflector, then the along-track interferometry cell: a moving ship drawn off its wake and
  put back.
- Read next: [`sar.md`](sar.md).

**`14_isar.py`**: a rolling frigate imaged by its own motion.
- Look at the window scores and the image from the steadiest window, then the antenna's rate from its flashes.
- Read next: [`isar.md`](isar.md).

**`19_sar_ocean_waves.py`**: waves in SAR images.
- Look at the same sea imaged from an aircraft and from a satellite: the waves travelling along azimuth fade from
  space.
- Read next: the ocean-waves section of [`sar.md`](sar.md).

**`22_sar_wide_swath.py`**: five receive channels let the pulse rate fall to a fifth.
- Look at the two images: one channel's ghosts nearly as bright as the ship, gone after the reconstruction.
- Try: a PRF of 1870 Hz, just under where a later pulse's samples land on an earlier one's. The noise cost
  climbs past 20 dB.
- Read next: the "Wide swath with several channels" section of [`sar.md`](sar.md).

**`23_sar_interference.py`**: a ground emitter whites out a stripe across a radar satellite's image.
- Look at the second plot: one smooth band for a jammer; for a search radar, a steady band plus a burst once per turn.
- Try: the repeat-pass cell. A radar's bursts pull each stripe's centre, and passes on other days average them out.
- Read next: the "Interference stripes, and finding the emitter" section of [`sar.md`](sar.md).

## 6. Propagation (30 minutes)

**`06_sea_propagation.py`**: two rays over a rough sea, an evaporation duct, the parabolic equation.
- Read next: [`sea.md`](sea.md), which also says where the model and measurements disagree.

**`03_hf.py`**: an ionosphere, ray fans, skip distance, MUF, ionograms.
- Read next: [`hf.md`](hf.md).

**`21_ionosphere_maps.py`**: the same ionosphere for a real place and time from IRI's maps, and the path to a
satellite.
- Look at the world map: the two crests of the equatorial anomaly either side of the dashed dip equator.
- Try: `SSN = 10` (solar minimum). Over Dayton at 15 UT foF2 falls from 8.1 to 5.2 MHz, MUF(3000) from 27.7 to
  18.8 MHz and the vertical TEC from 20 to 7.5 TECU.
- Read next: the "IRI's F2 maps" and "Through the ionosphere" sections of [`hf.md`](hf.md).

**`15_air_to_ground.py`**: line of sight over buildings, the best UAV altitude, a jammed control link.
- Read next: [`a2g.md`](a2g.md).

**`07_satcom.py`**: a satellite link, rain, an uplink jammer, and finding the jammer through two satellites.
- Read next: [`satcom.md`](satcom.md).

## 7. Countermeasures and whole scenarios (30 minutes)

**`11_drfm_and_isrj.py`**: DRFM spurs and interrupted-sampling false targets, then blanking them.
- Read next: [`drfm.md`](drfm.md).

**`10_scenarios_and_tacview.py`**: the mission run six ways, and a Tacview recording written next to the script.
- Open the `.acmi` file in Tacview to watch it.
- Read next: [`ops.md`](ops.md) and [`tacview.md`](tacview.md).

## 8. Your own data (15 minutes)

**`20_recordings.py`**: SigMF files written and read back, a modulation named blind, bearings from a five-channel
capture.
- Look at `rec.describe()` and at `a`, the blind analysis: carrier offset, symbol rate, Es/N0 and the name.
- Try: point `recordings.read` at one of your own captures (SigMF, `.cfile`, `.cs16`, `.cs8`, `.cu8` or IQ `.wav`).
- Read next: [`recordings.md`](recordings.md).

## Where next

The [live demo](https://hongselectronics.github.io/ew_toolbox/demo/) shows several of these scenes in 3D. Every
script's last cell runs the worked scenes behind the docs; they return `(lines, figs, data)`, so the numbers
behind every figure are in `data` in the Variable Explorer.
