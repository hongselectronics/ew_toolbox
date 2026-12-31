# Locating any HF transmitter from KiwiSDR recordings

`ew-toolbox kiwi-tdoa` (`ew_toolbox/geoloc/hf_tdoa.py`) locates an HF transmitter from recordings of it made at the
same time by receivers far apart that stamp their samples with GNSS time, such as public KiwiSDRs. It works on any
signal with some bandwidth (voice, data modems, broadcast), not only on radars: the HF radar analyser's
[where is it](hfradar.md#where-is-it) uses a radar's repeating pulses, this uses cross-correlation between
recordings.

Two ways of measuring the delay between each pair of receivers are compared. The second follows what
[SignalAssassin](https://gergltd.com/signalassassin/) (Isaac Gerg) describes in its geolocation section; no code is
taken from it.

| | One correlation per pair | Searched and checked |
|---|---|---|
| frequency difference between the two recordings | assumed zero | searched, ±2 Hz |
| weight of each pair | all equal | from its peak's sharpness and strength |
| pairs whose delays don't add up with the rest | kept | dropped |
| receivers the fix disagrees with | kept | dropped |

![A fix on the map with its CEP50 and CEP90 circles, the correlation surface of one pair, and the miss on eight
simulated captures](kiwi_tdoa/overview.png)

```bash
ew-toolbox kiwi-tdoa                                  # one simulated capture, both methods
ew-toolbox kiwi-tdoa --compare --trials 16            # and the miss over many captures
ew-toolbox kiwi-tdoa --kind am --doppler 0.8 --bad-clock 0
ew-toolbox kiwi-tdoa --input *_iq.wav --receiver "Utrecht,52.1,5.1" --receiver "Oslo,59.9,10.8"
```

Real recordings come from `kiwirecorder.py -m iq --kiwi-wav` (see [sources.md](sources.md)); positions are taken
from `--receiver NAME,LAT,LON`, matched by NAME in the file name, or from kiwirecorder's `gnss_pos/NAME.txt`.

## How

1. **One time grid.** Every recording is resampled onto one GNSS time grid over the stretch all of them cover,
   using the true sample rate its stamps give (each receiver's oscillator is a few parts per million off).
2. **Pair delays.** For each pair, the recordings are cut into quarter-second segments and each segment pair is
   cross-correlated. Summing the segments directly is the single correlation over the whole recording. Summing them
   with a Fourier transform across segments instead gives the cross-ambiguity function (delay against frequency
   difference, Stein 1981) at a resolution of one over the recording's length. The peak gives the delay and the
   frequency difference; the delay is refined by interpolating the correlation, which is only a sample or two wide.
3. **Do they add up?** A pair delay is the difference of two arrival times, so one arrival time per receiver
   should explain them all. That fit is made by least absolute deviations, so a few wrong pairs can't drag it, and
   pairs far from it are dropped.
4. **Where.** A grid over the receivers' area (and 20° around it) asks where a transmitter would have to be for
   skywave delays, by hops off a layer 300 km up, to explain the kept pair delays. The searched method weights each
   pair by its own error plus the skywave model's (0.15 ms by default).
5. **Who disagrees.** If some receiver's arrival is more than four model errors off the fix, the receiver whose
   absence lets the rest agree best is dropped, and from seven receivers on, two at once if one alone doesn't do:
   a stale GNSS time and a receiver locked on its second propagation mode together can mislead a one-at-a-time
   search. At least four are kept.
6. **Circles.** CEP50 and CEP90 are the radii of circles with the area inside the 50 % and 90 % chi-square
   contours, the chi-square scaled down by its minimum per degree of freedom when that is above one.

## Why the frequency search matters

The ionosphere moves, so each path has its own Doppler shift of a fraction of a hertz, and receivers' tuning is not
perfect. Two recordings 0.5 Hz apart turn five times against each other in ten seconds, and a single correlation
over the whole recording adds those turns up to almost nothing; the highest peak left may be a sidelobe, the second
propagation mode, or noise. In the middle panel above, the pair's peak sits 1.45 Hz off zero, where the single
correlation never looks; the other bright spots are the cross terms between each receiver's two modes.

## Results on simulated captures

Each capture: a transmitter at one of four demo sites, the eight nearest of sixteen receivers (300 to 1500 km
away), ten seconds at 12 kHz, signal-to-noise 3 to 20 dB. Each path has its own layer height (230 to 370 km;
the locator assumes 300), a second mode 0.4 to 1.5 ms later at 0.3 to 0.8 of the first's amplitude, its own
Doppler shift (0.4 Hz spread) and drift, and each receiver its own tuning error (0.2 Hz), clock rate (2 ppm) and
GNSS stamp jitter (5 µs). By default one receiver's GNSS time is 2 to 6 ms stale. Sixteen captures per row:

| Setting (signal: 2400 Bd QPSK unless noted) | Median miss, single | Median miss, searched | Truth in CEP90, single / searched | Median CEP90, single / searched |
|---|---:|---:|---:|---:|
| everything above | 604 km | 57 km | 13 / 15 | 1564 / 130 km |
| no stale clock | 112 km | 38 km | 16 / 16 | 313 / 97 km |
| no stale clock, no Doppler or tuning error | 80 km | 35 km | 16 / 16 | 234 / 100 km |
| and no second mode | 60 km | 60 km | 13 / 13 | 83 / 83 km |
| AM broadcast, everything | 444 km | 98 km | 14 / 10 | 2647 / 137 km |
| 8 kHz of noise (a wideband modem), everything | 425 km | 60 km | 12 / 13 | 1664 / 102 km |

The last clean row is the check that the two methods agree when there is nothing to search or check for. What is
left there is the skywave model's error: the real layer is not at 300 km.

What these results don't show:

- **They are simulated.** The channel is two discrete modes with constant Doppler drift; the real ionosphere
  spreads, fades and tilts. Nothing has been run on real KiwiSDR recordings yet.
- **The CEP90 circles are too small for AM** (10 of 16 inside). AM's useful bandwidth is narrower than its
  occupied one, and the skywave model's error dominates more than the circles allow for.
- **The single correlation here is the simple method, not the KiwiSDR TDoA service.** That service records longer
  (30 s), and a person picks the receivers.
- **Close receivers.** Below about 60 km the delay model is the ground wave; mixing ground and sky waves is not
  modelled.

## References

- S. Stein, "Algorithms for ambiguity function processing," *IEEE Trans. Acoust., Speech, Signal Process.*, 29(3),
  588-599, 1981.
- I. Gerg, SignalAssassin, https://gergltd.com/signalassassin/, section 04 (geolocation).
