# HF radar analyser

`hf-radar-analyser` finds the radar signals in an HF recording, measures each one, names it from a list of known
radars, and shows its paths through the ionosphere. It is a tool of its own inside the toolbox
(`ew_toolbox/hfradar/`), with its own command and Spyder script.

The idea, and the layout of what it reports, come from **uhf_satcom**'s HF Radar Analyser
([x.com/uhf_satcom](https://x.com/uhf_satcom)). The code here is written from scratch; the radar list is built from
open sources, and each entry names its own.

```bash
hf-radar-analyser --demo                                   # a synthetic band with four radars
hf-radar-analyser capture.sigmf-meta                       # every radar in a recording; the strongest in detail
hf-radar-analyser band.wav --tuned-mhz 6.5 --select 3 --out radar3.png --overview list.png --json signals.json
hf-radar-analyser --list                                   # the radar list, its sites and its sources
python -m ew_toolbox.hfradar --demo                        # the same, without the command on the path
```

Several recordings given together are treated as stretches of one listening: a signal heard again on about the
same frequency, at the same rate, counts once, with how many stretches it was heard in. In Spyder, run
`examples/24_hf_radar_analyser.py` cell by cell.

![The list of signals in the synthetic band](hfradar/overview.png)

## What it measures

![One signal: the text panel, one period folded, the paths, and the pulse timing](hfradar/signal.png)

For each signal, from its IQ:

| | how |
|---|---|
| Centre, width, SNR | averaged spectrum: occupied width above the noise, widths 3, 20 and 40 dB down |
| Period | the spectrogram's autocorrelation along time, pinned down on the same peak many periods out, then every period aligned to the fold |
| Continuous or pulsed | the folded spectrogram's rows against the noise outside the band: a continuous sweep fills the period |
| Pulse length | the folded envelope; for swept pulses, the length and start frequency whose chirp compresses best per unit of its own energy |
| Sweep | a robust straight line through the folded spectrogram's ridge, then the rate whose chirp compresses best |
| Waveform | swept pulses (FMOP) or continuous sweep (FMCW) when a chirp compresses it at least twice as well as a plain pulse; otherwise plain or coded pulses, by width times pulse |
| Switched sweeps | a strong line in the envelope's spectrum with a square wave's third harmonic, as ocean radars show; the copies of each path it makes are dropped |
| Rate | each period's strongest matched-filter arrival, and a straight line through them fitted to the most crowded band of arrivals, so the strongest arrival jumping between paths doesn't bias it |
| Paths | the compressed periods lined up on that clock; a spectrum across periods at each delay gives Doppler |

From those numbers it works out what they mean for the radar: the range cell (c/2B), the range up to which echoes
are unambiguous (c/2 × period), the radial speed that shows without folding (a quarter wavelength per period), the
pulse compression, and, if the first two paths are one and two (or two and three) hops off one layer 250 to 350 km
up, the ground range that their delay difference implies.

## The radar list

`ew_toolbox/hfradar/data/radars.json` holds 17 entries from open sources: 29B6 Contayner and its sounder, PLUTO,
JORN, ROTHR, five Chinese types, the Iranian OTHR, CODAR SeaSonde, WERA, SuperDARN and three unidentified types the
IARU Monitoring System lists. Each gives its waveforms, rates and widths, its frequency range, sites where a source
gives coordinates (or describes the place well enough, marked approx), and its sources:

- [IARU Region 1 Monitoring System: radars](https://www.iaru-r1.org/spectrum/monitoring-system/iarums-wiki/radars/)
- the Signal Identification Wiki's pages for
  [29B6](https://www.sigidwiki.com/wiki/29B6_'Kontayner'_OTH_Radar),
  [PLUTO II](https://sigidwiki.com/wiki/PLUTO_II_OTH_Radar),
  [JORN](https://www.sigidwiki.com/wiki/Jindalee_Operational_Radar_Network_(JORN)),
  [ROTHR](https://www.sigidwiki.com/wiki/Relocatable_Over-the-Horizon_Radar_(ROTHR)) and
  [CODAR](https://sigidwiki.com/wiki/CODAR)
- Wikipedia, Radartutorial, Hydro International and a Helzel filing, named in the entries they inform

A signal is named when its waveform matches and its rate is within a part in a thousand of a listed rate and its
width within a quarter of a listed width; "like ...?" when it fits partly (outside the radar's frequency range, say);
otherwise "not in the list". Same rate, pulse and sweep on several frequencies is flagged as probably one system.

**Your own list.** Put a file in the same format at `~/.ew_toolbox/radars.json`, or point `EW_TOOLBOX_RADARS` at a
file or a folder of them, or pass `--radars FILE`. Its entries come first, so they win where both lists describe
one radar.

## Limits

- **Tested on synthetic signals only so far.** The tests use FMOP, FMCW, switched FMCW, plain and coded pulses at
  their published rates and widths, through several paths with their own delay, strength, Doppler and wander, at
  several channel rates. Real recordings will need the detectors tuning.
- Doppler is given against the strongest path: the radar's exact frequency isn't known, so only differences mean
  much.
- With several strong paths a swept pulse's length can read up to about 10 % long.
- Coded pulses get a rate and a pulse length but no paths, since the code isn't known.
- Bursts (JORN, ROTHR, Foghorn) are measured within the stretch they fill; alternating rates within one stretch
  aren't separated yet.

## Where is it

![Where is it: the fix from nine receivers, and the close-up with the 95 % area and the sites in the list](hfradar/where.png)

A radar heard at several receivers that all keep GNSS time can be located from the differences in when its pulses
arrive, the way uhf_satcom's "Where is it?" map does with KiwiSDRs.

1. Each recording is read with its time stamps (a KiwiSDR IQ file carries a GNSS stamp on every block, which also
   gives that receiver's true sample rate).
2. The strongest recording is measured once, and its matched filter is run over every recording, so every receiver
   times the same feature of the same waveform. Each receiver's arrival is a phase within one period, on GNSS time.
3. A grid search over the Earth compares those phases with a skywave delay model: the fewest hops of at most
   3800 km off a layer 300 km up (ground wave under 60 km). The unknown emission time is taken out by a weighted
   circular mean, so only differences matter. The best cell is refined, and the area where the fit is within the 95 %
   bound is shaded.
4. Every site in the radar list is checked: its distance from the fix and whether it fits.

```bash
hf-radar-analyser --where-demo                       # simulated arrivals at nine receivers, saves hf_radar_where.png
hf-radar-analyser --where k_*.wav --receiver Isere=45.2,5.7 --receiver Assen=53.0,6.6 ...
hf-radar-analyser --kiwi-list --freq-khz 6337 --near 52,10        # free public KiwiSDRs with GNSS time
hf-radar-analyser --kiwi host1:8073 --kiwi host2:8073,53.0,6.6,Assen --freq-khz 6337 --rec-seconds 30 --where
```

Receiver positions come from `--receiver NAME=LAT,LON` (matched against the file name), from the `gnss_pos/NAME.txt`
files KiwiSDR's recorder writes, or from `--kiwi HOST:PORT,LAT,LON,NAME`. `--dry-run` with `--kiwi` prints the
recorder command instead of running it. Recording needs KiwiSDR's own Python client; see [sources](sources.md).

**How good is it?** With receivers on several continents the fix lands within about 20 to 110 km in simulation,
even with the real layer 20 km off what the model assumes. Receivers in one region give a long band rather than a
spot (Europe alone: a strip about 2000 square degrees). The skywave model is simple: real paths with tilted layers,
E-layer hops or a long path will put the fix off, and a receiver that took a different mode shows up as one that
doesn't agree. A synthetic run through the whole KiwiSDR file path (six files with their own clocks and starts,
written and read back in KiwiSDR's format) lands 14 km off with the right site inside the area; **real KiwiSDR
recordings haven't been tried yet.**

## Coming next

SpyServer and rtl_tcp sources for wider band searches, and receivers chosen and recorded from the analyser in one
step.
