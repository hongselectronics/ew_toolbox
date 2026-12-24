# Your own recordings

The estimators take complex NumPy arrays. `ew_toolbox.recordings` turns what a receiver saved into one, with the
sample rate and centre frequency when the file says them, and two commands run the toolbox on recordings:
`df-file` for bearings from a coherent multichannel capture (a KrakenSDR's five channels, a B210's two), and
`modclass-file` for naming a digital signal's modulation. Nothing here talks to a radio; record with the radio's
own software, then point the toolbox at the file.

## Formats

| File | What it is | Notes |
| --- | --- | --- |
| `name.sigmf-meta` + `name.sigmf-data` | [SigMF](https://github.com/sigmf/SigMF), the open recording standard | sample rate, centre frequency and channel count come from the metadata; `cf32_le`, `cf64_le`, `ci32_le`, `ci16_le`, `ci8`, `cu8` (and `_be` forms) |
| `.cfile`, `.fc32`, `.cf32` | complex float32 | GNU Radio's file sink |
| `.cs16`, `.sc16` | interleaved int16 | UHD's `rx_samples_to_file` default ("short") |
| `.cs8` | interleaved int8 | HackRF |
| `.cu8` | interleaved uint8 centred on 127.5 | RTL-SDR (`rtl_sdr`) |
| `.wav` | two-channel 16-bit PCM, I left and Q right | baseband IQ as SDR# and similar programs record it |
| one raw file per channel | RTL-SDR uint8, all starting together | `df-file --rtl ch0.bin ch1.bin ...` |

Raw files say nothing about themselves: give the sample rate (`--fs`), the centre frequency (`--freq-mhz`)
and, for several channels interleaved sample by sample, `--channels`. Another format name can be forced with
`--fmt` (any SigMF datatype name). Integer samples are scaled to about +-1.

```python
from ew_toolbox import recordings

rec = recordings.read("capture.sigmf-meta")         # or .cs16 with channels=, fmt=, sample_rate=
print(rec.describe())
x = rec.x                                           # (channels, samples), complex64
recordings.write_sigmf("sim", x, rec.sample_rate, rec.center_freq, "ci16_le")
```

```bash
ew-toolbox iq-info capture.sigmf-meta
ew-toolbox iq-info capture.cs16 --channels 2 --fs 2e6
```

## Bearings from a recording

```bash
ew-toolbox df-file --file kraken.sigmf-meta --sources 2           # frequency from the file
ew-toolbox df-file --file b210.cs16 --channels 2 --array line --elements 2 --freq-mhz 915
ew-toolbox df-file --rtl ch0.bin ch1.bin ch2.bin ch3.bin ch4.bin --freq-mhz 446 --cal-npy cal.npy --cal-az-deg 0
```

The array description (`--array`, `--elements`, `--radius-m`, `--first-az-deg`, `--counterclockwise`) has to
match how the antennas stood and which channel was which; calibrate with a recording of a source at a known
bearing (`--cal-npy`, `--cal-az-deg`), as [`df.md`](df.md) explains. Channel phase differences are the
recording's business: most coherent receivers need that calibration every time they start.

## Naming a modulation from a recording

`modclass-file` knows nothing about the signal but its sample rate (`ew_toolbox.modclass.blind`):

1. the carrier from the centre of the occupied band;
2. the symbol rate from the line a pulse-shaped signal's envelope has at that rate;
3. resampling to 8 samples a symbol, a root-raised-cosine matched filter (roll-off 0.35 unless `--rolloff`),
   and the sampling phase with the most symbol power;
4. the noise power from the spectrum's floor outside the occupied band (so leave some band either side);
5. the residual carrier taken out of the symbols, and the cumulant classifier of [`modclass.md`](modclass.md).

```bash
ew-toolbox modclass-file burst.sigmf-meta
ew-toolbox modclass-file burst.cs16 --fs 1e6 --start 200000 --samples 40000
```

It prints the carrier offset, the symbol rate, Es/N0, the cumulants and the name, and saves the recovered
constellation. On test bursts of all six constellations at 4.4 samples a symbol, 0.012 cycles a sample off
carrier and 15 dB Es/N0, it reads the rate to 0.2 %, Es/N0 to a dB and names each one right (the tests).

Limits: one signal in the band, a single-carrier linear modulation (not OFDM, FSK or analogue), the burst
already cut out of the recording (`--start`, `--samples`), and enough excess bandwidth (a roll-off of about
0.2 or more) for the symbol-rate line to show.

## Recording from a radio

`ew-toolbox iq-capture` records straight to SigMF from a USRP or Pluto, without transmitting. It writes the
receiver (`core:hw`), the start time (`core:datetime`), the frequency, and the gain (`ew_toolbox:gain_db`). A
B210 recording with `--channels 2` interleaves both channels and can go straight to `df-file`, which also takes a
SigMF calibration recording with `--cal-file`. See [`hardware_day.md`](hardware_day.md).

## Trying it before the hardware

`iq-make` writes SigMF test recordings the toolbox can read back, and that other tools (SDR++, GNU Radio,
inspectrum, the SigMF Python package) can open:

```bash
ew-toolbox iq-make --signal 16QAM --sps 5.3 --esn0-db 15 --out burst     # then: modclass-file burst.sigmf-meta
ew-toolbox iq-make --kind df --az-deg 95 140 --out kraken                # then: df-file --file kraken.sigmf-meta --sources 2
```
