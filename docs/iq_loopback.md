# IQ front end and cabled SDR loopback

For the first session with real radios, start with [`hardware_day.md`](hardware_day.md): driver checks,
receive-only captures and two-channel coherence come before this loopback.

The `ew_toolbox.iq` package closes the loop from waveform to PDWs:

```text
generic scenario ──► baseband IQ ──► SDR TX ═[cable + ≥30 dB pad]═► SDR RX ──► pulse detector ──► PDWs
                         │                                                                           │
                         └──────────── ground truth ──► alignment (latency, CFO) ◄───────────────────┘
                                                              │
                                                   deinterleave + score
```

Each emitter's `freq_hz` is an **IF offset** from the radio's centre frequency.
The waveform is played cyclically. The receiver captures about 1.3 periods,
and the alignment step finds the unknown TX-to-RX latency and the carrier
offset before scoring. Every run saves:

- the raw capture (`.cf32`, interleaved float32 I/Q, the GNU Radio / SigMF `cf32_le` layout)
- a JSON file with the scenario and radio settings
- the same capture as SigMF (`.sigmf-data` and `.sigmf-meta`, with the scenario in `ew_toolbox:scenario`), which
  `ew-toolbox iq-process --capture <prefix>.sigmf-meta` replays with nothing else
- the detected PDWs (`_pdws.csv`)
- a plot (`.png`)

You can reprocess any saved capture later with `iq-process`.

## Safety and legality: cable only

- **Cable only.** Connect TX to RX with an SMA cable through **at least 30 dB
  of fixed attenuation**, and keep antennas off both radios.
  - Ettus's B2xx manual: never apply more than −15 dBm to any RF input, and
    always use at least 30 dB of attenuation in loopback.
  - With a 30 dB pad, the default gains (UHD TX 50 dB, Pluto TX −30 dB) put
    roughly −50 to −60 dBm at the receiver.
- **Nothing radiates.** The waveforms are generic synthetic pulse trains, and
  `iq-loopback` refuses to transmit until you pass `--i-have-an-attenuator`.
- **Centre frequency.** The default is 2.45 GHz (the 2.4 GHz ISM band), which
  every supported radio can tune, including a stock Pluto (325–3800 MHz).

## Supported radios

| Radio | Driver | Ports | Notes |
|---|---|---|---|
| USRP B205mini-i | UHD (`import uhd`) | TX on `TX/RX`, RX on `RX2` | 70 MHz–6 GHz, USB 3 |
| USRP B206mini-i | UHD **4.9 or newer** | TX on `TX/RX`, RX on `RX2` | 70 MHz–6 GHz, USB 3 |
| ADALM-Pluto | pyadi-iio (`import adi`) + libiio | TX → RX | stock firmware: 325–3800 MHz, 20 MHz bandwidth |
| `sim` | none | — | simulated link for dry runs |

You can transmit and receive on the same radio, or across two radios (for
example `--tx-device pluto --rx-device b205mini`). When transmitting between
two radios, the carrier offset (a few kHz) and the clock offset (a few ppm)
are measured and removed during alignment.

## Windows setup (conda)

Use a separate environment, so UHD and libiio don't disturb `base`:

```powershell
conda create -n ewsdr -c conda-forge python=3.11 "uhd>=4.9" libiio pylibiio pyadi-iio -y
conda activate ewsdr
Set-Location "C:\Users\Jeremy Hong\Documents\ew_toolbox"
python -m pip install -e ".[dev]"
uhd_images_downloader
uhd_find_devices
```

**What you should see:** `uhd_find_devices` lists each B2xx with `type: b200`,
its `product` (B205mini or B206mini) and its `serial`. If no device is found,
install the USB driver that ships with UHD's Windows installer (or use Zadig →
WinUSB), then try again.

**Pluto.**
- Install Analog Devices' PlutoSDR USB drivers so the radio appears at
  `ip:192.168.2.1`.
- Run `iio_info -u ip:192.168.2.1`, or `iio_info -s` to list USB URIs, to check
  it's reachable.

## Running a loopback

Dry run with no hardware:

```powershell
ew-toolbox iq-loopback --tx-device sim --n-emitters 6 --seed 1 --out-prefix dry
```

A single B205mini-i (TX/RX → 30 dB → RX2):

```powershell
ew-toolbox iq-loopback --tx-device b205mini --i-have-an-attenuator --n-emitters 6 --seed 1 --out-prefix b205_loop
```

The Pluto on its own (TX → 30 dB → RX):

```powershell
ew-toolbox iq-loopback --tx-device pluto --i-have-an-attenuator --n-emitters 6 --seed 1 --out-prefix pluto_loop
```

Pluto transmitting into a B206mini-i. With more than one B2xx attached, name
the receiver by serial (from `uhd_find_devices`). Replace `YOUR_SERIAL` with
the real one:

```powershell
ew-toolbox iq-loopback --tx-device pluto --rx-device b206mini --rx-uhd-args "serial=YOUR_SERIAL" --i-have-an-attenuator --n-emitters 6 --seed 1 --out-prefix pluto_to_b206
```

The report looks like this (figures from the simulated link):

```text
Capture: noise floor -44.9 dBFS, peak -9.0 dBFS
Detection: 2435 pulses, Pd 93.2% of 2552 expected, 2.3% unmatched
Accuracy (median): TOA 3 ns, freq 4.8 kHz, PW 1.0%; latency offset 86299.9 us, CFO +3.02 kHz
Deinterleave (sdif): 8 clusters; recovery 1.00 (8/8), pulse accuracy 0.989, ARI 0.986, false clusters 0, PRI error 1.80e-03
```

**Field meanings.**

- **Pd**: unique transmitted pulses that were detected.
- **Unmatched**: detections with no transmitted counterpart. These are mostly
  overlapping pulses merged into one.
- **TOA accuracy**: measured against the best-fit latency, so a constant
  pipeline delay doesn't count as error.

**Setting levels.** Aim for a peak around −10 to −20 dBFS and at least 30 dB
between the noise floor and the peak.

- The report warns about clipping (peak above −1 dBFS) or low dynamic range.
- Adjust with `--tx-gain` and `--rx-gain`.
- On the Pluto, `--tx-gain` is an attenuation (≤ 0).

**Sample rate.**
- **B2xx.** The default 20 MS/s needs USB 3. On USB 2, use `--fs 10e6`, and
  watch for overflow warnings.
- **Pluto.** Each capture is a single buffer, so 20 MS/s normally works. If
  you see gaps (low Pd with good SNR), drop to `--fs 10e6`.
- **Low rates fit fewer emitters.** IF slots are spaced about 1.2 MHz apart
  and kept away from DC, so 20 MS/s fits about 11 emitters. `iq-sim` and
  `iq-loopback` say so if you ask for too many.

## Other commands

```powershell
ew-toolbox iq-sim --n-emitters 8 --seed 4 --snr-db 45 --out-prefix sim
ew-toolbox iq-process --capture b205_loop.cf32 --meta b205_loop.json --method cdif
ew-toolbox iq-waveform --n-emitters 6 --seed 1 --out-prefix wave
```

- `iq-sim` runs the same chain through a simulated link with noise, latency and CFO.
- `iq-process` reprocesses a saved capture with a different method or detector threshold.
- `iq-waveform` exports the transmit waveform and its truth table for other tools. For
  example, play `wave.cf32` from GNU Radio's File Source, or feed it to gr-pdw.

## Simulated performance

These results come from the simulated link: 10 random scenes per row, 20 MS/s,
0.1 s cyclic waveform, 45 dB full-scale SNR, 3 kHz CFO, SDIF with density
presort. Reproduce them with `iq-sim --seed 1..10`.

| Emitters | Pd: mean (range) | Median TOA error | Emitter recovery | Pulse accuracy |
|---|---|---|---|---|
| 4 | 0.95 (0.86–0.99) | 2.0 ns | 1.00 | 0.995 |
| 6 | 0.93 (0.89–0.97) | 2.3 ns | 1.00 | 0.988 |
| 8 | 0.86 (0.78–0.94) | 2.9 ns | 1.00 | 0.986 |
| 10 | 0.88 (0.76–0.97) | 2.6 ns | 1.00 | 0.985 |

**Why pulses are lost.** The lost pulses are overlaps. Two pulses at different
IFs that overlap in time come out as one merged pulse, the same pulse-on-pulse
loss a single wideband ESM channel has. The channelized detector described
[below](#channelized-detection-channelizedpy) recovers most of them.

**TOA error caveat.** The simulated TOA error is measured against the best-fit
latency, with no clock drift and an ideal channel. Expect real hardware to show
more: filter group delay varies across the band, and separate TX and RX radios
drift by a few ppm.

## Channelized detection (`channelized.py`)

```bash
ew-toolbox iq-sim --n-emitters 8 --seed 1                 # one wideband channel: Pd 85.6 %
ew-toolbox iq-sim --n-emitters 8 --seed 1 --channels 8    # channelized: Pd 97.0 %
ew-toolbox iq-channelize-demo --out channelized.png       # the comparison below, about 2 minutes
```

![Channelized detection](iq/channelized.png)

A channelized receiver splits the band into narrower channels before it looks
for pulses. Two pulses on different carriers land in different channels, so
each is measured on its own. `--channels 8` selects it on `iq-sim`,
`iq-loopback` and `iq-process`.

1. **Channelize.** At 20 MS/s, eight channels 2.5 MHz apart, each sampled at
   5 MS/s. They come from the overlap-save channelizer the search receiver
   uses (`search/channel.py`). Neighbouring passbands overlap a little, so a
   pulse on a boundary is seen whole by both.
2. **Detect in every channel** with the same detector as before. A channel
   holds about 8 dB less noise than the full band, so its threshold is set
   3 dB higher and still reaches weaker pulses.
3. **Arbitrate.** A pulse does not stay in its own channel. In the dense scene
   above there are 11,356 detections across the channels for 1,706 true
   pulses. Three kinds of copies are removed, strongest detection first:
   - **The neighbour's copy.** The channel next door sees the same pulse at
     the same time: whole if the pulse sits on the boundary, attenuated
     through the filter's edge, or in part if the pulse is short and so wider
     in frequency than a channel. A copy with the same start and end is merged
     into the stronger detection. The frequency is power-weighted, and the
     powers add only when each channel holds a different part of the spectrum.
   - **Same frequency.** A weaker detection inside a stronger one at the same
     measured frequency is the same pulse.
   - **Edge transients ("rabbit ears").** A pulse's sharp edges put a short
     spike into every other channel, 10 dB or more below the pulse. A weaker
     detection that starts or ends at a stronger pulse's edge is dropped, and
     so is any spike under 0.8 µs inside a pulse 10 dB stronger.

Ten random scenes per row, 45 dB full-scale SNR (`iq-channelize-demo`):

| Emitters | Pulses that overlap another | Wideband: Pd | unmatched | ARI | Channelized: Pd | unmatched | ARI |
|---|---|---|---|---|---|---|---|
| 4 | 5.7 % | 95.1 % | 1.9 % | 0.988 | 98.0 % | 3.7 % | 0.983 |
| 8 | 15.3 % | 86.4 % | 5.4 % | 0.982 | 98.1 % | 3.7 % | 0.983 |
| 11 | 20.4 % | 81.8 % | 7.3 % | 0.971 | 96.7 % | 6.0 % | 0.980 |

- **Detection improves most where the band is busiest**: from 82 % to 97 % of
  pulses with 11 emitters.
- **The deinterleaving score barely moves** (ARI within 0.01 either way). SDIF
  with presorting already tolerated the missing pulses in these scenes. The
  gain is in the pulses themselves, which matters for anything that needs
  every pulse, such as pulse-to-pulse TDOA or scan analysis.
- **On a quiet band it is not worth it.** With four emitters the channelized
  detector reports more spurious pulses (3.7 % against 1.9 %).
- **At lower SNR the balance shifts further.** At 30 dB (`--snr-db 30`) the
  edge transients sink toward the noise: detection is 97 to 98 % with 1.2 to
  2.2 % unmatched, against 82 to 95 % with 2.0 to 7.6 % for the wideband
  detector.

**What it costs.**
- **Precision.** A 2.5 MHz channel responds in about 0.4 µs. On the scene in
  the commands above, median errors go from 3 ns to 13 ns in TOA, 0.9 % to
  2.7 % in pulse width and 5 kHz to 13 kHz in frequency.
- **Speed.** About ten times slower: 0.8 s for 50 ms of IQ, against 0.08 s.
- **Emitters closer together than a channel is wide still merge** when their
  pulses overlap. One of the four-emitter scenes has two such emitters and
  19 % spurious detections.
- **Simultaneous-signal dynamic range.** A short pulse more than 10 dB weaker
  than a pulse it overlaps is taken for an edge transient and dropped.
- **Simulated link only.** It has not been run on a radio capture. The
  receiver's DC offset is removed as one constant for the whole capture.

A third detector, a model of the multiplier-free monobit receiver, is described
in [`monobit.md`](monobit.md) with a comparison of all three on dense scenes.
`run_pipeline(..., monobit=MonobitConfig.preset("monobit"))` selects it.

## How the detector works (`detect.py`)

1. **DC block:** remove AD936x LO leakage and DC offset with a 20 µs moving average.
2. **Power envelope:** instantaneous power smoothed over 0.2 µs.
3. **Noise floor:** the 10th percentile of the envelope, scaled to the mean
   noise power using a Monte-Carlo calibration for the smoothing length.
   Unlike a median, this stays valid when pulses occupy most of the record.
4. **Thresholding:** detect 10 dB above the floor, release 3 dB below that,
   and bridge gaps under 0.2 µs.
5. **Pulse measurements:**
   - TOA and PW at the −6 dB (half-voltage) points, with sub-sample interpolation
   - carrier frequency from the mean phase increment over the pulse's centre 60 %
   - amplitude in dBFS
