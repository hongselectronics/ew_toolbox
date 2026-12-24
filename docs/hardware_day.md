# Hardware day: bringing up the radios

A step-by-step plan for the first session with real radios: a USRP B205mini-i or B206mini-i, a B210, an
ADALM-Pluto, and receivers the toolbox reads recordings from (a KrakenSDR, a Signal Hound BB60, a Tektronix
RSA306B). Each step says what to run, what you should see, and what to do if you don't. Work through them in
order: each one checks something the next one relies on.

All commands are for Windows PowerShell in the conda environment the toolbox is installed in, run from the
repository folder:

```powershell
Set-Location "C:\Users\Jeremy Hong\Documents\ew_toolbox"
```

**Safety.** Steps 1 to 6 only receive: an antenna is fine, but keep the input below -15 dBm (the B2xx and Pluto
limit). Step 7 transmits, and only into a cable through at least 30 dB of fixed attenuation, with no antenna on
anything. The loopback command refuses to transmit until you confirm that.

## 0. Rehearse with no radio attached

The stand-in drivers run every code path the toolbox uses (the same calls to UHD and pyadi-iio, the same buffers)
and answer like a B210 and a Pluto. If something fails here, it is the toolbox or the Python install, not the radio.

```powershell
ew-toolbox hw-check --dry-run
ew-toolbox iq-capture --device b210 --channels 2 --dry-run --out rehearsal
```

Expect: `all good` from the first, then two channels at about -20 dBFS, `channels coherent to 1.000`, and
`rehearsal.sigmf-data`, `.sigmf-meta` and `.png` written. Delete the rehearsal files afterwards.

## 1. Install the drivers

```powershell
conda install -c conda-forge "uhd>=4.9" libiio pylibiio pyadi-iio
uhd_images_downloader
```

The B206mini-i needs UHD 4.9 or newer. `uhd_images_downloader` fetches the FPGA images the B2xx loads at start-up.
On Windows also install the USB drivers: Ettus's UHD Windows driver package (WinUSB) for the B2xx, and Analog
Devices' PlutoSDR-M2k drivers for the Pluto.

## 2. What is installed, and what is plugged in

Plug in one radio at a time: the USRPs into a USB 3 port (blue), the Pluto by its data port (not PWR).

```powershell
ew-toolbox hw-check
```

| line | expect | if not |
| --- | --- | --- |
| `UHD Python API` | `[ok]` with version 4.9 or later | the `fix:` line under it says what to install |
| `UHD FPGA images` | a count of B2xx files | run `uhd_images_downloader` |
| `USRP found` | `product B205mini` (or B206mini, B210) and its serial | USB 3 port, wait for the LED, Windows driver; `uhd_find_devices` should list it too |
| `pyadi-iio / libiio` | `[ok]` with versions | install line in `fix:` |
| `Pluto found` | `usb:...` with "PlutoSDR (ADALM-PLUTO)" | data port, LED blinking; it also answers at `ip:192.168.2.1` |
| `SigMF write and read` | `[ok]` | report it as a bug |

Write down each USRP's serial: with more than one plugged in, pass `--uhd-args "serial=<serial>"` to pick one.

## 3. Listen for a moment

```powershell
ew-toolbox hw-check --probe
```

Each radio found is opened and listens for 10 ms at 915 MHz. Expect one `listen` line per radio with a level in
dBFS (with an antenna, roughly -60 to -30), DC well below the level, `0.00 % clipped` and `0 overflows`. A B210
shows two levels. A `[!!]` here with an exception means the driver sees the radio but cannot stream from it: run
the vendor's own `uhd_usrp_probe` or `iio_info -u <uri>` to see the driver's message.

## 4. First light: receive a known signal

Pick a signal you know the frequency of, so that the capture checks the tuning as well as the samples.

**USRP B205mini-i / B206mini-i** (70 MHz to 6 GHz). An FM broadcast station is strong and easy:

```powershell
ew-toolbox iq-capture --device b205mini --fc 98.0e6 --fs 2e6 --gain 30 --out fm_b205
```

Expect the stations within 1 MHz of 98 MHz in `strongest lines`, each within about 1 kHz of its published
frequency (a 2 ppm reference is 200 Hz at 98 MHz). Open `fm_b205.png` to see them.

**ADALM-Pluto** (325 MHz to 3.8 GHz as shipped, so no FM). Use something local in the UHF: a 433.92 MHz key fob
pressed during the capture, or a known repeater output:

```powershell
ew-toolbox iq-capture --device pluto --fc 433.92e6 --fs 2e6 --gain 40 --seconds 2 --out ism_pluto
```

The Pluto's reference is looser (tens of ppm on many units): a line 10 kHz or so off the published frequency is normal. Note the
offset: it is this Pluto's frequency error, worth knowing for everything after.

| symptom | fix |
| --- | --- |
| `WARNING: clipping` | lower `--gain` by 10 dB and repeat |
| `note: very low level` | raise `--gain`; check the antenna is on the port the command uses (`RX2` on a USRP) |
| the expected line is missing | check `--fc` is in hertz (98.0e6, not 98) and the antenna suits the band |
| `overflows` | the computer is not keeping up: lower `--fs`, close other programs, use USB 3 |

## 5. How fast it can go

Raise the rate in steps and watch the overflow count:

```powershell
ew-toolbox iq-capture --device b205mini --fc 2.45e9 --fs 10e6 --seconds 1 --out rate10
ew-toolbox iq-capture --device b205mini --fc 2.45e9 --fs 20e6 --seconds 1 --out rate20
ew-toolbox iq-capture --device b205mini --fc 2.45e9 --fs 40e6 --seconds 1 --out rate40
```

On USB 3 a B205mini-i should stream 20 MS/s or more with no overflows; on USB 2 expect trouble above about 8 MS/s.
The pulse work in `iq-loopback` uses 20 MS/s by default, so this is the rate that matters. At 2.45 GHz Wi-Fi bursts
should appear in the spectrum. The files are large at these rates (160 MB a second at 40 MS/s in ci16); delete them
once the overflow count is noted.

## 6. Two coherent channels on the B210

Feed both receive ports (`RX2` on side A, both channels) from one source through a two-way splitter, so they see
the same signal. A signal generator is best; the Pluto transmitting through 30 dB of attenuation into the splitter
also works (step 7's safety rules apply).

```powershell
ew-toolbox iq-capture --device b210 --channels 2 --fc 915e6 --fs 2e6 --gain 30 --out b210_split
```

Expect `channels coherent to` above 0.99 and a phase difference that stays the same if you capture again without
retuning. Retune (capture at another `--fc`, then back) and the phase will change: the B210's local oscillator
sets a new offset at each tune. That is why direction finding calibrates on a source at a known bearing first.

Then with two antennas spaced half a wavelength apart (16.4 cm at 915 MHz) on a line:

```powershell
ew-toolbox iq-capture --device b210 --channels 2 --fc 915e6 --out cal
ew-toolbox iq-capture --device b210 --channels 2 --fc 915e6 --out target
ew-toolbox df-file --file target.sigmf-meta --array line --elements 2 --cal-file cal.sigmf-meta --cal-az-deg 0
```

Record `cal` with the source broadside (straight ahead) without retuning between the two captures. A two-element
line cannot tell front from back: a source at 30 degrees and one at 150 look the same.

## 7. Cabled loopback: the pulse pipeline end to end

Transmit into a cable only: TX, then at least 30 dB of fixed attenuation, then RX. No antennas attached anywhere.

```powershell
ew-toolbox iq-loopback --tx-device b205mini --rx-device pluto --i-have-an-attenuator --out-prefix lb1
```

Expect `recovery 1.00`, detection of more than 90 % of the expected pulses, and a median time-of-arrival error
under 100 ns: the same thresholds the stand-in-driver tests use. The CFO it reports is the two radios' frequency
error against each other. The run is saved as SigMF too, so it can be replayed:

```powershell
ew-toolbox iq-process --capture lb1.sigmf-meta
```

Swap the roles (`--tx-device pluto --rx-device b205mini`) and try the same radio on both ends (`--tx-device b205mini`
alone). If detection is poor, look at `lb1.png`: no pulses at all usually means the attenuation plus gains leave
the signal under the noise (raise `--rx-gain`); flat-topped pulses mean clipping (lower `--tx-gain`).

## 8. The KrakenSDR

The toolbox does not drive the KrakenSDR; its own DAQ software does, and the toolbox reads what it records. Record a
transmitter at a known bearing for calibration and the one you want, then:

```powershell
ew-toolbox df-file --file kraken_target.sigmf-meta --array circle --elements 5 --cal-file kraken_cal.sigmf-meta --cal-az-deg 0
```

If it records one raw 8-bit file per channel instead, give them with `--rtl ch0.bin ch1.bin ch2.bin ch3.bin ch4.bin`
and the frequency with `--freq-mhz`. Check which channel is which and which way round they go (`--first-az-deg`,
`--counterclockwise`).

## 9. The BB60 and RSA306B

The toolbox reads their recordings rather than driving them. Export IQ from Spike (Signal Hound) or SignalVu-PC
(Tektronix) as raw interleaved 16-bit or 32-bit float samples, or as WAV, then check the toolbox reads it:

```powershell
ew-toolbox iq-info export.bin --fmt ci16_le --fs 40e6
```

Give `--fmt` (a SigMF type name: `ci16_le`, `cf32_le`, ...) and `--fs` for raw files, since they carry neither. A
mean power far below what the program showed usually means the wrong `--fmt`.

## Results

Fill this in as you go; it is the record of what works.

| step | radio | result | notes (serial, frequency error, max clean rate, ...) |
| --- | --- | --- | --- |
| 2 | B205mini-i | | |
| 2 | B206mini-i | | |
| 2 | B210 | | |
| 2 | Pluto | | |
| 4 | B205mini-i | | |
| 4 | Pluto | | |
| 5 | B205mini-i | | |
| 6 | B210 | | |
| 7 | B205mini-i to Pluto | | |
| 7 | Pluto to B205mini-i | | |
| 8 | KrakenSDR | | |
| 9 | BB60 / RSA306B | | |
