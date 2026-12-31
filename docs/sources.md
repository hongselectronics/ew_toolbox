# Sources: receivers and archives on the internet

`ew_toolbox/sources/` turns receivers and data archives you can reach over the internet into inputs the tools can
use:

- **KiwiSDR**: hundreds of public HF receivers (0 to 30 MHz) worldwide, many with GNSS time, which is what lets
  several of them time the same signal (see "Where is it" in the [HF radar analyser](hfradar.md));
- **Sentinel-1**: every radar image the European satellites take, read from a free cloud archive, for finding
  interference emitters (see [SAR](sar.md));
- **SpyServer**: Airspy's public directory of about 220 Airspy and RTL-SDR servers, which send IQ of up to several
  megahertz of band, read with our own client; their IQ feeds the [band buffer](band_buffer.md) and the
  [signal identifier](signal_id.md).

A receiver gives back a `Capture`: complex samples, the nominal and measured sample rate, the tuning, the receiver
(name, position, whether it keeps GNSS time) and, when it has them, the time of every block.
`capture.write_sigmf(path)` saves it as SigMF with the receiver's position and the GNSS timing in the metadata. An
archive image comes back as the SAR tools' `Product`: the image and its latitude/longitude grid.

## KiwiSDR

```python
from ew_toolbox.sources import kiwi

rx = kiwi.fetch_public_list()                      # kiwisdr.com/public, cached for an hour
pick = kiwi.choose(rx, 6.337e6, n=6, near=(52, 10))  # free, covering 6.337 MHz, with GNSS time, spread out
caps = kiwi.record(pick, 6.337e6, seconds=30, outdir="kiwi")   # runs KiwiSDR's own recorder
cap = kiwi.read_kiwi_wav("kiwi/20261225T120000Z_6337000_iq.wav")
print(cap.fs, cap.fs_measured, cap.t0_s, cap.timing_rms_s)
```

**Recording uses KiwiSDR's own client.** This package doesn't speak the KiwiSDR protocol; it runs
`kiwirecorder.py` from [kiwiclient](https://github.com/jks-prv/kiwiclient), which you download yourself, and reads
the files it writes. Point `EW_TOOLBOX_KIWICLIENT` (or `kiwiclient=`, or `--kiwiclient` on the command line) at the
folder that holds `kiwirecorder.py`. `kiwi.record(..., dry_run=True)` returns the command without running it.

**The file format.** With IQ mode and `--kiwi-wav`, each block of samples is a `data` chunk (16-bit I and Q,
interleaved, little-endian) with a 10-byte `kiwi` chunk in front: a flag, a pad byte, then the GNSS seconds of the
week and nanoseconds of the block's first sample. `read_kiwi_wav` fits a straight line through those stamps, which
gives the receiver's true sample rate (each KiwiSDR runs off its own oscillator, a few parts per million off) and the
time of every sample. Stamps that don't fit, such as a stale fix, are dropped from the fit.

**Be a good guest.** Public KiwiSDRs have a few listener slots each and are run by volunteers. `record` refuses
more than two minutes unless you raise `max_seconds`, names itself `ew_toolbox`, and won't use a receiver the list
shows as full; `choose` picks free ones. Some receivers ask for a password or limit time per listener.

## Sentinel-1 radar images

`ew_toolbox/sources/sentinel1.py` searches Microsoft's Planetary Computer for Sentinel-1 ground-range images and reads
them straight from the archive, with no account: the image files are cloud-optimised GeoTIFFs, so only the reduced
copy inside each file is fetched, by byte range. A short-lived access token comes from the archive's anonymous
token service. Used by `ew-toolbox sar-rfi-scan` to find interference emitters (see [SAR](sar.md)).

```python
from ew_toolbox.sources import sentinel1 as s1

scenes = s1.search(s1.area(at=(54.7, 20.5), radius_km=150), "2026-12-01", "2026-12-25")
pick = s1.choose(scenes, 12)                        # newest first, ascending and descending in turn
product, note = s1.read_scene(pick[0], "vv", 16)    # power image at 1/16, with its geolocation grid
```

Geolocation comes from the image's ground control points; an image without them falls back to its catalogue
footprint's corners, and the note says so. The data is free under Copernicus's terms; reads are cached in
`~/.ew_toolbox/sentinel1`.

## SpyServer

```bash
ew-toolbox spyserver --list --freq-mhz 7.1 --near 39.8,-84.1     # servers that can give 7.1 MHz, nearest first
ew-toolbox spyserver --host 192.0.2.10 --freq-mhz 7.1 --rate-khz 250 --seconds 10 --out forty
ew-toolbox spyserver --demo                                       # a local server, streamed into the band buffer
```

`ew_toolbox/sources/spyserver.py` reads Airspy's public directory (`https://airspy.com/directory/status.json`,
cached for an hour under `~/.ew_toolbox`), with each server's position, radio, frequency range, maximum IQ rate, users
and whether guests may tune it. `choose` keeps servers that have a free slot and can give the frequency: in range,
and either tunable or already tuned within half their bandwidth. `--host` and `--port` take an address from that
list (the example's 192.0.2.10 is a documentation address: use a real one from `--list`).

`SpyServerClient` speaks the SpyServer protocol, written from its description; no code is taken from another
client:

- It says hello as `ew_toolbox` and reads the radio's description and the server's state.
- It asks for IQ only, 16-bit (8-bit where the server forces it), at a frequency and the largest decimation-stage
  rate under what you ask for.
- It streams blocks with the samples lost in transit counted from sequence numbers, and records a `Capture` with
  lost stretches filled with zeros so times stay right.
- It never retunes a server that doesn't let guests tune, and refuses recordings over 60 s.

`stream()` yields the (block, lost) pairs that `BandBuffer.feed` takes, so a server can fill the band buffer live.

`--demo` runs `FakeSpyServer`, a local server speaking the same protocol, playing a simulated band with one message in
97 dropped. The client streams 20 s of it into the band buffer, and auto detect and the identifier box and name
the signals.

## What has and hasn't been tried

- Tested: the file reader and writer (round trip, true rate, stale stamps), the timing fit, receiver choice, the
  recorder command, and the whole path from KiwiSDR-format files to a location, on synthetic signals.
- Sentinel-1: tested on files written in the archive's layout (tiled, compressed, overviews, ground control points)
  and served over HTTP by byte range, and on catalogue records shaped like the archive's. **Not yet run against the
  live archive.**
- SpyServer: the client is tested against the local server (handshake, settings, all four IQ formats, lost
  messages, a server that can't be retuned, the time cap), and the directory reader on a file shaped like the live
  one. **Not yet run against a real server**: the sandbox it was written in can't reach the internet.
- **Not yet tried against real KiwiSDRs:** the public list's page format (read from comment fields such as
  `<!-- gps=(45.2, 5.7) -->`, which may change), and several of the recorder's flags (`--kiwi-wav`, `--tlimit`,
  `--station`, `--dir`, the filter cut-offs). Check them with `--dry-run` against `kiwirecorder.py --help` before a
  first real recording.

## Coming next

rtl_tcp servers, and the band buffer fed live from a SpyServer for longer than one recording.
