# Sources: receivers and archives on the internet

`ew_toolbox/sources/` turns receivers and data archives you can reach over the internet into inputs the tools can
use:

- **KiwiSDR**: hundreds of public HF receivers (0 to 30 MHz) worldwide, many with GNSS time, which is what lets
  several of them time the same signal (see "Where is it" in the [HF radar analyser](hfradar.md));
- **Sentinel-1**: every radar image the European satellites take, read from a free cloud archive, for finding
  interference emitters (see [SAR](sar.md)).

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

## What has and hasn't been tried

- Tested: the file reader and writer (round trip, true rate, stale stamps), the timing fit, receiver choice, the
  recorder command, and the whole path from KiwiSDR-format files to a location, on synthetic signals.
- Sentinel-1: tested on files written in the archive's layout (tiled, compressed, overviews, ground control points)
  and served over HTTP by byte range, and on catalogue records shaped like the archive's. **Not yet run against the
  live archive.**
- **Not yet tried against real KiwiSDRs:** the public list's page format (read from comment fields such as
  `<!-- gps=(45.2, 5.7) -->`, which may change), and several of the recorder's flags (`--kiwi-wav`, `--tlimit`,
  `--station`, `--dir`, the filter cut-offs). Check them with `--dry-run` against `kiwirecorder.py --help` before a
  first real recording.

## Coming next

SpyServer and rtl_tcp (wider bands from Airspy and RTL-SDR servers), and an `ew-toolbox` command to list and record
from internet receivers for any of the tools.
