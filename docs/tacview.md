# Tacview: scenes in 3-D, from a file or live

[Tacview](https://www.tacview.net) is a flight-recording viewer. Its recording format (ACMI 2.2)
is public plain text, and so is its real-time protocol, so the toolbox writes both itself with
nothing but the standard library. `ew_toolbox/tacview/` holds the writer, a live host and
recordings of the toolbox's own scenes.

Tacview shows objects: platforms, emitters, beams, lock lines, labels and messages on a
timeline. It does not show plots, so coverage maps, spectra and ellipses' statistics stay with
Matplotlib.

## Recordings

Every command below writes its usual figure and, with `--acmi`, a recording:

```bash
ew-toolbox geo-fdoa --acmi tdoa_fdoa.acmi      # two aircraft fly; the fix tightens with every snapshot
ew-toolbox geo-tdoa --acmi tdoa.acmi           # four ground receivers, the emitter, the fix and its ellipse
ew-toolbox geo-aoa --acmi aoa.acmi             # three sites, each bearing drawn as a beam two sigma wide
ew-toolbox scan-locate --acmi scan.acmi        # rotating radars sweep their beams past the receivers
ew-toolbox hf-track --acmi track.acmi          # an aircraft through skywave coverage, look by look
ew-toolbox ops-mission --acmi mission.acmi    # a strike package against an air defence network, on an invented coast
ew-toolbox engage-demo --acmi engage.acmi      # an aircraft with a jammer against search-and-track radars
```

Open the file in Tacview (File > Open). Three samples are in `docs/tacview/`:
[`tdoa_fdoa.acmi`](tacview/tdoa_fdoa.acmi), [`scan_timing.acmi`](tacview/scan_timing.acmi) and
[`engage.acmi`](tacview/engage.acmi).

How things are drawn:

| In the scene | In Tacview |
|---|---|
| aircraft | `Air+FixedWing`, with heading |
| ground site, radar, emitter | `Ground+Static+Building` |
| a fix | a waypoint, labelled with its 95 % ellipse and miss distance |
| its 95 % ellipse | a ring of 24 waypoints chained by their `Next` property |
| a bearing, or a radar's beam | the site's radar beam (`RadarAzimuth`, `RadarRange`, the two beamwidths) |
| a radar tracking the aircraft | `LockedTarget` on the radar |
| what happens when | short messages on the timeline (Tacview puts the object's name and label in front) |

Sensors are blue, emitters and radars red, fixes orange. The geolocation, scan and engagement
scenes sit in the toolbox's generic high-desert test area. The HF track is placed in mid-ocean
(40 N, 30 W), away from any real site.

## Live

Tacview Advanced and higher can take the same text over TCP as it is produced. The toolbox is
the host and Tacview connects to it:

```bash
ew-toolbox tacview-stream engage.acmi --speed 20
```

```
Waiting for Tacview on 127.0.0.1:42674 (Recording > Real-Time Telemetry). Ctrl+C stops.
```

Then in Tacview: Recording > Real-Time Telemetry, address `127.0.0.1`, port `42674`, Connect.
The recording plays at its own pace times `--speed` and the host stops after the last frame.
`--repeat 3` serves three connections in turn.

The host listens on this computer only. `--host 0.0.0.0` opens it to the network; it does not
check a password, so do that only on a network you trust.

The handshake, from the published protocol: the host sends `XtraLib.Stream.0`,
`Tacview.RealTimeTelemetry.0` and its name, each ended by a line feed, then a zero byte. Tacview
answers with the same two lines, its user name and a password hash, ended by a zero byte. After
that the host sends ACMI text, frame by frame.

## From your own code

```python
from ew_toolbox.tacview import Recording, serve

rec = Recording("Two aircraft", ref_lat=35, ref_lon=-107)
ac = rec.put(rec.new_id(), 35.2, -106.9, 9000.0, heading=90.0, Type="Air+FixedWing", Name="Receiver")
for t in range(1, 60):
    rec.at(t)
    rec.put(ac, 35.2, -106.9 + 0.0024 * t, 9000.0, heading=90.0)
rec.message("Half way", ac)
rec.save("flight.acmi")            # or: serve(rec, speed=5)
```

`read_acmi()` parses a recording back into objects, tracks and events. The tests use it to check
every recording against the scene it came from.

## What is and is not checked

The text is checked against the published format (header, reference offsets, hexadecimal ids,
field order, escaping, one coordinate form per object) and the host against the published
handshake, with a stand-in client. The two samples were also opened in Tacview 1.9.6: the
aircraft, their labels, the rotating beams, the timeline messages and the ellipse (waypoints
joined by lines) all draw as described above.

References: Tacview technical documentation, "ACMI Telemetry File Format" (2.2) and "Real-Time
Telemetry Public Protocol".
