# Satellite links: budget, rain, a jammer on the uplink, and finding it

`ew_toolbox/satcom/` works a generic Ku-band link through a transparent ("bent-pipe")
transponder, then asks what a jammer on the uplink does to it and where that jammer is.

## The link, rain and jamming

```bash
ew-toolbox satcom-link
```

```
Ku-band link through a transparent transponder: 2.4 m dishes, 10 W, 2 Mbit/s
satellite at -30 deg seen from 40 N 35 W: azimuth 172.2, elevation 43.5 deg, 37515 km
uplink 14.25 GHz: EIRP 58.9 dBW, path loss 207.0 dB, satellite G/T 3 dB/K -> C/N0 83.5 dB-Hz
downlink 11.95 GHz: the carrier's share of 50 dBW is -11.8 dB, path loss 205.5 dB, terminal G/T 25.6 dB/K -> C/N0 86.9 dB-Hz
clear sky: C/N0 81.9 dB-Hz, Eb/N0 18.8 dB, margin 14.3 dB over the 4.5 dB needed
rain exceeded 0.1 % of the year (40 mm/h at 0.01 %): 3.5 dB up, 2.3 dB down -> margin 10.1 dB
jammer on the uplink, in the satellite's beam:
  bandwidth      EIRP to break the link    at 70 dBW: Eb/N0   J/S    power robbed
  barrage   36.0 MHz     66.7 dBW                        1.3 dB  11.1 dB    2.1 dB
  spot       2.4 MHz     55.0 dBW                      -10.3 dB  11.1 dB    2.1 dB
```

![Eb/N0 against jammer EIRP for barrage and spot noise; rain attenuation against percentage of the year](satcom/link.png)

- **The budget** is the link equation, `C/N0 = EIRP - L + G/T + 228.6`, for the uplink and the
  downlink, combined as `1 / (1/up + 1/down)`.
- **Rain** is Recommendations ITU-R P.838-3 (attenuation per km) and P.618-13 (attenuation
  exceeded for a percentage of the year). Both reproduce the ITU's own software validation
  examples to six figures (`tests/test_satcom.py`).
- **A jammer on the uplink** hurts in two ways. The transponder relays it, so the ground
  terminal hears it as noise (dashed line). And the transponder has only so much output power,
  shared in proportion to input power, so a strong jammer takes the carrier's share (dotted
  line). On this link the relayed jamming ends the link 18 dB before power robbing would.
- **Spot noise is cheaper than barrage** by the ratio of the bandwidths: 55 dBW on the carrier
  against 67 dBW across the whole transponder. The carrier's own EIRP is 59 dBW.
- **Spread spectrum** buys margin in the same currency: `tolerable_js_db` is the processing gain
  less the Eb/J0 the modem needs.

The amplifier is Saleh's travelling-wave tube, `P_out / P_sat = 4 p / (1 + p)^2`, or a linear one
that clips. Left out: the extra suppression of a weak signal by a strong one in a saturated
amplifier, and intermodulation.

### The ionosphere on the path

`satcom-link` also gives what the ionosphere does to the same path, from IRI's maps and IGRF-14
([`hf.md`](hf.md), "Through the ionosphere"):

```text
ionosphere on this path at 2026-12-21 15:00 UT (IRI maps, sunspot number 70):
     14250 MHz: 37 TECU along the path, delay    0.24 ns, Faraday rotation    0.1 deg, 0.0 to 0.1 through the day
       300 MHz: 37 TECU along the path, delay  548.08 ns, Faraday rotation  196.2 deg, 36.2 to 196.2 through the day
  (a fixed linear polarisation fades whenever the rotation passes an odd multiple of 90 deg; circular polarisation does not)
```

At Ku band it is nothing. At UHF the delay is half a microsecond and the polarisation turns by
more than half a turn over the day, which is why UHF satellite links use circular polarisation.
`transiono.faraday_loss_db` gives the mismatch loss of a linear link for any rotation.

## Finding the jammer through two satellites

```bash
ew-toolbox satcom-locate
ew-toolbox satcom-locate --hours 0,1,2        # three measurements an hour apart
```

```
Transmitter located through two satellites: 2 satellites at -30, -27 deg, 1 measurement(s), 0.5 us / 10 mHz
at the transmitter: TDOA 0.0852 ms, FDOA -12.702 Hz at 14.25 GHz
fix 3.3 km from the truth; 95 % ellipse 19.2 x 12.4 km, long axis 173 deg from north
95% ellipse coverage over 300 trials: 94.7%
one satellite's orbit wrong by (noise left out):
  1 km along the orbit                         fix moves    7.4 km
  1 km in height                               fix moves   16.9 km
  1 cm/s northward                             fix moves   18.5 km
  1 km along the orbit and 1 cm/s              fix moves   20.5 km
    the same, with a reference 1752 km away    fix moves    4.7 km
    the same, with a reference 537 km away     fix moves    1.5 km
    the same, with a reference 113 km away     fix moves    0.3 km
```

![The TDOA and FDOA lines crossing at the transmitter; the fix against its ellipse; what orbit errors do](satcom/locate.png)

A transmitter that reaches one satellite usually reaches its neighbour through a sidelobe. A
monitoring station that records both downlinks can measure the time difference (TDOA) and the
frequency difference (FDOA) between the two paths.

- **Left:** each measurement is a line on the Earth. The satellites are spread along the equator,
  so the TDOA line runs north-south; they drift north and south, so the FDOA line runs
  east-west. They cross at the transmitter. Here a kilometre east changes the TDOA by 0.20 us
  and a kilometre north changes the FDOA by 2.6 mHz.
- **Middle:** the solver is the toolbox's own, with the satellites as the moving platforms, and
  its ellipse is honest for measurement noise.
- **Right:** measurement noise is not what limits the method. An orbit known to a kilometre or a
  centimetre per second moves the fix by 7 to 19 km. The remedy is a reference transmitter at a
  known place, measured through the same two satellites: whatever its measurements differ from
  the prediction is taken as the model's error and subtracted. The closer the reference, the
  better it works.

**The ionosphere** adds a group delay and a Doppler shift to each uplink, and the two uplinks leave
the transmitter in slightly different directions. `ionosphere_bias` works out the difference:

```text
the ionosphere on the two uplinks (IRI maps, 2026-12-21 15 UT, noise left out):
  at   14250 MHz: TDOA bias   0.001 ns, FDOA bias  -0.0005 mHz, fix moves  0.000 km
  at     300 MHz: TDOA bias   2.812 ns, FDOA bias  -0.0227 mHz, fix moves  0.424 km
```

Even at UHF the two paths cross nearly the same ionosphere (the satellites are 3 degrees apart),
so the bias is a fraction of a kilometre: far less than a kilometre of orbit error does. Only the
uplinks are counted; the downlinks to the monitoring station are taken as known, as the rest of
the scene takes them.

The FDOA exists only because the two satellites move differently. `GeoSatellite` gives each a
small orbital inclination (0.05 and 0.03 degrees here), which is a few metres per second.

References: G. Maral and M. Bousquet, *Satellite Communications Systems*, ch. 5; A. A. M. Saleh,
IEEE Trans. Commun. 29(11), 1981; Recommendations ITU-R P.838-3 and P.618-13; K. C. Ho and
Y. T. Chan, IEEE TAES 33(3), 1997; D. P. Haworth et al., Int. J. Satellite Communications 15(4),
1997. Everything is generic and synthetic.
