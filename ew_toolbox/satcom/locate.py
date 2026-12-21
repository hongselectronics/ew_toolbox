"""Finding an uplink jammer from the two satellites that relay it.

A transmitter on the ground that reaches one satellite usually reaches its neighbour too,
through a sidelobe of its own antenna. A monitoring station that records both downlinks can
measure how much later the signal arrives through one satellite than through the other (TDOA)
and how much its frequency differs (FDOA). With the satellites' positions and velocities known,
each measurement puts the transmitter on a line on the Earth's surface, and the two lines cross
at it. The TDOA line runs roughly north-south and the FDOA line roughly east-west, because the
satellites are spread along the equator and drift mainly north and south.

The measurement model is the toolbox's own ``TDOAFDOA`` with the two satellites as the moving
platforms and the emitter held on the surface, so the fix and its ellipse come from the same
solver as every other scene. The downlink legs and the transponders' frequency translations are
taken as known and removed.

What limits the method in practice is not measurement noise but how well the satellites' orbits
are known. In the scene here a kilometre of position error or a centimetre per second of velocity
error moves the fix by 7 to 19 km, as much as the measurement noise does or more.
:func:`ephemeris_bias_km` works it out for any error, and :func:`calibrated`
shows the usual remedy: measure a transmitter at a known place through the same pair, and
subtract the error it reveals.

The ionosphere adds a little to each uplink: a group delay of 40.3 TEC / (c f^2) and a Doppler shift of
40.3 / (c f) times the rate of change of TEC. The two uplinks leave the transmitter in slightly different
directions, so the difference biases the TDOA and FDOA. :func:`ionosphere_bias` works it out from IRI's maps
(:mod:`ew_toolbox.hf.transiono`). At Ku band it is negligible; at UHF it is not.

References: K. C. Ho and Y. T. Chan, "Geolocation of a known altitude object from TDOA and FDOA
measurements," IEEE TAES 33(3), 1997; D. P. Haworth et al., "Interference localization for
EUTELSAT satellites: the first European transmitter location system," Int. J. Satellite
Communications 15(4), 1997. Everything here is generic and synthetic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geoloc.geodesy import LocalFrame
from ..geoloc.observables import TDOAFDOA
from ..geoloc.scenarios import Scene
from ..geoloc.solver import Fix, locate
from .geometry import GeoSatellite

DEFAULT_FRAME = (35.0, -35.0, 0.0)          # a point in mid-ocean


def jammer_scene(emitter_km=(120.0, 80.0), sat_lons=(-30.0, -27.0), inclinations_deg=(0.05, 0.03),
                 phases_deg=(0.0, 90.0), f_up_hz: float = 14.25e9, times_s=(0.0,), sigma_tdoa_us: float = 0.5,
                 sigma_fdoa_mhz: float = 10.0, frame=DEFAULT_FRAME) -> Scene:
    """A transmitter at sea level relayed by two neighbouring geostationary satellites.

    ``sigma_tdoa_us`` is in microseconds and ``sigma_fdoa_mhz`` in millihertz. ``times_s`` lists the
    instants of the measurements; hours apart, they see the satellites moving differently.
    """
    fr = LocalFrame(*frame)
    sats = [GeoSatellite(lon, inc, ph, f"SAT {chr(65 + i)}")
            for i, (lon, inc, ph) in enumerate(zip(sat_lons, inclinations_deg, phases_deg))]
    prob = TDOAFDOA(sats, f_up_hz, times_s, sigma_tdoa_us * 1e-6, sigma_fdoa_mhz * 1e-3)
    return Scene(fr, prob, fr.ground(*emitter_km), fr.h, np.zeros((len(sats), 2)),
                 f"{len(sats)} satellites at {', '.join(f'{lon:g}' for lon in sat_lons)} deg, "
                 f"{len(prob.times)} measurement(s), {sigma_tdoa_us:g} us / {sigma_fdoa_mhz:g} mHz")


def locate_jammer(scene: Scene, z, problem=None, half_km: float = 1500.0, n_grid: int = 301) -> Fix:
    """Fix on the surface from the measurements ``z``, searching ``half_km`` either side of the frame's origin."""
    return locate(problem or scene.problem, z, scene.frame, scene.h_m, half_km=half_km, n_grid=n_grid)


@dataclass(frozen=True)
class Misplaced:
    """A satellite believed to be where it is not: its true state plus a constant error."""

    sat: object
    dpos_m: tuple = (0.0, 0.0, 0.0)
    dvel_ms: tuple = (0.0, 0.0, 0.0)

    def state(self, t: float):
        pos, vel = self.sat.state(t)
        return pos + np.asarray(self.dpos_m, float), vel + np.asarray(self.dvel_ms, float)


def believed(scene: Scene, dpos_m=(0.0, 0.0, 0.0), dvel_ms=(0.0, 0.0, 0.0), which: int = 1) -> TDOAFDOA:
    """The same problem as the solver would set it up with satellite ``which`` wrong by the given amounts."""
    p = scene.problem
    sats = [Misplaced(s, tuple(dpos_m), tuple(dvel_ms)) if i == which else s for i, s in enumerate(p.platforms)]
    return TDOAFDOA(sats, p.f0, p.times, p.sig[0], p.sig[1])


def ephemeris_bias_km(scene: Scene, dpos_m=(0.0, 0.0, 0.0), dvel_ms=(0.0, 0.0, 0.0)) -> float:
    """How far the fix moves when one satellite's orbit is wrong by ``dpos_m`` and ``dvel_ms`` (noise-free)."""
    fix = locate(believed(scene, dpos_m, dvel_ms), scene.problem.model(scene.x_true), scene.frame, scene.h_m,
                 x0=scene.x_true)
    return float(np.hypot(*fix.offset_en(scene.x_true))) / 1e3


def calibrated(scene: Scene, z, wrong: TDOAFDOA, reference_km, z_reference) -> Fix:
    """Fix with a wrong orbit, corrected by a reference transmitter at a known place.

    ``z_reference`` are the reference's measurements through the same satellites. Whatever they differ
    from the wrong model's prediction for the known place is taken to be the model's error and
    subtracted from the target's measurements. The correction is exact at the reference and
    fades with distance from it.
    """
    ref = scene.frame.ground(*reference_km)
    corrected = np.asarray(z, float) - (np.asarray(z_reference, float) - wrong.model(ref))
    return locate_jammer(scene, corrected, wrong)


@dataclass
class IonoBias:
    f_hz: float
    stec_tecu: tuple            # slant TEC towards each satellite
    tdoa_bias_s: float
    fdoa_bias_hz: float
    fix_shift_km: float


def ionosphere_bias(scene: Scene, when, ssn: float = 70.0, f_hz: float | None = None) -> IonoBias:
    """What the ionosphere on the two uplinks does to the TDOA, the FDOA and the fix (noise left out).

    ``f_hz`` defaults to the scene's uplink frequency; give another to see the same geometry at, say, UHF
    (the scene is rebuilt at that frequency so the FDOA scales with it).
    """
    from ..geoloc.geodesy import ecef2lla
    from ..hf import transiono

    f = scene.problem.f0 if f_hz is None else float(f_hz)
    sc = scene
    if f_hz is not None and f != scene.problem.f0:
        p = scene.problem
        prob = TDOAFDOA(p.platforms, f, p.times, p.sig[0], p.sig[1])
        sc = Scene(scene.frame, prob, scene.x_true, scene.h_m, scene.sensors_en_km, scene.note)
    lat, lon, _ = ecef2lla(np.asarray(sc.x_true, dtype=float))
    lat, lon = float(np.squeeze(lat)), float(np.squeeze(lon))
    k = 40.3 / transiono.C
    bias = []
    stecs = []
    for t in sc.problem.times:
        from datetime import timedelta
        at = when + timedelta(seconds=float(t))
        rates = [transiono.stec_rate(lat, lon, p.state(t)[0], at, ssn) for p in sc.problem.platforms]
        stecs = [r[0] / 1e16 for r in rates]
        tdoa = [k * (rates[i][0] - rates[0][0]) / f ** 2 for i in range(1, len(rates))]
        fdoa = [k * (rates[i][1] - rates[0][1]) / f for i in range(1, len(rates))]
        bias += tdoa + fdoa
    bias = np.array(bias)
    clean = sc.problem.model(sc.x_true)
    fix = locate_jammer(sc, clean + bias)
    shift = float(np.hypot(*fix.offset_en(sc.x_true))) / 1e3
    n = len(sc.problem.platforms) - 1
    return IonoBias(f, tuple(stecs), float(bias[0]), float(bias[n]), shift)
