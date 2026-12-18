"""Emitter geolocation from TDOA, FDOA, AOA and received power on a WGS-84 Earth.

Measurement models (:mod:`.observables`), one surface solver with honest
error ellipses (:mod:`.solver`), the signal processing that produces the
measurements (:mod:`.dsp`: cross-correlation, Cramer-Rao bound,
cross-ambiguity function) and ready-made scenes (:mod:`.scenarios`).
Plotting lives in :mod:`.plots` and is imported on demand.
"""

from .dsp import (
    caf_peak,
    cross_ambiguity,
    frac_delay,
    rms_bandwidth_hz,
    tdoa_crlb_s,
    xcorr_delay,
)
from .geodesy import LocalFrame, azimuth, ecef2lla, enu_basis, lla2ecef, project_to_surface
from .observables import AOA, TDOA, TDOAFDOA, LinearTrack, ScanAngle, Stacked
from .rss import DRSS, RSS, path_loss_db, range_band_km, range_from_power_m, range_sigma_fraction
from .scenarios import Scene, aoa_scene, fdoa_scene, power_scene, tdoa_scene
from .solver import (
    Fix,
    error_ellipse,
    gdop_map,
    locate,
    monte_carlo_coverage,
    wrap_angle,
)

__all__ = [
    "AOA",
    "DRSS",
    "RSS",
    "TDOA",
    "TDOAFDOA",
    "Fix",
    "LinearTrack",
    "LocalFrame",
    "ScanAngle",
    "Scene",
    "Stacked",
    "aoa_scene",
    "azimuth",
    "caf_peak",
    "cross_ambiguity",
    "ecef2lla",
    "enu_basis",
    "error_ellipse",
    "fdoa_scene",
    "frac_delay",
    "gdop_map",
    "lla2ecef",
    "locate",
    "monte_carlo_coverage",
    "path_loss_db",
    "power_scene",
    "project_to_surface",
    "range_band_km",
    "range_from_power_m",
    "range_sigma_fraction",
    "rms_bandwidth_hz",
    "tdoa_crlb_s",
    "tdoa_scene",
    "wrap_angle",
    "xcorr_delay",
]
